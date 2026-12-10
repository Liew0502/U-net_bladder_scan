function write_phase1_reports(T, unmatched, datasetRoot, outputDir)
% Aggregate finite case-level measurements and document data-quality rules.
numeric = varfun(@isnumeric, T, 'OutputFormat','uniform');
metrics = string(T.Properties.VariableNames(numeric))';
metrics = setdiff(metrics, ["ImageFiles","MaskFiles","InstitutionCode","TrialCode", ...
    "ThroughAxis","AxialAxis","ImageQFormCode","ImageSFormCode","MaskQFormCode","MaskSFormCode"], 'stable');
n = zeros(size(metrics));
statistics = nan(numel(metrics),5);
for k = 1:numel(metrics)
    x = T.(metrics(k));
    x = x(isfinite(x));
    n(k) = numel(x);
    if ~isempty(x)
        statistics(k,:) = [min(x), max(x), mean(x), median(x), std(x)];
    end
end
summary = table(metrics,n,statistics(:,1),statistics(:,2),statistics(:,3), ...
    statistics(:,4),statistics(:,5), 'VariableNames', ...
    {'Metric','N','Minimum','Maximum','Mean','Median','SampleSD'});
writetable(summary, fullfile(outputDir,'Dataset_Summary.csv'));

f = fopen(fullfile(outputDir,'Data_Quality_Report.txt'),'wt','n','UTF-8');
assert(f >= 0, 'Cannot write data quality report.');
cleanup = onCleanup(@() fclose(f));
fprintf(f,'KIB4027 | PHASE 1 DATA QUALITY REPORT\n\n');
fprintf(f,'Input root: %s\n',datasetRoot);
fprintf(f,'Expected: 50 labeled pairs. Discovered: %d case IDs, %d MRI files, %d mask files, %d complete filename pairs.\n', ...
    height(T),sum(T.ImageFiles),sum(T.MaskFiles),nnz(T.ImageFiles==1 & T.MaskFiles==1));
fprintf(f,'Fully read: %d MRIs, %d masks. Unrecognized files: %d.\n', ...
    nnz(T.ImageRead),nnz(T.MaskRead),numel(unmatched));
for p = unmatched', fprintf(f,'  %s\n',p); end
folders = dir(fullfile(datasetRoot,'**','*'));
folders = folders([folders.isdir] & ~ismember(string({folders.name}),[".",".."]));
fprintf(f,'Directory tree (relative to input root):\n');
for k = 1:numel(folders)
    path = fullfile(folders(k).folder,folders(k).name);
    fprintf(f,'  %s\n',path(strlength(string(datasetRoot))+2:end));
end
fprintf(f,'Naming: <case_id>_img.nii and <case_id>_mask.nii, single-file NIfTI.\n');
fprintf(f,'Case IDs are text. Preserve leading zeros when importing CSV in Excel.\n');
fprintf(f,'Duplicate checks: filename-role multiplicity and SHA-256 of complete file and stored voxel payload per role.\n');
fprintf(f,'Cases with duplicate fingerprints: %d. Cases with read or analysis errors: %d.\n', ...
    nnz(contains(T.Flags,"Duplicate ")),nnz(contains(T.Flags,"read or analysis failed")));
fprintf(f,'Duplicate checks do not establish whether different acquisitions belong to the same person.\n');
fprintf(f,'Source: Cross-institution Male Pelvic Structures, Zenodo v1 (DOI 10.5281/zenodo.7013610).\n');
fprintf(f,'Public index matches: %d institution code 1, %d trial code 1, %d trial code 2.\n', ...
    nnz(T.InstitutionCode==1),nnz(T.TrialCode==1),nnz(T.TrialCode==2));
fprintf(f,'Indexes: https://zenodo.org/records/7013610/files/institution.txt and /files/trial.txt.\n');
fprintf(f,'Index files identify sources by code. Institution name was not inferred.\n\n');

fprintf(f,'GEOMETRY AND ALIGNMENT\n');
printCounts(f, 'MRI acquisition planes', T.AcquisitionPlane(T.ImageRead));
printCounts(f, 'MRI axis codes (in array order)', T.ImageAxisCodes(T.ImageRead));
printCounts(f, 'MRI header spatial units', T.ImageUnits(T.ImageRead));
printCounts(f, 'Mask header spatial units', T.MaskUnits(T.MaskRead));
printCounts(f, 'MRI selected transform', T.ImageForm(T.ImageRead));
printCounts(f, 'Mask selected transform', T.MaskForm(T.MaskRead));
fprintf(f,'Through-plane axis: coded slice_dim when provided, otherwise unique coarsest spacing. Plane comes from the affine-plane normal (within 15 degrees).\n');
fprintf(f,'Paired grids agreeing within 0.01 mm at all 8 voxel-center corners: %d of %d readable pairs.\n', ...
    nnz(T.GridMatch),nnz(T.ImageRead & T.MaskRead));
for k = find(isfinite(T.CornerDelta_mm) & ~T.GridMatch)'
    fprintf(f,'  %s: corner offset %.4f mm (%.4f mask voxels); origin offset %.4f mm.\n', ...
        T.CaseID(k),T.CornerDelta_mm(k),T.CornerDelta_maskVoxels(k),T.OriginDelta_mm(k));
end
fprintf(f,'A corner offset below 0.5 mask voxels bounds every voxel-center displacement below half a voxel. An equivalent nearest-index mapping does not make the affines equal.\n');
fprintf(f,'Transforms stored in row-major order, voxel coordinates zero-based, world coordinates RAS. Active sform is preferred over qform.\n');
fprintf(f,'Unknown spatial units are treated as millimetres for this cohort. Compare paired spacing, anatomy and the published MRI protocol before interpreting physical values.\n');
fprintf(f,'FOV = dimension times voxel spacing along each array axis. PatientCoverage fields give the RAS bounding box extents including voxel widths.\n');
fprintf(f,'Alignment overlays show selected slices and supplement the header comparison. They do not establish annotation accuracy slice by slice.\n');
printMetrics(f,summary,["Dim1","Dim2","Dim3","SliceCount","Spacing1_mm","Spacing2_mm","Spacing3_mm", ...
    "FOV1_mm","FOV2_mm","FOV3_mm","ThroughToInPlane","AcquisitionObliquity_deg","CornerDelta_mm"]);

fprintf(f,'\nINTENSITIES\n');
printCounts(f,'MRI stored MATLAB type',T.ImageType(T.ImageRead));
for type = unique(T.ImageType(T.ImageRead))'
    group = T.ImageType==type & isfinite(T.P99);
    if any(group)
        fprintf(f,'  %s P99 range: %.5g to %.5g.\n',type,min(T.P99(group)),max(T.P99(group)));
    end
end
fprintf(f,'%d nonfinite voxels across readable MRIs. %d constant volumes.\n', ...
    sum(T.MRIInvalid,'omitnan'),nnz(T.ConstantMRI));
fprintf(f,'Statistics use finite, NIfTI-scaled voxels and include background. SD is the sample SD. Nonzero P01/P99 are candidate window references.\n');
fprintf(f,'Exact zero and the four in-plane corner patches (5%% of width and height) are background proxies. Neither is an anatomical body mask.\n');
fprintf(f,'Intensity outliers: per-case max, mean, SD or P99 more than 3.5 scaled median absolute deviations from the median on the natural log scale. Flags prompt review.\n');
printMetrics(f,summary,["MRIMin","MRIMax","MRIMean","MRISD","P005","P01","P05","P50", ...
    "P95","P99","P995","ZeroPercent","NegativePercent","CornerMedian","CornerZeroPercent","NonzeroP01","NonzeroP99"]);

fprintf(f,'\nREFERENCE MASKS\n');
allLabels = unique(split(strjoin(T.Labels(T.MaskRead),"|"),"|"));
fprintf(f,'Unique labels: %s. Readable masks with label 1: %d/%d.\n', ...
    strjoin(allLabels,", "),nnz(T.HasBladder),nnz(T.MaskRead));
fprintf(f,'Label 1 is bladder. Background for the binary task is every other voxel. Volume uses the affine voxel determinant / 1000.\n');
fprintf(f,'Bladder-positive axial slices: %d. Bladder-negative axial slices: %d.\n', ...
    sum(T.PositiveAxialSlices,'omitnan'),sum(T.NegativeAxialSlices,'omitnan'));
fprintf(f,'Disconnected region check uses 26-neighbour connectivity in the native 3D voxel grid. Secondary components smaller than 10 voxels are counted separately.\n');
fprintf(f,'Bladder reaches an array edge in %d masks, including %d at the first or last axial slice.\n', ...
    nnz(T.BladderTouchesArrayEdge==1),nnz(T.BladderTouchesAxialEnd==1));
fprintf(f,'With native array ordering: %d first-slice and %d last-slice contacts (%d both). These can reflect limited scan coverage.\n', ...
    nnz(T.FirstAxialSliceBladderVoxels>0),nnz(T.LastAxialSliceBladderVoxels>0), ...
    nnz(T.FirstAxialSliceBladderVoxels>0 & T.LastAxialSliceBladderVoxels>0));
for k = find(T.Components26>1)'
    fprintf(f,'  %s: %d disconnected regions, secondary component %d voxels.\n', ...
        T.CaseID(k),T.Components26(k),T.SecondComponentVoxels(k));
end
printMetrics(f,summary,["BladderVoxels","BladderVolume_mL","PositiveAxialSlices","NegativeAxialSlices", ...
    "ForegroundPercent","ForegroundToBackground","Components26","LargestComponentPercent", ...
    "SecondComponentVoxels","BladderInsideMRIExactZeroPercent"]);
fprintf(f,'\nCASES TO REVIEW\n');
for k = find(T.Flags ~= "")'
    fprintf(f,'%s | %s\n',T.CaseID(k),T.Flags(k));
end
fprintf(f,'Every discovered case is listed in the inventory. Empty measurements represent unavailable results.\n');

fprintf(f,'\nMATLAB ENVIRONMENT\n');
fprintf(f,'MATLAB %s\n',version);
features = ["Image_Toolbox", "Medical_Imaging_Toolbox", "Neural_Network_Toolbox", ...
    "Video_and_Image_Blockset", "Distrib_Computing_Toolbox"];
commands = ["niftiread","medicalVolume","trainnet","unet","gpuDevice"];
for k = 1:numel(features)
    fprintf(f,'%s: feature license test = %d, function path = %s\n', ...
        features(k),license('test',features(k)),which(commands(k)));
end
fprintf(f,'Installed products reported by MATLAB:\n');
products = ver;
for k = 1:numel(products)
    fprintf(f,'  %s %s %s\n',products(k).Name,products(k).Version,products(k).Release);
end
try
    device = gpuDevice;
    fprintf(f,'GPU: %s | compute capability %s | driver %s | available %d | supported %d\n', ...
        device.Name,device.ComputeCapability,device.GraphicsDriverVersion, ...
        device.DeviceAvailable,device.DeviceSupported);
    fprintf(f,'MATLAB GPU memory snapshot: %.2f GiB total, %.2f GiB available.\n', ...
        device.TotalMemory/2^30,device.AvailableMemory/2^30);
    assert(gather(sum(gpuArray(single([1 2]))))==3);
    fprintf(f,'GPU allocation and arithmetic passed.\n');
catch err
    fprintf(f,'GPU probe: %s\n',err.message);
end
try
    trainingOptions('adam','ExecutionEnvironment','gpu','MiniBatchSize',2);
    fprintf(f,'Modern U-Net prerequisites: unet callable path present = %d; trainnet path present = %d; GPU training options accepted.\n', ...
        ~isempty(which('unet')),~isempty(which('trainnet')));
catch err
    fprintf(f,'Training options probe: %s\n',err.message);
end
fprintf(f,'The probes did not construct a network or run training.\n');
writeConfig(T, outputDir);
end

function printCounts(f,titleText,values)
fprintf(f,'%s:',titleText);
for value = unique(values)'
    fprintf(f,' %s=%d',value,nnz(values==value));
end
fprintf(f,'\n');
end

function printMetrics(f,S,list)
fprintf(f,'%-36s %4s %12s %12s %12s %12s\n','Measurement','N','Minimum','Maximum','Mean','Median');
for metric = list
    r = S(S.Metric==metric,:);
    fprintf(f,'%-36s %4d %12.5g %12.5g %12.5g %12.5g\n', ...
        r.Metric,r.N,r.Minimum,r.Maximum,r.Mean,r.Median);
end
end

function writeConfig(T, outputDir)
f = fopen(fullfile(outputDir,'Proposed_Preprocessing_Config.txt'),'wt','n','UTF-8');
assert(f >= 0, 'Cannot write proposed preprocessing config.');
cleanup = onCleanup(@() fclose(f));
fprintf(f,'KIB4027 | CANDIDATE PREPROCESSING FOR PHASE 2 REVIEW\n\n');
valid = T.ImageRead;
hasReference = T.ImageRead & T.MaskRead & T.HasBladder;
labeled = hasReference & T.GridMatch;
slices = T.AxialSlices(valid);
fprintf(f,'MEASURED\n');
fprintf(f,'%d readable MRI volumes, %d verified image/mask grids with label 1.\n',nnz(valid),nnz(labeled));
fprintf(f,'Available label 1 masks: %d. Missing masks: %d. Paired grids above 0.01 mm tolerance: %d.\n', ...
    nnz(T.MaskRead & T.HasBladder),nnz(T.MaskFiles==0),nnz(isfinite(T.CornerDelta_mm)&~T.GridMatch));
fprintf(f,'Acquisition-axis inference: %d/%d axial. In-plane spacing %.3f to %.3f mm. Through-plane %.3f to %.3f mm.\n', ...
    nnz(T.AcquisitionPlane(valid)=="axial"),nnz(valid),min(T.InPlaneMin_mm(valid)), ...
    max(T.InPlaneMax_mm(valid)),min(T.ThroughPlane_mm(valid)),max(T.ThroughPlane_mm(valid)));
fprintf(f,'Largest in-plane FOV: %.1f mm. Median anisotropy ratio: %.2f.\n', ...
    max(T{valid,{'FOV1_mm','FOV2_mm'}},[],'all'),median(T.ThroughToInPlane(valid),'omitnan'));
fprintf(f,'Axial slices across all MRIs: %d, mean %.2f per scan. Axial slices with a bladder reference: %d.\n', ...
    sum(slices,'omitnan'),mean(slices,'omitnan'),sum(T.AxialSlices(hasReference),'omitnan'));
fprintf(f,'Axial slices passing the strict grid check: %d.\n',sum(T.AxialSlices(labeled),'omitnan'));
fprintf(f,'Whole-scan zeros range from %.3g%% to %.3g%%. Nonzero P99 ranges from %.3g to %.3g.\n', ...
    min(T.ZeroPercent(valid)),max(T.ZeroPercent(valid)),min(T.NonzeroP99(valid)),max(T.NonzeroP99(valid)));
if nnz(labeled) >= 30
    counts = sort(T.AxialSlices(labeled));
    fprintf(f,'Any 30 cases passing the strict grid check: estimated %d slices (30 x mean); possible total %d–%d before stratification.\n', ...
        round(30*mean(counts)),sum(counts(1:30)),sum(counts(end-29:end)));
    fprintf(f,'Expected positive/negative slices for those 30 using cohort averages: approximately %d/%d.\n', ...
        round(30*mean(T.PositiveAxialSlices(labeled))),round(30*mean(T.NegativeAxialSlices(labeled))));
end
if nnz(hasReference) >= 30
    counts = sort(T.AxialSlices(hasReference));
    fprintf(f,'Any 30 cases with a reference, pending grid review: estimated %d slices (30 x mean); possible total %d–%d before stratification.\n', ...
        round(30*mean(counts)),sum(counts(1:30)),sum(counts(end-29:end)));
end

fprintf(f,'\nRECOMMENDATIONS FOR REVIEW\n');
fprintf(f,'Use 2D native axial slices for both baselines if the reported geometry supports it. Preserve through-plane spacing and original geometry.\n');
fprintf(f,'For consistent physical scale, pilot a common 1.0 mm in-plane grid. This preserves native 1 mm cases and downsamples finer scans.\n');
fprintf(f,'Check 0.8 mm in-plane as a sensitivity setting on development cases, particularly for small bladder contours.\n');
for step = [1.0 0.8]
    covered = all(T{valid,{'FOV1_mm','FOV2_mm'}} <= 256*step + 0.01, 2);
    fprintf(f,'At %.1f mm/pixel, 256 x 256 nominal coverage is %.1f mm and fits %d/%d existing in-plane FOVs without cropping (0.01 mm tolerance).\n', ...
        step,256*step,nnz(covered),nnz(valid));
end
fprintf(f,'At 1.0 mm, resize only through the physical in-plane resampling, then center-pad smaller fields. Record transforms and pad widths.\n');
fprintf(f,'If a finer grid would clip a scan, prefer a larger canvas divisible by the network stride or use an image-only crop with coverage checks.\n');
fprintf(f,'Use anti-aliased linear downsampling for MRI and nearest-neighbor for label masks. Return predictions to the reference MRI grid for scoring.\n');
fprintf(f,'Compare per-volume P1–P99 clipping and [0,1] scaling on a reproducible MRI-only support region with robust median/IQR scaling.\n');
fprintf(f,'Keep valid nonzero MRI signal. Inspect nonzero corner background and apparent padding before setting the support rule.\n');
fprintf(f,'Begin without denoising or bias-field correction. Consider either only if review of development scans shows a recurring artifact and a validation comparison supports the added step. Histogram spread alone does not diagnose bias fields or noise.\n');
if nnz(hasReference) < 50
    fprintf(f,'A 30/10/10 labeled split needs 50 readable cases with bladder references. Resolve missing or unreadable references, or agree on an adjusted split.\n');
else
    fprintf(f,'The case count supports a 30/10/10 patient-level split once the group agrees on the flagged grid discrepancies.\n');
end
fprintf(f,'No split IDs are assigned in Phase 1.\n');
fprintf(f,'Review the grid discrepancies and boundary contacts before freezing inclusion rules. Preserve original labels and document any adopted alignment tolerance.\n');
fprintf(f,'GPU starting point for Phase 2: 256 x 256 grayscale single-precision inputs, 3 or 4 downsampling levels, 16–32 initial filters, minibatch 2–4.\n');
fprintf(f,'Each raw single-precision input slice is 0.25 MiB. Training memory is dominated by feature maps, gradients and optimizer state. Confirm headroom with a small pilot in Phase 2.\n');
fprintf(f,'Read slices on demand if host memory is tight. Augment image and mask together on training cases only. Keep label 1 and background examples.\n');
end
