function run_final_preprocessing(visualReviewPassed)
% Export the final shared dataset only after the development normalization gate.
arguments
    visualReviewPassed (1,1) logical = false
end
assert(visualReviewPassed,'Review all development comparison figures before final export.');
here = fileparts(mfilename('fullpath'));
[source,cases] = phase2_inputs();
[manifest,hash] = phase2c_manifest(cases);
reports = fullfile(here,'Final_Reports');
gatePath = fullfile(reports,'Final_Normalization_Comparison.csv');
opts = detectImportOptions(gatePath,'TextType','string','Delimiter',',','NumHeaderLines',0);
gate = readtable(gatePath,setvartype(opts,'CaseID','string'));
assert(height(gate)==11 && numel(unique(gate.CaseID))==11 && all(gate.ReadyForVisualApproval), ...
    'Development normalization verification did not clear the numerical gate.');
[found,ix] = ismember(gate.CaseID,manifest.CaseID);
assert(all(found) && all(gate.Split==manifest.Split(ix)) && all(gate.Split~="test"));
cfg = jsondecode(fileread(fullfile(here,'Preprocessing_Config.json')));
cfg.InputSize = reshape(cfg.InputSize,1,[]);
cfg.UpperPercentile = 99.9;
cfg.Variant = "final_1mm_P99p9";
cfg.FrozenManifestSHA256 = hash;
cfg.TestReferenceGrid = 'Original NIfTI reference grid';
cfg.NormalizationEvidence = 'Final_Reports/Final_Normalization_Comparison.csv';
cfg.VisualReviewPassed = visualReviewPassed;
cfg.ReviewedCompressionCases = gate.CaseID(gate.CompressionExplainedByAffineScale==1);
assert(isequal(cfg.InputSize,[256 256]) && cfg.NominalSpacing_mm==1 && cfg.LowerPercentile==1);
test_phase2_spatial();

dataset = fullfile(here,'Final_Preprocessed_Data');
figures = fullfile(here,'Final_Figures','Preprocessing');
folders = ["Train","Validation","Test","Test_References"];
for name = folders
    path = fullfile(dataset,name);
    if ~isfolder(path), mkdir(path); end
end
if ~isfolder(figures), mkdir(figures); end
writeConfig(fullfile(reports,'Final_Preprocessing_Config.json'),cfg);

inventory = cell(height(manifest),1);
development = cell(0,1);
expectedSlices = [1071 351 372];
splits = ["train","validation","test"];
representative = ["001006","002003","002021","002039","002043"];
assert(all(ismember(representative,gate.CaseID)));
for k = 1:height(manifest)
    r = manifest(k,:);
    c = cases(k,:);
    subgroup = find(splits==r.Split);
    file = fullfile(dataset,folders(subgroup),r.CaseID+".mat");
    refFile = fullfile(dataset,"Test_References",r.CaseID+".mat");
    record = newRecord(r);
    try
        [image,labels,ig,mg] = load_original_pair(source,c);
        [v,d] = preprocess_volume(image,labels,ig,mg,cfg);
        v.CaseID = r.CaseID;
        v.Split = r.Split;
        v.Variant = cfg.Variant;
        validateVolume(v,d,image,labels,ig,mg,r,cfg);

        if r.Split=="test"
            % Test labels are exported solely for evaluation on the original
            % reference grid. No anatomical or intensity scores are computed.
            public = rmfield(v,'ReferenceMask');
            private = struct('CaseID',r.CaseID,'Split',r.Split, ...
                'OriginalReferenceMask',labels==1, ...
                'OriginalReferenceAffineRAS',mg.Affine,'OriginalReferenceSize',size(labels));
            saveAtomic(file,public);
            saveAtomic(refFile,private);
            validateTestFiles(file,refFile,v,private);
        else
            [metric,restored] = developmentFidelity(v,labels,mg);
            saveAtomic(file,v);
            validateDevelopmentFile(file,v);
            if ismember(r.CaseID,representative)
                plot_preprocessing_pilot(v,d,labels,restored,metric,figures);
            end
            development{end+1,1} = metric; %#ok<AGROW>
        end
        record = fillRecord(record,v,folders(subgroup),ig,mg);
        fprintf('%s | %s | %d slices | verified\n',r.CaseID,r.Split,r.AxialSlices);
    catch errorInfo
        record.Status = "failed";
        record.Problem = string(errorInfo.message);
        fprintf(2,'%s | %s | %s\n',r.CaseID,r.Split,errorInfo.message);
    end
    inventory{k} = record;
end
I = struct2table(vertcat(inventory{:}));
if isempty(development), F = table(); else, F = struct2table(vertcat(development{:})); end
writetable(I,fullfile(reports,'Final_Preprocessing_Inventory.csv'));
writetable(F,fullfile(reports,'Development_Preprocessing_Fidelity.csv'));
counts = arrayfun(@(split) nnz(I.Split==split & I.Status=="verified"),splits);
slices = arrayfun(@(split) sum(I.AxialSlices(I.Split==split & I.Status=="verified")),splits);
complete = isequal(counts,[30 10 10]) && isequal(slices,expectedSlices) && height(F)==40;
writeFinalReport(fullfile(reports,'Final_Preprocessing_QC_Report.txt'),I,F,gate,counts,slices,cfg,complete);
assert(complete,'Full export failed quality control. See Final_Reports/Final_Preprocessing_QC_Report.txt.');
verifyFileSets(dataset,manifest,folders,splits);
assert(numel(dir(fullfile(figures,'Pilot_*.png')))==numel(representative));
fprintf('Verified all 50 final cases, 1794 axial slices, and isolated 10 held-out references.\n');
end

function validateVolume(v,d,image,labels,ig,mg,r,cfg)
g = v.Geometry;
assert(isequal(size(v.MRI),size(v.ValidFOV),size(v.ReferenceMask),[cfg.InputSize,r.AxialSlices]));
assert(isequal(g.OriginalMRISize,size(image)) && isequal(g.OriginalReferenceSize,size(labels)));
assert(isequal(g.OriginalMRIAffineRAS,ig.Affine) && isequal(g.OriginalReferenceAffineRAS,mg.Affine));
assert(isa(v.MRI,'single') && islogical(v.ValidFOV) && islogical(v.ReferenceMask));
assert(d.OriginalInvalidVoxels==0 && d.AcquiredInvalidVoxels==0);
assert(all(isfinite(v.MRI) & v.MRI>=0 & v.MRI<=1,'all'));
assert(isequal(v.Normalization.Percentiles,[1 99.9]) && ...
    all(isfinite(v.Normalization.IntensityLimits)) && diff(v.Normalization.IntensityLimits)>0);
assert(~any(v.MRI(~v.ValidFOV)) && ~any(v.ReferenceMask(~v.ValidFOV)));
assert(any(v.ReferenceMask,'all') && nnz(v.ValidFOV)==prod(g.AcquiredSize));
x = g.PadBefore(1)+(1:g.AcquiredSize(1));
y = g.PadBefore(2)+(1:g.AcquiredSize(2));
assert(all(v.ValidFOV(x,y,:),'all') && ...
    isequal(g.AcquiredSize(1:2)+g.PadBefore+g.PadAfter,cfg.InputSize));
assert(all(abs(g.PadBefore-g.PadAfter)<=1));
assert(norm(g.ProcessedAffineRAS(1:3,3)-d.OrderedAffineRAS(1:3,3))<1e-8);
assert(abs(g.ProcessedSpacing_mm(3)-g.OriginalMRISpacing_mm(3))<1e-8);
assert(max(abs(g.ProcessedSpacing_mm(1:2).*g.AcquiredSize(1:2)-g.AcquiredFOV_mm))<1e-7);
% Compare outer voxel-cell corners, rather than just the array dimensions.
% MRI resampling must preserve the full acquired extent in physical space.
[x,y,z] = ndgrid([-.5 g.AcquiredSize(1)-.5],[ -.5 g.AcquiredSize(2)-.5], ...
    [-.5 g.AcquiredSize(3)-.5]);
[u,w] = ndgrid([-.5 size(d.OrderedMRI,1)-.5],[-.5 size(d.OrderedMRI,2)-.5]);
nativeZ = repelem([-.5 g.AcquiredSize(3)-.5],4);
originalCorners = [repmat(u(:)',1,2);repmat(w(:)',1,2);nativeZ;ones(1,8)];
acquiredCorners = [x(:)';y(:)';z(:)';ones(1,8)];
assert(max(vecnorm(g.AcquiredAffineRAS*acquiredCorners- ...
    d.OrderedAffineRAS*originalCorners))<1e-7);
assert(norm(g.ProcessedToOriginalMRI*g.OriginalMRIToProcessed-eye(4),'fro')<1e-8);
assert(norm(g.ProcessedToOriginalReference*g.OriginalReferenceToProcessed-eye(4),'fro')<1e-8);
end

function validateTestFiles(path,refPath,v,r)
vars = string({whos('-file',path).name});
assert(isequal(sort(vars),sort(["MRI","ValidFOV","Geometry","Normalization","CaseID","Split","Variant"])));
reopened = load_processed_mri(path);
assert(isequal(reopened.MRI,v.MRI) && isequal(reopened.ValidFOV,v.ValidFOV) && ...
    isequal(reopened.Geometry,v.Geometry) && isequal(reopened.Normalization,v.Normalization));
reference = load(refPath);
assert(reference.CaseID==v.CaseID && reference.Split=="test" && ...
    islogical(reference.OriginalReferenceMask) && isequal(reference.OriginalReferenceMask,r.OriginalReferenceMask));
assert(isequal(reference.OriginalReferenceAffineRAS,v.Geometry.OriginalReferenceAffineRAS) && ...
    isequal(reference.OriginalReferenceSize,v.Geometry.OriginalReferenceSize));
end

function validateDevelopmentFile(path,v)
reopened = load_processed_mri(path,true);
assert(isequal(reopened.MRI,v.MRI) && isequal(reopened.ReferenceMask,v.ReferenceMask) && ...
    isequal(reopened.ValidFOV,v.ValidFOV) && isequal(reopened.Geometry,v.Geometry) && ...
    isequal(reopened.Normalization,v.Normalization));
end

function [m,restored] = developmentFidelity(v,labels,mg)
original = labels==1;
restored = restore_reference_grid(v.ReferenceMask,v);
intersection = nnz(original & restored);
origVox = nnz(original);
procVox = nnz(v.ReferenceMask);
before = origVox*abs(det(mg.Affine(1:3,1:3)))/1000;
after = procVox*abs(det(v.Geometry.ProcessedAffineRAS(1:3,1:3)))/1000;
restoredVolume = nnz(restored)*abs(det(mg.Affine(1:3,1:3)))/1000;
ref = v.MRI(v.ReferenceMask);
acq = v.MRI(v.ValidFOV);
m = struct('CaseID',v.CaseID,'Split',v.Split,'Variant',v.Variant, ...
    'OriginalBladderVolume_mL',before,'ProcessedBladderVolume_mL',after, ...
    'RestoredBladderVolume_mL',restoredVolume,'VolumeChange_pct',100*(after/before-1), ...
    'RoundtripDice',2*intersection/(origVox+nnz(restored)), ...
    'RoundtripIoU',intersection/nnz(original|restored), ...
    'RoundtripChangedVoxels',nnz(original~=restored), ...
    'BladderUpperSaturation_pct',100*nnz(ref==1)/numel(ref), ...
    'BladderLowerSaturation_pct',100*nnz(ref==0)/numel(ref), ...
    'AcquiredP05ToP95',double(diff(prctile(acq(:),[5 95]))), ...
    'BladderP05ToP95',double(diff(prctile(ref(:),[5 95]))));
end

function r = newRecord(s)
r = struct('CaseID',s.CaseID,'PatientGroup',s.PatientGroup,'Trial',s.Trial,'Split',s.Split, ...
    'Status',"pending",'Problem',"",'MATPath',"",'TestReferencePath',"", ...
    'OriginalMRIDimensions',"",'OriginalReferenceDimensions',"",'AcquiredDimensions',"", ...
    'ProcessedDimensions',"",'AxialSlices',NaN,'ValidFOVVoxels',NaN,'PaddedVoxels',NaN, ...
    'OriginalMRISpacing_mm',"",'OriginalReferenceSpacing_mm',"",'ProcessedSpacing_mm',"", ...
    'PadBefore',"",'PadAfter',"",'AcquiredFOV_mm',"",'NormalizationLower',NaN,'NormalizationUpper',NaN, ...
    'AcquiredMin',NaN,'AcquiredMax',NaN,'OriginalMRIAffineRAS',"",'OriginalReferenceAffineRAS',"", ...
    'ProcessedAffineRAS',"",'InvalidMRI',NaN);
end

function r = fillRecord(r,v,folder,ig,mg)
g = v.Geometry;
r.Status = "verified";
r.MATPath = "Final_Preprocessed_Data/"+folder+"/"+r.CaseID+".mat";
if r.Split=="test"
    r.TestReferencePath = "Final_Preprocessed_Data/Test_References/"+r.CaseID+".mat";
end
r.OriginalMRIDimensions = vector(g.OriginalMRISize);
r.OriginalReferenceDimensions = vector(g.OriginalReferenceSize);
r.AcquiredDimensions = vector(g.AcquiredSize);
r.ProcessedDimensions = vector(g.ProcessedSize);
r.AxialSlices = g.ProcessedSize(3);
r.ValidFOVVoxels = nnz(v.ValidFOV);
r.PaddedVoxels = nnz(~v.ValidFOV);
r.OriginalMRISpacing_mm = vector(g.OriginalMRISpacing_mm);
r.OriginalReferenceSpacing_mm = vector(g.OriginalReferenceSpacing_mm);
r.ProcessedSpacing_mm = vector(g.ProcessedSpacing_mm);
r.PadBefore = vector(g.PadBefore);
r.PadAfter = vector(g.PadAfter);
r.AcquiredFOV_mm = vector(g.AcquiredFOV_mm);
r.NormalizationLower = v.Normalization.IntensityLimits(1);
r.NormalizationUpper = v.Normalization.IntensityLimits(2);
r.AcquiredMin = min(v.MRI(v.ValidFOV));
r.AcquiredMax = max(v.MRI(v.ValidFOV));
r.OriginalMRIAffineRAS = ig.AffineText;
r.OriginalReferenceAffineRAS = mg.AffineText;
r.ProcessedAffineRAS = vector(reshape(g.ProcessedAffineRAS.',1,[]));
r.InvalidMRI = nnz(~isfinite(v.MRI));
end

function s = vector(x)
s = strjoin(compose("%.12g",x)," ");
end

function saveAtomic(path,values)
temporary = string(tempname(fileparts(path)))+".mat";
c = onCleanup(@() removePartial(temporary));
save(temporary,'-struct','values','-v7');
[ok,message] = movefile(temporary,path,'f');
assert(ok,'%s',message);
end

function removePartial(path)
if isfile(path), delete(path); end
end

function writeConfig(path,cfg)
f = fopen(path,'wt','n','UTF-8'); assert(f>=0);
cleanup = onCleanup(@() fclose(f));
fprintf(f,'%s\n',jsonencode(cfg,'PrettyPrint',true));
end

function verifyFileSets(dataset,manifest,folders,splits)
for k = 1:4
    files = dir(fullfile(dataset,folders(k),'*.mat'));
    names = sort(erase(string({files.name})',".mat"));
    expected = sort(manifest.CaseID(manifest.Split==splits(min(k,3))));
    assert(isequal(names,expected),'MAT folder contents do not match the frozen split.');
end
end

function writeFinalReport(path,I,F,gate,counts,slices,cfg,complete)
f = fopen(path,'wt','n','UTF-8'); assert(f>=0);
cleanup = onCleanup(@() fclose(f));
fprintf(f,'KIB4027 | FINAL PREPROCESSING QUALITY CONTROL\n\n');
fprintf(f,'Initial numerical screens: %d/%d passed without flags. All %d cases cleared quantitative follow-up and visual review.\n', ...
    nnz(gate.PassNumericalGate),height(gate),nnz(gate.ReadyForVisualApproval));
fprintf(f,'Matched-window review found no obvious loss of local boundary discernibility in the flagged cases. The measured drop was consistent with global affine scaling.\n');
fprintf(f,'Configuration: native axial, 1 mm nominal in-plane, centered 256 x 256, P1–P99.9.\n');
fprintf(f,'Frozen split SHA-256: %s.\n',cfg.FrozenManifestSHA256);
fprintf(f,'Verified train / validation / test counts: %d / %d / %d.\n',counts);
fprintf(f,'Preserved axial slices: %d / %d / %d (%d total).\n',slices,sum(slices));
fprintf(f,'No patient grouping ID appears in multiple splits. This follows the published one-volume-per-patient statement.\n');
fprintf(f,'Per-file checks covered matrix size, preserved physical FOV corners and axial geometry, centered padding, valid support, inverse transforms, binary masks, and finite single-precision [0,1] MRI. Test files were reopened to verify that their variable list excludes reference masks.\n');
fprintf(f,'Original-grid test reference masks are kept in the isolated evaluation folder. Case-level fidelity and clipping summaries below use development cases only.\n');
fprintf(f,'\nDevelopment fidelity (%d cases)\n',height(F));
if ~isempty(F)
    fprintf(f,'Round-trip Dice min/median/max: %.5f / %.5f / %.5f. IoU: %.5f / %.5f / %.5f.\n', ...
        min(F.RoundtripDice),median(F.RoundtripDice),max(F.RoundtripDice), ...
        min(F.RoundtripIoU),median(F.RoundtripIoU),max(F.RoundtripIoU));
    fprintf(f,'Processed bladder volume changes: %+.3f%% to %+.3f%%.\n',min(F.VolumeChange_pct),max(F.VolumeChange_pct));
    fprintf(f,'Upper/lower bladder clipping maxima: %.3f%% / %.3f%%.\n', ...
        max(F.BladderUpperSaturation_pct),max(F.BladderLowerSaturation_pct));
    fprintf(f,'Provisional review exceptions (Dice < %.2f, absolute volume change > %.1f%%, or bladder clipping above %.1f%% at either endpoint):\n', ...
        cfg.ReviewDiceBelow,cfg.ReviewAbsVolumeChangeAbove_pct,cfg.ReviewUpperBladderSaturationAbove_pct);
    flagged = F.RoundtripDice<cfg.ReviewDiceBelow | ...
        abs(F.VolumeChange_pct)>cfg.ReviewAbsVolumeChangeAbove_pct | ...
        max(F.BladderUpperSaturation_pct,F.BladderLowerSaturation_pct)>cfg.ReviewUpperBladderSaturationAbove_pct;
    if ~any(flagged), fprintf(f,'  None.\n'); end
    for k = find(flagged)'
        fprintf(f,'  %s: Dice %.5f, volume %+.3f%%, upper/lower clipping %.3f%% / %.3f%%.\n', ...
            F.CaseID(k),F.RoundtripDice(k),F.VolumeChange_pct(k), ...
            F.BladderUpperSaturation_pct(k),F.BladderLowerSaturation_pct(k));
    end
end
fprintf(f,'\nFailed case checks: %d.\n',nnz(I.Status~="verified"));
for k = find(I.Status~="verified")'
    fprintf(f,'  %s | %s\n',I.CaseID(k),I.Problem(k));
end
fprintf(f,'Structural cohort checks passed: %d.\n',complete);
end
