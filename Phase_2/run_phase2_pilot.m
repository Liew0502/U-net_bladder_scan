function run_phase2_pilot()
% Run approved Phase 2A/2B work from the frozen manifest. Pilot only.
here = fileparts(mfilename('fullpath'));
reviewPath = fullfile(here,'Alignment_Review.csv');
opts = detectImportOptions(reviewPath,'TextType','string','Delimiter',',','NumHeaderLines',0);
review = readtable(reviewPath,setvartype(opts,'CaseID','string'));
[source, cases] = phase2_inputs();
manifest = make_phase2_split(review);
test_phase2_spatial();
selection = selectPilot(cases,manifest);
writetable(selection,fullfile(here,'Pilot_Case_Selection.csv'));

cfg = struct('InputSize',[256 256],'NominalSpacing_mm',1, ...
    'LowerPercentile',1,'UpperPercentile',99,'Plane','native axial', ...
    'Orientation','Closest RAS array axes via permutation/flips; native obliquity retained', ...
    'MRIInterpolation','Bilinear with anti-aliasing for downsampling', ...
    'MaskInterpolation','Direct physical-space nearest neighbour from original reference', ...
    'SpacingRule','Preserve original in-plane cell extent; ceil(FOV / nominal spacing), snap numerical near-integers within 1e-4', ...
    'IntensitySupport','Finite resampled acquired voxels before padding', ...
    'Padding','Centered zeros; odd extra pixel after the acquired region', ...
    'MRIType','single','MaskType','logical','SplitSeed',42,'SplitCandidates',4096, ...
    'SpatialUnits','Assume mm only when missing; preserve coded geometry', ...
    'ReviewDiceBelow',.95,'ReviewAbsVolumeChangeAbove_pct',5, ...
    'ReviewUpperBladderSaturationAbove_pct',5,'IntensityReviewUpperPercentiles',[99.5 99.9], ...
    'Variant','baseline_1mm_P99');
fid = fopen(fullfile(here,'Preprocessing_Config.json'),'wt','n','UTF-8');
assert(fid>=0);
fprintf(fid,'%s\n',jsonencode(cfg,'PrettyPrint',true));
fclose(fid);
matFolder = fullfile(here,'Pilot_MAT');
figureFolder = fullfile(here,'Figures');
if ~isfolder(matFolder), mkdir(matFolder); end
if ~isfolder(figureFolder), mkdir(figureFolder); end

inventory = cell(height(selection),1);
metrics = cell(0,1);
for k = 1:height(selection)
    item = selection(k,:);
    assert(ismember(item.Split,["train","validation"]));
    r = cases(cases.CaseID==item.CaseID,:);
    [mri,labels,ig,mg] = load_original_pair(source,r);
    [baseline,d] = preprocess_volume(mri,labels,ig,mg,cfg);
    baseline = identify(baseline,item,cfg);
    [metric,restored] = measure(baseline,d,labels,ig,mg,cfg);
    verifyVolume(baseline,d,labels,cfg);
    path = fullfile(matFolder,item.CaseID+".mat");
    save(path,'-struct','baseline','-v7');
    checkMAT(path,baseline);
    inventory{k} = volumeRecord(baseline,d,item,ig,mg);
    metrics{end+1,1} = metric; %#ok<AGROW>
    plot_preprocessing_pilot(baseline,d,labels,restored,metric,figureFolder);
    spatialFlag = metric.RoundtripDice<cfg.ReviewDiceBelow || ...
        abs(metric.VolumeChange_pct)>cfg.ReviewAbsVolumeChangeAbove_pct;
    intensityFlag = metric.BladderUpperSaturation_pct>cfg.ReviewUpperBladderSaturationAbove_pct;
    if spatialFlag
        alternative = cfg;
        alternative.NominalSpacing_mm = .8;
        alternative.Variant = 'alternative_0p8mm_P99';
        metrics{end+1,1} = evaluateAlternative(mri,labels,ig,mg,item,alternative); %#ok<AGROW>
    end
    if intensityFlag
        windows = {baseline};
        evidence = metric;
        variants = ["alternative_1mm_P99p5","alternative_1mm_P99p9"];
        for j = 1:numel(cfg.IntensityReviewUpperPercentiles)
            alternative = cfg;
            alternative.UpperPercentile = cfg.IntensityReviewUpperPercentiles(j);
            alternative.Variant = variants(j);
            [evidence(j+1),windows{j+1}] = evaluateAlternative(mri,labels,ig,mg,item,alternative); %#ok<AGROW>
            metrics{end+1,1} = evidence(j+1); %#ok<AGROW>
        end
        plot_intensity_alternatives(windows,evidence,figureFolder);
    end
    fprintf('%s (%s) Dice %.5f, volume change %+.2f%%, upper saturation %.2f%%\n', ...
        item.CaseID,item.Split,metric.RoundtripDice,metric.VolumeChange_pct,metric.BladderUpperSaturation_pct);
end
M = struct2table(vertcat(metrics{:}));
I = struct2table(vertcat(inventory{:}));
writetable(I,fullfile(here,'Preprocessing_Inventory.csv'));
writetable(M,fullfile(here,'Preprocessing_Roundtrip_Metrics.csv'));
write_pilot_qc(fullfile(here,'Preprocessing_QC_Report.txt'),M,I,cfg,review,manifest);
end

function selection = selectPilot(cases,manifest)
% From dev cases only, choose all available acquisition profiles represented
% by trial, matrix, rounded spacing and dtype, plus bladder size extremes.
dev = manifest.Split~="test";
C = cases(dev,:);
S = manifest(dev,:);
profile = compose("trial %d | %dx%d | %.3f x %.3f x %.3f mm | %s",C.Trial, ...
    C.Dim1,C.Dim2,C.Spacing1_mm,C.Spacing2_mm,C.ThroughPlane_mm,C.ImageType);
target = quantile(C.BladderVolume_mL,[0 .5 1]);
reason = strings(height(C),1);
names = ["smallest development bladder","closest to development median bladder","largest development bladder"];
for k = 1:3
    [~,idx] = min(abs(C.BladderVolume_mL-target(k)));
    reason(idx) = names(k);
end
for p = unique(profile)'
    indices = find(profile==p);
    used = indices(reason(indices)~="");
    if isempty(used)
        vols = C.BladderVolume_mL(indices);
        [~,k] = min(abs(vols-median(vols)));
        reason(indices(k)) = "closest to profile median bladder volume";
    else
        reason(used) = reason(used)+"; represents its delivered profile";
    end
end
selected = reason~="";
selection = table(C.CaseID,C.Trial,S.Split,profile,S.IntensityScale,C.BladderVolume_mL,reason, ...
    'VariableNames',{'CaseID','Trial','Split','DeliveredProfile','IntensityScale','BladderVolume_mL','SelectionReason'});
selection = selection(selected,:);
assert(all(ismember(selection.Split,["train","validation"])));
end

function volume = identify(volume,item,cfg)
volume.CaseID = item.CaseID;
volume.Split = item.Split;
volume.Variant = string(cfg.Variant);
end

function [result,v] = evaluateAlternative(mri,labels,ig,mg,item,cfg)
[v,d] = preprocess_volume(mri,labels,ig,mg,cfg);
v = identify(v,item,cfg);
verifyVolume(v,d,labels,cfg);
result = measure(v,d,labels,ig,mg,cfg);
end

function verifyVolume(v,d,labels,cfg)
g = v.Geometry;
assert(isequal(size(v.MRI),size(v.ReferenceMask),size(v.ValidFOV),[cfg.InputSize,size(labels,3)]));
assert(isa(v.MRI,'single') && islogical(v.ReferenceMask) && islogical(v.ValidFOV));
assert(d.OriginalInvalidVoxels==0 && d.AcquiredInvalidVoxels==0);
assert(all(isfinite(v.MRI) & v.MRI>=0 & v.MRI<=1,'all'));
assert(~any(v.ReferenceMask(~v.ValidFOV)) && ~any(v.MRI(~v.ValidFOV)));
assert(nnz(v.ValidFOV)==prod(g.AcquiredSize));
assert(abs(g.ProcessedSpacing_mm(3)-g.OriginalMRISpacing_mm(3))<1e-8);
assert(max(abs(g.ProcessedSpacing_mm(1:2).*g.AcquiredSize(1:2)-g.AcquiredFOV_mm))<1e-7);
assert(isequal(g.AcquiredSize(1:2)+g.PadBefore+g.PadAfter,cfg.InputSize));
assert(norm(g.ProcessedToOriginalReference*g.OriginalReferenceToProcessed-eye(4),'fro')<1e-8);
end

function checkMAT(path,expected)
v = load_processed_mri(path,true);
inputs = load_processed_mri(path);
assert(~isfield(inputs,'ReferenceMask') && isequal(inputs.MRI,v.MRI));
assert(isequal(v.MRI,expected.MRI) && isequal(v.ReferenceMask,expected.ReferenceMask));
planes = cell(1,size(v.MRI,3));
for k = 1:numel(planes)
    [slice,support,ref] = extract_axial_slice(v,k);
    assert(~any(slice(~support)) && ~any(ref(~support)));
    planes{k} = ref;
end
assert(isequal(reconstruct_axial_masks(planes,v),v.ReferenceMask));
end

function [m,restored] = measure(v,d,labels,ig,mg,cfg)
original = labels==1;
restored = restore_reference_grid(v.ReferenceMask,v);
maskVoxels = nnz(v.ReferenceMask);
assert(maskVoxels>0,'The pilot reference disappeared during resampling.');
refValues = v.MRI(v.ReferenceMask);
acquiredValues = v.MRI(v.ValidFOV);
overlap = nnz(original & restored);
origVol = nnz(original)*abs(det(mg.Affine(1:3,1:3)))/1000;
processedVol = maskVoxels*abs(det(v.Geometry.ProcessedAffineRAS(1:3,1:3)))/1000;
restoredVol = nnz(restored)*abs(det(mg.Affine(1:3,1:3)))/1000;
g = v.Geometry;
% Physical-space map from the MRI grid verifies alignment in the original
% source data independently of the forward preprocessing grid.
onMRI = map_reference_mask(original,mg.Affine,size(labels),ig.Affine);
m = struct('CaseID',v.CaseID,'Split',v.Split,'Variant',v.Variant, ...
    'NominalSpacing_mm',cfg.NominalSpacing_mm,'EffectiveSpacing1_mm',g.ProcessedSpacing_mm(1), ...
    'EffectiveSpacing2_mm',g.ProcessedSpacing_mm(2),'UpperPercentile',cfg.UpperPercentile, ...
    'OriginalBladderVolume_mL',origVol,'ProcessedBladderVolume_mL',processedVol, ...
    'RestoredBladderVolume_mL',restoredVol,'VolumeChange_pct',100*(processedVol/origVol-1), ...
    'RestoredVolumeChange_pct',100*(restoredVol/origVol-1), ...
    'BladderLowerSaturation_pct',100*nnz(refValues==0)/maskVoxels, ...
    'BladderUpperSaturation_pct',100*nnz(refValues==1)/maskVoxels, ...
    'AcquiredUpperSaturation_pct',100*nnz(acquiredValues==1)/numel(acquiredValues), ...
    'AcquiredIntensityP05ToP95',diff(prctile(acquiredValues,[5 95])), ...
    'BladderIntensityP05ToP95',diff(prctile(refValues,[5 95])), ...
    'OriginalAlignmentBladderChangedVoxels',nnz(onMRI~=original), ...
    'RoundtripDice',2*overlap/(nnz(original)+nnz(restored)), ...
    'RoundtripIoU',overlap/nnz(original|restored), ...
    'RoundtripChangedVoxels',nnz(original~=restored),'OriginalBladderVoxels',nnz(original), ...
    'ProcessedBladderVoxels',maskVoxels,'RestoredBladderVoxels',nnz(restored), ...
    'AcquiredInvalidVoxels',d.AcquiredInvalidVoxels);
end

function row = volumeRecord(v,d,item,ig,mg)
g = v.Geometry;
vals = v.MRI(v.ValidFOV);
row = struct('CaseID',v.CaseID,'Split',v.Split,'Trial',item.Trial,'Variant',v.Variant, ...
    'MATPath',"Pilot_MAT/"+v.CaseID+".mat",'OriginalMRIDimensions',vector(g.OriginalMRISize), ...
    'OriginalReferenceDimensions',vector(g.OriginalReferenceSize),'ProcessedDimensions',vector(g.ProcessedSize), ...
    'AcquiredDimensions',vector(g.AcquiredSize),'OriginalMRISpacing_mm',vector(g.OriginalMRISpacing_mm), ...
    'OriginalReferenceSpacing_mm',vector(g.OriginalReferenceSpacing_mm), ...
    'ProcessedSpacing_mm',vector(g.ProcessedSpacing_mm),'AcquiredFOV_mm',vector(g.AcquiredFOV_mm), ...
    'PadBefore',vector(g.PadBefore),'PadAfter',vector(g.PadAfter),'MRIClass',string(class(v.MRI)), ...
    'MaskClass',string(class(v.ReferenceMask)),'FiniteAcquiredVoxels',v.Normalization.FiniteAcquiredVoxels, ...
    'InvalidOriginalVoxels',d.OriginalInvalidVoxels,'InvalidAcquiredVoxels',d.AcquiredInvalidVoxels, ...
    'ValidFOVVoxels',nnz(v.ValidFOV),'AcquiredIntensityMin',min(vals),'AcquiredIntensityMax',max(vals), ...
    'NormalizationLower',v.Normalization.IntensityLimits(1),'NormalizationUpper',v.Normalization.IntensityLimits(2), ...
    'OriginalMRIAffineRAS',ig.AffineText,'OriginalReferenceAffineRAS',mg.AffineText, ...
    'AcquiredAffineRAS',vector(reshape(g.AcquiredAffineRAS.',1,[])), ...
    'ProcessedAffineRAS',vector(reshape(g.ProcessedAffineRAS.',1,[])));
end

function s = vector(x)
s = strjoin(compose("%.12g",x)," ");
end
