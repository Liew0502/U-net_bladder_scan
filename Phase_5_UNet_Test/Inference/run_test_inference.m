function run_test_inference()
% Run and freeze Phase 5A predictions using the ten MRI-only test MAT files.
here=fileparts(mfilename('fullpath'));
assignment=fileparts(fileparts(here));
p4b=fullfile(assignment,'Phase_4B_Refinement');
p3=fullfile(assignment,'Phase_3_UNet');
p2=fullfile(assignment,'Phase_2');
addpath(p4b,p3,p2);
assert(~isfile(fullfile(here,'Frozen_Test_Prediction_Manifest.csv')), ...
    'Existing frozen predictions must be preserved.');
for folder=["Processed","Original_Grid","Probabilities"]
    path=fullfile(here,folder);
    assert(isempty(dir(fullfile(path,'*.mat'))),'Existing prediction files must be preserved.');
end

[cfg,modelPath]=frozenConfig(p4b,p3);
timer=tic;
s=load(modelPath,'Network','epoch','Config','update');
cfg.ModelLoading_s=toc(timer);
verifyNetwork(s);
device=gpuDevice;
timer=tic;
net=dlupdate(@gpuArray,s.Network);
wait(device);
cfg.ModelGPUTransfer_s=toc(timer);
timer=tic;
% Warm up the fixed batch and supported remainder sizes before timing.
for n=1:cfg.BatchSize
    x=dlarray(gpuArray(zeros(256,256,1,n,'single')),'SSCB');
    prediction=predict(net,x);
    wait(device);
    assert(size(prediction,3)==2 && size(prediction,4)==n);
end
cfg.SyntheticWarmup_s=toc(timer);
cfg.GPU=string(device.Name);
cfg.GPUTotalMemory_GiB=device.TotalMemory/2^30;
cfg.GPUComputeCapability=string(device.ComputeCapability);
cfg.MATLABVersion=string(version);
cfg.CPUIdentifier=string(getenv('PROCESSOR_IDENTIFIER'));

[manifest,manifestHash]=phase3_manifest();
assert(strcmp(manifestHash,cfg.FrozenManifestSHA256));
cases=manifest(manifest.Split=="test",:);
assert(height(cases)==10 && numel(unique(cases.CaseID))==10 && ...
    ~any(ismember(cases.PatientGroup,manifest.PatientGroup(manifest.Split~="test"))) && ...
    all(matches(cases.CaseID,regexpPattern('[0-9]{6}'))) && sum(cases.AxialSlices)==372);
inputRoot=fullfile(p2,'Final_Preprocessed_Data','Test');
files=dir(fullfile(inputRoot,'*.mat'));
assert(isequal(sort(erase(string({files.name})',".mat")),sort(cases.CaseID)));
geometry=readGeometryIndex(p2,cases);
volumes=cell(height(cases),1);
inputSeconds=zeros(height(cases),1);
inputPeak=zeros(height(cases),2);
inputLog="Verified model SHA-256 "+cfg.ModelSHA256+newline+ ...
    "Verified byte-identical Experiment F epoch-20 checkpoint and initialized 2D U-Net architecture."+newline+ ...
    "Verified frozen inference config SHA-256 "+cfg.SourceInferenceConfigSHA256+newline+ ...
    "Verified frozen split SHA-256 "+cfg.FrozenManifestSHA256+newline+ ...
    "Ten unique zero-padded test IDs, 372 axial slices and disjoint patient groups."+newline;
expected=sort(["MRI","ValidFOV","Geometry","Normalization","CaseID","Split","Variant"]);
for k=1:height(cases)
    id=cases.CaseID(k);
    inputPath=fullfile(inputRoot,id+".mat");
    names=sort(string({whos('-file',inputPath).name}));
    assert(isequal(names,expected),'Unexpected variable in MRI-only case %s.',id);
    timer=tic;
    v=load_processed_mri(string(inputPath));
    inputSeconds(k)=toc(timer);
    assert(v.CaseID==id && v.Split=="test" && v.Variant==cfg.PreprocessingVariant && ...
        isequal(v.Normalization.Percentiles,cfg.NormalizationPercentiles) && ...
        all(isfinite(v.Normalization.IntensityLimits)) && diff(v.Normalization.IntensityLimits)>0);
    assert(isa(v.MRI,'single') && all(isfinite(v.MRI) & v.MRI>=0 & v.MRI<=1,'all') && ...
        ~any(v.MRI(~v.ValidFOV)));
    nativeSize=sscanf(geometry.OriginalReferenceDimensions(k),'%f')';
    verify_test_geometry(v,cases(k,:),nativeSize);
    a=reshape(sscanf(geometry.OriginalReferenceAffineRAS(k),'%f'),4,4)';
    % The Phase 2 CSV records the full-precision affine to 12 significant digits.
    assert(max(abs(v.Geometry.OriginalReferenceAffineRAS-a),[],'all')<1e-8);
    inputPeak(k,:)=[min(v.MRI(v.ValidFOV)),max(v.MRI(v.ValidFOV))];
    volumes{k}=v;
    inputLog=inputLog+sprintf('%s | %d native axial slices | %d valid pixels | canonical order and geometry verified | seven allow-listed MRI-only variables.\n', ...
        id,cases.AxialSlices(k),nnz(v.ValidFOV));
end
writeText(fullfile(here,'Test_Input_Verification.txt'),inputLog+ ...
    "Only the MRI-only Test directory was listed or opened. Held-out reference files and raw annotations were outside the run.");
writeText(fullfile(here,'Test_Inference_Config.json'),jsonencode(cfg,'PrettyPrint',true));
runConfigHash=refinement_file_sha(fullfile(here,'Test_Inference_Config.json'));

for folder=["Processed","Original_Grid","Probabilities"], mkdir(fullfile(here,folder)); end
inv=cell(height(cases),1);
times=cell(height(cases),1);
hashes=cell(height(cases),1);
for k=1:height(cases)
    id=cases.CaseID(k);
    v=volumes{k};
    g=v.Geometry;
    timer=tic;
    [q,r,p,t]=predict_test_volume(net,v,cfg,device);
    pipelineSeconds=toc(timer)+inputSeconds(k);
    timer=tic;
    [repeatQ,repeatR,repeatP]=predict_test_volume(net,v,cfg,device);
    repeatSeconds=toc(timer);
    assert(isequal(q,repeatQ) && isequal(r,repeatR),'Nonreproducible binary prediction for %s.',id);
    probDelta=max(abs(repeatP-p),[],'all');
    assert(islogical(q) && islogical(r) && nnz(q(~v.ValidFOV))==0 && ...
        isequal(size(q),g.ProcessedSize) && isequal(size(r),g.OriginalReferenceSize) && ...
        isequal(q,(p>=cfg.Threshold) & v.ValidFOV) && ~any(p(~v.ValidFOV)));
    names=["Processed/"+id+".mat","Original_Grid/"+id+".mat","Probabilities/"+id+".mat"];
    paths=fullfile(here,names);
    timer=tic;
    savePredictions(paths,id,g,q,r,p);
    exportSeconds=toc(timer);
    timer=tic;
    verifyWritten(paths,id,g,q,r,p);
    sums=strings(1,3);
    for j=1:numel(paths), sums(j)=refinement_file_sha(paths(j)); end
    artifactSeconds=toc(timer);
    inv{k}=table(id,size(q,3),dimensions(size(q)),dimensions(size(r)),nnz(v.ValidFOV), ...
        inputPeak(k,1),inputPeak(k,2),min(p(v.ValidFOV)),max(p(v.ValidFOV)),nnz(q),nnz(r), ...
        ~any(q,'all'),~any(r,'all'),probDelta, ...
        'VariableNames',{'CaseID','AxialSlices','ProcessedDimensions','OriginalGridDimensions','ValidFOVPixels', ...
        'MRIMinValid','MRIMaxValid','ProbabilityMinValid','ProbabilityMaxValid','ProcessedForegroundVoxels', ...
        'OriginalGridForegroundVoxels','EmptyProcessedPrediction','EmptyOriginalGridPrediction','RepeatMaxProbabilityDifference'});
    times{k}=table(id,size(q,3),inputSeconds(k),t.NetworkInference_s,t.GPUTransfer_s,t.ThresholdReconstruction_s, ...
        t.OriginalGridRestoration_s,pipelineSeconds,repeatSeconds,exportSeconds,artifactSeconds,'VariableNames', ...
        {'CaseID','AxialSlices','MRILoading_s','NetworkInference_s','GPUTransfer_s','ThresholdReconstruction_s', ...
        'OriginalGridRestoration_s','Pipeline_s','UntimedRepeatPass_s','FileExport_s','ArtifactVerificationAndHashing_s'});
    hashes{k}=table(id,names(1),sums(1),names(2),sums(2),names(3),sums(3),'VariableNames', ...
        {'CaseID','ProcessedFile','ProcessedSHA256','OriginalGridFile','OriginalGridSHA256','ProbabilityFile','ProbabilitySHA256'});
    fprintf('%s | %d slices | %d processed foreground voxels | network %.4fs\n',id,size(q,3),nnz(q),t.NetworkInference_s);
end
I=vertcat(inv{:}); T=vertcat(times{:}); H=vertcat(hashes{:});
assert(height(I)==10 && sum(I.AxialSlices)==372);
for folder=["Processed","Original_Grid","Probabilities"], assert(numel(dir(fullfile(here,folder,'*.mat')))==10); end
assert(strcmp(refinement_file_sha(modelPath),cfg.ModelSHA256) && ...
    strcmp(refinement_file_sha(fullfile(p4b,'Final_UNet_Inference_Config.json')),cfg.SourceInferenceConfigSHA256));
writetable(I,fullfile(here,'Test_Inference_Inventory.csv'));
writetable(T,fullfile(here,'Test_Inference_Timing.csv'));
writetable(H,fullfile(here,'Test_Prediction_Checksums.csv'));
H.ModelSHA256=repmat(cfg.ModelSHA256,height(H),1);
H.SourceInferenceConfigSHA256=repmat(cfg.SourceInferenceConfigSHA256,height(H),1);
H.TestInferenceConfigSHA256=repmat(string(runConfigHash),height(H),1);
H.FrozenSplitManifestSHA256=repmat(cfg.FrozenManifestSHA256,height(H),1);
H.ReferenceMasksAccessed=false(height(H),1);
writeText(fullfile(here,'Test_Prediction_Verification.txt'), ...
    sprintf(['Verified ten processed masks, ten original-grid masks, ten probability volumes and 372 slices.\n' ...
    'A full second predict pass reproduced all binary masks exactly on both grids. Maximum probability repeat difference %.9g.\n' ...
    'Two-channel finite probability range and normalization, binary masks, zero padding and reopened grid metadata checks passed.\n' ...
    'Original-grid size and affine were verified against the Phase 2 metadata. No held-out reference masks or raw annotations were accessed.\n' ...
    'Empty predictions retained: processed %d, original grid %d.\n'],max(I.RepeatMaxProbabilityDifference), ...
    nnz(I.EmptyProcessedPrediction),nnz(I.EmptyOriginalGridPrediction)));
writeRunReport(here,cfg,I,T);
% Publish the freeze manifest only after verification and report generation.
writetable(H,fullfile(here,'Frozen_Test_Prediction_Manifest.csv'));
end

function [cfg,modelPath]=frozenConfig(p4b,p3)
path=fullfile(p4b,'Final_UNet_Inference_Config.json');
cfg=jsondecode(fileread(path));
cfg.SourceInferenceConfigSHA256=string(refinement_file_sha(path));
assert(cfg.SourceInferenceConfigSHA256=="14608f80078f4aa3703d416ed953b619731beda11a5845533981a45314171917");
% Keep only inference settings and provenance in the Phase 5A configuration.
cfg=rmfield(cfg,{'ValidationDice','ValidationIoU','BuiltInVsExplicitMaxDelta','BuiltInVsExplicitRawThresholdDisagreements'});
cfg.ModelSHA256=string(cfg.ModelSHA256);
cfg.FrozenManifestSHA256=string(cfg.FrozenManifestSHA256);
modelPath=fullfile(p4b,cfg.ModelFile);
assert(strcmp(cfg.SelectedArm,'F') && cfg.Epoch==20 && isequal(cfg.InputSize(:)',[256 256 1]));
assert(cfg.BackgroundChannel==1 && cfg.BladderChannel==2 && cfg.BladderLabel==1 && ...
    cfg.Threshold==0.5 && cfg.UseValidFOV && ~cfg.AnatomicalPostprocessing && ...
    strcmp(cfg.InferenceFunction,'predict with built-in terminal softmax') && ...
    strcmp(cfg.ReconstructionFunction,'reconstruct_axial_masks') && ...
    strcmp(cfg.RestorationFunction,'restore_reference_grid'));
assert(strcmp(refinement_file_sha(modelPath),cfg.ModelSHA256) && ...
    strcmp(refinement_file_sha(fullfile(p4b,'Experiment_F','Best_UNet_Model.mat')),cfg.ModelSHA256));
assert(strcmp(refinement_file_sha(fullfile(p3,'Frozen_Split_Manifest.csv')),cfg.FrozenManifestSHA256));
cfg.NormalizationPercentiles=cfg.NormalizationPercentiles(:)';
cfg.BatchSize=4;
cfg.Device="GPU";
cfg.ThresholdComparison=">=";
cfg.ProbabilityOutsideValidFOV=0;
cfg.ReferenceMasksAccessed=false;
end

function verifyNetwork(s)
c=read_unet_config();
net=s.Network;
assert(s.epoch==20 && s.update==5360 && strcmp(s.Config.Name,'F') && s.Config.ExplicitDiceSoftmax && ...
    isa(net,'dlnetwork') && net.Initialized && numel(net.InputNames)==1 && numel(net.OutputNames)==1);
assert(c.EncoderDepth==4 && c.FirstFilters==32 && isequal(c.InputSize,[256 256 1]));
expected=build_pilot_unet(c);
assert(isequal(net.Connections,expected.Connections) && isequal(net.InputNames,expected.InputNames) && ...
    isequal(net.OutputNames,expected.OutputNames) && isequal(net.Learnables(:,1:2),expected.Learnables(:,1:2)));
layers=net.Layers;
for k=1:numel(layers)
    a=layers(k); b=expected.Layers(k);
    assert(strcmp(class(a),class(b)) && strcmp(a.Name,b.Name));
    for field=["InputSize","Normalization","Probability","NumFilters","FilterSize","Stride","PaddingSize","PoolSize"]
        if isprop(a,field), assert(isequal(a.(field),b.(field))); end
    end
end
terminal=layers(strcmp({layers.Name},net.OutputNames{1}));
assert(isa(terminal,'nnet.cnn.layer.SoftmaxLayer') && sum(arrayfun(@(a) isa(a,'nnet.cnn.layer.SoftmaxLayer'),layers))==1);
assert(isequal(cellfun(@size,net.Learnables.Value,'UniformOutput',false), ...
    cellfun(@size,expected.Learnables.Value,'UniformOutput',false)));
assert(all(cellfun(@(x) all(isfinite(extractdata(x)),'all'),net.Learnables.Value)));
assert(isequal(string(c.Classes(:))',["background","bladder"]));
end

function t=readGeometryIndex(p2,cases)
file=fullfile(p2,'Final_Reports','Final_Preprocessing_Inventory.csv');
opts=detectImportOptions(file,'TextType','string','Delimiter',',');
opts=setvartype(opts,'CaseID','string');
opts.SelectedVariableNames={'CaseID','Split','Status','OriginalReferenceDimensions','OriginalReferenceAffineRAS'};
t=readtable(file,opts);
[ok,k]=ismember(cases.CaseID,t.CaseID);
assert(all(ok)); t=t(k,:);
assert(all(t.Split=="test" & t.Status=="verified"));
end

function savePredictions(paths,CaseID,Geometry,ProcessedPrediction,OriginalGridPrediction,BladderProbability)
AxialSliceIndices=1:size(ProcessedPrediction,3);
ProcessedAffineRAS=Geometry.ProcessedAffineRAS;
OriginalGridAffineRAS=Geometry.OriginalReferenceAffineRAS;
save(paths(1),'CaseID','ProcessedPrediction','ProcessedAffineRAS','AxialSliceIndices','-v7');
save(paths(2),'CaseID','OriginalGridPrediction','OriginalGridAffineRAS','-v7');
save(paths(3),'CaseID','BladderProbability','ProcessedAffineRAS','AxialSliceIndices','-v7');
end

function verifyWritten(paths,id,g,q,r,p)
a=load(paths(1)); b=load(paths(2)); c=load(paths(3));
assert(a.CaseID==id && b.CaseID==id && c.CaseID==id && ...
    isequal(a.ProcessedPrediction,q) && isequal(b.OriginalGridPrediction,r) && isequal(c.BladderProbability,p));
assert(isequal(a.ProcessedAffineRAS,g.ProcessedAffineRAS,c.ProcessedAffineRAS) && ...
    isequal(b.OriginalGridAffineRAS,g.OriginalReferenceAffineRAS) && ...
    isequal(a.AxialSliceIndices,1:size(q,3),c.AxialSliceIndices));
end

function s=dimensions(a)
s=join(string(a),"x");
end

function writeRunReport(here,cfg,I,T)
report=sprintf(['KIB4027 | PHASE 5A INDEPENDENT U-NET TEST INFERENCE\n\n' ...
    'Frozen Experiment F epoch 20. %d patients, %d native axial slices. Batch size %d on %s (%.2f GiB).\n' ...
    'MATLAB %s. CPU %s.\n' ...
    'Empty binary volumes retained: processed %d, original grid %d. Repeated inference matched all binary masks on both grids.\n\n' ...
    'Model MAT load %.4f s, model GPU transfer %.4f s, synthetic warm-up %.4f s.\n' ...
    'MRI loading %.4f s, synchronized network inference %.4f s, GPU batch transfers %.4f s.\n' ...
    'Threshold and reconstruction %.4f s, original-grid restoration %.4f s.\n' ...
    'Primary segmentation pipeline %.4f s for ten patients, mean %.4f s/patient. Including model load and transfer %.4f s, before warm-up.\n' ...
    'Separate file export %.4f s, artifact reopening and checksums %.4f s, repeat verification pass %.4f s.\n\n' ...
    'The primary pipeline sums first-pass MRI load and per-case segmentation wall time, excluding warm-up, audits, repeat passes and exports. Network timing synchronizes the GPU before and after predict and reports transfers separately.\n' ...
    'The fixed >=0.5 rule, valid-FOV support and shared restoration were used for every axial slice. Inference used MRI and stored affine metadata only. No held-out labels were accessed and no reference-dependent scores were calculated.\n' ...
    'Prediction file and provenance SHA-256 digests are frozen in Frozen_Test_Prediction_Manifest.csv. Stop for review before Phase 5B.\n'], ...
    height(I),sum(I.AxialSlices),cfg.BatchSize,cfg.GPU,cfg.GPUTotalMemory_GiB,cfg.MATLABVersion,cfg.CPUIdentifier, ...
    nnz(I.EmptyProcessedPrediction),nnz(I.EmptyOriginalGridPrediction),cfg.ModelLoading_s,cfg.ModelGPUTransfer_s,cfg.SyntheticWarmup_s, ...
    sum(T.MRILoading_s),sum(T.NetworkInference_s),sum(T.GPUTransfer_s),sum(T.ThresholdReconstruction_s), ...
    sum(T.OriginalGridRestoration_s),sum(T.Pipeline_s),mean(T.Pipeline_s), ...
    sum(T.Pipeline_s)+cfg.ModelLoading_s+cfg.ModelGPUTransfer_s, ...
    sum(T.FileExport_s),sum(T.ArtifactVerificationAndHashing_s),sum(T.UntimedRepeatPass_s));
writeText(fullfile(here,'Test_Inference_Report.txt'),report);
end

function writeText(path,content)
f=fopen(path,'wt','n','UTF-8'); assert(f>=0);
cleanup=onCleanup(@() fclose(f));
fprintf(f,'%s\n',content);
end
