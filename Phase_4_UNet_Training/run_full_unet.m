function run_full_unet()
% Authenticate and verify the development checkpoint before extending Adam.
out=fileparts(mfilename('fullpath'));
base=fileparts(out);
p3=fullfile(base,'Phase_3_UNet');
p3e=fullfile(base,'Phase_3E_Stability');
addpath(p3,p3e);
assert(~isfile(fullfile(out,'Per_Update_Diagnostics.csv')),'This output already contains a training run.');
c=read_unet_config();
recommended=jsondecode(fileread(fullfile(p3e,'Recommended_UNet_Config.json')));
frozen=fullfile(p3,'Frozen_Split_Manifest.csv');
assert(isfile(frozen) && strcmp(fileSHA(frozen),recommended.FrozenManifestSHA256));
[train,val,~,hash,source,inventory]=load_unet_development(c);
assert(strcmp(hash,recommended.FrozenManifestSHA256) && height(train.Members)==30 && ...
    height(val.Members)==10 && height(train.Index)==1071 && height(val.Index)==351);
assert(isequal(c.InputSize,[256 256 1]) && c.EncoderDepth==4 && c.FirstFilters==32 && ...
    isequal(string(c.Classes(:))',["background","bladder"]) && isequal(c.LabelIDs(:)',[0 1]) && ...
    c.ActualBatchSize==4 && c.PilotGradientClipNorm==1 && c.LearningRate==1e-4 && ...
    c.Threshold==0.5 && c.DiceEpsilon==1e-6 && c.DiceWeight==0.5 && c.CEWeight==0.5 && ...
    isequal(c.NormalizationPercentiles,[1 99.9]) && c.Seed==42);
assert(strcmp(recommended.Experiment,'B') && recommended.PrimarySeed==42 && ...
    recommended.EmptyBatchCEOnly && recommended.LearningRate==c.LearningRate && ...
    recommended.GradientClipGlobalL2==c.PilotGradientClipNorm && recommended.DiceEpsilon==c.DiceEpsilon && ...
    recommended.BatchSize==c.ActualBatchSize && recommended.EncoderDepth==c.EncoderDepth && ...
    recommended.InitialFilters==c.FirstFilters && recommended.Threshold==c.Threshold && ...
    recommended.DiceWeightForegroundBatch==c.DiceWeight && recommended.CEWeightForegroundBatch==c.CEWeight && ...
    strcmp(recommended.PreprocessingVariant,c.PreprocessingVariant));
refs=prepare_unet_validation_refs(source,inventory,val,out);
prior=fullfile(p3e,'Experiment_B');
checkpoint=fullfile(prior,'Latest.mat');
bestPath=fullfile(prior,'Best.mat');
status=jsondecode(fileread(fullfile(prior,'Run_Status.json')));
assert(status.BestEpoch==10 && status.CompletedEpochs==10 && status.AppliedUpdates==2680);
p=struct('Name',"Phase 4 U-Net",'Seed',42,'Epochs',50,'Patience',10,'LearningRate',1e-4, ...
    'EmptyCEOnly',true,'Optimizer',"Adam",'Cap',1,'SnapshotLevels',[1e3 1e6 1e9 1e12 1e15], ...
    'ActivationWatchLevel',1e4,'SustainedGradientLevel',1e6, ...
    'StableNorm',recommended.GradientNormMethod,'ManifestSHA256',hash,'Architecture',c, ...
    'SourceCheckpoint',checkpoint,'SourceCheckpointSHA256',fileSHA(checkpoint), ...
    'PriorWallSeconds',status.WallSeconds,'TrainPatients',30,'TrainSlices',1071, ...
    'ValidationPatients',10,'ValidationSlices',351,'SharedNormalizationPercentiles',[1 99.9], ...
    'ValidationObjective',"Common unmodified Dice plus log-domain CE",'Selection',"Strict mean original-grid patient Dice");
assert(strcmp(p.SourceCheckpointSHA256,fileSHA(bestPath)),'Phase 3E latest and best are expected to be identical at epoch 10.');
[s,h,m,p]=verifyContinuation(checkpoint,p,c,out,prior,val,refs);
phase4_training_loop(out,c,p,train,val,refs,s,h,m);
end

function [s,h,m,p]=verifyContinuation(checkpoint,p,c,out,prior,val,refs)
s=load(checkpoint);
f=fopen(fullfile(out,'Checkpoint_Continuation_Verification.txt'),'wt','n','UTF-8');
assert(f>=0); closeReport=onCleanup(@() fclose(f));
fprintf(f,'Phase 3E B seed-42 latest and best share SHA-256 %s\n',p.SourceCheckpointSHA256);
fprintf(f,'Directly authenticated Phase 3 frozen manifest SHA-256 %s\n',p.ManifestSHA256);
assert(s.epoch==10 && s.bestEpoch==10 && s.update==2680 && s.Network.Initialized);
cfg=s.Config;
assert(isequaln(cfg.Architecture,c) && strcmp(cfg.Name,'B') && cfg.Seed==p.Seed && ...
    cfg.EmptyCEOnly && cfg.Cap==p.Cap && cfg.LearningRate==p.LearningRate && strcmp(cfg.ManifestSHA256,p.ManifestSHA256));
template=build_pilot_unet(c);
net=s.Network;
assert(isequal(template.Connections,net.Connections) && isequal(template.InputNames,net.InputNames) && ...
    isequal(template.OutputNames,net.OutputNames));
assert(isequal(size(template.Layers),size(net.Layers)) && ...
    isequal(template.Learnables(:,1:2),net.Learnables(:,1:2)) && isequal(template.State(:,1:2),net.State(:,1:2)));
for k=1:numel(net.Layers)
    a=template.Layers(k); b=net.Layers(k);
    assert(strcmp(class(a),class(b)) && strcmp(a.Name,b.Name));
    for field=["Probability","InputSize","Normalization","NumFilters","FilterSize","Stride","PaddingSize","PoolSize"]
        if isprop(a,field), assert(isequal(a.(field),b.(field))); end
    end
    if isa(a,'nnet.cnn.layer.DropoutLayer')
        fprintf(f,'Dropout %s, probability %.6g\n',a.Name,a.Probability);
    end
end
assert(isequal(cellfun(@size,template.Learnables.Value,'UniformOutput',false), ...
    cellfun(@size,net.Learnables.Value,'UniformOutput',false)));
fprintf(f,'Architecture, channel configuration, augmentation and stored run configuration verified.\n');
parameterPeak=stability_tensor_peak(net.Learnables);
assert(isfinite(parameterPeak) && (isempty(net.State) || isfinite(stability_tensor_peak(net.State))));
fprintf(f,'Epoch %d, Adam iteration %d, parameter peak %.9g, %d network state entries.\n', ...
    s.epoch,s.update,parameterPeak,height(net.State));

h=readtable(fullfile(prior,'Epoch_History.csv'));
m=read_phase4_metrics(fullfile(prior,'Patient_Metrics.csv'));
assert(isequal(h.Epoch,(1:10)') && height(m)==100);
% Independently infer the untouched epoch-10 network before restoring training RNG.
verificationOut=fullfile(out,'Continuation_Verification');
[observed,loss]=phase4_validate_epoch(dlupdate(@gpuArray,net),val,refs,c,verificationOut,10);
expected=m(m.Epoch==10,:);
assert(isequal(observed.CaseID,expected.CaseID));
for k=1:height(observed)
    id=observed.CaseID(k);
    a=readPrediction(prior,id);
    b=readPrediction(verificationOut,id);
    assert(isequal(a.OriginalGridPrediction,b.OriginalGridPrediction) && ...
        isequal(a.ProcessedPrediction,b.ProcessedPrediction),'Checkpoint thresholded predictions differed.');
end
assert(max(abs(observed.Dice-expected.Dice))<1e-12 && max(abs(observed.IoU-expected.IoU))<1e-12);
assert(abs(loss-h.CommonValidationLoss(end))<1e-6 && ...
    isequal(observed.NegativeFalsePixels,expected.NegativeFalsePixels));
fprintf(f,'Reproduced all ten processed and original-grid binary masks exactly.\n');
fprintf(f,'Dice %.8f +/- %.8f, IoU %.8f +/- %.8f, common loss %.8g, negative FPR %.8g.\n', ...
    mean(observed.Dice),std(observed.Dice),mean(observed.IoU),std(observed.IoU),loss, ...
    sum(observed.NegativeFalsePixels)/sum(observed.NegativeValidPixels));

essential={'AverageGradient','AverageSquaredGradient'};
hasMoments=all(isfield(s,essential));
if hasMoments
    hasMoments=validMoment(s.AverageGradient,net.Learnables,false) && ...
        validMoment(s.AverageSquaredGradient,net.Learnables,true);
end
if ~hasMoments
    fprintf(f,'Essential Adam moments unavailable or invalid. Fresh B seed-42 run from epoch 1.\n');
    p.Resumed=false; p.PriorWallSeconds=0;
    s=[]; h=table(); m=table();
    return
end
fprintf(f,'Adam first and second moments match all %d parameter tensors. Peaks %.9g and %.9g.\n', ...
    height(net.Learnables),stability_tensor_peak(s.AverageGradient),stability_tensor_peak(s.AverageSquaredGradient));
% Restore every available RNG. A missing optional stream starts at seed 42.
rng(42,'twister');
parallel.gpu.rng(42);
defaults=RandStream('mt19937ar','Seed',42);
randomFields={'HostRandomState','GPURandomState','ShuffleAugmentationState'};
fallbacks={rng,parallel.gpu.rng,defaults.State};
for k=1:numel(randomFields)
    field=randomFields{k};
    if isfield(s,field) && ~isempty(s.(field))
        fprintf(f,'%s restored from the checkpoint.\n',field);
    else
        fprintf(f,'%s missing and initialized with seed 42. Exact sequence continuation is limited.\n',field);
        s.(field)=fallbacks{k};
    end
end
p.Resumed=true;
for k=1:height(val.Members)
    geometry=val.Geometry{k};
    voxelMl=abs(det(geometry.OriginalReferenceAffineRAS(1:3,1:3)))/1000;
    take=m.CaseID==val.Members.CaseID(k);
    m.ReferenceVolume_mL(take)=m.OriginalReferencePixels(take)*voxelMl;
    m.PredictedVolume_mL(take)=m.OriginalPredictionPixels(take)*voxelMl;
end
m=m(:,observed.Properties.VariableNames);
fprintf(f,'Resume epoch 11, next Adam iteration 2681. GPU and acceleration kernels may vary at floating-point precision across processes.\n');
fprintf('Verified epoch-10 checkpoint | Dice %.6f | IoU %.6f | resuming Adam at iteration 2681\n', ...
    mean(observed.Dice),mean(observed.IoU));
end

function ok=validMoment(moment,learnables,isSecond)
ok=istable(moment) && ~isempty(moment) && isequal(moment(:,1:2),learnables(:,1:2)) && ...
    isequal(cellfun(@size,moment.Value,'UniformOutput',false), ...
    cellfun(@size,learnables.Value,'UniformOutput',false)) && isfinite(stability_tensor_peak(moment));
if ok && isSecond
    ok=all(cellfun(@(x) all(extractdata(x)>=0,'all'),moment.Value));
end
end

function s=readPrediction(out,id)
s=load(fullfile(out,'Validation_Predictions','Epoch_10',id+".mat"), ...
    'OriginalGridPrediction','ProcessedPrediction');
end

function hash=fileSHA(path)
f=fopen(path,'rb'); assert(f>=0);
closeFile=onCleanup(@() fclose(f));
d=java.security.MessageDigest.getInstance('SHA-256');
while ~feof(f)
    bytes=fread(f,2^20,'*int8');
    d.update(bytes);
end
hash=lower(reshape(dec2hex(typecast(d.digest(),'uint8'),2).',1,[]));
end
