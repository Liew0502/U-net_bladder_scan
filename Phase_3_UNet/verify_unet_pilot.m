function verify_unet_pilot()
% Audit saved validation results and checkpoints independently of training.
here=fileparts(mfilename('fullpath'));
c=read_unet_config();
[manifest,hash,sourceHash]=phase3_manifest();
assert(strcmp(hash,c.FrozenManifestSHA256) && strcmp(sourceHash,c.Phase2ManifestObservedSHA256));
expected=sort(manifest.CaseID(manifest.Split=="validation"));
H=readtable(fullfile(here,'Pilot_Training_History.csv'));
p=fullfile(here,'Pilot_Validation_Metrics.csv');
opts=detectImportOptions(p,'TextType','string','Delimiter',',','NumHeaderLines',0);
V=readtable(p,setvartype(opts,'CaseID','string'));
assert(height(H)==5 && height(V)==50 && H.Updates(end)==5*ceil(1071/c.ActualBatchSize));
assert(all(H.TrainingSlices==1071 & H.ValidationSlices==351));
assert(all(isfinite(H.TrainLoss) & isfinite(H.ValidationLoss)) && ...
    all(isfinite(V.Dice) & V.Dice>=0 & V.Dice<=1 & isfinite(V.IoU) & V.IoU>=0 & V.IoU<=1));
for epoch=1:5
    P=V(V.Epoch==epoch,:);
    assert(isequal(sort(P.CaseID),expected) && sum(P.Slices)==351);
    assert(abs(H.MeanPatientDice(epoch)-mean(P.Dice))<1e-12);
    assert(abs(H.SDPatientDice(epoch)-std(P.Dice))<1e-12);
    assert(abs(H.MeanPatientIoU(epoch)-mean(P.IoU))<1e-12);
    assert(abs(H.SDPatientIoU(epoch)-std(P.IoU))<1e-12);
    folder=fullfile(here,'Validation_Predictions',sprintf('Epoch_%02d',epoch));
    files=dir(fullfile(folder,'*.mat'));
    assert(isequal(sort(erase(string({files.name})',".mat")),expected));
    for k=1:height(P)
        id=P.CaseID(k);
        ref=load(fullfile(here,'Validation_References',id+".mat"));
        pred=load(fullfile(folder,id+".mat"));
        assert(ref.CaseID==id && pred.CaseID==id && pred.epoch==epoch);
        r=ref.OriginalReferenceMask;
        q=pred.OriginalGridPrediction;
        assert(islogical(r) && islogical(q) && isequal(size(r),size(q)));
        assert(isequal(size(pred.ProcessedPrediction),[256 256 P.Slices(k)]));
        assert(isequal(ref.OriginalReferenceAffineRAS,pred.Geometry.OriginalReferenceAffineRAS));
        overlap=nnz(r & q);
        assert(abs(P.Dice(k)-2*overlap/(nnz(r)+nnz(q)))<1e-12);
        assert(abs(P.IoU(k)-overlap/nnz(r|q))<1e-12);
    end
end
[bestDice,bestEpoch]=max(H.MeanPatientDice);
checkModel(fullfile(here,'Best_Pilot_Model.mat'),bestEpoch,bestEpoch,bestDice,c);
checkModel(fullfile(here,'Latest_Pilot_Model.mat'),5,bestEpoch,bestDice,c);
f=fopen(fullfile(here,'Pilot_Output_Verification.txt'),'wt');
cleanup=onCleanup(@() fclose(f));
fprintf(f,'Verified frozen allocation and unchanged Phase 2 manifest bytes relative to Phase 3 start.\n');
fprintf(f,'Verified 5 epochs, %d Adam updates, and all native-grid Dice and IoU values from 50 saved validation predictions and native references.\n',H.Updates(end));
fprintf(f,'Verified CPU-portable best (epoch %d) and latest (epoch 5) checkpoints with optimizer state and RNG metadata. No held-out references or test inferences were accessed.\n',bestEpoch);
fprintf('Pilot artifacts verified. Best epoch %d | Dice %.5f\n',bestEpoch,bestDice);
end

function checkModel(path,epoch,bestEpoch,bestDice,c)
state=load(path);
assert(state.epoch==epoch && state.bestEpoch==bestEpoch && abs(state.bestDice-bestDice)<1e-12);
assert(state.step==epoch*ceil(1071/c.ActualBatchSize));
assert(strcmp(state.FrozenManifestSHA256,c.FrozenManifestSHA256));
assert(isa(state.network,'dlnetwork') && state.network.Initialized);
assert(sum(cellfun(@numel,state.network.Learnables.Value))==c.ParameterCount);
assert(all(cellfun(@(x) ~isa(extractdata(x),'gpuArray'),state.network.Learnables.Value)));
assert(height(state.AverageGradient)==height(state.network.Learnables));
assert(height(state.AverageSquaredGradient)==height(state.network.Learnables));
if isfield(c,'PilotGradientClipNorm')
    for values={state.network.Learnables.Value,state.AverageGradient.Value,state.AverageSquaredGradient.Value}
        assert(all(cellfun(@(x) all(isfinite(extractdata(x)),'all'),values{1})), ...
            'The guarded checkpoint contains nonfinite weights or Adam moments.');
    end
end
assert(isfield(state,'HostRandomState') && isfield(state,'GPURandomState') && ...
    isfield(state,'ShuffleAugmentationState'));
end
