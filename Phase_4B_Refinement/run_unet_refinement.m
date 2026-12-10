function run_unet_refinement(names)
% Controlled continuations. Each run independently restores epoch 10.
arguments
    names (1,:) string=["E","F"]
end
assert(all(ismember(names,["E","F","G"])));
[out,p4,c,train,val,refs,manifest,hash]=refinement_inputs();
verify_refinement_softmax(c,out);
checkpoint=fullfile(p4,'Best_UNet_Model.mat');
[s,baseMetrics]=verifyBaseline(out,p4,c,val,refs,checkpoint,hash);
replay_refinement_spikes(out,p4,c,manifest,hash);
phase4=jsondecode(fileread(fullfile(p4,'Full_UNet_Config.json')));
prior=jsondecode(fileread(fullfile(fileparts(p4),'Phase_3E_Stability','Experiment_B','Run_Status.json')));
p=phase4;
p.Epochs=20;
p.PriorWallSeconds=prior.WallSeconds;
p.SourceCheckpoint=checkpoint;
p.SourceCheckpointSHA256=refinement_file_sha(checkpoint);
p.Resumed=true;
h=readtable(fullfile(p4,'Full_Training_History.csv'));
h=h(h.Epoch==10,:);
for name=names
    folder=fullfile(out,"Experiment_"+name);
    p.Name=name;
    p.ExplicitDiceSoftmax=name~="E";
    p.LearningRate=1e-4;
    if name~="F", p.LearningRate=5e-5; end
    refinement_training_loop(folder,c,p,train,val,refs,s,h,baseMetrics);
end
end

function [s,metrics]=verifyBaseline(out,p4,c,val,refs,path,hash)
expectedSHA='2c6495fe84b6fda9deaac2ebf2febab562c64ab2a9ab4457badf2b6c2c9d9bc2';
expectedHash='ccacbc5c7300fc0a7778f520b921010ebfbf53543ec6a23e4909f96104958dad';
assert(strcmp(refinement_file_sha(path),expectedSHA) && strcmp(hash,expectedHash));
s=load(path);
assert(s.epoch==10 && s.bestEpoch==10 && s.update==2680 && s.Network.Initialized && ...
    strcmp(s.Config.ManifestSHA256,hash) && isequaln(s.Config.Architecture,c) && ...
    s.Config.EmptyCEOnly && s.Config.Cap==1 && ~isempty(s.HostRandomState) && ...
    ~isempty(s.GPURandomState) && ~isempty(s.ShuffleAugmentationState));
template=build_pilot_unet(c);
assert(isequal(template.Connections,s.Network.Connections) && ...
    isequal(template.InputNames,s.Network.InputNames) && isequal(template.OutputNames,s.Network.OutputNames));
assert(isequal(template.Learnables(:,1:2),s.Network.Learnables(:,1:2)) && ...
    isequal(template.State(:,1:2),s.Network.State(:,1:2)) && isempty(s.Network.State));
for k=1:numel(template.Layers)
    a=template.Layers(k); b=s.Network.Layers(k);
    assert(strcmp(class(a),class(b)) && strcmp(a.Name,b.Name));
    for field=["Probability","InputSize","Normalization","NumFilters","FilterSize","Stride","PaddingSize","PoolSize"]
        if isprop(a,field), assert(isequal(a.(field),b.(field))); end
    end
end
for moments={s.AverageGradient,s.AverageSquaredGradient}
    m=moments{1};
    assert(isequal(m(:,1:2),s.Network.Learnables(:,1:2)) && ...
        isequal(cellfun(@size,m.Value,'UniformOutput',false), ...
        cellfun(@size,template.Learnables.Value,'UniformOutput',false)));
end
assert(all(cellfun(@(x) all(extractdata(x)>=0,'all'),s.AverageSquaredGradient.Value)));
peaks=[stability_tensor_peak(s.Network.Learnables),stability_tensor_peak(s.AverageGradient), ...
    stability_tensor_peak(s.AverageSquaredGradient)];
assert(all(isfinite(peaks)));

baseline=fullfile(out,'Baseline_Verification');
[metrics,loss,q]=refinement_validate_epoch(dlupdate(@gpuArray,s.Network),val,refs,c,baseline,10,true);
old=read_phase4_metrics(fullfile(p4,'Final_Validation_Summary.csv'));
assert(isequal(metrics.CaseID,old.CaseID) && ...
    max(abs([metrics.Dice-old.Dice;metrics.IoU-old.IoU]))<1e-12);
for id=metrics.CaseID'
    sub=fullfile('Validation_Predictions','Epoch_10',id+".mat");
    a=load(fullfile(p4,'Best_Checkpoint_Validation',sub));
    b=load(fullfile(baseline,sub));
    assert(isequal(a.ProcessedPrediction,b.ProcessedPrediction) && ...
        isequal(a.OriginalGridPrediction,b.OriginalGridPrediction));
end
assert(q.MaximumDifference<=3e-7 && q.NormalizationError<=2e-7);
f=fopen(fullfile(out,'Refinement_Implementation_Audit.txt'),'wt'); assert(f>=0);
cleanup=onCleanup(@() fclose(f));
fprintf(f,'MATLAB %s | GPU %s\n',version,gpuDevice().Name);
fprintf(f,'Phase 4 best SHA-256 %s\nFrozen manifest SHA-256 %s\n',expectedSHA,hash);
fprintf(f,'Architecture, class order, dropout and batch dimensions verified against the Phase 3 U-Net. Original epoch %d and Adam iteration %d. All three random states are available.\n',s.epoch,s.update);
fprintf(f,'Parameter and Adam moment absolute peaks: %.9g, %.9g, %.9g.\n',peaks);
fprintf(f,'Reproduced all 10 baseline binary masks exactly on both grids. Mean Dice %.9g, mean IoU %.9g, common loss %.9g.\n',mean(metrics.Dice),mean(metrics.IoU),loss);
fprintf(f,'On all 351 validation slices (%d class probabilities), built-in vs explicit FP32 max absolute delta %.9g, normalization error %.9g, raw threshold disagreements %d. Tolerances 3e-7 and 2e-7.\n', ...
    q.Count,q.MaximumDifference,q.NormalizationError,q.ThresholdDifferences);
fprintf(f,'Both variants use canonical built-in inference output for mask generation and use the same native-grid reconstruction and common Dice-plus-CE validation loss. The explicit path in F computes probabilities from pre-softmax logits only in training.\n');
fprintf(f,'Only the frozen training and validation cases were used. Phase 4 safeguards, optimizer moments, dropout, augmentation, preprocessing and threshold are reused.\n');
end
