function evaluate_full_unet()
% Reload the selected network and independently reproduce validation results.
out=fileparts(mfilename('fullpath'));
base=fileparts(out);
addpath(fullfile(base,'Phase_3_UNet'),fullfile(base,'Phase_3E_Stability'));
c=read_unet_config();
[train,val,~,hash,source,inventory]=load_unet_development(c);
refs=prepare_unet_validation_refs(source,inventory,val,out);
run=jsondecode(fileread(fullfile(out,'Run_Status.json')));
cfg=jsondecode(fileread(fullfile(out,'Full_UNet_Config.json')));
H=readtable(fullfile(out,'Full_Training_History.csv'));
V=read_phase4_metrics(fullfile(out,'Full_Validation_Metrics.csv'));
best=load(fullfile(out,'Best_UNet_Model.mat'));
latest=load(fullfile(out,'Latest_UNet_Model.mat'));
assert(strcmp(hash,cfg.ManifestSHA256) && H.Epoch(end)==run.CompletedEpochs && ...
    isequal(H.Epoch,(1:run.CompletedEpochs)') && height(V)==10*height(H));
[~,bestRow]=max(H.MeanDice);
assert(best.epoch==run.BestEpoch && H.Epoch(bestRow)==best.epoch && latest.epoch==run.CompletedEpochs);
for checkpoint={best,latest}
    s=checkpoint{1};
    assert(s.update==268*s.epoch && strcmp(s.Config.ManifestSHA256,hash) && ...
        all(isfinite([stability_tensor_peak(s.Network.Learnables), ...
        stability_tensor_peak(s.AverageGradient),stability_tensor_peak(s.AverageSquaredGradient)])));
end
for epoch=1:height(H)
    one=V(V.Epoch==epoch,:);
    assert(isequal(one.CaseID,val.Members.CaseID) && sum(one.Slices)==351 && ...
        all(isfinite(one{:,3:end}),'all'));
    assert(max(abs([mean(one.Dice)-H.MeanDice(epoch),std(one.Dice)-H.SDDice(epoch), ...
        mean(one.IoU)-H.MeanIoU(epoch),std(one.IoU)-H.SDIoU(epoch)]))<1e-12);
end
if startsWith(run.Outcome,'Early stopping')
    assert(run.CompletedEpochs-run.BestEpoch==cfg.Patience);
end
diagnostics=readtable(fullfile(out,'Per_Update_Diagnostics.csv'),'TextType','string','Delimiter',',');
applied=diagnostics(diagnostics.Status=="applied",:);
assert(isequal(diagnostics.Update,(268*(run.StartEpoch-1)+1:run.LastAttemptedUpdate)') && ...
    height(applied)==run.AppliedUpdates-268*(run.StartEpoch-1) && all(applied.PostClipNorm<=1.00001));
assert(all(isfinite(applied{:,9:22}),'all'));
keys=compose("%s:%d",train.Index.CaseID,train.Index.AxialIndex);
for epoch=run.StartEpoch:run.CompletedEpochs
    rows=applied(applied.Epoch==epoch,:);
    observed=split(strjoin(rows.CaseSliceIDs,"|"),"|");
    assert(isequal(sort(observed(:)),sort(keys)) && height(rows)==268 && ...
        rows.PositiveSlices(end)+rows.NegativeSlices(end)==3);
end
if cfg.Resumed && ~isempty(diagnostics)
    initial=load(cfg.SourceCheckpoint,'AverageGradient','AverageSquaredGradient','ShuffleAugmentationState');
    assert(abs(diagnostics.PreFirstMomentMax(1)-stability_tensor_peak(initial.AverageGradient))<1e-8);
    assert(abs(diagnostics.PreSecondMomentMax(1)-stability_tensor_peak(initial.AverageSquaredGradient))<1e-8);
    stream=RandStream('mt19937ar','Seed',42);
    stream.State=initial.ShuffleAugmentationState;
    order=randperm(stream,height(train.Index));
    assert(diagnostics.CaseSliceIDs(1)==strjoin(keys(order(1:4)),"|"));
    refCount=0; supportCount=0;
    for k=order(1:4)
        [~,target,support]=augment_unet_slice(train.MRI(:,:,k),train.Target(:,:,k),train.Support(:,:,k),stream,c);
        refCount=refCount+nnz(target); supportCount=supportCount+nnz(support);
    end
    assert(diagnostics.ReferencePixels(1)==refCount && diagnostics.ValidPixels(1)==supportCount);
end

independent=fullfile(out,'Best_Checkpoint_Validation');
[P,loss]=phase4_validate_epoch(dlupdate(@gpuArray,best.Network),val,refs,c,independent,best.epoch);
expected=V(V.Epoch==best.epoch,:);
assert(isequal(P.CaseID,expected.CaseID) && abs(loss-H.CommonValidationLoss(bestRow))<1e-6);
assert(max(abs(P{:,3:end}-expected{:,3:end}),[],'all')<1e-10);
if best.epoch<run.StartEpoch
    original=fileparts(cfg.SourceCheckpoint);
else
    original=out;
end
native=cell(height(P),1);
for k=1:height(P)
    id=P.CaseID(k);
    epochDir=sprintf('Epoch_%02d',best.epoch);
    a=load(fullfile(original,'Validation_Predictions',epochDir,id+".mat"));
    b=load(fullfile(independent,'Validation_Predictions',epochDir,id+".mat"));
    assert(isequal(a.ProcessedPrediction,b.ProcessedPrediction) && ...
        isequal(a.OriginalGridPrediction,b.OriginalGridPrediction));
    ref=refs{k}; pred=b.OriginalGridPrediction; native{k}=b.ProcessedPrediction;
    tp=nnz(pred & ref); fp=nnz(pred & ~ref); fn=nnz(ref & ~pred);
    assert(abs(P.Dice(k)-2*tp/(2*tp+fp+fn))<1e-12 && abs(P.IoU(k)-tp/(tp+fp+fn))<1e-12);
    i=find(val.Index.CaseID==id);
    positive=val.Index.BladderPresent(i);
    miss=reshape(sum(val.Target(:,:,i) & ~native{k},[1 2]),[],1);
    P.FalsePositiveVoxels(k)=fp; P.FalseNegativeVoxels(k)=fn;
    P.VolumeError_mL(k)=P.PredictedVolume_mL(k)-P.ReferenceVolume_mL(k);
    P.PositiveSlices(k)=nnz(positive);
    detected=reshape(any(native{k},[1 2]),[],1);
    P.MissedPositiveSlices(k)=nnz(positive & ~detected);
    P.NegativeSlicesWithFalsePositive(k)=nnz(~positive & detected);
    % Exact native boundary voxel overlap is descriptive and spacing dependent.
    refBoundary=bwperim(ref,6); predBoundary=bwperim(pred,6);
    P.ExactBoundaryDice(k)=2*nnz(refBoundary & predBoundary)/(nnz(refBoundary)+nnz(predBoundary));
    P.MaximumProcessedFalseNegativePixels(k)=max(miss);
end
[~,rank]=sort(P.Dice);
P.RepresentativeRole=repmat("",height(P),1);
representative=rank([1,ceil(height(P)/2),end]);
P.RepresentativeRole(representative)=["Worst";"Typical";"Best"];
writetable(P,fullfile(out,'Final_Validation_Summary.csv'));
figures=fullfile(out,'Figures');
if ~isfolder(figures), mkdir(figures); end
overlay(figures,val,P,native,representative);
phase4_reports(out,figures,H,P,diagnostics,run,cfg,loss);
fprintf('Final verification passed | epoch %d | 10 binary masks reproduced exactly on both grids.\n',best.epoch);
end

function overlay(folder,val,P,predictions,representative)
f=figure('Visible','off','Color','w','Position',[55 55 1160 780]);
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
for row=1:2
    for k=reshape(representative,1,[])
        id=P.CaseID(k); ix=find(val.Index.CaseID==id);
        R=val.Target(:,:,ix); Q=predictions{k};
        if row==1
            slices=find(val.Index.BladderPresent(ix));
            errorPixels=reshape(sum(xor(R,Q),[1 2]),[],1);
        else
            slices=find(~val.Index.BladderPresent(ix));
            errorPixels=reshape(sum(Q,[1 2]),[],1);
        end
        ax=nexttile;
        if isempty(slices), axis(ax,'off'); title(ax,'No slice of this class'); continue; end
        [peak,t]=max(errorPixels(slices)); z=slices(t);
        if peak==0 && row==1
            [~,t]=max(val.Index.ForegroundPixels(ix(slices))); z=slices(t);
        end
        q=ix(z);
        label=sprintf('%s %s | %s | axial %d',P.RepresentativeRole(k),id, ...
            stringValue(row,"positive","negative"),val.Index.AxialIndex(q));
        unet_prediction_panel(ax,val.MRI(:,:,q),R(:,:,z),Q(:,:,z),label);
    end
end
sgtitle(sprintf('Epoch %d validation | cyan reference and orange prediction',P.Epoch(1)));
exportgraphics(f,fullfile(folder,'Validation_Overlays.png'),'Resolution',300);
close(f);
end

function v=stringValue(value,one,two)
v=one;
if value~=1, v=two; end
end
