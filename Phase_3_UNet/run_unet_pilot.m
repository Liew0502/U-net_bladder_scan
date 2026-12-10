function run_unet_pilot()
% Independent five-epoch fit. It starts only after the tiny-fit engineering check.
here=fileparts(mfilename('fullpath'));
c=read_unet_config();
tiny=load(fullfile(here,'Tiny_Subset_Status.mat'),'status');
assert(tiny.status.Pass && strcmp(tiny.status.ManifestHash,c.FrozenManifestSHA256) && ...
    tiny.status.BatchSize==c.ActualBatchSize,'Review tiny fit before the pilot.');
[train,val,~,hash,source,inventory]=load_unet_development(c);
assert(strcmp(hash,c.FrozenManifestSHA256));
refs=prepare_unet_validation_refs(source,inventory,val,here);
rng(c.Seed,'twister'); parallel.gpu.rng(c.Seed);
net=dlupdate(@gpuArray,build_pilot_unet(c));
stream=RandStream('mt19937ar','Seed',c.Seed);
gradStep=dlaccelerate(@unet_gradient_step);
average=[]; square=[]; step=0; best=-Inf; bestEpoch=0;
device=gpuDevice;
startMem=double(device.AvailableMemory)/2^30;
clock=tic;
history=cell(c.PilotEpochs,1);
allMetrics=cell(c.PilotEpochs,1);
lastwarn('');
for epoch=1:c.PilotEpochs
    atEpoch=tic;
    order=randperm(stream,height(train.Index));
    nBatches=ceil(numel(order)/c.ActualBatchSize);
    updateLoss=zeros(nBatches,1);
    gradientNorm=zeros(nBatches,1);
    audit=zeros(1,3);  % flips, retries, fallback
    for j=1:nBatches
        ix=order((j-1)*c.ActualBatchSize+1:min(j*c.ActualBatchSize,numel(order)));
        [x,y,m,changes]=trainingBatch(train,ix,stream,c);
        audit=audit+changes;
        [xb,yb,mb]=unet_gpu_batch(x,y,m);
        [loss,g,state]=dlfeval(gradStep,net,xb,yb,mb,c);
        [g,gradientNorm(j)]=boundGradient(g,c.PilotGradientClipNorm);
        net.State=state;
        step=step+1;
        [net,average,square]=adamupdate(net,g,average,square,step,c.LearningRate);
        updateLoss(j)=double(gather(extractdata(loss)));
        assert(isfinite(updateLoss(j)),'Nonfinite pilot training loss.');
        if mod(j,50)==0
            fprintf('Epoch %d/%d | update %d/%d | loss %.4f | %.1fs\n', ...
                epoch,c.PilotEpochs,j,nBatches,updateLoss(j),toc(atEpoch));
        end
    end
    trainingSeconds=toc(atEpoch);
    [P,validationLoss]=validateEpoch(net,val,refs,c,here,epoch);
    allMetrics{epoch}=P;
    history{epoch}=struct('Epoch',epoch,'Updates',step,'TrainingSlices',numel(order), ...
        'ValidationSlices',sum(P.Slices),'TrainLoss',mean(updateLoss),'ValidationLoss',validationLoss, ...
        'MeanPatientDice',mean(P.Dice),'SDPatientDice',std(P.Dice), ...
        'MeanPatientIoU',mean(P.IoU),'SDPatientIoU',std(P.IoU), ...
        'NegativeSliceFalsePixels',sum(P.NegativeSliceFalsePixels), ...
        'NegativeSliceValidPixels',sum(P.NegativeSliceValidPixels), ...
        'NegativeSliceFPR',sum(P.NegativeSliceFalsePixels)/sum(P.NegativeSliceValidPixels), ...
        'TrainingSeconds',trainingSeconds,'EpochSeconds',toc(atEpoch), ...
        'GPUAvailableGiB',double(device.AvailableMemory)/2^30, ...
        'LRFlips',audit(1),'RejectedTransforms',audit(2),'IdentityFallbacks',audit(3), ...
        'ClippedUpdates',nnz(gradientNorm>c.PilotGradientClipNorm), ...
        'MaxGradientNorm',max(gradientNorm));
    h=history{epoch};
    if h.MeanPatientDice>best
        best=h.MeanPatientDice;
        bestEpoch=epoch;
    end
    writeCheckpoint(fullfile(here,'Latest_Pilot_Model.mat'),net,average,square, ...
        epoch,step,stream,c,hash,bestEpoch,best);
    if bestEpoch==epoch
        copyfile(fullfile(here,'Latest_Pilot_Model.mat'),fullfile(here,'Best_Pilot_Model.mat'),'f');
    end
    H=struct2table(vertcat(history{1:epoch}));
    writetable(H,fullfile(here,'Pilot_Training_History.csv'));
    writetable(vertcat(allMetrics{1:epoch}),fullfile(here,'Pilot_Validation_Metrics.csv'));
    fprintf('Epoch %d | train %.4f | val %.4f | patient Dice %.4f +/- %.4f | IoU %.4f +/- %.4f | %.1fs\n', ...
        epoch,h.TrainLoss,h.ValidationLoss,h.MeanPatientDice,h.SDPatientDice,h.MeanPatientIoU,h.SDPatientIoU,h.EpochSeconds);
end
figures(H,allMetrics{bestEpoch},val,here,bestEpoch);
seconds=toc(clock);
[message,id]=lastwarn;
f=fopen(fullfile(here,'Pilot_Training_Report.txt'),'wt');
fprintf(f,'5-epoch pilot | actual batch %d | all train and validation slices | seed %d | Adam %.6g\n', ...
    c.ActualBatchSize,c.Seed,c.LearningRate);
fprintf(f,'Stability follow-up: global gradient L2 cap %.3g before Adam. %d updates clipped; largest pre-clip norm %.6g.\n', ...
    c.PilotGradientClipNorm,sum(H.ClippedUpdates),max(H.MaxGradientNorm));
fprintf(f,'Best epoch %d, mean original-grid patient Dice %.6f. Latest epoch %d. %d optimizer updates. Total wall time %.2f s including validation/checkpoints/plots.\n', ...
    bestEpoch,best,c.PilotEpochs,step,seconds);
fprintf(f,'Training loss is the mean of mini-batch objectives, including any final partial batch. Validation loss pools all valid pixels by summing the Dice/CE sufficient statistics across batches.\n');
fprintf(f,'Validation uses predict (inference), channel 2 threshold %.2f, valid FOV, original-grid Dice/IoU and sample SD across ten patients. No anatomical post-processing.\n',c.Threshold);
fprintf(f,'GPU available snapshots start/end %.3f / %.3f GiB. Exact peak unavailable. MATLAB GPU kernels can be nondeterministic despite fixed host and device seeds.\n', ...
    startMem,double(device.AvailableMemory)/2^30);
fprintf(f,'Last MATLAB warning (blank if none): %s %s\n',id,message);
fprintf(f,'No held-out test MATs or test references were opened.\n');
fclose(f);
f=fopen(fullfile(here,'GPU_Feasibility_Report.txt'),'at');
fprintf(f,'Gradient-capped 5-epoch pilot finished at batch %d. Available GPU memory snapshots (GiB) by epoch: %s. Wall time %.2f s including outputs.\n', ...
    c.ActualBatchSize,mat2str(H.GPUAvailableGiB',4),seconds);
fclose(f);
fprintf('Pilot complete: best epoch %d, validation Dice %.4f.\n',bestEpoch,best);
end

function [g,normValue]=boundGradient(g,cap)
% Reduce on-device since entire gradient tensors are already resident.
% Single precision is sufficient at the guarded operating range. An
% invalid norm aborts instead of silently skipping a training slice.
terms=gpuArray.zeros(1,height(g),'single');
for k=1:height(g)
    raw=extractdata(g.Value{k});
    terms(k)=sum(raw.^2,'all');
end
normValue=double(gather(sqrt(sum(terms))));
assert(isfinite(normValue),'Nonfinite global gradient norm before Adam.');
if normValue>cap
    scale=single(cap/normValue);
    g=dlupdate(@(x) x.*scale,g);
end
end

function [x,y,m,audit]=trainingBatch(d,ix,stream,c)
n=numel(ix);
x=zeros(256,256,n,'single'); y=false(256,256,n); m=false(256,256,n);
audit=zeros(1,3);
for k=1:n
    j=ix(k);
    [x(:,:,k),y(:,:,k),m(:,:,k),h]=augment_unet_slice(d.MRI(:,:,j),d.Target(:,:,j),d.Support(:,:,j),stream,c);
    audit=audit+h([5 7 8]);
end
end

function [metrics,loss]=validateEpoch(net,d,refs,c,here,epoch)
folder=fullfile(here,'Validation_Predictions',sprintf('Epoch_%02d',epoch));
if ~isfolder(folder), mkdir(folder); end
totals=zeros(1,5);
for k=1:height(d.Members)
    CaseID=d.Members.CaseID(k);
    idx=find(d.Index.CaseID==CaseID);
    shape=[256 256 numel(idx)];
    predicted=false(shape);
    for j=1:c.ActualBatchSize:numel(idx)
        local=j:min(numel(idx),j+c.ActualBatchSize-1);
        ix=idx(local);
        [x,y,m]=unet_gpu_batch(d.MRI(:,:,ix),d.Target(:,:,ix),d.Support(:,:,ix));
        [p,z]=predict(net,x,Outputs=[string(net.OutputNames{1}),string(c.LogitLayer)]);
        [~,terms]=unet_masked_loss(p,z,y,m,c);
        totals=totals+double(gather(extractdata(terms)));
        prob=reshape(gather(extractdata(p(:,:,2,:))),256,256,[]);
        predicted(:,:,local)=prob>=c.Threshold;
    end
    v=struct('ValidFOV',d.Support(:,:,idx),'Geometry',d.Geometry{k});
    ProcessedPrediction=reconstruct_axial_masks(predicted,v);
    OriginalGridPrediction=restore_reference_grid(ProcessedPrediction,v);
    ref=refs{k};
    intersect=nnz(OriginalGridPrediction & ref);
    neg=~d.Index.BladderPresent(idx);
    fp=nnz(ProcessedPrediction(:,:,neg));
    support=nnz(v.ValidFOV(:,:,neg));
    records(k)=struct('Epoch',epoch,'CaseID',CaseID,'Slices',numel(idx), ...
        'Dice',2*intersect/(nnz(OriginalGridPrediction)+nnz(ref)), ...
        'IoU',intersect/nnz(OriginalGridPrediction|ref), ...
        'OriginalReferenceVoxels',nnz(ref),'OriginalPredictedVoxels',nnz(OriginalGridPrediction), ...
        'NegativeSlices',nnz(neg),'NegativeSliceFalsePixels',fp, ...
        'NegativeSliceValidPixels',support,'NegativeSliceFPR',fp/max(1,support));
    Geometry=v.Geometry;
    save(fullfile(folder,CaseID+".mat"),'CaseID','epoch','ProcessedPrediction','OriginalGridPrediction','Geometry','-v7');
end
metrics=struct2table(records);
loss=unet_loss_from_terms(totals,c);
assert(height(metrics)==10 && sum(metrics.Slices)==351 && isfinite(loss));
end

function writeCheckpoint(path,net,a,b,epoch,step,stream,c,hash,bestEpoch,bestDice)
network=dlupdate(@gather,net);
AverageGradient=dlupdate(@gather,a);
AverageSquaredGradient=dlupdate(@gather,b);
HostRandomState=rng;
GPURandomState=parallel.gpu.rng;
ShuffleAugmentationState=stream.State;
Config=c;
FrozenManifestSHA256=hash;
temporary=string(tempname(fileparts(path)))+".mat";
save(temporary,'network','AverageGradient','AverageSquaredGradient','epoch','step', ...
    'HostRandomState','GPURandomState','ShuffleAugmentationState','Config','FrozenManifestSHA256', ...
    'bestEpoch','bestDice','-v7.3');
[ok,msg]=movefile(temporary,path,'f');
assert(ok,'%s',msg);
end

function figures(H,P,d,here,bestEpoch)
f=figure('Visible','off','Color','w','Position',[40 40 1050 480]);
tiledlayout(1,2,'TileSpacing','compact');
nexttile; plot(H.Epoch,H.TrainLoss,'-o',H.Epoch,H.ValidationLoss,'-s'); xlabel('Epoch');
ylabel('Combined loss'); legend('Training','Validation'); xticks(1:height(H));
nexttile; errorbar(H.Epoch,H.MeanPatientDice,H.SDPatientDice,'-o'); hold on;
errorbar(H.Epoch,H.MeanPatientIoU,H.SDPatientIoU,'-s'); xline(bestEpoch,':');
xlabel('Epoch'); ylabel('Original-grid overlap'); xticks(1:height(H));
legend('Patient Dice mean ± SD','Patient IoU mean ± SD','Best Dice epoch','Location','best');
exportgraphics(f,fullfile(here,'Pilot_Learning_Curves.png'),'Resolution',300); close(f);
[~,sorted]=sort(P.Dice);
examples=sorted([1,ceil(height(P)/2),end]);
folder=fullfile(here,'Validation_Predictions',sprintf('Epoch_%02d',bestEpoch));
f=figure('Visible','off','Color','w','Position',[40 40 1120 720]);
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
for pass=1:2
    for k=examples'
        id=P.CaseID(k);
        ix=find(d.Index.CaseID==id);
        pred=load(fullfile(folder,id+".mat"),'ProcessedPrediction');
        if pass==1
            [~,z]=max(d.Index.ForegroundPixels(ix));
        else
            neg=find(~d.Index.BladderPresent(ix));
            if isempty(neg)
                z=1;
            else
                per=reshape(sum(pred.ProcessedPrediction(:,:,neg),[1 2]),[],1);
                [~,p]=max(per); z=neg(p);
            end
        end
        crop=ix(z);
        unet_prediction_panel(nexttile,d.MRI(:,:,crop),d.Target(:,:,crop),pred.ProcessedPrediction(:,:,z), ...
            sprintf('%s | axial %d | volume Dice %.3f',id,z,P.Dice(k)));
    end
end
sgtitle(sprintf('Best validation epoch %d | cyan reference, orange prediction',bestEpoch));
exportgraphics(f,fullfile(here,'Pilot_Validation_Overlays.png'),'Resolution',300); close(f);
end
