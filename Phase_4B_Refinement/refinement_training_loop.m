function refinement_training_loop(out,c,p,train,val,refs,resume,history,patients)
if ~isfolder(out), mkdir(out); end
snap=fullfile(out,'Snapshots');
if ~isfolder(snap), mkdir(snap); end
logFile=fullfile(out,'Per_Update_Diagnostics.csv');
assert(~isfile(logFile),'Experiment already exists. Preserve its output before re-running.');
writeText(fullfile(out,'Experiment_Config.json'),jsonencode(p,'PrettyPrint',true));
rng(p.Seed,'twister'); parallel.gpu.rng(p.Seed);
stream=RandStream('mt19937ar','Seed',p.Seed);
if isempty(resume)
    net=dlupdate(@gpuArray,build_pilot_unet(c));
    mom=[]; sq=[]; update=0; completed=0; best=-Inf; bestEpoch=0;
else
    net=dlupdate(@gpuArray,resume.Network);
    mom=dlupdate(@gpuArray,resume.AverageGradient);
    sq=dlupdate(@gpuArray,resume.AverageSquaredGradient);
    update=resume.update; completed=resume.epoch; bestEpoch=resume.bestEpoch;
    best=history.MeanDice(history.Epoch==bestEpoch);
    copyfile(p.SourceCheckpoint,fullfile(out,'Best_UNet_Model.mat'));
    copyfile(p.SourceCheckpoint,fullfile(out,'Latest_UNet_Model.mat'));
    rng(resume.HostRandomState);
    parallel.gpu.rng(resume.GPURandomState);
    stream.State=resume.ShuffleAugmentationState;
    writetable(history,fullfile(out,'Epoch_History.csv'));
    writetable(patients,fullfile(out,'Patient_Metrics.csv'));
end
startEpoch=completed;
[layers,~,layerMap]=unique(string(net.Learnables.Layer),'stable');
if p.ExplicitDiceSoftmax
    stepFn=dlaccelerate(@refinement_gradient);
else
    stepFn=dlaccelerate(@stability_gradient);
end
attempted=update; nextSpike=1; clock=tic;
before=[stability_tensor_peak(net.Learnables) 0 0];
if ~isempty(resume)
    before(2:3)=[stability_tensor_peak(mom),stability_tensor_peak(sq)];
end
reason=""; previousActivationSpike=false;
fid=fopen(logFile,'wt');
fc=fopen(fullfile(out,'Activation_Ranges.csv'),'wt');
cleanup=onCleanup(@() closeLogs(fid,fc));
fprintf(fid,['Epoch,Update,Batch,CaseSliceIDs,PositiveSlices,NegativeSlices,ValidPixels,ReferencePixels,' ...
    'ForegroundProbabilitySum,DiceLoss,CELoss,TotalLoss,RawGradientNorm,PostClipNorm,ClipFactor,' ...
    'MaxAbsLogit,PreParameterMax,PreFirstMomentMax,PreSecondMomentMax,PostParameterMax,' ...
    'PostFirstMomentMax,PostSecondMomentMax,Status']);
for k=1:numel(layers), fprintf(fid,',Grad_%s',matlab.lang.makeValidName(layers(k))); end
fprintf(fid,'\n');
fprintf(fc,'Epoch,Update,Reason,Layer,Min,Max,MaxAbs\n');
device=gpuDevice;
fprintf('Experiment %s | seed %d | lr %.6g | empty CE %d\n',p.Name,p.Seed,p.LearningRate,p.EmptyCEOnly);
for epoch=startEpoch+1:p.Epochs
    order=randperm(stream,height(train.Index));
    n=ceil(numel(order)/4);
    norms=zeros(n,1); losses=zeros(n,1); caps=false(n,1); trainTime=tic;
    for batch=1:n
        proposed=update+1;
        attempted=proposed;
        indices=order((batch-1)*4+1:min(batch*4,numel(order)));
        % Same seeds and separate shuffle/augmentation stream match inputs
        % across configurations. Take the state before consuming draws.
        states=struct('CPU',rng,'GPU',parallel.gpu.rng,'Data',stream.State);
        [im,tar,support,augmentation]=augmentBatch(train,indices,stream,c);
        index=train.Index(indices,:);
        foreground=reshape(any(tar,[1 2]),[],1);
        [x,y,m]=unet_gpu_batch(im,tar,support);
        s=nan(1,8); l=NaN; raw=NaN; post=NaN; factor=NaN; peaks=nan(1,numel(layers));
        after=nan(1,3); status="applied";
        try
            if p.ExplicitDiceSoftmax
                [loss,g,state,stats]=dlfeval(stepFn,net,x,y,m,c,true,"total");
            else
                [loss,g,state,stats]=dlfeval(stepFn,net,x,y,m,c,p.EmptyCEOnly,"auto","total");
            end
            v=double(gather(extractdata([loss stats])));
            l=v(1); s=v(2:end);
            [raw,tensorPeak]=stability_gradient_norm(g);
            for j=1:numel(layers)
                peaks(j)=max(tensorPeak(layerMap==j),[],'includemissing');
            end
            assert(all(isfinite([l s raw peaks])),'Nonfinite loss, logits or raw gradient before Adam.');
            assert(s(3)==nnz(tar) && s(5)==nnz(support),'Batch target/FOV accounting disagrees.');
            spike=nextSpike<=numel(p.SnapshotLevels) && raw>=p.SnapshotLevels(nextSpike);
            activationSpike=false;
            if batch==1 || mod(batch,134)==0 || spike
                why="interval";
                if spike, why="spike"; end
                featurePeak=activations(fc,net,x,states.GPU,epoch,proposed,why);
                activationSpike=featurePeak>=p.ActivationWatchLevel;
                if activationSpike
                    saveSnapshot(snap,"HighActivation",proposed,epoch,net,mom,sq,states,p, ...
                        im,tar,support,index,augmentation,l,s,raw);
                end
                assert(isfinite(featurePeak),'Nonfinite inspected feature activation.');
                assert(~(activationSpike && previousActivationSpike && raw>=p.SnapshotLevels(1)), ...
                    'Sustained activation growth with elevated raw gradient.');
                previousActivationSpike=activationSpike;
            end
            if spike
                saveSnapshot(snap,"PreSpike",proposed,epoch,net,mom,sq,states,p, ...
                    im,tar,support,index,augmentation,l,s,raw);
                nextSpike=find([p.SnapshotLevels Inf]>raw,1);
            end
            recent=norms(max(1,batch-19):batch-1);
            assert(~(raw>=p.SustainedGradientLevel && nnz(recent>=p.SustainedGradientLevel)>=2), ...
                'Sustained numerical deterioration: three raw gradient norms above the stop level within 20 batches of one epoch.');
            factor=single(min(1,p.Cap/max(raw,realmin)));
            if factor<1, g=dlupdate(@(t) t.*factor,g); end
            post=stability_gradient_norm(g);
            assert(isfinite(post) && post<=p.Cap*(1+1e-5),'Post-clip norm exceeds the bound.');
            candidate=net; candidate.State=state;
            [candidate,a,b]=adamupdate(candidate,g,mom,sq,proposed,p.LearningRate);
            after=[stability_tensor_peak(candidate.Learnables),stability_tensor_peak(a),stability_tensor_peak(b)];
            assert(all(isfinite(after)),'Nonfinite parameter or Adam moment after the proposed update.');
        catch errInfo
            status="failed";
            reason=string(errInfo.message);
            saveSnapshot(snap,"Failure",proposed,epoch,net,mom,sq,states,p, ...
                im,tar,support,index,augmentation,l,s,raw);
            fprintf(2,'%s update %d stopped: %s\n',p.Name,proposed,reason);
        end
        label=strjoin(compose("%s:%d",index.CaseID,index.AxialIndex),"|");
        fprintf(fid,'%d,%d,%d,%s,%d,%d,%d,%d',epoch,proposed,batch,label, ...
            nnz(foreground),nnz(~foreground),nnz(support),nnz(tar));
        fprintf(fid,',%.10g',[s(2),s(6:7),l,raw,post,double(factor),s(8),before,after]);
        fprintf(fid,',%s',status); fprintf(fid,',%.9g',peaks); fprintf(fid,'\n');
        if status=="failed", break; end
        net=candidate; mom=a; sq=b; update=proposed; before=after;
        norms(batch)=raw; losses(batch)=l; caps(batch)=factor<1;
        if mod(batch,100)==0
            fprintf('%s epoch %d | %d/%d | raw g %.4g | %.1fs\n',p.Name,epoch,batch,n,raw,toc(trainTime));
        end
    end
    if reason~="", break; end
    trainingSeconds=toc(trainTime);
    try
        [V,common]=refinement_validate_epoch(net,val,refs,c,out,epoch);
    catch errInfo
        reason="Validation stopped: "+string(errInfo.message);
        fprintf(2,'%s epoch %d | %s\n',p.Name,epoch,reason);
        break;
    end
    completed=epoch;
    patients=[patients;V]; %#ok<AGROW>
    quant=prctile(norms,[50 95 99]);
    h=struct('Epoch',epoch,'Updates',update,'TrainLoss',mean(losses),'CommonValidationLoss',common, ...
        'MeanDice',mean(V.Dice),'SDDice',std(V.Dice),'MeanIoU',mean(V.IoU),'SDIoU',std(V.IoU), ...
        'NegativeFalsePixels',sum(V.NegativeFalsePixels),'NegativeValidPixels',sum(V.NegativeValidPixels), ...
        'NegativeFPR',sum(V.NegativeFalsePixels)/sum(V.NegativeValidPixels), ...
        'ClipFraction',mean(caps),'GradientMedian',quant(1),'GradientP95',quant(2),'GradientP99',quant(3), ...
        'GradientMax',max(norms),'TrainingSeconds',trainingSeconds,'ElapsedSeconds',p.PriorWallSeconds+toc(clock), ...
        'AvailableGPU_GiB',device.AvailableMemory/2^30);
    history=[history;struct2table(h)]; %#ok<AGROW>
    writetable(history,fullfile(out,'Epoch_History.csv'));
    writetable(patients,fullfile(out,'Patient_Metrics.csv'));
    if h.MeanDice>best
        best=h.MeanDice; bestEpoch=epoch;
    end
    writeCheckpoint(fullfile(out,'Latest_UNet_Model.mat'),net,mom,sq,epoch,update,stream,p,bestEpoch);
    if bestEpoch==epoch
        copyfile(fullfile(out,'Latest_UNet_Model.mat'),fullfile(out,'Best_UNet_Model.mat'),'f');
    end
    fprintf('%s epoch %d | Dice %.4f | IoU %.4f | common loss %.4g | gmax %.4g | %.1fs\n', ...
        p.Name,epoch,h.MeanDice,h.MeanIoU,common,h.GradientMax,toc(clock));
    if epoch-bestEpoch>=p.Patience
        reason="Early stopping: 10 completed epochs without strict Dice improvement";
        break
    end
end
if reason=="", reason="Planned endpoint reached"; end
if update~=completed*268
    % Save the last finite model even if the first epoch did not finish.
    writeCheckpoint(fullfile(out,'Latest_Finite_Update.mat'),net,mom,sq,completed,update,stream,p,bestEpoch);
end
status=struct('Experiment',p.Name,'CompletedEpochs',completed,'AppliedUpdates',update, ...
    'LastAttemptedUpdate',attempted,'BestEpoch',bestEpoch,'Outcome',reason,'StartEpoch',startEpoch+1, ...
    'Phase4WallSeconds',toc(clock),'TotalWallSeconds',p.PriorWallSeconds+toc(clock));
writeText(fullfile(out,'Run_Status.json'),jsonencode(status,'PrettyPrint',true));

end

function [x,y,m,a]=augmentBatch(d,ix,stream,c)
n=numel(ix); x=zeros(256,256,n,'single'); y=false(size(x)); m=false(size(x)); a=zeros(n,8);
for k=1:n
    j=ix(k);
    [x(:,:,k),y(:,:,k),m(:,:,k),a(k,:)]=augment_unet_slice(d.MRI(:,:,j),d.Target(:,:,j),d.Support(:,:,j),stream,c);
end
end

function peak=activations(f,net,x,randomState,epoch,update,reason)
names=["Encoder-Stage-1-ReLU-2","Encoder-Stage-4-ReLU-2","Encoder-Stage-4-DropOut", ...
    "LatentNetwork-Bridge-ReLU-2","LatentNetwork-Bridge-DropOut","Decoder-Stage-4-ReLU-2", ...
    "encoderDecoderFinalConvLayer"];
after=parallel.gpu.rng;
cleanup=onCleanup(@() parallel.gpu.rng(after));
parallel.gpu.rng(randomState);
v=cell(1,numel(names));
[v{:}]=forward(net,x,Outputs=names);
peaks=zeros(size(v));
for k=1:numel(v)
    a=extractdata(v{k});
    vals=double(gather([min(a,[],'all','includemissing') max(a,[],'all','includemissing')]));
    fprintf(f,'%d,%d,%s,%s,%.9g,%.9g,%.9g\n',epoch,update,reason,names(k),vals,max(abs(vals)));
    peaks(k)=max(abs(vals),[],'includemissing');
end
peak=max(peaks,[],'includemissing');
end

function saveSnapshot(folder,kind,update,epoch,net,a,b,states,Config,MRI,ReferenceMask,ValidFOV,Index,Augmentation,loss,stats,rawNorm)
Network=dlupdate(@gather,net);
AverageGradient=gatherTable(a); AverageSquaredGradient=gatherTable(b);
save(fullfile(folder,sprintf('%s_%05d.mat',kind,update)),'Network','AverageGradient','AverageSquaredGradient', ...
    'states','Config','MRI','ReferenceMask','ValidFOV','Index','Augmentation','loss','stats','rawNorm','update','epoch','-v7.3');
end

function writeCheckpoint(path,net,a,b,epoch,update,stream,Config,bestEpoch)
Network=dlupdate(@gather,net);
AverageGradient=gatherTable(a); AverageSquaredGradient=gatherTable(b);
HostRandomState=rng; GPURandomState=parallel.gpu.rng; ShuffleAugmentationState=stream.State;
temp=string(tempname(fileparts(path)))+".mat";
save(temp,'Network','AverageGradient','AverageSquaredGradient','HostRandomState', ...
    'GPURandomState','ShuffleAugmentationState','Config','epoch','update','bestEpoch','-v7.3');
[ok,msg]=movefile(temp,path,'f'); assert(ok,'%s',msg);
end

function a=gatherTable(a)
if ~isempty(a), a=dlupdate(@gather,a); end
end

function writeText(path,content)
f=fopen(path,'wt','n','UTF-8'); assert(f>=0);
cleanup=onCleanup(@() fclose(f));
fprintf(f,'%s\n',content);
end

function closeLogs(a,b)
fclose(a); fclose(b);
end
