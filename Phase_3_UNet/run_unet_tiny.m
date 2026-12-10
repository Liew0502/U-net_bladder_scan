function status = run_unet_tiny()
% Fit nine audited training slices. This is an implementation check.
here=fileparts(mfilename('fullpath'));
c=read_unet_config();
[train,~,~,hash]=load_unet_development(c);
assert(strcmp(hash,c.FrozenManifestSHA256));
rows=chooseSlices(train);
index=train.Index(rows,:);
writetable(index,fullfile(here,'Tiny_Subset_Slices.csv'));
x=train.MRI(:,:,rows); y=train.Target(:,:,rows); m=train.Support(:,:,rows);
clear train
rng(c.Seed,'twister'); parallel.gpu.rng(c.Seed);
net=dlupdate(@gpuArray,build_pilot_unet(c));
stream=RandStream('mt19937ar','Seed',c.Seed);
device=gpuDevice;
freeStart=double(device.AvailableMemory)/2^30;
gradStep=dlaccelerate(@unet_gradient_step);
a=[]; z=[]; step=0;
batchSize=c.ActualBatchSize;
idx=numel(rows)+1;
clock=tic;
reports=measure(net,x,y,m,c,0);
losses=zeros(c.TinyMaxUpdates,1);
while step<c.TinyMaxUpdates
    if idx>numel(rows)
        order=randperm(stream,numel(rows)); idx=1;
    end
    last=min(numel(rows),idx+batchSize-1);
    j=order(idx:last); idx=last+1;
    [xb,yb,mb]=unet_gpu_batch(x(:,:,j),y(:,:,j),m(:,:,j));
    [loss,g,state]=dlfeval(gradStep,net,xb,yb,mb,c);
    net.State=state;
    step=step+1;
    [net,a,z]=adamupdate(net,g,a,z,step,c.LearningRate);
    losses(step)=gather(extractdata(loss));
    assert(isfinite(losses(step)),'Nonfinite tiny-subset training loss.');
    if mod(step,25)==0 || step==c.TinyMaxUpdates
        r=measure(net,x,y,m,c,step);
        reports(end+1)=r; %#ok<AGROW>
        writetable(struct2table(reports),fullfile(here,'Tiny_Subset_History.csv'));
        fprintf('Tiny %d/%d | loss %.4f | positive Dice %.4f | negative FP %.4f%% | %.1fs\n', ...
            step,c.TinyMaxUpdates,r.InferenceLoss,r.PositiveDice,100*r.NegativeFPR,toc(clock));
        if r.PositiveDice>=c.TinyTargetDice && r.NegativeFPR<=c.TinyMaxNegativeFPR, break; end
    end
end
seconds=toc(clock);
[final,pred]=measure(net,x,y,m,c,step);
writetable(table((1:step)',losses(1:step),'VariableNames',{'Update','TrainingLoss'}), ...
    fullfile(here,'Tiny_Subset_Update_Loss.csv'));
positive=reshape(any(y,[1 2]),[],1);
tp=reshape(sum(pred & y,[1 2]),[],1);
predCount=reshape(sum(pred,[1 2]),[],1);
den=predCount+index.ForegroundPixels;
dice=nan(height(index),1); dice(positive)=2*tp(positive)./den(positive);
index.PredictedPixels=predCount; index.ForegroundDice=dice;
writetable(index,fullfile(here,'Tiny_Subset_Prediction_Metrics.csv'));
status=struct('Pass',final.PositiveDice>=c.TinyTargetDice && final.NegativeFPR<=c.TinyMaxNegativeFPR, ...
    'Updates',step,'Seconds',seconds,'InitialDice',reports(1).PositiveDice, ...
    'FinalDice',final.PositiveDice,'FinalLoss',final.InferenceLoss,'NegativeFPR',final.NegativeFPR, ...
    'NegativeFalsePixels',final.NegativeFalsePixels,'BatchSize',batchSize,'ManifestHash',hash, ...
    'GPUStartAvailableGiB',freeStart,'GPUEndAvailableGiB',double(device.AvailableMemory)/2^30);
save(fullfile(here,'Tiny_Subset_Status.mat'),'status');
plots(x,y,pred,index,reports,losses(1:step),here);
f=fopen(fullfile(here,'Tiny_Subset_Training_Report.txt'),'wt');
fprintf(f,'UNet tiny fit | augmentation disabled | fresh seed %d | Adam %.6g | batch %d\n', ...
    c.Seed,c.LearningRate,batchSize);
fprintf(f,'%d positive and %d negative training slices. Positive Dice pools all selected positive pixels.\n',nnz(positive),nnz(~positive));
fprintf(f,'Initial/full-subset inference loss %.6f / %.6f; final optimization batch loss %.6f.\n', ...
    reports(1).InferenceLoss,final.InferenceLoss,losses(step));
fprintf(f,'Positive Dice %.5f to %.5f. Negative false-positive pixels %d of %d valid (%.5f%%).\n', ...
    reports(1).PositiveDice,final.PositiveDice,final.NegativeFalsePixels,final.NegativeValidPixels,100*final.NegativeFPR);
fprintf(f,'%d updates in %.2f s. GPU memory available start/end %.3f / %.3f GiB (snapshots, not peak).\n', ...
    step,seconds,status.GPUStartAvailableGiB,status.GPUEndAvailableGiB);
fprintf(f,'Provisional target: Dice %.2f and negative FPR at most %.3f%%. Met: %d.\n', ...
    c.TinyTargetDice,100*c.TinyMaxNegativeFPR,status.Pass);
for k=1:height(index)
    fprintf(f,'%s | axial %d | positive %d | reference %d | predicted %d | positive Dice %.5f\n', ...
        index.CaseID(k),index.AxialIndex(k),index.BladderPresent(k),index.ForegroundPixels(k),predCount(k),dice(k));
end
fclose(f);
end

function rows=chooseSlices(d)
% Three profiles: Trial 1 high-scale, Trial 2 large lower-scale, and
% Trial 2 mid-profile. Pick the two largest masks and a nearby negative.
cases=["001006","002039","002024"];
rows=[];
for id=cases
    members=find(d.Index.CaseID==id);
    assert(~isempty(members) && all(d.Index.Split(members)=="train"));
    [~,q]=sort(d.Index.ForegroundPixels(members),'descend');
    positives=members(q(1:2));
    assert(all(d.Index.BladderPresent(positives)));
    neg=members(~d.Index.BladderPresent(members));
    [~,p]=min(abs(neg-positives(1)));
    rows=[rows;positives;neg(p)]; %#ok<AGROW>
end
end

function [r,pred]=measure(net,x,y,m,c,step)
pred=false(size(y)); totals=zeros(1,5);
for j=1:c.ActualBatchSize:size(x,3)
    ix=j:min(size(x,3),j+c.ActualBatchSize-1);
    [a,b,s]=unet_gpu_batch(x(:,:,ix),y(:,:,ix),m(:,:,ix));
    [p,z]=predict(net,a,Outputs=[string(net.OutputNames{1}),string(c.LogitLayer)]);
    [~,t]=unet_masked_loss(p,z,b,s,c);
    probs=reshape(gather(extractdata(p(:,:,2,:))),256,256,[]);
    pred(:,:,ix)=probs>=c.Threshold & m(:,:,ix);
    totals=totals+double(gather(extractdata(t)));
end
positive=reshape(any(y,[1 2]),1,[]);
ref=y(:,:,positive); out=pred(:,:,positive);
fp=nnz(pred(:,:,~positive)); valid=nnz(m(:,:,~positive));
r=struct('Update',step,'InferenceLoss',unet_loss_from_terms(totals,c), ...
    'PositiveDice',2*nnz(ref & out)/(nnz(ref)+nnz(out)), ...
    'NegativeFalsePixels',fp,'NegativeValidPixels',valid,'NegativeFPR',fp/valid);
end

function plots(x,y,p,index,r,l,here)
fig=figure('Visible','off','Color','w','Position',[50 50 1020 450]);
tiledlayout(1,2,'TileSpacing','compact');
nexttile; plot(l,'Color',[.25 .45 .7]); hold on; plot([r.Update],[r.InferenceLoss],'-o');
xlabel('Optimizer update'); ylabel('Combined loss'); legend('Training batch','Full tiny subset');
nexttile; plot([r.Update],[r.PositiveDice],'-o'); hold on; plot([r.Update],[r.NegativeFPR],'-s');
xlabel('Optimizer update'); ylabel('Fraction'); legend('Positive Dice','Negative false-positive rate');
exportgraphics(fig,fullfile(here,'Tiny_Subset_Learning_Curves.png'),'Resolution',300); close(fig);
fig=figure('Visible','off','Color','w','Position',[50 50 1120 1020]);
tiledlayout(3,3,'TileSpacing','compact','Padding','compact');
for k=1:height(index)
    unet_prediction_panel(nexttile,x(:,:,k),y(:,:,k),p(:,:,k), ...
        sprintf('%s | axial %d | %d predicted px',index.CaseID(k),index.AxialIndex(k),index.PredictedPixels(k)));
end
sgtitle('Tiny fit | cyan reference, orange prediction');
exportgraphics(fig,fullfile(here,'Tiny_Subset_Predictions.png'),'Resolution',300); close(fig);
end
