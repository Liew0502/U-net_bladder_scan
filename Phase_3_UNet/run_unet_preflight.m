function run_unet_preflight()
% Execute dataset, augmentation, architecture, loss and GPU preflight.
here = fileparts(mfilename('fullpath'));
c = unet_config();
[train,val,~,hash,~,~,sourceHash] = load_unet_development(c);
writetable([train.Index;val.Index],fullfile(here,'Slice_Index.csv'));
summary = dataSummary(train,val);
writetable(summary,fullfile(here,'Training_Data_Summary.csv'));
fid = fopen(fullfile(here,'Dataset_Loader_Verification.txt'),'wt');
fprintf(fid,'UNet dataset verification\nFrozen manifest SHA-256 %s\n',hash);
fprintf(fid,'Phase 2 manifest bytes SHA-256 %s.\n',sourceHash);
if ~strcmp(hash,sourceHash)
    fprintf(fid,'Recovered the exact frozen bytes in Frozen_Split_Manifest.csv. Phase 2 IDs lost leading zeros; allocation matched all 50 original case/trial/split records and the final preprocessing inventory. Phase 2 file was preserved.\n');
end
fprintf(fid,'All pairs, slice IDs, binary logical labels, finite single MRI, valid FOV, 256 x 256 shapes, P1-P99.9 and variant %s verified.\n',c.PreprocessingVariant);
fprintf(fid,'Class 0 background = channel 1. Class 1 bladder = channel 2.\n');
fprintf(fid,'No split overlap. All slices included. No Test or Test_References files opened.\n');
fprintf(fid,'Minimum cosine of processed array dimension 1 to RAS right: %.6f. Anatomical flip reverses array dimension 1.\n', ...
    min([train.Index.RightwardAxisCosine;val.Index.RightwardAxisCosine]));
for k=1:height(summary)
    r=summary(k,:);
    fprintf(fid,'%s: %d cases, %d slices, %d positive, %d negative, %d foreground / %d valid pixels.\n', ...
        r.Split,r.Cases,r.Slices,r.Positive,r.Negative,r.ForegroundPixels,r.ValidPixels);
end
fclose(fid);
preview(train,val,c,here);

rng(c.Seed,'twister');
net = build_pilot_unet(c);
dummy = dlarray(zeros(256,256,1,1,'single'),'SSCB');
p = predict(net,dummy);
assert(isequal([size(p,1),size(p,2),size(p,3),size(p,4)],[256 256 2 1]));
err = max(abs(extractdata(sum(p,3))-1),[],'all');
assert(err<1e-5 && all(extractdata(p)>=0,'all'));
writeArchitecture(net,err,here);
testLoss(c,here);

device = gpuDevice;
assert(contains(device.Name,'RTX 3060'));
c.MATLABVersion = version;
products = ver;
relevant = ismember(string({products.Name}),["MATLAB","Deep Learning Toolbox","Computer Vision Toolbox", ...
    "Parallel Computing Toolbox","Image Processing Toolbox","Statistics and Machine Learning Toolbox"]);
c.Toolboxes = products(relevant);
c.GPU = device.Name;
c.FrozenManifestSHA256 = hash;
c.Phase2ManifestObservedSHA256 = sourceHash;
c.ParameterCount = sum(cellfun(@numel,net.Learnables.Value));
c.ActualBatchSize = 0;
fid = fopen(fullfile(here,'GPU_Feasibility_Report.txt'),'wt');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s | compute capability %s | %.3f GiB total | %.3f GiB available at start\n', ...
    device.Name,device.ComputeCapability,device.TotalMemory/2^30,device.AvailableMemory/2^30);
fprintf(fid,'Memory readings are point-in-time snapshots from MATLAB. Exact peak usage is unmeasured.\n');
for bs=[4 2 1]
    try
        s=smoke(net,train,bs,c,device);
        c.ActualBatchSize=bs;
        fprintf(fid,'Batch %d passed: loss %.7f, all %d gradient tensors finite, parameter update %.7g. Forward/backward/update %.3fs.\n', ...
            bs,s.loss,s.numGrad,s.change,s.seconds);
        fprintf(fid,'Available before and after smoke update %.3f / %.3f GiB.\n',s.before,s.after);
        break;
    catch errInfo
        fprintf(fid,'Batch %d failed: %s\n',bs,errInfo.message);
        if ~contains(lower(errInfo.message),["out of memory","insufficient memory","alloc"],'IgnoreCase',true)
            rethrow(errInfo);
        end
        reset(device);
        device=gpuDevice;
    end
end
assert(c.ActualBatchSize>0,'GPU could not support the requested architecture even at batch size 1.');
f = fopen(fullfile(here,'UNet_Config.json'),'wt','n','UTF-8');
fprintf(f,'%s\n',jsonencode(c,'PrettyPrint',true)); fclose(f);
disp(summary);
fprintf('UNet preflight complete. Batch size %d.\n',c.ActualBatchSize);
end

function s = dataSummary(train,val)
sets={train,val};
for k=1:2
    i=sets{k}.Index;
    rows(k)=struct('Split',i.Split(1),'Cases',numel(unique(i.CaseID)),'Slices',height(i), ...
        'Positive',nnz(i.BladderPresent),'Negative',nnz(~i.BladderPresent), ...
        'ForegroundPixels',sum(i.ForegroundPixels),'ValidPixels',sum(i.ValidPixels), ...
        'ForegroundFraction',sum(i.ForegroundPixels)/sum(i.ValidPixels));
end
s=struct2table(rows);
end

function preview(train,val,c,here)
addpath(fullfile(fileparts(here),'Phase_2'));
t = find(train.Index.ForegroundPixels==max(train.Index.ForegroundPixels),1);
paired = [t find(~train.Index.BladderPresent,1)];
vid = find(val.Index.ForegroundPixels==max(val.Index.ForegroundPixels),1);
f=figure('Visible','off','Color','w','Position',[40 40 1000 680]);
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
for k=1:2
    data={train,val};
    rows = [paired(k),vid];
    for j=1:2
        d=data{j}; n=rows(j);
        paint(nexttile,d.MRI(:,:,n),d.Target(:,:,n),d.Support(:,:,n), ...
            sprintf('%s | %s | axial %d',d.Index.Split(n),d.Index.CaseID(n),d.Index.AxialIndex(n)));
    end
    n=find(~val.Index.BladderPresent,1);
    paint(nexttile,val.MRI(:,:,n),val.Target(:,:,n),val.Support(:,:,n), ...
        sprintf('%s | axial %d | negative',val.Index.CaseID(n),val.Index.AxialIndex(n)));
end
sgtitle('MRI and reference pairing | cyan bladder, gold valid FOV');
exportgraphics(f,fullfile(here,'Dataset_Pairing_Overlays.png'),'Resolution',300); close(f);

f=figure('Visible','off','Color','w','Position',[40 40 1120 740]);
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
stream=RandStream('mt19937ar','Seed',c.Seed);
for n=paired
    x=train.MRI(:,:,n); y=train.Target(:,:,n); m=train.Support(:,:,n);
    paint(nexttile,x,y,m,sprintf('Original %s | axial %d',train.Index.CaseID(n),train.Index.AxialIndex(n)));
    for j=1:2
        [i,t,v,h]=augment_unet_slice(x,y,m,stream,c);
        assert(isequal(size(i),[256 256]) && islogical(t) && islogical(v) && ...
            all(isfinite(i) & i>=0 & i<=1,'all') && ~any(t(~v)) && ~any(i(~v)));
        assert(nnz(y)==0 || nnz(t)>0);
        paint(nexttile,i,t,v,sprintf('%.1f deg | scale %.2f | L/R flip %d',h(1),h(4),h(5)));
    end
end
% A centered flip with no rotation, scale or translation must reverse rows.
onlyFlip=c; onlyFlip.RotationDegrees=0; onlyFlip.TranslationPixels=0;
onlyFlip.ScaleInterval=[1 1]; onlyFlip.LeftRightFlipProbability=1;
n=paired(1);
[i,t,v]=augment_unet_slice(train.MRI(:,:,n),train.Target(:,:,n),train.Support(:,:,n),stream,onlyFlip);
assert(isequal(i,flip(train.MRI(:,:,n),1)) && isequal(t,flip(train.Target(:,:,n),1)) && ...
    isequal(v,flip(train.Support(:,:,n),1)));
sgtitle('Paired training augmentation | cyan bladder, gold valid FOV');
exportgraphics(f,fullfile(here,'Augmentation_Preview.png'),'Resolution',300); close(f);
end

function paint(ax,x,y,m,titleText)
imagesc(ax,x',[0 1]); colormap(ax,gray(256)); axis(ax,'image','off'); hold(ax,'on');
if any(y,'all'), contour(ax,double(y'),[.5 .5],'Color',[0 .95 .95],'LineWidth',1); end
contour(ax,double(m'),[.5 .5],'Color',[1 .74 .15],'LineWidth',.8);
title(ax,titleText,'Interpreter','none');
end

function writeArchitecture(net,err,here)
path=fullfile(here,'UNet_Architecture_Summary.txt');
f=fopen(path,'wt'); cleanup=onCleanup(@() fclose(f));
fprintf(f,'MATLAB unet | input 256x256x1 | no input normalization | encoder depth 4 | initial filters 32\n');
fprintf(f,'Encoder stages: 256x256x32, 128x128x64, 64x64x128, 32x32x256; bridge 16x16x512.\n');
fprintf(f,'Decoder stages: 32x32x256, 64x64x128, 128x128x64, 256x256x32. Skip connections concatenate encoder features.\n');
fprintf(f,'Two 3x3 convolutions with ReLU per block, 2x2 max pool and transposed-convolution upsampling; installed MATLAB dropout layers listed below.\n');
fprintf(f,'Random initialization uses the layer initializers below. One terminal two-channel softmax. Background then bladder.\n');
fprintf(f,'Learnable parameters: %d. Dummy output 256x256x2. Maximum channel probability sum error %.8g.\n\n', ...
    sum(cellfun(@numel,net.Learnables.Value)),err);
for i=1:numel(net.Layers)
    l=net.Layers(i);
    fprintf(f,'%02d | %s | %s',i,l.Name,class(l));
    if isprop(l,'NumFilters')
        fprintf(f,' | %d filters | kernel %s | weights %s | bias %s',l.NumFilters,mat2str(l.FilterSize), ...
            string(l.WeightsInitializer),string(l.BiasInitializer));
    end
    if isprop(l,'Probability'), fprintf(f,' | p=%g',l.Probability); end
    fprintf(f,'\n');
end
fprintf(f,'\nConnections (including skips)\n');
for i=1:height(net.Connections)
    fprintf(f,'%s -> %s\n',string(net.Connections.Source(i)),string(net.Connections.Destination(i)));
end
end

function testLoss(c,here)
Y=single([1 0;0 1]); M=ones(2,'single');
names=["perfect","incorrect","empty both","empty false positives","partial","padding A","padding B","mixed batch"];
ys={Y,Y,zeros(2,'single'),zeros(2,'single'),Y,Y,Y,cat(4,Y,zeros(2,'single'))};
ps={Y,1-Y,zeros(2,'single'),.6*ones(2,'single'),single([.7 .2;.2 .4]), ...
    single([.8 .3;.1 .7]),single([.8 .3;.99 .7]),cat(4,.8*Y+.1,.25*ones(2,'single'))};
pad=M; pad(2,1)=0;
ms={M,M,M,M,M,pad,pad,cat(4,M,M)};
values=zeros(1,numel(names)); gradientNorms=values;
for i=1:numel(names)
    p=dlarray(cat(3,1-ps{i},ps{i}),'SSCB');
    q=min(single(1-1e-7),max(single(1e-7),ps{i}));
    z=dlarray(log(cat(3,1-q,q)),'SSCB');
    [l,g,gz]=dlfeval(@testGradient,p,z,dlarray(ys{i},'SSCB'),dlarray(ms{i},'SSCB'),c);
    values(i)=extractdata(l);
    assert(all(isfinite(extractdata(g)),'all') && all(isfinite(extractdata(gz)),'all') && isfinite(values(i)));
    if i==6 || i==7
        q=extractdata(g);
        z=extractdata(gz);
        assert(all(q(2,1,:)==0,'all') && all(z(2,1,:)==0,'all'));
    end
    gradientNorms(i)=norm(extractdata(g(:)));
end
assert(values(1)<1e-7 && values(3)<1e-7);
assert(values(2)>values(5) && values(5)>values(1));
assert(values(4)>values(3) && abs(values(6)-values(7))<1e-7 && values(8)>0);
% Explicit hand calculation for the mixed mini-batch.
tp=sum(ps{8}.*ys{8},'all');
expected=.5*(1-(2*tp+c.DiceEpsilon)/(sum(ps{8},'all')+sum(ys{8},'all')+c.DiceEpsilon)) ...
    +.5*(-sum(ys{8}.*log(ps{8})+(1-ys{8}).*log(1-ps{8}),'all')/8);
assert(abs(values(8)-expected)<1e-6);
[~,g]=dlfeval(@logitGradient,dlarray(zeros(2,2,2,2,'single'),'SSCB'), ...
    dlarray(ys{8},'SSCB'),dlarray(ms{8},'SSCB'),c);
assert(all(isfinite(extractdata(g)),'all') && any(extractdata(g)~=0,'all'));
% A saturated wrong softmax output must still produce a CE update.
[saturatedLoss,g]=dlfeval(@logitGradient,dlarray(reshape(single([1000 -1000]),1,1,2),'SSC'), ...
    dlarray(single(1)),dlarray(single(1)),c);
saturatedGradient=norm(extractdata(g(:)));
assert(isfinite(extractdata(saturatedLoss)) && saturatedGradient>.5);
f=fopen(fullfile(here,'Loss_Function_Test_Report.txt'),'wt');
fprintf(f,'Loss = 0.5 x foreground soft Dice loss + 0.5 x valid two-class CE.\n');
fprintf(f,'Dice uses the sums of m*p*y, m*p and m*y over every valid pixel in each mini-batch. Epsilon %.1g.\n',c.DiceEpsilon);
fprintf(f,'CE uses both channels and divides by valid pixel count. Shifted log-sum-exp on logits implements exact categorical CE and preserves the gradient at saturated mistakes.\n');
fprintf(f,'Synthetic ordering, padding invariance, hand-calculated mixed batch and probability/logit gradient checks passed.\n');
for i=1:numel(names)
    fprintf(f,'%s | loss %.8f | probability gradient norm %.8g\n',names(i),values(i),gradientNorms(i));
end
fprintf(f,'Saturated false-negative check: combined loss %.6f, finite logit gradient norm %.6f.\n', ...
    extractdata(saturatedLoss),saturatedGradient);
fclose(f);
end

function [l,g,gz] = testGradient(p,z,y,m,c)
l=unet_masked_loss(p,z,y,m,c); [g,gz]=dlgradient(l,p,z);
end

function [l,g] = logitGradient(p,y,m,c)
l=unet_masked_loss(softmax(p),p,y,m,c); g=dlgradient(l,p);
end

function s=smoke(net,train,bs,c,device)
net=dlupdate(@gpuArray,net);
pos=find(train.Index.BladderPresent,bs);
neg=find(~train.Index.BladderPresent,bs);
ids=[pos(1:ceil(bs/2));neg(1:floor(bs/2))];
[x,y,m]=unet_gpu_batch(train.MRI(:,:,ids),train.Target(:,:,ids),train.Support(:,:,ids));
before=double(device.AvailableMemory)/2^30;
clock=tic;
[loss,grad,state]=dlfeval(@unet_gradient_step,net,x,y,m,c);
net.State=state;
assert(all(cellfun(@(g) ~isempty(g) && gather(all(isfinite(extractdata(g)),'all')),grad.Value)));
[updated,~,~]=adamupdate(net,grad,[],[],1,c.LearningRate);
delta=max(abs(extractdata(net.Learnables.Value{1}-updated.Learnables.Value{1})),[],'all');
wait(device);
s=struct('loss',double(gather(extractdata(loss))),'numGrad',height(grad), ...
    'change',double(gather(delta)),'seconds',toc(clock),'before',before, ...
    'after',double(device.AvailableMemory)/2^30);
assert(isfinite(s.loss) && s.change>0);
end
