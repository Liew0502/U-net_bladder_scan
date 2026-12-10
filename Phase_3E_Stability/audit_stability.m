function audit_stability(runGPU)
% Analytic edge test and measured network/acceleration audit.
arguments
    runGPU (1,1) logical = true
end
here=fileparts(mfilename('fullpath'));
p3=fullfile(fileparts(here),'Phase_3_UNet');
addpath(p3);
c=read_unet_config();
f=fopen(fullfile(here,'Stability_Loss_Gradient_Tests.txt'),'wt','n','UTF-8');
cleanup=onCleanup(@() fclose(f));
fprintf(f,'Toy arrays: 4x4 pixels, two slices, one padded corner per slice. Norms are L2.\n');
fprintf(f,'Probability derivative is the unweighted Dice-only derivative. Other toy columns differentiate through softmax to logits.\n');
fprintf(f,'Pattern | Probability | Dice dP | Dice dLogit | Combined loss / dLogit | CE-only-empty loss / dLogit\n');
shape=[4 4 1 2]; m=ones(shape,'single'); m(1,1,:,:)=0;
maxD=0;
for pattern=["empty","small-one-pixel","mixed"]
    y=zeros(shape,'single');
    if pattern=="small-one-pixel", y(2,2,1,1)=1; end
    if pattern=="mixed", y(2:3,2:3,1,1)=1; end
    for p=[0 1e-12 1e-9 1e-6 1e-3 .01 .5 .99 1]
        z=log(p/(1-p));
        z=max(-1000,min(1000,z));
        logits=dlarray(cat(3,zeros(shape,'single'),repmat(single(z),shape)),'SSCB');
        pIndependent=dlarray(repmat(single(p),shape),'SSCB');
        [~,gp]=dlfeval(@toyProbability,pIndependent,dlarray(y),dlarray(m),c);
        [d,gd,base,gBase,alt,gAlt]=dlfeval(@toyLogits,logits,dlarray(y),dlarray(m),c);
        n=[normValue(gp),normValue(gd),normValue(gBase),normValue(gAlt)];
        losses=double(extractdata([d base alt]));
        assert(all(isfinite([n losses])));
        assert(all(extractdata(gBase(1,1,:,:))==0,'all'));
        if pattern~="empty", assert(abs(losses(2)-losses(3))<1e-5); end
        if pattern=="empty", maxD=max(maxD,n(2)); end
        fprintf(f,'%s | %.4g | %.6g | %.6g | %.6g / %.6g | %.6g / %.6g\n', ...
            pattern,p,n(1:2),losses(2),n(3),losses(3),n(4));
    end
end
assert(maxD<1);
zneg=dlarray(cat(3,zeros(shape,'single'),10*ones(shape,'single')),'SSCB');
[~,~,~,~,v,g]=dlfeval(@toyLogits,zneg,dlarray(zeros(shape,'single')),dlarray(m),c);
assert(extractdata(v)>9 && normValue(g)>.01);
% Proof test that single precision unscaled squares would overflow here.
t=table({dlarray(single([1e30 -1e30]))},'VariableNames',{'Value'});
huge=stability_gradient_norm(t);
assert(isfinite(huge) && abs(huge/(sqrt(2)*1e30)-1)<1e-5);
fprintf(f,'Toy saturated false positive retains CE penalty and nonzero logit gradient. Scaled norm of [1e30,-1e30] = %.7g.\n',huge);
fprintf(f,'Max measured empty-case Dice logit norm on the toy grid %.7g. Check the installed softmax backward against its analytic derivative before drawing conclusions.\n',maxD);
checkSoftmaxBackward(f,false);

if ~runGPU, return; end
checkSoftmaxBackward(f,true);
[train,~,~,hash]=load_unet_development(c);
rng(42,'twister'); parallel.gpu.rng(42);
net=dlupdate(@gpuArray,build_pilot_unet(c));
archive=load(fullfile(p3,'Best_Pilot_Model.mat'),'network');
net4=dlupdate(@gpuArray,archive.network);
positive=find(train.Index.BladderPresent);
negative=find(~train.Index.BladderPresent);
[~,small]=min(train.Index.ForegroundPixels(positive));
batches={negative(1:4),[positive(20:21);negative(10:11)],[positive(small);negative(20:22)]};
labels=["empty","mixed","one-small-region"];
fprintf(f,'\nReal training batches. Identical pre-forward GPU RNG reset for each objective. Dice-only, combined and alternate parameter gradients.\n');
for checkpoint=["initialized","phase3-epoch4"]
    N=net; if checkpoint=="phase3-epoch4", N=net4; end
    for k=1:numel(batches)
        j=batches{k};
        [x,y,m]=unet_gpu_batch(train.MRI(:,:,j),train.Target(:,:,j),train.Support(:,:,j));
        parallel.gpu.rng(42);
        [base,g]=dlfeval(@stability_gradient,N,x,y,m,c,false,"auto","total");
        gb=stability_gradient_norm(g);
        parallel.gpu.rng(42);
        [alt,g]=dlfeval(@stability_gradient,N,x,y,m,c,true,"auto","total");
        ga=stability_gradient_norm(g);
        parallel.gpu.rng(42);
        [dice,g,~,s]=dlfeval(@stability_gradient,N,x,y,m,c,false,"auto","dice");
        gd=stability_gradient_norm(g);
        v=double(gather(extractdata(s)));
        fprintf(f,'%s %s [%s] | ref %d | predicted foreground sum %.7g | Dice %.8g / %.8g | combined %.8g / %.8g | alt %.8g / %.8g\n', ...
            checkpoint,labels(k),strjoin(compose("%s:%d",train.Index.CaseID(j),train.Index.AxialIndex(j))," "), ...
            v(3),v(2),gpuScalar(dice),gd,gpuScalar(base),gb,gpuScalar(alt),ga);
    end
end
filepath=fullfile(here,'Stability_Implementation_Audit.txt');
a=fopen(filepath,'wt','n','UTF-8'); closeAudit=onCleanup(@() fclose(a));
fprintf(a,'MATLAB %s | %s | manifest %s\n',version,gpuName(),hash);
fprintf(a,'Audit of Phase 3 loss, gradient/update loop, constructor, batches and augmentation.\n');
fprintf(a,'Shifted log-sum-exp gives categorical CE on both channels and avoids a probability floor. Valid pixels gate all sufficient statistics. Dice uses epsilon %.1g and remains mathematically defined for empty labels. Its probability-space derivative is not a parameter-space diagnosis.\n',c.DiceEpsilon);
fprintf(a,'Input is SSCB 256x256x1xB. Background is channel 1 and bladder is channel 2. The network already includes softmax. RAS loader verifies array dimension 1 before any left-right reversal.\n');
fprintf(a,'forward uses training mode and updates net.State. predict uses inference mode. Adam iteration starts at one, with new moments each run; learning rates are explicit, with R2024b default betas/epsilon. The constructor uses He initialization in encoder/decoder convolutions, Glorot in the final classifier and zero biases. There are no normalization layer changes.\n');
fprintf(a,'Verified Phase 3 issues: clipped-probability CE lost gradient under saturation; later optimizer moments overflowed without clipping. The former GPU FP32 square-and-sum norm can overflow on finite gradients. The earlier loop checked loss after Adam and did not independently verify state extrema each update. These are measured or code-inspected mechanisms. The initial trigger of gradient growth is unresolved.\n');
fprintf(a,'Phase 3E preserves architecture, dropout, augmentation, dataset and channel mapping, and checks finite loss, gradients, parameter/moment extrema, and scaled clipping. The alternative changes only entirely negative training batches to full-weight CE. Common validation is unchanged.\n');

fn=dlaccelerate(@stability_gradient);
gpuComparison(a,fn,net,train,batches{2},c);
gpuComparison(a,fn,net,train,batches{2}(1:3),c);
% Determinism distinction: dropout draw versus repeated inference.
j=batches{2};
[x,~,~]=unet_gpu_batch(train.MRI(:,:,j),train.Target(:,:,j),train.Support(:,:,j));
i1=predict(net,x); i2=predict(net,x);
parallel.gpu.rng(42); f1=forward(net,x);
parallel.gpu.rng(43); f2=forward(net,x);
fprintf(a,'Repeated predict maximum absolute difference %.7g; train forward with different seeds %.7g.\n', ...
    gpuScalar(max(abs(i1-i2),[],'all')),gpuScalar(max(abs(f1-f2),[],'all')));
fprintf(a,'External dlaccelerate comparisons test matched inputs, state and RNG reset. Any mismatch may involve trace/dropout/kernel execution; it does not identify the onset of divergence.\n');
fprintf('Measured objective/acceleration audit written.\n');
end

function [loss,g]=toyProbability(p,y,m,c)
q=stripdims(p); y=stripdims(y); m=stripdims(m);
loss=1-(2*sum(m.*q.*y,'all')+c.DiceEpsilon)/(sum(m.*q,'all')+sum(m.*y,'all')+c.DiceEpsilon);
g=dlgradient(loss,p);
end

function [d,gd,b,gb,a,ga]=toyLogits(z,y,m,c)
p=softmax(z);
[a,t,components]=stability_objective(p,z,y,m,c,true);
b=unet_loss_from_terms(t,c);
d=components(1);
gd=dlgradient(d,z,RetainData=true);
gb=dlgradient(b,z,RetainData=true);
ga=dlgradient(a,z);
end

function n=normValue(v)
u=double(gather(extractdata(v))); n=norm(u(:));
end

function x=gpuScalar(v)
x=double(gather(extractdata(v)));
end

function gpuComparison(f,fn,net,train,j,c)
[x,y,m]=unet_gpu_batch(train.MRI(:,:,j),train.Target(:,:,j),train.Support(:,:,j));
parallel.gpu.rng(42);
dlfeval(fn,net,x,y,m,c,false,"auto","total"); % warm this shape
parallel.gpu.rng(42);
[A,ga,~,~,pa]=dlfeval(fn,net,x,y,m,c,false,"auto","total");
parallel.gpu.rng(42);
[B,gb,~,~,pb]=dlfeval(@stability_gradient,net,x,y,m,c,false,"auto","total");
parallel.gpu.rng(42);
[C,gc,~,~,pc]=dlfeval(@stability_gradient,net,x,y,m,c,false,"none","total");
fprintf(f,'Batch %d | accelerated/direct-auto loss %.9g / %.9g; relative parameter gradient difference %.7g; probability max difference %.7g.\n', ...
    numel(j),gpuScalar(A),gpuScalar(B),relative(ga,gb),gpuScalar(max(abs(pa-pb),[],'all')));
fprintf(f,'Batch %d | direct-auto/forward-none loss %.9g / %.9g; relative gradient difference %.7g; probability max difference %.7g.\n', ...
    numel(j),gpuScalar(B),gpuScalar(C),relative(gb,gc),gpuScalar(max(abs(pb-pc),[],'all')));
end

function d=relative(a,b)
diff=dlupdate(@(x,y) x-y,a,b);
d=stability_gradient_norm(diff)/max(1e-12,stability_gradient_norm(b));
end

function n=gpuName()
d=gpuDevice; n=d.Name;
end

function checkSoftmaxBackward(f,onGPU)
backend="CPU";
if onGPU, backend="GPU"; end
for score=[-1000 -30 -13 -1 0]
    x=reshape(single([0 score]),1,1,2);
    if onGPU, x=gpuArray(x); end
    [p,g]=dlfeval(@softmaxBackward,dlarray(x,'SSC'),false);
    [manual,gm]=dlfeval(@softmaxBackward,dlarray(x,'SSC'),true);
    values=double(gather(extractdata([stripdims(p) stripdims(manual)])));
    observed=double(gather(extractdata(g)));
    other=double(gather(extractdata(gm)));
    fprintf(f,'%s foreground logit %.0f | builtin p %.9g and dP/dZfg %.9g | explicit exp-normalize p %.9g and gradient %.9g | analytic p(1-p) %.9g\n', ...
        backend,score,values(1),observed(1,1,2),values(2),other(1,1,2),values(1)*(1-values(1)));
end
end

function [p,g]=softmaxBackward(z,explicit)
if explicit
    t=stripdims(z);
    a=t(:,:,1); b=t(:,:,2); shift=max(a,b);
    p=exp(b-shift)/(exp(a-shift)+exp(b-shift));
else
    s=softmax(z); p=s(:,:,2);
end
g=dlgradient(p,z);
end
