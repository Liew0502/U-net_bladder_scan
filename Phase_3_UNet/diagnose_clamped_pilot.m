function diagnose_clamped_pilot()
% Explain the measurable failure in the archived first run.
here=fileparts(mfilename('fullpath'));
archive=fullfile(here,'Initial_Clamped_Pilot');
old=jsondecode(fileread(fullfile(archive,'UNet_Config.json')));
[~,v]=load_unet_development(unet_config());
f=fopen(fullfile(here,'Loss_Stability_Diagnosis.txt'),'wt');
cleanup=onCleanup(@() fclose(f));
fprintf(f,'Archived run: best epoch 2; validation predictions were empty at epochs 3–5.\n');
fprintf(f,'Evaluate probability saturation on validation only. Original loss probability floor %.1g.\n',old.CEMinProbability);
for name=["Best_Pilot_Model","Latest_Pilot_Model"]
    cp=load(fullfile(archive,name+".mat"),'network','epoch');
    net=dlupdate(@gpuArray,cp.network);
    below=0; zero=0; fg=0; top=0; minimumMargin=Inf; maximumMargin=-Inf;
    for j=1:4:height(v.Index)
        idx=j:min(j+3,height(v.Index));
        [x,~,~]=unet_gpu_batch(v.MRI(:,:,idx),v.Target(:,:,idx),v.Support(:,:,idx));
        [p,z]=predict(net,x,Outputs=[string(net.OutputNames{1}),"encoderDecoderFinalConvLayer"]);
        probs=reshape(gather(extractdata(p(:,:,2,:))),256,256,[]);
        margin=reshape(gather(extractdata(z(:,:,2,:)-z(:,:,1,:))),256,256,[]);
        q=probs(v.Target(:,:,idx));
        below=below+nnz(q<=old.CEMinProbability); zero=zero+nnz(q==0); fg=fg+numel(q);
        top=max(top,max(probs(v.Support(:,:,idx))));
        freeMargin=margin(v.Target(:,:,idx));
        if ~isempty(freeMargin)
            minimumMargin=min(minimumMargin,min(freeMargin));
            maximumMargin=max(maximumMargin,max(freeMargin));
        end
    end
    fprintf(f,'Epoch %d | bladder probabilities <= floor: %d/%d; exactly zero: %d; max acquired bladder probability %.9g; foreground logit margin [%.4g, %.4g].\n', ...
        cp.epoch,below,fg,zero,top,minimumMargin,maximumMargin);
end
logits=dlarray(reshape(single([1000 -1000]),1,1,2),'SSC');
[lossOld,gOld]=dlfeval(@floorLoss,logits,old.CEMinProbability);
[lossNew,gNew]=dlfeval(@logitLoss,logits);
fprintf(f,'Synthetic saturated false negative: clipped CE %.6g, logit gradient norm %.6g; log-domain CE %.6g, gradient norm %.6g.\n', ...
    double(extractdata(lossOld)),norm(extractdata(gOld(:))), ...
    double(extractdata(lossNew)),norm(extractdata(gNew(:))));
fprintf(f,'The probability floor capped CE and zeroed its gradient below the floor. Log-domain CE keeps the same categorical objective and permits recovery from highly confident errors. The architecture, masks, weights, thresholds and optimizer settings are held fixed.\n');
fprintf('Validation-only saturation diagnosis saved.\n');
end

function [loss,g]=floorLoss(z,floorProbability)
p=softmax(z);
loss=-log(max(p(:,:,2),floorProbability));
g=dlgradient(loss,z);
end

function [loss,g]=logitLoss(z)
q=stripdims(z);
a=q(:,:,1); b=q(:,:,2);
m=max(a,b);
loss=log(exp(a-m)+exp(b-m))-(b-m);
g=dlgradient(loss,z);
end
