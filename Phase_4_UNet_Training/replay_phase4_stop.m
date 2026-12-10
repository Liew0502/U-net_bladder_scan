function replay_phase4_stop()
% Partition gradients at saved foreground spikes without applying updates.
out=fileparts(mfilename('fullpath'));
base=fileparts(out);
addpath(fullfile(base,'Phase_3_UNet'),fullfile(base,'Phase_3E_Stability'));
c=read_unet_config();
[split,hash]=phase3_manifest();
allowed=split.CaseID(split.Split=="train");
files=[dir(fullfile(out,'Snapshots','PreSpike_*.mat')); ...
    dir(fullfile(out,'Snapshots','Failure_*.mat'))];
report=fullfile(out,'Stop_Batch_Replay.txt');
f=fopen(report,'wt','n','UTF-8'); assert(f>=0);
closeReport=onCleanup(@() fclose(f));
fprintf(f,'Saved Phase 4 pre-update weights and training batches. GPU RNG was restored before each forward pass. This replay applies no Adam updates.\n');
for item=reshape(files,1,[])
    s=load(fullfile(item.folder,item.name));
    assert(strcmp(s.Config.ManifestSHA256,hash) && all(ismember(s.Index.CaseID,allowed)));
    net=dlupdate(@gpuArray,s.Network);
    [x,y,m]=unet_gpu_batch(s.MRI,s.ReferenceMask,s.ValidFOV);
    values=zeros(1,3);
    components=["total","dice","ce"];
    for k=1:numel(components)
        parallel.gpu.rng(s.states.GPU);
        gradient=dlfeval(@componentGradient,net,x,y,m,c,components(k));
        values(k)=stability_gradient_norm(gradient);
    end
    assert(all(isfinite(values)));
    fprintf(f,'Epoch %d update %d | valid foreground %d pixels | logged raw %.9g | replay total %.9g | Dice %.9g | CE %.9g\n', ...
        s.epoch,s.update,nnz(s.ReferenceMask),s.rawNorm,values);
end
fprintf(f,'Gradient magnitudes are component norms before the combined objective weights and can overlap or partially cancel. The captured batches establish component contributions for those updates. The initiating cause of activation growth remains open.\n');
end

function g=componentGradient(net,x,y,m,c,which)
[p,z]=forward(net,x,Outputs=[string(net.OutputNames{1}),string(c.LogitLayer)]);
[loss,~,parts]=stability_objective(p,z,y,m,c,true);
switch which
    case "dice", loss=parts(1);
    case "ce", loss=parts(2);
end
g=dlgradient(loss,net.Learnables);
end
