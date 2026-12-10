function replay_stability_spikes()
% Inspect recorded training (never test) batches around actual large updates.
here=fileparts(mfilename('fullpath'));
addpath(fullfile(fileparts(here),'Phase_3_UNet'));
c=read_unet_config();
[manifest,hash]=phase3_manifest();
eligible=manifest.CaseID(manifest.Split=="train");
f=fopen(fullfile(here,'Stability_Spike_Replay.txt'),'wt','n','UTF-8'); assert(f>=0);
cleanup=onCleanup(@() fclose(f));
fprintf(f,'Replay of the first and highest saved spikes per available reference group.\n');
fprintf(f,'Same batch, pre-update weights and reset GPU RNG across differentiation variants. GPU replay need not exactly reproduce the original kernel trace/dropout state.\n');
for out=reshape(dir(fullfile(here,'Experiment_*')),1,[])
    if ~out.isdir, continue; end
    snaps=dir(fullfile(out.folder,out.name,'Snapshots','PreSpike_*.mat'));
    if isempty(snaps), continue; end
    strength=zeros(numel(snaps),1); foreground=false(numel(snaps),1);
    for k=1:numel(snaps)
        s=load(fullfile(snaps(k).folder,snaps(k).name),'rawNorm','stats');
        strength(k)=s.rawNorm; foreground(k)=s.stats(3)>0;
    end
    for group=[false true]
        take=find(foreground==group);
        if isempty(take), continue; end
        [~,ix]=max(strength(take));
        for chosen=reshape(unique([take(1),take(ix)],'stable'),1,[])
            z=snaps(chosen);
            P=load(fullfile(z.folder,z.name));
            assert(strcmp(P.Config.ManifestSHA256,hash) && all(ismember(P.Index.CaseID,eligible)));
            N=dlupdate(@gpuArray,P.Network);
            [x,y,m]=unet_gpu_batch(P.MRI,P.ReferenceMask,P.ValidFOV);
            summary=zeros(1,4);
            labels=["combined","alternate","dice","ce"];
            for q=1:numel(labels)
                parallel.gpu.rng(P.states.GPU);
                [~,grad]=dlfeval(@componentGradient,N,x,y,m,c,labels(q));
                summary(q)=stability_gradient_norm(grad);
            end
            fprintf(f,'%s | update %d | %s | reference %d | acquired %d | logged raw %.7g | measured combined %.7g, alternate %.7g, Dice %.7g, CE %.7g\n', ...
                P.Config.Name,P.update,groupLabel(group),P.stats(3),P.stats(5),P.rawNorm,summary);
        end
    end
end
fprintf(f,'The replay is a mechanism check. The size of a particular component in these recorded batches is not evidence that it initiated all later divergence.\n');
fprintf('Spike replay written.\n');
end

function label=groupLabel(hasForeground)
if hasForeground, label="foreground-present"; else, label="all-negative"; end
end

function [l,g]=componentGradient(net,x,y,m,c,which)
[p,z]=forward(net,x,Outputs=[string(net.OutputNames{1}),string(c.LogitLayer)]);
[l,~,parts]=stability_objective(p,z,y,m,c,which=="alternate");
if which=="dice", l=parts(1); end
if which=="ce", l=parts(2); end
g=dlgradient(l,net.Learnables);
end
