function replay_refinement_spikes(out,p4,c,manifest,hash)
% Existing dropout forward passes are matched by restoring the saved GPU RNG.
f=fopen(fullfile(out,'Spike_Replay_Comparison.txt'),'wt'); assert(f>=0);
closeReport=onCleanup(@() fclose(f));
fprintf(f,'Original and explicit Dice, CE and combined norms from identical saved weights, inputs and reset GPU RNG. No Adam steps.\n');
for name=["PreSpike_04259.mat","Failure_04288.mat"]
    s=load(fullfile(p4,'Snapshots',name));
    assert(strcmp(s.Config.ManifestSHA256,hash) && ...
        all(ismember(s.Index.CaseID,manifest.CaseID(manifest.Split=="train"))));
    N=dlupdate(@gpuArray,s.Network);
    [x,y,m]=unet_gpu_batch(s.MRI,s.ReferenceMask,s.ValidFOV);
    norms=zeros(2,3);
    for explicit=[false true]
        j=0;
        for component=["total","dice","ce"]
            j=j+1;
            parallel.gpu.rng(s.states.GPU);
            [~,g,~,stats]=dlfeval(@refinement_gradient,N,x,y,m,c,explicit,component);
            norms(1+explicit,j)=stability_gradient_norm(g);
            if j==1
                terms(1+explicit,:)=double(gather(extractdata(stats))); %#ok<AGROW>
            end
        end
        values=norms(1+explicit,:);
        fprintf(f,'Update %d | reference %d | explicit %d | logged total %.9g | replay total %.9g | Dice %.9g | CE %.9g\n', ...
            s.update,nnz(s.ReferenceMask),explicit,s.rawNorm,values);
    end
    assert(all(isfinite(norms),'all') && ...
        abs(norms(1,1)-s.rawNorm)<=1e-3*max(1,s.rawNorm) && ...
        abs(norms(1,3)-norms(2,3))<=1e-4*max(1,norms(1,3)));
    assert(isequal(terms(1,[3 5 7 8]),terms(2,[3 5 7 8])), ...
        'Forward logits, CE, or data support changed in the matched replay.');
end
fprintf(f,'CE and logits matched for each replay. Different component norms do not establish the initiating cause or prove that future activation growth is prevented.\n');
end
