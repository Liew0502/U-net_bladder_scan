function verify_stability_outputs()
% Independent verification of matched batches, checkpoints and native metrics.
here=fileparts(mfilename('fullpath'));
addpath(fullfile(fileparts(here),'Phase_3_UNet'));
[manifest,hash]=phase3_manifest();
train=sort(manifest.CaseID(manifest.Split=="train"));
validation=sort(manifest.CaseID(manifest.Split=="validation"));
folders=dir(fullfile(here,'Experiment_*'));
f=fopen(fullfile(here,'Stability_Output_Verification.txt'),'wt','n','UTF-8'); assert(f>=0);
closeLog=onCleanup(@() fclose(f));
baseline=table();
baselineStart=table();
for d=reshape(folders,1,[])
    if ~d.isdir, continue; end
    path=fullfile(d.folder,d.name);
    if ~isfile(fullfile(path,'Run_Status.json')), continue; end
    state=jsondecode(fileread(fullfile(path,'Run_Status.json')));
    cfg=jsondecode(fileread(fullfile(path,'Experiment_Config.json')));
    assert(strcmp(cfg.ManifestSHA256,hash));
    logPath=fullfile(path,'Per_Update_Diagnostics.csv');
    opts=detectImportOptions(logPath,'TextType','string','Delimiter',',','NumHeaderLines',0);
    t=readtable(logPath,opts);
    applied=t(t.Status=="applied",:);
    assert(height(applied)==state.AppliedUpdates && height(t)==state.LastAttemptedUpdate);
    ids=regexp(char(strjoin(t.CaseSliceIDs,"|")),'[0-9]{6}(?=:)','match');
    assert(all(ismember(string(ids),train)));
    for epoch=1:state.CompletedEpochs
        this=applied(applied.Epoch==epoch,:);
        pairs=split(strjoin(this.CaseSliceIDs,"|"),"|");
        assert(numel(pairs)==1071 && numel(unique(pairs))==1071);
        assert(height(this)==268 && this.PositiveSlices(end)+this.NegativeSlices(end)==3);
    end
    assert(all(applied.PostClipNorm<=1.00001));
    if cfg.Seed==42
        fields={'CaseSliceIDs','PositiveSlices','NegativeSlices','ValidPixels','ReferencePixels'};
        start=t(1,{'PreParameterMax','ForegroundProbabilitySum','TotalLoss','RawGradientNorm'});
        if isempty(baseline), baseline=t(:,fields); baselineStart=start;
        else
            n=min(height(t),height(baseline));
            assert(isequal(t(1:n,fields),baseline(1:n,:)),'Same-seed input order or mask totals differed.');
            assert(isequal(start,baselineStart),'Same-seed first foreground batch did not match.');
        end
    end
    if state.CompletedEpochs>0
        P=readIDs(fullfile(path,'Patient_Metrics.csv'));
        H=readtable(fullfile(path,'Epoch_History.csv'));
        [~,bestRow]=max(H.MeanDice);
        assert(H.Epoch(bestRow)==state.BestEpoch);
        for epoch=1:state.CompletedEpochs
            m=P(P.Epoch==epoch,:);
            assert(isequal(sort(m.CaseID),validation) && sum(m.Slices)==351);
            for k=1:height(m)
                id=m.CaseID(k);
                g=load(fullfile(here,'Validation_References',id+".mat"));
                q=load(fullfile(path,'Validation_Predictions',sprintf('Epoch_%02d',epoch),id+".mat"));
                assert(g.CaseID==id && q.CaseID==id && isequal(size(g.OriginalReferenceMask),size(q.OriginalGridPrediction)));
                assert(isequal(g.OriginalReferenceAffineRAS,q.Geometry.OriginalReferenceAffineRAS));
                a=g.OriginalReferenceMask; b=q.OriginalGridPrediction; hit=nnz(a&b);
                assert(abs(m.Dice(k)-2*hit/(nnz(a)+nnz(b)))<1e-12 && abs(m.IoU(k)-hit/nnz(a|b))<1e-12);
            end
            assert(abs(H.MeanDice(epoch)-mean(m.Dice))<1e-12 && abs(H.MeanIoU(epoch)-mean(m.IoU))<1e-12);
        end
        verifyCheckpoint(fullfile(path,'Best.mat'),state.BestEpoch,hash);
        verifyCheckpoint(fullfile(path,'Latest.mat'),state.CompletedEpochs,hash);
    end
    fprintf(f,'%s | %d completed epochs, %d applied updates, checkpoint states and %d native case metrics checked.\n', ...
        state.Experiment,state.CompletedEpochs,state.AppliedUpdates,10*state.CompletedEpochs);
end
fprintf(f,'Matched seed-42 case/slice order and transformed target/support counts verified over all common updates. First foreground batch had matching parameter peak, probability sum, loss and gradient norm. Test files were outside this audit.\n');
fprintf('Independent stability verification completed.\n');
end

function r=readIDs(path)
o=detectImportOptions(path,'TextType','string','Delimiter',',','NumHeaderLines',0);
r=readtable(path,setvartype(o,'CaseID','string'));
end

function verifyCheckpoint(path,epoch,hash)
s=load(path);
assert(s.epoch==epoch && s.update==268*epoch && strcmp(s.Config.ManifestSHA256,hash));
assert(s.Network.Initialized && isfinite(stability_tensor_peak(s.Network.Learnables)) && ...
    isfinite(stability_tensor_peak(s.AverageGradient)) && isfinite(stability_tensor_peak(s.AverageSquaredGradient)));
for data={s.Network.Learnables.Value,s.AverageGradient.Value,s.AverageSquaredGradient.Value}
    assert(all(cellfun(@(x) ~isa(extractdata(x),'gpuArray'),data{1})));
end
end
