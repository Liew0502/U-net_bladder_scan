function select_refinement_model()
% Compare completed continuations and independently verify the frozen model.
[out,p4,c,train,val,refs,~,hash]=refinement_inputs();
source=fullfile(p4,'Best_UNet_Model.mat');
baselineDir=fullfile(out,'Baseline_Verification');
[base,bLoss]=refinement_validate_epoch(dlupdate(@gpuArray,loadNetwork(source)), ...
    val,refs,c,baselineDir,10);
bestValue=mean(base.Dice);
selected="Baseline";
predictionSource=fullfile(p4,'Best_Checkpoint_Validation');
rows=summaryRow("Baseline",1e-4,false,10,"Verified fallback",true,base,bLoss,mean(base.Dice),mean(base.IoU),NaN,NaN,0);
rows.BestNewEpoch=NaN; rows.BestNewDice=NaN; rows.SafeguardUpdate=NaN;
rows.LongWallClockEpoch=NaN; rows.LongWallClockEpochSeconds=NaN;
names=["E","F","G"];
curves=struct('Name',"Baseline",'H',table(),'D',table(),'A',table());
matched=[];
firstIDs=[];
probabilityRows=table();
numericalRows=table();
for name=names
    folder=fullfile(out,"Experiment_"+name);
    statusFile=fullfile(folder,'Run_Status.json');
    if ~isfile(statusFile)
        assert(name=="G",'Mandatory experiment has no run status.');
        continue
    end
    state=jsondecode(fileread(statusFile));
    p=jsondecode(fileread(fullfile(folder,'Experiment_Config.json')));
    H=readtable(fullfile(folder,'Epoch_History.csv'));
    V=read_phase4_metrics(fullfile(folder,'Patient_Metrics.csv'));
    D=readtable(fullfile(folder,'Per_Update_Diagnostics.csv'),'TextType','string','Delimiter',',');
    A=readtable(fullfile(folder,'Activation_Ranges.csv'),'TextType','string','Delimiter',',');
    verifyRun(folder,state,H,V,D,train,val,hash);
    ids=D(:,{'CaseSliceIDs','ReferencePixels','ValidPixels','PositiveSlices','NegativeSlices'});
    first=D(1,{'PreParameterMax','PreFirstMomentMax','PreSecondMomentMax'});
    if isempty(matched)
        matched=ids; firstIDs=first;
    else
        n=min(height(matched),height(ids));
        assert(isequal(matched(1:n,:),ids(1:n,:)) && isequal(firstIDs,first));
    end
    regular=startsWith(state.Outcome,'Planned endpoint') || startsWith(state.Outcome,'Early stopping');
    sub=H(H.Epoch==state.BestEpoch,:);
    bestRows=V(V.Epoch==state.BestEpoch,:);
    s=load(fullfile(folder,'Best_UNet_Model.mat'),'Network');
    [recheck,recheckLoss,prob]=refinement_validate_epoch(dlupdate(@gpuArray,s.Network),val,refs,c, ...
        fullfile(folder,'Best_Validation_Verification'),state.BestEpoch,true);
    assert(isequal(recheck.CaseID,bestRows.CaseID) && max(abs(recheck{:,3:end}-bestRows{:,3:end}),[],'all')<1e-10 && ...
        abs(recheckLoss-sub.CommonValidationLoss)<1e-6 && prob.MaximumDifference<=3e-7 && prob.NormalizationError<=2e-7);
    probabilityRows=[probabilityRows;table(name,state.BestEpoch,prob.MaximumDifference,prob.NormalizationError, ...
        prob.ThresholdDifferences,prob.Count,'VariableNames',{'Experiment','Epoch','MaximumProbabilityDifference', ...
        'MaximumNormalizationError','RawThresholdDisagreements','ClassProbabilitiesChecked'})]; %#ok<AGROW>
    for type=["All-negative","Foreground-containing"]
        d=D((D.ReferencePixels==0)==(type=="All-negative"),:);
        accepted=d.Status=="applied";
        numericalRows=[numericalRows;table(name,type,height(d),nnz(~accepted),nnz(d.RawGradientNorm>=1e3), ...
            max(d.RawGradientNorm,[],'omitnan'),prctile(d.RawGradientNorm,99), ...
            mean(d.ClipFactor(accepted)<1),max(d.MaxAbsLogit,[],'omitnan'), ...
            'VariableNames',{'Experiment','ReferenceGroup','Attempts','RejectedAttempts','RawNormAtLeast1000', ...
            'MaximumRawNorm','RawNormP99','ClippedFractionOfApplied','MaximumAbsLogit'})]; %#ok<AGROW>
    end
    result=summaryRow(name,p.LearningRate,p.ExplicitDiceSoftmax,state.CompletedEpochs,string(state.Outcome), ...
        regular,bestRows,sub.CommonValidationLoss,H.MeanDice(end),H.MeanIoU(end), ...
        max(D.RawGradientNorm,[],'omitnan'),max(A.MaxAbs,[],'omitnan'),state.Phase4WallSeconds);
    if height(H)>1
        [result.BestNewDice,k]=max(H.MeanDice(2:end));
        result.BestNewEpoch=H.Epoch(k+1);
    else
        result.BestNewDice=NaN;
        result.BestNewEpoch=NaN;
    end
    result.SafeguardUpdate=NaN;
    if any(D.Status~="applied"), result.SafeguardUpdate=D.Update(find(D.Status~="applied",1)); end
    result.LongWallClockEpoch=NaN; result.LongWallClockEpochSeconds=NaN;
    if height(H)>2
        times=H.TrainingSeconds(2:end);
        [peak,k]=max(times);
        if peak>10*median(times)
            result.LongWallClockEpoch=H.Epoch(k+1); result.LongWallClockEpochSeconds=peak;
        end
    end
    rows=[rows;result(:,rows.Properties.VariableNames)]; %#ok<AGROW>
    curves(end+1)=struct('Name',name,'H',H,'D',D,'A',A); %#ok<AGROW>
    if regular && sub.MeanDice>bestValue
        bestValue=sub.MeanDice;
        selected=name;
        source=fullfile(folder,'Best_UNet_Model.mat');
        predictionSource=folder;
    end
end
writetable(rows,fullfile(out,'Refinement_Experiment_Comparison.csv'));
writetable(probabilityRows,fullfile(out,'Inference_Probability_Verification.csv'));
writetable(numericalRows,fullfile(out,'Refinement_Numerical_Groups.csv'));
refinement_figures(out,curves(2:end),rows);
target=fullfile(out,'Final_Selected_UNet_Model.mat');
[ok,msg]=copyfile(source,target,'f'); assert(ok,'%s',msg);
checksum=refinement_file_sha(target);
assert(strcmp(checksum,refinement_file_sha(source)));
s=load(target);
assert(strcmp(s.Config.ManifestSHA256,hash));
[P,loss,q]=refinement_validate_epoch(dlupdate(@gpuArray,s.Network),val,refs,c, ...
    fullfile(out,'Selected_Checkpoint_Validation'),s.epoch,true);
epochFolder=sprintf('Epoch_%02d',s.epoch);
for k=1:height(P)
    id=P.CaseID(k);
    relative=fullfile('Validation_Predictions',epochFolder,id+".mat");
    a=load(fullfile(predictionSource,relative));
    b=load(fullfile(out,'Selected_Checkpoint_Validation',relative));
    assert(isequal(a.ProcessedPrediction,b.ProcessedPrediction) && ...
        isequal(a.OriginalGridPrediction,b.OriginalGridPrediction));
    hit=nnz(refs{k} & b.OriginalGridPrediction);
    assert(abs(P.Dice(k)-2*hit/(nnz(refs{k})+nnz(b.OriginalGridPrediction)))<1e-12 && ...
        abs(P.IoU(k)-hit/nnz(refs{k} | b.OriginalGridPrediction))<1e-12);
end
assert(abs(mean(P.Dice)-bestValue)<1e-12 && q.MaximumDifference<=3e-7 && q.NormalizationError<=2e-7);
writetable(P,fullfile(out,'Selected_Validation_Metrics.csv'));
predictionRoot=fullfile(out,'Selected_Checkpoint_Validation','Validation_Predictions',epochFolder);
predictionHashes=strings(height(P),1);
for k=1:height(P)
    predictionHashes(k)=refinement_file_sha(fullfile(predictionRoot,P.CaseID(k)+".mat"));
end
writetable(table(P.CaseID,predictionHashes,'VariableNames',{'CaseID','SHA256'}), ...
    fullfile(out,'Selected_Prediction_Checksums.csv'));
config=struct('SelectedArm',selected,'Epoch',s.epoch,'ModelFile',"Final_Selected_UNet_Model.mat", ...
    'ModelSHA256',checksum,'FrozenManifestSHA256',hash,'InputSize',c.InputSize, ...
    'PreprocessingVariant',c.PreprocessingVariant,'NormalizationPercentiles',c.NormalizationPercentiles, ...
    'BackgroundChannel',1,'BladderChannel',2,'BladderLabel',1,'Threshold',c.Threshold, ...
    'InferenceFunction',"predict with built-in terminal softmax",'UseValidFOV',true, ...
    'ReconstructionFunction',"reconstruct_axial_masks",'RestorationFunction',"restore_reference_grid", ...
    'AnatomicalPostprocessing',false,'ValidationDice',mean(P.Dice),'ValidationIoU',mean(P.IoU), ...
    'BuiltInVsExplicitMaxDelta',q.MaximumDifference,'BuiltInVsExplicitRawThresholdDisagreements',q.ThresholdDifferences);
f=fopen(fullfile(out,'Final_UNet_Inference_Config.json'),'wt'); assert(f>=0);
fprintf(f,'%s\n',jsonencode(config,'PrettyPrint',true)); fclose(f);
configHash=refinement_file_sha(fullfile(out,'Final_UNet_Inference_Config.json'));
writeSelection(out,selected,rows,P,loss,s.epoch,checksum,configHash,q);
fprintf('Selected %s epoch %d | Dice %.6f | all ten masks reproduced exactly.\n',selected,s.epoch,mean(P.Dice));
end

function verifyRun(folder,state,H,V,D,train,val,hash)
assert(isequal(H.Epoch,(10:state.CompletedEpochs)') && height(V)==height(H)*10);
assert(isequal(D.Update,(2681:state.LastAttemptedUpdate)'));
accepted=D(D.Status=="applied",:);
assert(height(accepted)==state.AppliedUpdates-2680 && all(accepted.PostClipNorm<=1.00001));
assert(all(isfinite(accepted{:,9:22}),'all'));
negative=accepted.ReferencePixels==0;
expected=0.5*(accepted.DiceLoss+accepted.CELoss); expected(negative)=accepted.CELoss(negative);
assert(all(abs(expected-accepted.TotalLoss)<=double(eps('single'))*max(1,abs(expected))));
keys=sort(compose("%s:%d",train.Index.CaseID,train.Index.AxialIndex));
for epoch=10:state.CompletedEpochs
    if epoch>10
        d=accepted(accepted.Epoch==epoch,:);
        cases=split(strjoin(d.CaseSliceIDs,"|"),"|");
        assert(isequal(sort(cases(:)),keys) && height(d)==268 && d.PositiveSlices(end)+d.NegativeSlices(end)==3);
    end
    rows=V(V.Epoch==epoch,:);
    assert(isequal(rows.CaseID,val.Members.CaseID) && sum(rows.Slices)==351 && all(isfinite(rows{:,3:end}),'all'));
    h=H(H.Epoch==epoch,:);
    assert(max(abs([mean(rows.Dice)-h.MeanDice,std(rows.Dice)-h.SDDice, ...
        mean(rows.IoU)-h.MeanIoU,std(rows.IoU)-h.SDIoU]))<1e-12);
end
[~,best]=max(H.MeanDice);
assert(H.Epoch(best)==state.BestEpoch);
files=["Best_UNet_Model.mat","Latest_UNet_Model.mat"];
for k=1:numel(files)
    s=load(fullfile(folder,files(k)));
    expectedEpoch=[state.BestEpoch,state.CompletedEpochs];
    assert(s.epoch==expectedEpoch(k) && s.update==268*s.epoch && strcmp(s.Config.ManifestSHA256,hash));
    assert(all(isfinite([stability_tensor_peak(s.Network.Learnables), ...
        stability_tensor_peak(s.AverageGradient),stability_tensor_peak(s.AverageSquaredGradient)])));
end
end

function t=summaryRow(name,rate,explicit,last,status,eligible,rows,loss,lastDice,lastIoU,maxNorm,maxActivation,elapsed)
negativeFPR=sum(rows.NegativeFalsePixels)/sum(rows.NegativeValidPixels);
t=table(name,rate,explicit,last,status,eligible,rows.Epoch(1),mean(rows.Dice),std(rows.Dice), ...
    mean(rows.IoU),std(rows.IoU),loss,negativeFPR,sum(rows.MissedPositiveSlices),lastDice,lastIoU,maxNorm,maxActivation,elapsed, ...
    'VariableNames',{'Experiment','LearningRate','ExplicitDiceSoftmax','CompletedEpoch','Outcome','Eligible','BestEpoch', ...
    'BestDice','BestDiceSD','BestIoU','BestIoUSD','BestCommonLoss','BestNegativeFPR','BestMissedPositiveSlices', ...
    'LatestDice','LatestIoU','MaxAttemptedRawGradient','MaxInspectedActivation','ContinuationWallSeconds'});
end

function net=loadNetwork(path)
s=load(path,'Network'); net=s.Network;
end

function writeSelection(out,selected,S,P,loss,epoch,sha,configHash,q)
f=fopen(fullfile(out,'Final_Model_Selection_Report.txt'),'wt','n','UTF-8'); assert(f>=0);
cleanup=onCleanup(@() fclose(f));
fprintf(f,'KIB4027 | PHASE 4B FINAL U-NET MODEL SELECTION\n\n');
fprintf(f,'Both experiments independently restored the epoch-10 model, Adam iteration and moments, and all random streams. Batch IDs and augmented foreground/support counts matched across overlapping attempts. Training used only the frozen development set.\n');
fprintf(f,'The original checkpoint remains eligible. A refinement must end without a safeguard stop and strictly improve original-grid mean validation Dice to replace it.\n');
for k=1:height(S)
    r=S(k,:);
    fprintf(f,'%s | completed %d, best %d, Dice %.6f +/- %.6f, IoU %.6f +/- %.6f, latest Dice %.6f, max raw %.6g, max feature %.6g, continuation %.1fs | %s\n', ...
        r.Experiment,r.CompletedEpoch,r.BestEpoch,r.BestDice,r.BestDiceSD,r.BestIoU,r.BestIoUSD, ...
        r.LatestDice,r.MaxAttemptedRawGradient,r.MaxInspectedActivation,r.ContinuationWallSeconds,r.Outcome);
    if isfinite(r.BestNewEpoch)
        fprintf(f,'  Best newly completed epoch %d had Dice %.6f.\n',r.BestNewEpoch,r.BestNewDice);
    end
    if isfinite(r.SafeguardUpdate)
        fprintf(f,'  Safeguard rejected global Adam update %d. The best checkpoint from this run was ineligible for promotion.\n',r.SafeguardUpdate);
    end
    if isfinite(r.LongWallClockEpoch)
        fprintf(f,'  Epoch %d contains an anomalous wall-clock interval (%.1f s recorded). The uninterrupted update sequence was verified. The raw timing is unsuitable for comparing compute speed.\n', ...
            r.LongWallClockEpoch,r.LongWallClockEpochSeconds);
    end
end
if ~any(S.Experiment=="G")
    if selected=="Baseline"
        fprintf(f,'Neither eligible refinement exceeded the fallback score. The controlled alternatives and replay provide no basis to replace the verified model or extend the selection search.\n');
    else
        fprintf(f,'The selected arm met the stability endpoint and improved mean Dice by %.6f. The modest gain and variation across epochs supported freezing after the initial comparison, with no combined arm or epoch-30 extension.\n',mean(P.Dice)-S.BestDice(1));
    end
end
fprintf(f,'Selected %s epoch %d | Dice %.6f +/- %.6f | IoU %.6f +/- %.6f | common validation loss %.8g.\n', ...
    selected,epoch,mean(P.Dice),std(P.Dice),mean(P.IoU),std(P.IoU),loss);
fprintf(f,'All ten binary predictions match the saved masks exactly on the processed and original grids. Dice range %.6f–%.6f.\n',min(P.Dice),max(P.Dice));
fprintf(f,'Bladder-negative pixel false-positive rate %.6f%% (%d/%d). Completely missed positive slices %d/%d. Median absolute volume error %.4f mL.\n', ...
    100*sum(P.NegativeFalsePixels)/sum(P.NegativeValidPixels),sum(P.NegativeFalsePixels),sum(P.NegativeValidPixels), ...
    sum(P.MissedPositiveSlices),sum(P.PositiveSlices),median(abs(P.PredictedVolume_mL-P.ReferenceVolume_mL)));
fprintf(f,'At the selected checkpoint, built-in vs explicit inference probability max difference %.8g, normalization error %.8g, raw threshold disagreements %d across %d class probabilities. Built-in inference is canonical.\n', ...
    q.MaximumDifference,q.NormalizationError,q.ThresholdDifferences,q.Count);
fprintf(f,'Model SHA-256 %s\nInference configuration SHA-256 %s\n',sha,configHash);
fprintf(f,'Long-term stability and performance on independent cases remain unverified. Validation used the fixed threshold and raw masks without anatomical post-processing. Stop for review before Phase 5.\n');
end
