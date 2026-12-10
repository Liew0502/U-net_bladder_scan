function write_stability_report(recommendation,decision)
% Write interpretation after measured comparisons and checkpoint audit.
arguments
    recommendation (1,1) string = ""
    decision (1,1) string = ""
end
here=fileparts(mfilename('fullpath'));
p3=fullfile(fileparts(here),'Phase_3_UNet');
comparisonPath=fullfile(here,'Experiment_Comparison.csv');
options=detectImportOptions(comparisonPath,'TextType','string','Delimiter',',','NumHeaderLines',0);
summary=readtable(comparisonPath,options);
pilot=readtable(fullfile(p3,'Pilot_Training_History.csv'));
assert(isfile(fullfile(here,'Stability_Output_Verification.txt')));
path=fullfile(here,'Stability_Investigation_Report.txt');
f=fopen(path,'wt','n','UTF-8'); assert(f>=0);
closeReport=onCleanup(@() fclose(f));
fprintf(f,'KIB4027 | PHASE 3E U-NET STABILITY INVESTIGATION\n\n');
fprintf(f,'Scope: ten-epoch development experiments, all 1,071 training and 351 validation slices, ten original-grid validation references and frozen patient allocation. The held-out test files were outside all experiments.\n');
fprintf(f,'The Phase 3 five-epoch clipped pilot reached %.6f mean patient Dice in epoch 4 and %.6f in epoch 5. The largest logged raw gradient there was %.6g.\n', ...
    pilot.MeanPatientDice(4),pilot.MeanPatientDice(5),max(pilot.MaxGradientNorm));
fprintf(f,'Phase 3E retained the installed four-stage, 32-filter U-Net, augmentation, dropout, Adam, batch size four, threshold 0.5 and global gradient cap one. Learning rate and the empty-batch objective vary only as listed.\n');
fprintf(f,'All runs use the same validation objective, valid-FOV Dice plus log-domain CE. Training loss is an average of the selected mini-batch objective, so a CE-only empty-batch training loss is not directly comparable with the baseline objective.\n\n');

fprintf(f,'MEASURED EXPERIMENTS\n');
fprintf(f,'%-14s %9s %7s %6s %10s %10s %10s %11s %11s %10s\n', ...
    'Run','Rate','EmptyCE','Epochs','Best Dice','Final Dice','Late Dice','Late SD','Raw g max','Wall sec');
for k=1:height(summary)
    s=summary(k,:);
    fprintf(f,'%-14s %9.2g %7d %6d %10.5f %10.5f %10.5f %11.5f %11.4g %10.1f\n', ...
        s.Experiment,s.LearningRate,s.EmptyBatchCEOnly,s.Epochs,s.BestDice,s.LastDice, ...
        s.Epoch6To10MeanDice,s.Epoch6To10DiceSD,s.RawGradientMax,s.WallSeconds);
    fprintf(f,'  Best epoch %d: patient Dice %.5f +/- %.5f; IoU %.5f +/- %.5f; common loss %.5g.\n', ...
        s.BestEpoch,s.BestDice,s.BestDiceSD,s.BestIoU,s.BestIoUSD,s.BestEpochCommonLoss);
    fprintf(f,'  Epochs 6–10: minimum Dice %.5f; mean IoU %.5f; mean negative-slice FPR %.5f%%. Overall clipped %.2f%%; raw >=1e3/1e6/1e9: %d/%d/%d. Status %s.\n', ...
        s.Epoch6To10DiceMin,s.Epoch6To10MeanIoU,100*s.Epoch6To10MeanNegativeFPR, ...
        100*s.ClipFraction,s.RawAtLeast1e3,s.RawAtLeast1e6,s.RawAtLeast1e9,s.Status);
end
fprintf(f,'Late statistics use all completed epochs from 6 through 10. SD in the late columns describes epoch-to-epoch variation. Per-patient SD is stated with the best epoch.\n\n');

fprintf(f,'MECHANISM CHECKS\n');
fprintf(f,'For an empty target, Dice loss is S/(S+epsilon), where S is the predicted foreground sum over valid pixels. The direct derivative for any valid p_i is epsilon/(S+epsilon)^2. It becomes 1/epsilon at S=0. This is a probability derivative, and does not specify the actual parameter gradient.\n');
fprintf(f,'The installed softmax returned p=0 at foreground logit -1000 and a backward derivative about 1.192e-7 on both CPU and GPU. The explicit exp-normalize reference and analytic expression gave zero at that saturation. The effect can combine with the empty-mask Dice derivative. The training experiments keep the installed network and do not alter CE.\n');
fprintf(f,'The log-domain CE retains a nonzero corrective gradient for wrong saturated classes. Phase 3 had separately demonstrated that a probability floor in CE masked that corrective gradient.\n');
fprintf(f,'The scaled gradient norm handled finite values of 1e30. Experiment A sustained raw norms far above the FP32 direct-square range while the applied cap kept the saved optimizer states finite. Finite state alone did not indicate useful training.\n');
fprintf(f,'The matched-start GPU audit found near agreement for external acceleration versus direct-auto execution. Completely disabling forward acceleration changed the measured gradients slightly on the tested batches. The test does not make a claim about every trace or the exact onset of activation growth.\n');
replay=fullfile(here,'Stability_Spike_Replay.txt');
if isfile(replay), fprintf(f,'\n%s\n',strtrim(fileread(replay))); end
fprintf(f,'\nConfirmed mechanism: Dice accounted for the measured captured all-negative spikes when replayed, and CE-only removed that component. This does not establish that all spikes, all foreground gradients or the initial rise in activation magnitudes have the same cause.\n');
fprintf(f,'\nREVIEW DECISION\n%s\n',decision);
if recommendation=="", return; end

rep=recommendation+"_seed137";
first=summary(summary.Experiment==recommendation,:);
confirmation=summary(summary.Experiment==rep,:);
assert(height(first)==1 && first.Epochs==10 && first.Status=="completed");
assert(height(confirmation)==1 && confirmation.Epochs==10 && confirmation.Status=="completed");
assert(isfinite(first.Epoch6To10MeanDice) && isfinite(confirmation.Epoch6To10MeanDice));
run=jsondecode(fileread(fullfile(here,"Experiment_"+recommendation,'Experiment_Config.json')));
config=struct('RecommendationStatus',"Next monitored training candidate for review", ...
    'Experiment',recommendation,'PrimarySeed',run.Seed,'ConfirmationSeed',confirmation.Seed, ...
    'LearningRate',run.LearningRate,'EmptyBatchCEOnly',run.EmptyCEOnly,'GradientClipGlobalL2',run.Cap, ...
    'GradientNormMethod',run.StableNorm,'DiceEpsilon',run.Architecture.DiceEpsilon, ...
    'DiceWeightForegroundBatch',.5,'CEWeightForegroundBatch',.5, ...
    'Seed42LateValidationDice',first.Epoch6To10MeanDice, ...
    'Seed137LateValidationDice',confirmation.Epoch6To10MeanDice, ...
    'BatchSize',4,'EncoderDepth',4,'InitialFilters',32,'Threshold',.5, ...
    'PreprocessingVariant',run.Architecture.PreprocessingVariant,'FrozenManifestSHA256',run.ManifestSHA256, ...
    'ValidationLoss',"Common unmodified Dice plus log-domain CE", ...
    'RequiredNumericalMonitoring',"Pre-Adam finite checks; scaled norms and logit/moment checks; snapshot and stop on nonfinite failure");
name=fullfile(here,'Recommended_UNet_Config.json');
j=fopen(name,'wt','n','UTF-8'); assert(j>=0);
fprintf(j,'%s\n',jsonencode(config,'PrettyPrint',true)); fclose(j);
end
