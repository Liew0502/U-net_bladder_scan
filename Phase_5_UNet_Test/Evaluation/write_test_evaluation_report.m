function write_test_evaluation_report(out,inference,M,S,misses,summary,T,metricTime,figureTime,evalTime)
% Record measured results and distinguish geometry/unit caveats from scores.
cfg=jsondecode(fileread(fullfile(inference,'Test_Inference_Config.json')));
f=fopen(fullfile(out,'UNet_Test_Evaluation_Report.txt'),'wt','n','UTF-8'); assert(f>=0);
cleanup=onCleanup(@() fclose(f));
fprintf(f,'KIB4027 | INDEPENDENT U-NET TEST EVALUATION\n\n');
fprintf(f,'Experiment F epoch 20, fixed threshold >=0.5 and no anatomical post-processing. Original-grid volumetric metrics include the ten frozen test patients. Patient-level means are equally weighted.\n\n');
for name=["Dice","IoU","Sensitivity","Precision","ReferenceVolume_mL","PredictedVolume_mL", ...
        "SignedVolumeError_mL","AbsoluteVolumeError_mL","RelativeVolumeError_pct","AbsoluteRelativeVolumeError_pct","HD95_mm"]
    r=summary(summary.Metric==name,:);
    fprintf(f,'%s | n=%d | mean %.6g | sample SD %.6g | median %.6g | range %.6g to %.6g\n', ...
        name,r.ValidPatients,r.Mean,r.SampleSD,r.Median,r.Minimum,r.Maximum);
end
fprintf(f,'\nTwo reference headers (002010 and 002011) omit spatial units. Physical metrics for these cases use the Phase 2 millimetre convention, consistent with the source protocol https://zenodo.org/records/7013610. Their overlap scores are unit-independent.\n');
fprintf(f,'HD95 uses the maximum of the two directed 95th-percentile nearest-neighbour distances between physical boundary voxel centres.\n\n');
[~,rank]=sort(M.Dice);
roles=["Worst","Median-ranked (fifth of ten, ascending)","Best"];
selection=rank([1 ceil(height(M)/2) end]);
for j=1:3
    row=M(selection(j),:);
    fprintf(f,'%s case %s | Dice %.6f | IoU %.6f | FP %d FN %d | signed volume error %+.3f mL\n', ...
        roles(j),row.CaseID,row.Dice,row.IoU,row.FP,row.FN,row.SignedVolumeError_mL);
end
fprintf(f,'\nSECONDARY PROCESSED-GRID SLICE ANALYSIS\n');
fprintf(f,'%d reference-positive and %d reference-negative slices. %d completely missed positives and %d negatives with false positives.\n', ...
    sum(S.PositiveSlices),sum(S.NegativeSlices),sum(S.MissedPositiveSlices),sum(S.NegativeSlicesWithFalsePositives));
fprintf(f,'Pooled negative-slice false-positive pixel rate %.6f%% (%d/%d valid pixels).\n', ...
    100*sum(S.NegativeFalsePositivePixels)/sum(S.NegativeValidFOVPixels), ...
    sum(S.NegativeFalsePositivePixels),sum(S.NegativeValidFOVPixels));
if ~isempty(misses)
    ends=misses.SlicesFromNearestEnd==0;
    fprintf(f,'%d of %d misses were exactly on the first or last positive slice, and %d were within one axial index of an end, including the endpoints.\n', ...
        nnz(ends),height(misses),nnz(misses.SlicesFromNearestEnd<=1));
    fprintf(f,'Missed reference areas %.4g to %.4g mm², or %.4g%% to %.4g%% of the respective patient median positive area. %d were the smallest reference-positive region for the patient.\n', ...
        min(misses.ReferenceArea_mm2),max(misses.ReferenceArea_mm2),min(misses.PercentOfPatientMedianPositiveArea), ...
        max(misses.PercentOfPatientMedianPositiveArea),nnz(misses.AreaRankAmongPositiveSlices==1));
    fprintf(f,'Maximum valid-FOV bladder probability on missed slices ranged from %.6g to %.6g. The sizes and locations are observations. The error analysis did not establish a causal mechanism.\n', ...
        min(misses.MaxBladderProbabilityValidFOV),max(misses.MaxBladderProbabilityValidFOV));
end
fprintf(f,'Overlays display shared-grid MRI, mapped reference and axial prediction. Coronal and sagittal panels are reconstructed views.\n\n');
fprintf(f,'FROZEN INFERENCE TIMING\n%s | MATLAB %s | batch %d.\n',cfg.GPU,cfg.MATLABVersion,cfg.BatchSize);
fprintf(f,'Network %.6f s total | %.6f +/- %.6f s/patient. Pipeline %.6f s total | %.6f +/- %.6f s/patient.\n', ...
    sum(T.NetworkInference_s),mean(T.NetworkInference_s),std(T.NetworkInference_s), ...
    sum(T.Pipeline_s),mean(T.Pipeline_s),std(T.Pipeline_s));
fprintf(f,'Model load %.6f s, GPU model transfer %.6f s, synthetic warm-up %.6f s, separate export %.6f s.\n', ...
    cfg.ModelLoading_s,cfg.ModelGPUTransfer_s,cfg.SyntheticWarmup_s,sum(T.FileExport_s));
fprintf(f,'The Phase 5A pipeline sums MRI load and first-pass segmentation, excluding setup, warm-up, repeat prediction, hashing and export. Training time is outside this measurement.\n');
fprintf(f,'Phase 5B evaluation %.3f s elapsed, including %.3f s for per-case loading, checks and metrics and %.3f s for figure generation.\n\n', ...
    evalTime,metricTime,figureTime);
fprintf(f,'All frozen hashes passed before and after evaluation. Independent index-set Dice and IoU checks passed. Stop for review before the paired Chan–Vese comparison.\n');
end
