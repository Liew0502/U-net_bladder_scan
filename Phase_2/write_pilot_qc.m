function write_pilot_qc(path,M,I,cfg,review,manifest)
% Save measured pilot findings and predeclared review thresholds.
f = fopen(path,'wt','n','UTF-8');
assert(f>=0);
cleanup = onCleanup(@() fclose(f));
B = M(M.Variant==string(cfg.Variant),:);
fprintf(f,'KIB4027 | PHASE 2A AND 2B QUALITY CONTROL\n\n');
fprintf(f,'Alignment: 48 pairs passed the Phase 1 0.01 mm threshold. The two reviewed pairs were retained after direct physical-space nearest-neighbour mapping.\n');
for k=1:height(review)
    fprintf(f,'  %s: %.5f mm maximal corner separation, %d changed labels, %d changed bladder voxels.\n', ...
        review.CaseID(k),review.MaxCornerDifference_mm(k),review.ChangedLabelVoxels(k),review.ChangedBladderVoxels(k));
end
fprintf(f,'MRI spatial units are unset in the cohort. Millimetres were inferred using the paired headers where coded, concordant grids, plausible pelvic fields of view, and the public release description. No header was rewritten.\n');
fprintf(f,'Patient grouping uses distinct release IDs, consistent with the authors’ 589 volumes from 589 patients; public files do not independently link patient identities across trials.\n');
fprintf(f,'Split_Manifest.csv fixes the common held-out cohort. Trial codes are from the verified Zenodo linkage.\n');
for name=["train","validation","test"]
    r = manifest(manifest.Split==name,:);
    fprintf(f,'  %s: %d cases, %d native slices, trials 1/2 = %d/%d, finer-spacing cases = %d, higher intensity-scale cases = %d.\n', ...
        name,height(r),sum(r.AxialSlices),nnz(r.Trial==1),nnz(r.Trial==2), ...
        nnz(r.ResolutionGroup=="<0.99 mm"),nnz(r.P99>1));
end
fprintf(f,'\nPilot: %d development cases (%d training, %d validation).\n', ...
    height(B),nnz(B.Split=="train"),nnz(B.Split=="validation"));
fprintf(f,'All baseline volumes passed size, dtype, finite value, [0,1] range, valid-FOV, padding, slice count, native through-plane spacing and inverse-affine assertions.\n');
fprintf(f,'All original-to-MRI bladder comparisons in the pilot changed %d voxels in total.\n',sum(B.OriginalAlignmentBladderChangedVoxels));
fprintf(f,'Effective baseline spacing: %.6f–%.6f mm across the two in-plane axes. Invalid acquired voxels: %d.\n', ...
    min([B.EffectiveSpacing1_mm;B.EffectiveSpacing2_mm]),max([B.EffectiveSpacing1_mm;B.EffectiveSpacing2_mm]),sum(I.InvalidAcquiredVoxels));
fprintf(f,'Round-trip Dice min/median/max = %.5f / %.5f / %.5f. IoU min/median/max = %.5f / %.5f / %.5f.\n', ...
    min(B.RoundtripDice),median(B.RoundtripDice),max(B.RoundtripDice),min(B.RoundtripIoU),median(B.RoundtripIoU),max(B.RoundtripIoU));
fprintf(f,'Processed bladder volume change range: %+.3f%% to %+.3f%%. Upper bladder saturation: %.3f%% to %.3f%%. Lower: %.3f%% to %.3f%%.\n', ...
    min(B.VolumeChange_pct),max(B.VolumeChange_pct),min(B.BladderUpperSaturation_pct), ...
    max(B.BladderUpperSaturation_pct),min(B.BladderLowerSaturation_pct),max(B.BladderLowerSaturation_pct));
fprintf(f,'Dice and IoU compare masks before and after spatial preprocessing and restoration. These scores measure preprocessing round-trip fidelity.\n');
fprintf(f,'Anatomical detail evidence: original-grid contour comparisons and voxel differences in the pilot PNGs, with volume and overlap statistics per case.\n');
fprintf(f,'\nReview triggers (pilot heuristics): Dice < %.2f, absolute processed volume change > %.1f%%, or upper bladder saturation > %.1f%%.\n', ...
    cfg.ReviewDiceBelow,cfg.ReviewAbsVolumeChangeAbove_pct,cfg.ReviewUpperBladderSaturationAbove_pct);
fprintf(f,'%-7s %-11s %8s %8s %11s %11s %9s\n','Case','Split','Dice','IoU','Volume %','Upper clip','Changed');
for k=1:height(B)
    fprintf(f,'%-7s %-11s %8.5f %8.5f %+11.3f %11.3f %9d\n',B.CaseID(k),B.Split(k), ...
        B.RoundtripDice(k),B.RoundtripIoU(k),B.VolumeChange_pct(k),B.BladderUpperSaturation_pct(k),B.RoundtripChangedVoxels(k));
end
fprintf(f,'\nDevelopment-only alternatives\n');
A = M(M.Variant~=string(cfg.Variant),:);
if isempty(A)
    fprintf(f,'No baseline case reached a review trigger.\n');
else
    for k=1:height(A)
        base = B(B.CaseID==A.CaseID(k),:);
        fprintf(f,'%s | %s: Dice %.5f to %.5f; volume change %+.2f%% to %+.2f%%; upper bladder saturation %.2f%% to %.2f%%.\n', ...
            A.CaseID(k),A.Variant(k),base.RoundtripDice,A.RoundtripDice(k),base.VolumeChange_pct, ...
            A.VolumeChange_pct(k),base.BladderUpperSaturation_pct,A.BladderUpperSaturation_pct(k));
        fprintf(f,'  Normalized P5-to-P95 span: acquired MRI %.3f to %.3f, bladder %.3f to %.3f.\n', ...
            base.AcquiredIntensityP05ToP95,A.AcquiredIntensityP05ToP95(k), ...
            base.BladderIntensityP05ToP95,A.BladderIntensityP05ToP95(k));
    end
end
fprintf(f,'Saved MATs and pilot figures illustrate the 1 mm P1–P99 baseline. Intensity review figures and metrics show the alternatives.\n');
fprintf(f,'Synthetic tests cover affine translation, orientation flips, odd padding, boundary voxels, downsampling and prediction restoration. Saved pilot files were reopened and their slices reconstructed.\n');
fprintf(f,'The pilot accessed only training and validation MRI/reference volumes. The Phase 2A alignment audit was limited to the two flagged geometries before splitting.\n');
if all(B.RoundtripDice>=cfg.ReviewDiceBelow & abs(B.VolumeChange_pct)<=cfg.ReviewAbsVolumeChangeAbove_pct)
    fprintf(f,'The 1 mm grid cleared the spatial review screens on all pilot cases. Retain it as the shared spatial candidate.\n');
end
flagged = B(B.BladderUpperSaturation_pct>cfg.ReviewUpperBladderSaturationAbove_pct,:);
relaxed = A(A.UpperPercentile==99.9,:);
if ~isempty(flagged) && isequal(sort(relaxed.CaseID),sort(flagged.CaseID)) && ...
        all(relaxed.BladderUpperSaturation_pct<=cfg.ReviewUpperBladderSaturationAbove_pct)
    fprintf(f,'P99.9 brought both flagged development cases below the saturation review threshold. Consider it as the shared upper clipping candidate. The comparison covers the flagged cases.\n');
end
fprintf(f,'Review pilot figures and variant comparisons before selecting the shared Phase 2C configuration.\n');
end
