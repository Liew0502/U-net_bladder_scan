function verify_test_metric_function(out)
% Manually enumerated masks and expected values on an anisotropic grid.
f=fopen(fullfile(out,'Metric_Function_Verification.txt'),'wt'); assert(f>=0);
closeFile=onCleanup(@() fclose(f));
fprintf(f,'Synthetic 5x2x2 lattice with 2x3x4 mm voxels (0.024 mL). Reference occupies centres 2 and 3 along the first axis.\n');
fprintf(f,'Precision is undefined (NaN) when prediction is empty. Sensitivity and relative volume errors are undefined for empty reference. Both-empty Dice and IoU are NaN. HD95 is NaN when either mask is empty.\n');
fprintf(f,'HD95 uses physical RAS centres of boundary voxels with at least one background face-neighbour, and the maximum of the two directed 95th percentiles. Nearest-neighbour search avoids all-pairs matrices.\n');
groups={ [2 3], [4 5], [3 4], [], 2, [1 2 3] };
names=["Perfect","Nonoverlapping","Partial overlap","Empty prediction","Under-segmentation","Over-segmentation"];
% TP FP FN TN Dice IoU Sensitivity Precision ref mL pred mL diff absdiff rel absrel HD95
expected=[2 0 0 18 1 1 1 1 .048 .048 0 0 0 0 0;
          0 2 2 16 0 0 0 0 .048 .048 0 0 0 0 4;
          1 1 1 17 .5 1/3 .5 .5 .048 .048 0 0 0 0 2;
          0 0 2 18 0 0 0 NaN .048 0 -.048 .048 -100 100 NaN;
          1 0 1 18 2/3 .5 .5 1 .048 .024 -.024 .024 -50 50 2;
          2 1 0 17 .8 2/3 1 2/3 .048 .072 .024 .024 50 50 2];
ref=false(5,2,2); ref(2:3,1,1)=true;
for i=1:numel(groups)
    pred=false(size(ref)); pred(groups{i},1,1)=true;
    m=test_segmentation_metrics(pred,ref,diag([2 3 4 1]));
    actual=table2array(struct2table(m));
    assert(isequal(isnan(actual),isnan(expected(i,:))) && ...
        all(abs(actual(~isnan(actual))-expected(i,~isnan(actual)))<1e-12),'Synthetic metric mismatch.');
    fprintf(f,'%s passed | TP %d FP %d FN %d TN %d | Dice %.5f IoU %.5f | HD95 %.5f mm.\n', ...
        names(i),actual(1:6),actual(end));
end
m=test_segmentation_metrics(false(size(ref)),false(size(ref)),diag([2 3 4 1]));
assert(all(isnan([m.Dice m.IoU m.Precision m.Sensitivity m.RelativeVolumeError_pct m.HD95_mm])));
fprintf(f,'Both-empty undefined conventions passed. All requested metrics matched the manually calculated values.\n');
end
