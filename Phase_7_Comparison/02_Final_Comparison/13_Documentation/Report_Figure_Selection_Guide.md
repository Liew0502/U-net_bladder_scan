# Figure selection for the report and presentation

## Methodology

Use **Shared_Preprocessing** and **Parallel_UNet_ChanVese_Workflow**
to show which inputs were shared and where dimensionality, manual
initialisation and postprocessing differ. Use **Verified_UNet_Architecture**
or **ChanVese_Workflow** to explain each method. The **Shared_Original_Grid_Evaluation**
diagram shows the common reference and patient-level pairing.

## Results

Use **Test_Overlap_Means** for the headline original-grid Dice and IoU
with sample SD. Use **Individual_and_Paired_Overlap** and
**Paired_Dice_Differences** to show the outlier and the paired data.
Use **Paired_Confidence_Intervals** for the exploratory uncertainty and
Holm-adjusted p-values. **Validation_versus_Test** describes performance
on the two cohorts. The U-Net learning curves and developer-reported
Chan–Vese optimisation scores appear in separate figures.

## Discussion

Use **002011_U-Net_negative_slice_false_positive** to show an error that
contributed to the worst U-Net case and **002018_Frozen_ChanVese_Stages**
to show excess Chan–Vese foreground. The complete galleries provide
matched views on every axial slice. **ChanVese_Postprocessing_Voxel_Changes**
and **ChanVese_Stagewise_Overlap** show the supplementary ablation with
the final primary protocol preserved. Use the sagittal view and
original-grid 3D surfaces to discuss reconstruction and volume
agreement. Use **Computational_Efficiency** alongside the CPU/GPU and
unmeasured operator-time caveats.

## Oral presentation

A compact sequence is the parallel workflow, overlap means, paired
differences, one case from each error direction, and the ablation.
Include the small sample, exploratory inference and method differences
when describing the findings.
