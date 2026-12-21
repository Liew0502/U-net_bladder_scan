# Bladder MRI Segmentation with U-Net and Chan–Vese

KIB4027 Pattern and Image Analysis · Group 9

This MATLAB project compares an automatic 2D U-Net with a semi-automatic 3D Chan–Vese method for bladder segmentation in pelvic MRI. Both methods were scored against the same original-grid bladder reference masks on 10 held-out patients. The repository includes the source scans and labels, preprocessing and training code, frozen predictions, and the final comparison.

## Held-out results

The U-Net used the frozen Experiment F checkpoint at epoch 20. The primary comparison used the supplied final, postprocessed Chan–Vese masks. Values are patient-level means ± sample standard deviations.

| Metric | U-Net | Chan–Vese |
| --- | ---: | ---: |
| Dice | 0.917 ± 0.131 | 0.847 ± 0.116 |
| Intersection over union | 0.866 ± 0.179 | 0.748 ± 0.161 |
| Sensitivity | 0.943 ± 0.060 | 0.846 ± 0.100 |
| Precision | 0.913 ± 0.183 | 0.886 ± 0.193 |
| 95th-percentile Hausdorff distance | 3.96 ± 5.87 mm | 11.12 ± 13.37 mm |

U-Net had higher Dice in 9 of 10 cases. The mean paired Dice difference was +0.070, with a 95% paired bootstrap interval of −0.022 to +0.167. Sensitivity was the only metric that met the Holm-adjusted 0.05 threshold in this exploratory comparison. The comparison package also reports the initial, raw and postprocessed Chan–Vese stages separately. [Final comparison report](Phase_7_Comparison/02_Final_Comparison/13_Documentation/Final_Comparison_Report.txt) · [Paired patient metrics](Phase_7_Comparison/02_Final_Comparison/01_Performance_Metrics/Paired_Test_Patient_Metrics.csv) · [Statistical analysis](Phase_7_Comparison/02_Final_Comparison/02_Statistical_Analysis/Paired_Statistical_Analysis.csv)

## Repository guide

| Location | Contents |
| --- | --- |
| [Phase 1](Phase_1/Data_Quality_Report.txt) and [Phase 2](Phase_2/README.md) | Data inspection, geometric alignment, normalization, and the frozen 30/10/10 patient split |
| [Phase 3](Phase_3_UNet/README.md) and [Phase 3E](Phase_3E_Stability/README.md) | U-Net pilot, augmentation, masked loss, and stability experiments |
| [Phase 4](Phase_4_UNet_Training/README.md) and [Phase 4B](Phase_4B_Refinement/README.md) | Training, validation, refinement, and final checkpoint selection |
| [Phase 5 inference](Phase_5_UNet_Test/Inference/README.md) and [evaluation](Phase_5_UNet_Test/Evaluation/README.md) | Frozen held-out predictions and original-grid scoring |
| [Final U-Net results](UNet_Final_Results/README.md) | Architecture, learning curves, visualizations, and MAT segmentation packages for all 50 patients |
| [Phase 7A · Chan–Vese verification](Phase_7_Comparison/01_ChanVese_Verification/README.md) | Supplied artifacts, reproduction checks, and runtime benchmarks. The [latest Chan–Vese ZIP](CHAN-VESE-20261221T083318Z-1-001.zip) is at the repository root. The verification reports use the Phase 7 input snapshot. |
| [Phase 7B · Paired comparison](Phase_7_Comparison/02_Final_Comparison/README.md) | Paired metrics, statistical analysis, ablation, and visual comparisons for all 372 held-out axial slices |

For report and presentation assets, see the [U-Net figure guide](UNet_Final_Results/08_Documentation/Report_Figure_Selection_Guide.md) and [comparison figure guide](Phase_7_Comparison/02_Final_Comparison/13_Documentation/Report_Figure_Selection_Guide.md).

## Run the comparison

From the repository root in MATLAB R2024b, with Image Processing, Computer Vision, and Statistics and Machine Learning toolboxes installed:

```matlab
addpath(fullfile('Phase_7_Comparison', '02_Final_Comparison', 'MATLAB_Scripts'))
run_final_comparison("metrics")
```

This mode regenerates numerical outputs from the saved inputs on CPU. Use `run_final_comparison()` to regenerate the full package, including figures. Use a separate working copy to preserve the committed outputs. Other phase guides may include the original course workspace's leading `Assignment` path component. Omit it when running from the checkout root. U-Net training and inference use Deep Learning Toolbox, Parallel Computing Toolbox, and a supported GPU.

## Dataset credit

The assignment uses 50 MRI and reference-mask pairs from the [Cross-institution Male Pelvic Structures dataset](https://zenodo.org/records/7013610), DOI `10.5281/zenodo.7013610`. The dataset record credits Li et al., *Prototypical few-shot segmentation for cross-institution male pelvic structures with spatial registration* (2022).
