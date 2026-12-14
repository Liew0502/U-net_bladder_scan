# Phase 7B final U-Net and Chan–Vese comparison

The primary comparison pairs the frozen automatic 2D U-Net (Experiment F,
epoch 20) with the original supplied semi-automatic 3D Chan–Vese final
masks. Both methods are scored against the same original-grid bladder
references for ten patients. Raw Chan–Vese is a supplementary ablation.

## MATLAB R2024b

From the course workspace, with Image Processing, Computer Vision, and
Statistics and Machine Learning toolboxes installed:

```matlab
addpath(fullfile('Assignment','Phase_7_Comparison','02_Final_Comparison','MATLAB_Scripts'))
run_final_comparison()
```

`run_final_comparison("metrics")` runs numerical analyses separately.
`run_final_comparison("package")` refreshes the numerical outputs and
documentation and indexes the already generated figures. The full run
also renders all galleries and plots. GPU execution is unnecessary for
the comparison because primary predictions and timings are reused.

| Folder | Contents |
|---|---|
| `01_Performance_Metrics` | Paired patient metrics, raw differences, descriptive statistics and wins |
| `02_Statistical_Analysis` | Exact signed-rank and Holm p-values, rank-biserial effects and 20,000-resample bootstrap intervals |
| `03_Performance_Graphs` | Overlap, sensitivity, precision, HD95 and volume figures |
| `04_Computational_Efficiency` | Patient-level and stage-level timing comparison |
| `05_ChanVese_Ablation` | Initial, raw and final scores, stage-wise changes and supplementary U-Net versus raw comparison |
| `06_Validation_Comparison` | Original-grid validation/test results and distinct development histories |
| `07_Patient_Segmentation` | All 372 eight-panel axial comparisons, representative slices and ten contact sheets |
| `08_Three_Plane_Reconstruction` | Axial, coronal and sagittal comparisons for each patient |
| `09_3D_Reconstruction` | Native-affine surfaces with matched limits and views within patients |
| `10_Error_Analysis` | Patient-level observed errors, slice selections and comparative examples |
| `11_Methodology_Workflows` | Shared preprocessing and evaluation, parallel pipelines, Chan–Vese workflow and verified U-Net architecture |
| `12_Report_and_Presentation_Figures` | Curated figures and vector copies |
| `13_Documentation` | Final report, limitations, methods, figure index and integrity checks |

The exact test uses sign enumeration, average ranks for tied absolute
differences and omission of zero and nonfinite pairs. Positive
rank-biserial values favour U-Net. Raw paired differences throughout are
U-Net minus Chan–Vese. Bootstrap intervals are pointwise and exploratory.

Six-character case IDs should be imported as text. The figures align
all predictions and references on the same native reference lattice. MRI
resampling for display, when needed, uses the saved MRI and reference
affines. It changes only the background image used for visualisation.
The surface renderer pads outside the occupied array for display closure.
