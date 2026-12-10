# Bladder MRI Segmentation with 2D U-Net

KIB4027 Pattern and Image Analysis · Group 9

This MATLAB project uses a 2D U-Net to segment the bladder on axial pelvic MRI slices. It reconstructs the slice predictions into a 3D mask and restores the mask to the original scan grid for patient-level evaluation. The repository includes the source scans and labels, preprocessing code, model checkpoints, and saved test predictions and reports.

## Final results package

The [final U-Net results package](UNet_Final_Results/README.md) brings together the verified architecture, selected training history, validation and test results, and segmentation outputs for all 50 patients.

| Split | Patients | Axial slice figures |
| --- | ---: | ---: |
| Training | 30 | 1,071 |
| Validation | 10 | 351 |
| Independent test | 10 | 372 |
| **Total** | **50** | **1,794** |

- [Report and presentation figures](UNet_Final_Results/07_Report_and_Presentation_Figures) · [Figure selection guide](UNet_Final_Results/08_Documentation/Report_Figure_Selection_Guide.md)
- [Figure index](UNet_Final_Results/08_Documentation/Figure_Index.csv) · [Patient gallery inventory](UNet_Final_Results/08_Documentation/Patient_Segmentation_Inventory.csv) · [MAT segmentation masks](UNet_Final_Results/06_Final_Segmentation_Masks)
- [Verified architecture](UNet_Final_Results/01_Network_Architecture/UNet_Architecture.png) · [Selected learning curves](UNet_Final_Results/02_Training_Results/Learning_Curves/Selected_Training_Learning_Curves.png) · [Final results summary](UNet_Final_Results/08_Documentation/Final_UNet_Results_Summary.txt)

Each patient has a summary and an axial contact sheet. The validation and test galleries also include three-plane reconstructions and 3D bladder surfaces. Training galleries show predictions on the fitted data. The selected training history follows Experiment B (seed 42) through epoch 10 and Experiment F through epoch 20.

## Dataset and workflow

The assignment uses 50 paired NIfTI MRI scans and reference masks. The [frozen patient split](Phase_3_UNet/Frozen_Split_Manifest.csv) assigns 30 cases to training, 10 to validation, and 10 to testing. Preprocessing uses nominal 1 × 1 mm in-plane spacing, per-volume intensity normalization, and padding to 256 × 256. A valid field-of-view mask identifies acquired pixels. Held-out inference reads MRI and geometry only. Reference masks are opened during evaluation.

| Phase | Contents |
| --- | --- |
| [1 · Dataset inspection](Phase_1/Data_Quality_Report.txt) | NIfTI pairing, acquisition geometry, and data quality checks |
| [2 · Preprocessing](Phase_2/README.md) | Frozen split, geometric alignment, normalization, and export of processed volumes |
| [3 · U-Net pilot](Phase_3_UNet/README.md) | Network setup, paired augmentation, and masked Dice and cross-entropy loss |
| [3E · Stability experiments](Phase_3E_Stability/README.md) | Gradient diagnostics and training objective comparisons |
| [4 · Training and validation](Phase_4_UNet_Training/README.md) | Checkpoint continuation and original-grid validation |
| [4B · Refinement](Phase_4B_Refinement/README.md) | Stability refinements and final checkpoint selection |
| [5A · Held-out inference](Phase_5_UNet_Test/Inference/README.md) | Frozen test predictions and timing |
| [5B · Held-out evaluation](Phase_5_UNet_Test/Evaluation/README.md) | Original-grid 3D metrics, slice-level error analysis, and figures |

## Validation and independent test results

Phase 5 used **Experiment F at epoch 20**, selected on the validation set. It converted bladder probabilities to binary masks at a fixed threshold of 0.5. Dice and IoU are computed on each patient's original reference grid. The mean and sample SD give each patient equal weight.

| Split | Patients | Dice | IoU |
| --- | ---: | ---: | ---: |
| Validation | 10 | 0.94648 ± 0.03525 | 0.90023 ± 0.06129 |
| Independent test | 10 | 0.91681 ± 0.13149 | 0.86587 ± 0.17866 |

Additional independent test results

| Metric | Mean ± SD |
| --- | ---: |
| Sensitivity | 0.943 ± 0.060 |
| Precision | 0.913 ± 0.183 |
| Absolute bladder volume error | 2.64 ± 2.97 mL |
| 95th-percentile Hausdorff distance (HD95) | 3.96 ± 5.87 mm |

Patient-level Dice ranged from 0.554 to 0.983. See the [evaluation report](Phase_5_UNet_Test/Evaluation/UNet_Test_Evaluation_Report.txt), [per-patient metrics](Phase_5_UNet_Test/Evaluation/UNet_Test_Patient_Metrics.csv), and [representative overlays](Phase_5_UNet_Test/Evaluation/Figures/Representative_Test_Overlays.png).

## Running the MATLAB code

The project used MATLAB R2024b with Computer Vision Toolbox, Deep Learning Toolbox, Image Processing Toolbox, and Parallel Computing Toolbox. Training and inference use a MATLAB-supported GPU. The optional HD95 calculation uses Statistics and Machine Learning Toolbox.

Start MATLAB in the repository root. The phase guides use paths relative to the original course workspace. For this checkout, remove the leading `'Assignment'` component from their `fullfile` calls. The saved [final checkpoint](Phase_4B_Refinement/Final_Selected_UNet_Model.mat) and [inference settings](Phase_4B_Refinement/Final_UNet_Inference_Config.json) are already included.

To reproduce Phase 5, follow the [inference guide](Phase_5_UNet_Test/Inference/README.md) and then the [evaluation guide](Phase_5_UNet_Test/Evaluation/README.md) in a separate working copy. The entry points `run_test_inference` and `run_test_evaluation` protect existing outputs. Move the previous outputs out of the corresponding phase folders in that copy before rerunning, while keeping the scripts, input data, and checkpoint in place.

## Dataset credit

The source dataset is [Cross-institution Male Pelvic Structures](https://zenodo.org/records/7013610), DOI `10.5281/zenodo.7013610`. The dataset record credits Li et al., *Prototypical few-shot segmentation for cross-institution male pelvic structures with spatial registration* (2022).
