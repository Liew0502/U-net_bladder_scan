# Final U-Net results

This package consolidates the frozen Experiment F epoch-20 U-Net for
KIB4027. Earlier phase folders remain the source records. The final
trajectory follows Experiment B seed 42 through epoch 10, then
Experiment F through epoch 20. It excludes the separate Phase 4 extension.

| Folder | Contents |
|---|---|
| `01_Network_Architecture` | Verified network diagram, exact layers and connections, final hyperparameters |
| `02_Training_Results` | Dataset distribution, augmentation, tiny-subset debugging archive, selected learning curves, all 30 training patients |
| `03_Training_Stability_Experiments` | Separate Phase 3, 3E, 4 and 4B results, activation and gradient diagnostics |
| `04_Validation_Results` | Selected-model metrics and all ten validation patient galleries, reconstructed planes, surfaces and errors |
| `05_Independent_Test_Results` | Metrics, all ten test patient galleries, reconstructed planes, surfaces, errors and inference timings |
| `06_Final_Segmentation_Masks` | One MATLAB numerical mask package per patient, within Train, Validation or Test |
| `07_Report_and_Presentation_Figures` | Curated report and presentation assets |
| `08_Documentation` | Configuration, results summary, figure index, patient inventory and verification |
| `MATLAB_Scripts` | Reproducible gallery generation, consolidation and verification |

## MATLAB R2024b execution

From the course workspace with the local GPU enabled:

```matlab
addpath(fullfile('Assignment','UNet_Final_Results','MATLAB_Scripts'))
run_final_patient_gallery()
consolidate_final_results()
verify_final_package()
```

The gallery uses the frozen model for inference on unaugmented training
MRI. Validation and test examples use their saved predictions. Test
affines, masks, and available probability volumes are copied into new
MAT packages. The independently frozen source files keep their original
paths and digests. Phase 4B saved binary validation predictions, so
the validation packages have an empty probability field. The original
tiny-subset run saved initial aggregate measurements and final prediction
images. The archive has no initial tiny-subset binary mask artifact.

Individual axial panels use the shared processed grid and valid field of
view for metrics. Correctly empty slices have undefined Dice and IoU.
Primary patient Dice and IoU use the full original reference lattice.
Coronal and sagittal displays reconstruct the axial prediction and
preserve physical aspect ratio. Surface mesh padding closes displayed
boundaries for rendering only. For source headers with unknown units,
physical measures follow the documented millimetre convention.

Read six-character `CaseID` values as text. Training-set images
describe fitted data. Tiny-subset results describe implementation
debugging. Independent test results include all ten frozen cases.
