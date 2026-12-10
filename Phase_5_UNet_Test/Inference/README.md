# KIB4027 Phase 5A independent U-Net inference

Run from the course workspace with MATLAB R2024b and the course GPU.

```matlab
addpath(fullfile('Assignment','Phase_5_UNet_Test','Inference'))
run_test_inference()
```

The entry point verifies the frozen Phase 4B Experiment F epoch-20
checkpoint and its inference configuration. It checks the MRI-only
variable list before loading any case from the ten frozen test IDs.
The preprocessing inventory contributes only stored grid metadata.

`predict_test_volume.m` calls inference-mode `predict` using the
network's terminal softmax, batches of four, and any shorter final
batch. Bladder channel 2 uses the fixed `>=0.5` rule. Shared
reconstruction clears artificial padding. Shared affine restoration
returns the mask to the original grid using geometry embedded in
the test MRI file. The second full predict pass verifies
reproducibility on both grids. The entry point refuses to overwrite
existing predictions or a frozen manifest.

| Output | Contents |
|---|---|
| `Test_Inference_Config.json` | Verified settings, provenance, device, model loading and warm-up times |
| `Test_Input_Verification.txt` | Frozen split, MRI-only, axial ordering and geometry checks |
| `Test_Inference_Inventory.csv` | One row per case with slice counts, shape, probability range and foreground counts |
| `Test_Inference_Timing.csv` | Per-case load, synchronized GPU inference, transfers, reconstruction, restoration, total and separate audit/export times |
| `Processed/<CaseID>.mat` | Binary prediction, axial indices and zero-based voxel-center RAS affine on the processed grid |
| `Original_Grid/<CaseID>.mat` | Binary prediction and RAS affine on the original reference grid |
| `Probabilities/<CaseID>.mat` | Single-precision bladder probabilities and axial indices on the processed grid, with zero padding |
| `Test_Prediction_Verification.txt` | Repeat inference, padding, saved grid and mask checks |
| `Test_Prediction_Checksums.csv` | SHA-256 hashes for all saved case files |
| `Frozen_Test_Prediction_Manifest.csv` | Final freeze record pairing six-character case IDs, configuration, model and file checksums |
| `Test_Inference_Report.txt` | Measured timing, prediction coverage and phase boundary |

MATLAB users should import the CSV `CaseID` column as text to preserve
leading zeroes. Phase 5A uses held-out MRI files and their geometry
metadata only. Reference-based evaluation belongs to Phase 5B.
