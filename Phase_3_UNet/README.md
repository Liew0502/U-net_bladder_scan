# KIB4027 Phase 3 · 2D U-Net pilot

Use MATLAB R2024b with Computer Vision, Deep Learning, Image Processing,
and Parallel Computing toolboxes. Run from the course workspace.

```matlab
addpath(fullfile('Assignment','Phase_3_UNet'))
run_unet_preflight()
status = run_unet_tiny();
if status.Pass
    run_unet_pilot()
    verify_unet_pilot()
end
```

The preflight checks the dataset, paired augmentation, architecture, loss
and GPU. The tiny fit uses a fresh model and no augmentation. The five-epoch
pilot initializes a separate model and optimizer at seed 42. If the tiny
fit misses the engineering target, inspect its figures and report before
proceeding. This phase uses training and validation images only. The
original references opened during validation are the ten validation
NIfTIs.

## Frozen dataset and class mapping

The Phase 2C split checksum is recorded in the final preprocessing
configuration. Phase 3 verifies the case/trial/split allocation against
both the Phase 2 manifest and final inventory. Should the Phase 2 manifest
bytes differ, the loader requires an independently checksum-verified copy.
It can reproduce the original bytes in an isolated scratch directory using
the original deterministic splitter. It preserves the Phase 2 manifest
and refuses to train if the allocations differ.

The data loader reads training and validation MAT files through the shared
Phase 2 helpers. It caches all 1,071 training and 351 validation slices.
Label 0 is background and label 1 is bladder. Softmax channels 1 and 2 are
background and bladder, respectively. Use channel 2 at threshold 0.5 and
the shared FOV and restoration utilities.

## Model, augmentation and loss

- MATLAB `unet` creates a same-padded, four-level, 32-filter 2D U-Net with
  concatenated skips, two-class softmax and the installed dropout defaults.
  The input layer uses no automatic normalization. Inspect the architecture
  report for layer names, connections and learnable parameters.
- Training draws a centered affine with rotation ±10°, translation ±10
  pixels per axis, scale 0.9–1.1 and a 50% left/right reflection draw.
  Processed RAS affines establish that array dimension 1 is the rightward
  axis. The reflection reverses that dimension. MRI uses linear
  interpolation and labels/FOV use nearest neighbour. The same affine is
  applied to all three arrays. The image and target are zeroed outside the
  transformed support. A transform is rejected if over 2% of existing
  foreground pixel centers leave the canvas, the target disappears, or
  rasterized foreground area falls below 85% of scaled original area minus
  two pixels. Up to eight draws are attempted before using the original
  slice. Source bladder regions at the native scan boundary are preserved
  in the input references. Validation uses the original processed inputs.
- Each Adam update uses the mean of foreground soft Dice loss and
  categorical cross-entropy. For Dice, the foreground probabilities and
  target are pooled over valid pixels across the mini-batch, with epsilon
  1e-6. Cross-entropy uses both channels and divides by the valid pixel
  count. Shifted log-sum-exp evaluates categorical cross-entropy directly
  from pre-softmax scores, with finite gradients for saturated mistakes.
  Padding is excluded from both terms. The design retains negative slices
  so bladder false positives contribute to the objective.
- Training uses Adam at 1e-4, shuffles slices with a fixed MT19937 stream
  and keeps the final partial batch. Validation runs in inference mode,
  pools loss terms over all valid pixels, and computes Dice and IoU for
  each reconstructed 3D patient prediction after Phase 2 affine restoration.
  The best checkpoint maximizes mean patient Dice. GPU kernel
  nondeterminism can remain despite fixed seeds and recorded RNG states.
- The five-epoch stability follow-up caps the global gradient L2 norm at
  1 before Adam. The first unclipped run with log-domain cross-entropy
  reached useful validation overlap but later overflowed the second moment.
  Its artifacts are preserved in `Unclipped_LogDomain_Pilot/`. The
  tiny diagnostic uses the same network and loss without gradient clipping.

## Output files

| File or folder | Contents |
|---|---|
| `UNet_Config.json`, `GPU_Feasibility_Report.txt` | Architecture configuration, release/toolboxes, GPU, actual batch size and device-memory snapshots |
| `Dataset_Loader_Verification.txt`, `Training_Data_Summary.csv`, `Slice_Index.csv` | Verified development allocation, class counts and native slice indices |
| `Frozen_Split_Manifest.csv` | Original checksum-verified allocation copy, if recovered |
| `Dataset_Pairing_Overlays.png`, `Augmentation_Preview.png` | Label pairing, anatomical flip, valid support and paired affine transforms |
| `UNet_Architecture_Summary.txt`, `Loss_Function_Test_Report.txt` | Layer/connection list and differentiable loss tests |
| `Tiny_Subset_Training_Report.txt`, `Tiny_Subset_*.csv`, `Tiny_Subset_*.png` | Slice IDs, losses, foreground Dice, false positives and debugging outputs |
| `Validation_Reference_Verification.txt`, `Validation_References/` | Validation-only native references and affine checks |
| `Pilot_Training_History.csv`, `Pilot_Validation_Metrics.csv`, `Pilot_Training_Report.txt` | Epoch losses, per-patient native-grid overlap, false positives, GPU observations and timing |
| `Pilot_Learning_Curves.png`, `Pilot_Validation_Overlays.png`, `Validation_Predictions/` | Learning curves, best-epoch overlays and per-epoch processed and original-grid masks |
| `Best_Pilot_Model.mat`, `Latest_Pilot_Model.mat` | CPU-portable trained network, Adam moments, counters, RNG state and configuration |
| `Pilot_Output_Verification.txt` | Independent audit of saved validation masks, patient metrics and both checkpoints |
| `Initial_Clamped_Pilot/`, `Loss_Stability_Diagnosis.txt` | Archived first run and validation-only diagnosis of the saturated probability-floor gradient |
| `Unclipped_LogDomain_Pilot/` | Archived log-domain run, useful epoch-4 checkpoint and epoch-5 instability evidence |

Import the six-character `CaseID` column as text when opening a CSV in
Excel. The tiny fit is an implementation check. Patient-level validation
overlap from this short pilot measures development performance.

## Measured review outcome

The log-domain tiny fit reached pooled positive Dice 0.9182 after 125
updates, with zero predicted bladder pixels on its three negative slices.
The gradient-capped pilot completed 1,340 Adam updates. Its best checkpoint
is epoch 4, with mean original-grid patient Dice 0.8846 (SD 0.0630) and
mean IoU 0.7981 (SD 0.0981). Epoch 5 fell to mean Dice 0.7289 and validation
loss 3.9994. Both checkpoints reopened with finite optimizer moments.
Review the rising pre-clip norms and the decline at epoch 5 before the
full training experiment. The held-out test set remains reserved.
