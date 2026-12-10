# KIB4027 Phase 3E · U-Net stability

This investigation reuses the Phase 2 final development dataset and the
checksum-verified Phase 3 frozen split. Its reports and checkpoints live
here. MATLAB R2024b Update 5 and the RTX 3060 Laptop GPU were used.

## Execution

From the course workspace:

```matlab
addpath(fullfile('Assignment','Phase_3E_Stability'))
audit_stability()
run_stability_experiments()
summarize_stability_experiments()
replay_stability_spikes()
verify_stability_outputs()
```

The default run executes A (original objective at 1e-4), B (CE-only
all-negative batches at 1e-4), and C (original objective at 5e-5).
An explicit `run_stability_experiments("D")` runs the combined adjustment
when justified by A–C. E and F designate 1e-5 with the original and
empty-batch CE objectives, respectively, if further investigation is
warranted. Pass `true` as the second argument to run a seed-137 replication.
Run names are write-once to preserve the evidence.

The completed investigation also ran `run_stability_experiments("B",true)`
for seed 137. After that run, regenerate the summary, spike replay, and
verification before calling `write_stability_report("B",decisionText)`
with the review decision. The report records why B was selected and why
the conditional lower-rate experiments were unnecessary.

The audited loader reads all 1,071 training and 351 validation slices and
uses original NIfTI masks from the ten validation cases for native-grid
metrics. A run saves at most ten epochs. Validation evaluates the common
original Dice-plus-CE loss under inference mode, channel 2 at threshold
0.5, valid FOV, and shared affine restoration.

## Numerical diagnostics

The raw norm scales the gradient by its maximum magnitude before the sum
of squares, then multiplies on the host in double precision. Every
gradient is screened before Adam. The exact applied tensors are measured
again after clipping. A nonfinite loss, raw gradient, model parameter, or
Adam moment stops the affected run and preserves pre-update state. The
optimizer cap is 1. Clip frequency is reported with raw-norm severity.

Each epoch uses all samples, including the final three-slice batch. Seed-42
runs use the same independent MT19937 order/augmentation stream and
initialization seed. The audit compares GPU execution paths separately
because identical seeds do not guarantee bitwise CUDA reproducibility.
Before a diagnostic activation replay, the pre-forward GPU RNG state is
reloaded and the live RNG state is restored afterward. The first crossings
of raw norm 1e3, 1e6, 1e9, 1e12 and 1e15 trigger snapshot capture. A single
update can cross multiple boundaries. Interval captures also report
selected pre-update train-mode activation ranges.

## Files

| Output | Contents |
|---|---|
| `Stability_Implementation_Audit.txt`, `Stability_Loss_Gradient_Tests.txt` | Loss, GPU/CPU gradient, dropout and acceleration checks |
| `Stability_Spike_Replay.txt` | Component gradient measurements on recorded training spikes |
| `Experiment_*/Experiment_Config.json`, `Run_Status.json` | Effective configuration, seed, update and epoch counts, stop status |
| `Experiment_*/Per_Update_Diagnostics.csv` | Mini-batch IDs/indices, target and FOV counts, loss components, foreground probability sum, raw/post-clip norms, factor, logits, parameter and moment peaks, and layer maxima |
| `Experiment_*/Activation_Ranges.csv`, `Snapshots/` | Interval/spike feature ranges and pre-update model, optimizer, RNG, augmented batch and augmentation parameters |
| `Experiment_*/Epoch_History.csv`, `Patient_Metrics.csv` | Per-epoch objectives and native-grid validation results |
| `Experiment_*/Best.mat`, `Latest.mat` | CPU-reopenable checkpoints with momentum and RNG metadata |
| `Experiment_*/Validation_Predictions/`, `Validation_Overlays.png` | Restored and processed validation predictions and representative overlays |
| `Experiment_Comparison.csv`, `Gradient_Batch_Group_Summary.csv`, `Layer_Gradient_Diagnostics.csv` | Comparative late-epoch, clipping, spike and parameter summaries |
| `Figures/` | Comparative curves and gradient plots |
| `Stability_Output_Verification.txt`, `Stability_Investigation_Report.txt` | Independent data/artifact checks and interpretation |
| `Recommended_UNet_Config.json` | Settings and numerical monitoring for the next reviewed training run |

Interpret the variant with CE-only empty batches as a changed training
objective. Its CE term receives full weight in those batches. Validation
loss remains the same function for every arm.

Compare numerical stop status first, then late-epoch Dice, IoU, common
loss, negative-slice false positives and raw gradient severity. Use
temporal variation across epochs 6–10 and an independent-seed check where
practical. Treat exploratory highest-epoch Dice and clip frequency as
descriptive measurements.
