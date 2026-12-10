# KIB4027 Phase 4 U-Net training and validation

The development run extends Phase 3E Experiment B, seed 42, with MATLAB
R2024b and GPU execution. It uses the checksum-verified frozen case
allocation and Phase 2 final preprocessing. The Phase 3E checkpoint is
preserved in its original directory.

## Run

Start MATLAB in the course workspace and run:

```matlab
addpath(fullfile('Assignment','Phase_4_UNet_Training'))
run_full_unet()
replay_phase4_stop()  % Optional when spike or failure snapshots exist.
evaluate_full_unet()
```

`run_full_unet` verifies the end-of-epoch-10 checkpoint and independently
recreates its ten validation masks before enabling training. It restores
the CPU, GPU and shuffle/augmentation RNG states when available along
with the Adam iteration counter and both moments. The run refuses to
overwrite per-update evidence from an existing run. Repeating
`evaluate_full_unet` regenerates the final validation analysis without
training or changing either checkpoint.

## Configuration and selection

- Standard 2D U-Net with 256 × 256 × 1 images, four encoder stages,
  32 initial filters, the original dropout setup, and two class channels.
- Adam at a constant learning rate of 0.0001, batch size four with the
  final three-slice batch, seed 42 and a global gradient L2 cap of one.
- Every epoch uses all 1,071 training slices from 30 patients and all 351
  validation slices from ten patients. Existing paired geometric
  augmentation applies during training. The shared P1–P99.9
  normalization and valid-FOV masks apply in both splits.
- The training objective is equal-weight valid-FOV soft Dice and
  log-domain cross-entropy. An entirely negative mini-batch receives
  cross-entropy alone. The Dice epsilon is 1e-6. Validation always uses
  the original common Dice-plus-CE objective.
- Inference thresholds bladder channel 2 at 0.5. The shared affine
  restoration returns each prediction to the reference grid for primary
  scoring. Anatomical post-processing and hold-out evaluation are
  outside this phase.
- A new best requires a strict increase in mean native-grid patient Dice.
  The verified epoch-10 score initializes selection on resume. Training
  stops after ten completed epochs without improvement, a maximum of 50
  total epochs, or the recorded numerical stop condition.

## Outputs

| Path | Contents |
|---|---|
| `Full_UNet_Config.json` | Effective training, data and numerical-monitoring configuration |
| `Checkpoint_Continuation_Verification.txt` | Architecture, start-state, RNG and independent epoch-10 verification |
| `Full_Training_History.csv` | Complete epoch history, including the original ten epochs when resuming |
| `Full_Validation_Metrics.csv` | Native-grid per-patient metrics and bladder volumes in mL |
| `Per_Update_Diagnostics.csv`, `Activation_Ranges.csv`, `Snapshots/` | Phase 4 batches, optimizer checks, feature monitoring and any triggered snapshots |
| `Best_UNet_Model.mat`, `Latest_UNet_Model.mat` | Selected and latest completed model, optimizer and RNG states |
| `Validation_Predictions/`, `Best_Checkpoint_Validation/` | Saved continuation predictions and independently regenerated best binary masks on both grids |
| `Final_Validation_Summary.csv` | Best-checkpoint case metrics, volume discrepancies, boundary overlap and slice errors |
| `Full_Training_Report.txt`, `Training_Stability_Report.txt`, `Run_Status.json` | Results, stop decision, timing, numerical observations and analysis |
| `Stop_Batch_Replay.txt` | Dice and CE gradient norms from saved pre-update weights on the stopped run |
| `Figures/` | Learning curves, per-update gradients, intermediate activations and representative overlays |

The original per-update records for epochs 1–10 remain under
`Phase_3E_Stability/Experiment_B`. Phase 4 records continue their global
iteration numbering. Training-only time sums the timed epoch updates.
Training-loop wall time includes validation and checkpointing.
