# KIB4027 Phase 4B U-Net stability refinement

Run from the course workspace in MATLAB R2024b with the GPU available.

```matlab
addpath(fullfile('Assignment','Phase_4B_Refinement'))
run_unet_refinement()
select_refinement_model()
```

The default comparison restores the byte-verified Phase 4 epoch-10
checkpoint independently for E and F. Both continue Adam at iteration
2681 and restore CPU, GPU and shuffle/augmentation RNG states. E uses
the original conditional loss at 5e-5. F uses the stable explicit
softmax for the Dice input at 1e-4. F passes the same logits to the
existing log-domain CE implementation. The terminal softmax is bypassed
in F training and remains canonical for inference and the common
validation objective. Existing data, architecture, augmentation,
clipping, safeguards and validation reconstruction are reused.

The initial endpoint is epoch 20. An explicit
`run_unet_refinement("G")` executes the optional combined arm only
after its need has been established. Existing run directories refuse
to overwrite per-update evidence. The selection command can be repeated
without training.

The verified epoch-10 fallback remains eligible for selection. A
refinement can replace it after a regular stopping condition and a
strict improvement in mean native-grid patient Dice. The saved model
is independently checked on all ten validation patients. No held-out
images or masks are opened by these scripts.

| Output | Contents |
|---|---|
| `Refinement_Implementation_Audit.txt` | Baseline checksum, architecture, Adam and RNG checks, and inference equivalence |
| `Softmax_Gradient_Verification.txt` | Synthetic normalization, analytical derivative, saturation and masking results |
| `Spike_Replay_Comparison.txt` | Matched original and explicit component gradients on Phase 4 updates 4259 and 4288 |
| `Experiment_*/Epoch_History.csv`, `Patient_Metrics.csv` | Validation and training history, including the common epoch-10 baseline |
| `Experiment_*/Per_Update_Diagnostics.csv`, `Activation_Ranges.csv`, `Snapshots/` | Batch, numerical and feature evidence |
| `Experiment_*/Best_UNet_Model.mat`, `Latest_UNet_Model.mat` | Best and latest completed checkpoints |
| `Refinement_Experiment_Comparison.csv`, `Figures/` | Comparison table and validation, gradient and activation curves |
| `Refinement_Numerical_Groups.csv`, `Inference_Probability_Verification.csv` | Batch-group numerical comparison and best-checkpoint probability checks for each arm |
| `Final_Selected_UNet_Model.mat`, `Final_UNet_Inference_Config.json` | Frozen checkpoint and inference configuration with model SHA-256 |
| `Selected_Validation_Metrics.csv`, `Selected_Prediction_Checksums.csv`, `Selected_Checkpoint_Validation/` | Reproduced predictions, patient metrics and SHA-256 hashes |
| `Final_Model_Selection_Report.txt` | Results, selection reasoning, remaining limitations and inference configuration SHA-256 |

The Phase 4 monitoring code was adapted only in this directory for
the different gradient function and endpoint. Earlier outputs and
checkpoints remain available in their original directories.
