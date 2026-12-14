# Phase 7A Chan–Vese verification

Run the following from the course workspace in MATLAB R2024b with Image
Processing Toolbox and Statistics and Machine Learning Toolbox installed:

```matlab
addpath(fullfile('Assignment','Phase_7_Comparison','01_ChanVese_Verification'))
audit_chanvese_archive()
run_chanvese_reproduction()
evaluate_chanvese_reproduction()
```

`Supplied_Archive/CHAN-VESE` contains the unmodified handoff. The supplied
postprocessed original-grid test masks remain the primary Chan–Vese
predictions. `Reproduced_Masks/Validation` and `Reproduced_Masks/Test`
hold one MAT per patient with the initial, raw contour, and postprocessed
binary masks on both grids, acquired FOV, geometry, and the legacy
postprocessing output before export masking.

The reproduction uses authoritative MRI, the supplied frozen settings
and saved one-click seeds. Only training masks contribute to the
location prior. Benchmark passes load MRI and geometry without
references. All validation and test masks are saved before scoring.
Test references and U-Net results are read for evaluation and figures.

| Output | Contents |
| --- | --- |
| `ChanVese_File_Inventory.csv` | Archive files, SHA-256, MAT variable names and absent provenance |
| `ChanVese_Implementation_Audit.txt`, `ChanVese_Developer_Clarifications.txt` | Source and method review, developer confirmations and estimates |
| `ChanVese_Dataset_Verification.txt`, `ChanVese_Dataset_Inputs.csv` | Frozen membership, authoritative input hashes, dimensions and matching seed indices |
| `ChanVese_Optimization_History.csv`, `ChanVese_Validation_Optimization.png` | Actual historical grids and developer-reported validation shortlist |
| `ChanVese_Original_Artifact_Checksums.csv` | Digests for the supplied prediction, configuration, seed and progress MATs |
| `ChanVese_Verified_Test_Metrics.csv` | Original supplied final predictions, scored with the shared U-Net metric function |
| `ChanVese_Initial_Mask_Metrics.csv`, `ChanVese_Raw_Contour_Metrics.csv`, `ChanVese_Postprocessed_Metrics.csv` | Supplementary ablation for validation and test, with original-grid and processed-grid scores |
| `ChanVese_Validation_Metrics.csv`, `ChanVese_Validation_Reproduction_Report.txt` | All validation stages plus comparison with the reported legacy-grid Dice |
| `ChanVese_Ablation_Summary.csv`, `ChanVese_Reproduction_Report.txt` | Patient-level summaries, the effect of each step and fidelity checks |
| `ChanVese_Test_Reproduction_Differences.csv`, `ChanVese_Valid_FOV_Audit.csv` | Per-case exact-match, Dice, CSV verification and padding checks |
| `ChanVese_Runtime_Benchmark.csv`, `ChanVese_Processing_Times.csv`, `ChanVese_Processing_Time_Summary.csv` | Three repeats per case and patient-level timing aggregates |
| `ChanVese_Runtime_Report.txt`, `ChanVese_Manual_Interaction_Estimate.txt` | Timing boundaries, hardware, separately reported prior and manual estimates |
| `Comparative_Figures` | Six paired examples on each grid. The original grid shows the supplied final prediction; the processed grid shows the reproduced final stage. |

Treat case IDs as text when importing CSV files. The historical validation
scores are developer-reported. The historical sweep combinations are
saved in the archive and determine the candidate order via the supplied
script's sorting rule. Historical input files and output affines are
absent. Current authoritative geometry was verified independently.
Physical measurements for 002010 and 002011 follow the Phase 2
millimetre convention for unspecified source header units.

The successful reproduction verifies the saved final masks. The raw
stage remains supplementary. This phase stops before the paired
Phase 7B comparison of the two implemented pipelines.
