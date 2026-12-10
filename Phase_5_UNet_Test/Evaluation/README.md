# KIB4027 Phase 5B independent U-Net evaluation

Run from the course workspace in MATLAB R2024b. The optional HD95
calculation uses the Statistics and Machine Learning Toolbox.

```matlab
addpath(fullfile('Assignment','Phase_5_UNet_Test','Evaluation'))
run_test_evaluation()
```

The entry point checks the frozen split, prediction manifest, model and
configuration hashes before opening the ten references. It uses the
observed Phase 2 binary reference schema and verifies case IDs,
dimensions, physical affine, orientation and spacing. Prediction and
reference arrays are used directly on the original grid for the primary
3D evaluation. For secondary slice analysis only, the shared geometry
maps a copy of each reference to the processed MRI grid.

The primary statistics give each patient equal weight. Sample standard
deviations use an (n-1) denominator. Undefined values are represented
as NaN and omitted from per-metric summaries, with valid patient counts
shown. Empty predictions have undefined precision and HD95. An empty
reference makes sensitivity and relative volume errors undefined.
Both-empty Dice and IoU are undefined. HD95 uses nearest-neighbour
distances between physical centres of 6-connected boundary voxels and
the maximum of the two directed 95th percentiles.

Physical voxel volume is the absolute affine determinant divided by
1,000. Eight reference headers declare millimetres. Cases 002010 and
002011 have unspecified source units and use the inherited Phase 2
millimetre convention supported by the spacing reported in the
[source dataset record](https://zenodo.org/records/7013610).

| File or folder | Contents |
|---|---|
| `Evaluation_Config.json` | Provenance hashes, frozen threshold, grid and metric settings |
| `Test_Reference_Verification.txt` | Reference schema, pairing, orientation, spacing and unit caveat |
| `Metric_Function_Verification.txt` | Six hand-calculated tests plus both-empty conventions |
| `UNet_Test_Patient_Metrics.csv` | Original-grid 3D confusion counts, overlap, volume errors and HD95 |
| `UNet_Test_Statistical_Summary.csv` | Valid count, mean, sample SD, median and range per metric |
| `UNet_Test_Slice_Error_Analysis.csv` | Processed-grid slice counts and valid-FOV false-positive rates |
| `UNet_Test_Missed_Positive_Slices.csv` | Missed regions, area, position, probability maxima and RAS centroid |
| `UNet_Test_Processing_Time_Summary.csv` | Frozen Phase 5A per-patient timings and aggregates |
| `Figures/` | Patient charts, axial overlays, reconstructed views, error panels and native 3D surfaces |
| `UNet_Test_Evaluation_Report.txt` | Results, representative cases and timing boundaries |
| `Evaluation_Output_Verification.txt` | Independent score recomputation and before/after hashes |

Read `CaseID` as text when importing CSVs. The run preserves the frozen
inputs and stops for review before paired comparison.
