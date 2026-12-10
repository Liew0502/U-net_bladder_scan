# KIB4027 Phase 2

## Final shared dataset

Use `Final_Preprocessed_Data` for both Chan–Vese and U-Net. The final
configuration uses native axial slices, the closest RAS array orientation,
nominal **1 × 1 mm** in-plane spacing, anti-aliased bilinear MRI resampling,
and physical-space nearest-neighbour mask mapping. It preserves the acquired
field of view, tilt, through-plane spacing, and slice count. Each volume
uses per-volume P1–P99.9 clipping and scaling to [0,1] on finite acquired
voxels before centered zero padding to 256 × 256. Padding is tagged by
`ValidFOV`. The MRI array is `single` and the bladder masks are `logical`.

P99.9 reduced upper bladder clipping from about 32% and 29% to under 3%
in the two affected pilot cases. The matched-window comparison across all
11 pilot cases also checked bladder-to-annulus contrast. The two provisional
compression flags were consistent with uniform scaling, with clear
boundaries on visual review. See the normalization comparison and review in
`Final_Reports` for the measurements and review criteria.

| Folder | Cases | Axial slices | Contents |
|---|---:|---:|---|
| `Final_Preprocessed_Data/Train` | 30 | 1,071 | MRI and processed reference mask |
| `Final_Preprocessed_Data/Validation` | 10 | 351 | MRI and processed reference mask |
| `Final_Preprocessed_Data/Test` | 10 | 372 | MRI and inference metadata |
| `Final_Preprocessed_Data/Test_References` | 10 | 372 | Original-grid reference masks, reserved for final evaluation |
| `Final_Reports` | | | Normalization comparison, final configuration, inventory, QC and development fidelity |
| `Final_Figures` | | | Matched-window normalization comparisons and representative final preprocessing figures |

`Split_Manifest.csv` remains the frozen allocation for both methods. Treat
the six-character case IDs as patient groups. Import IDs as text in Excel
to preserve leading zeros.

### MAT variables and workflow

Every MRI MAT carries `MRI`, `ValidFOV`, `Geometry`, `Normalization`,
`CaseID`, `Split`, and `Variant`. Development MATs also carry
`ReferenceMask` on the processed MRI grid. The geometry struct contains the
original MRI and reference dimensions and affines, the acquired and
processed grids, effective spacing, padding widths, and zero-based
coordinate transformations in both directions. The normalization struct
records the percentile pair and the original intensity limits.

```matlab
addpath(fullfile('Assignment','Phase_2'))
root = fullfile('Assignment','Phase_2','Final_Preprocessed_Data');
caseID = "001006"; % development example
v = load_processed_mri(fullfile(root,'Train',caseID+".mat"),true);
[mriSlice, acquired, targetSlice] = extract_axial_slice(v,1);
```

For U-Net, load each training case with the reference enabled and pair MRI
and bladder slices by case ID and axial index. Use `ValidFOV` to identify
padding in any sampling or loss design and clear predictions in padding.
For Chan–Vese, restrict the contour and region statistics to the acquired
region. If the implementation lacks a support-mask input, use the acquired
rectangle and paste the result back into the shared canvas:

```matlab
rows = v.Geometry.PadBefore(1) + (1:v.Geometry.AcquiredSize(1));
cols = v.Geometry.PadBefore(2) + (1:v.Geometry.AcquiredSize(2));
acquiredSlice = mriSlice(rows,cols);
% Insert the result of segmenting acquiredSlice into this rectangle.
% predSlice = false(size(mriSlice));
% predSlice(rows,cols) = acquiredPrediction;
```

Stack predictions in processed axial order, then restore to the original
reference grid:

```matlab
% predictedSlices can be a logical 3-D array or a cell of axial masks.
processed = reconstruct_axial_masks(predictedSlices,v);
originalGrid = restore_reference_grid(processed,v);
```

For final evaluation, load the test MRI without a reference and open the
corresponding file in `Test_References` only after prediction. That file
contains `OriginalReferenceMask`, `OriginalReferenceAffineRAS`,
`OriginalReferenceSize`, `CaseID`, and `Split`. Compare the restored mask
with `OriginalReferenceMask` after checking that case ID, dimensions and
affine agree. The held-out references are reserved for the evaluator.

### Reproduce the final export

```matlab
addpath(fullfile('Assignment','Phase_2'))
comparison = verify_final_normalization();
% Pass true after reviewing the matched-window development figures and CSV.
run_final_preprocessing(true);
```

The export checks the frozen manifest checksum before reading cases and
verifies each MAT after reopening it. Its fidelity report uses training and
validation references.

## Phase 2A and 2B pilot archive

This folder contains the physical-space alignment review, frozen split, and
shared preprocessing pilot for the Chan–Vese and U-Net teams. The original
NIfTIs and Phase 1 results are source material.

## Run in MATLAB R2024b

From the course workspace:

```matlab
addpath(fullfile('Assignment','Phase_2'))
alignment = run_alignment_review();
% Review Figures/Alignment_*.png and Alignment_Review.csv before freezing.
manifest = make_phase2_split(alignment);
run_phase2_pilot();
```

`make_phase2_split` validates and reuses an existing manifest. The first run
uses MT19937 seed 42 and evaluates 4,096 assignments with the fixed trial
quotas. The score is squared deviation from each feature's trial-quota-weighted
target, divided by the category frequency. Features include matrix, spacing,
stored dtype, intensity group, resolution group, and their joint
trial/resolution/intensity group. Intensity and resolution receive double
weight. The procedure uses only metadata and MRI statistics. It treats each
case ID as a patient-level grouping unit based on the dataset authors'
one-volume-per-patient description. The public release supplies no independent
patient linkage key.

`run_phase2_pilot` selects training and validation cases using the delivered
grid and stored dtype profiles plus the smallest, median-nearest, and largest
development bladder volumes. It runs the baseline, flags review cases, and
evaluates applicable alternatives on those development cases. The choices
tested by this pilot are documented in the QC report and metrics.

## Use the same inputs for both methods

```matlab
v = load_processed_mri("Assignment/Phase_2/Pilot_MAT/CASE_ID.mat");
[mriSlice, validFOV] = extract_axial_slice(v, 1);
% After prediction, pass a logical 3D stack or a cell of ordered 2D masks:
% processedMask = reconstruct_axial_masks(predictedSlices, v);
% referenceGridMask = restore_reference_grid(processedMask, v);
```

Replace `CASE_ID` with a six-character ID from `Pilot_Case_Selection.csv`.
Pass `true` to `load_processed_mri` when a labeled development reference is
needed. Both methods should use `ValidFOV` to exclude synthetic padding from
final predictions. Chan–Vese should also constrain region intensity
statistics to the acquired region. If the implementation cannot accept a
support mask, use the acquired rectangle described by `PadBefore` and
`AcquiredSize` and paste its output into the processed canvas.

The MAT files store image intensities as `single` and masks as `logical`.
Their affines map zero-based voxel centres to physical RAS coordinates.
The metadata includes both original grids, the acquired and padded grids,
effective spacing, normalization limits, and forward and inverse mappings.
Spatial units are interpreted as millimetres where unspecified. The native
slice spacing, count, and tilt are preserved. The in-plane lattice preserves
the acquired field of view with spacing close to the target. Phase 1 flagged
two small header differences. The Phase 2A review checks complete multiclass
labels under physical nearest-neighbour mapping and leaves source files intact.

## Outputs

| File or folder | Contents |
|---|---|
| `Alignment_Review.csv` and `Figures/Alignment_*.png` | Complete label-change counts, affine evidence and overlays for the two flagged pairs |
| `Split_Manifest.csv`, `Split_Summary.csv` | Frozen IDs and balance checks for both methods and later expansion experiments |
| `Pilot_Case_Selection.csv` | Development case IDs and the reason for each selection |
| `Preprocessing_Config.json` | Baseline settings and pilot review thresholds |
| `Preprocessing_Inventory.csv` | Baseline MAT paths, dimensions, spacing, FOV, padding, intensity limits and affines |
| `Preprocessing_Roundtrip_Metrics.csv` | Original/restored reference fidelity, volume change, saturation and tested alternatives |
| `Preprocessing_QC_Report.txt` | Measured results, review thresholds and outstanding configuration choices |
| `Figures/Pilot_*.png`, `Figures/Intensity_Review_*.png` | 300 dpi MRI stages, contours, differences, histograms and clipping comparisons |
| `Pilot_MAT/` | Baseline volumes for the selected development cases |
| `test_phase2_spatial.m` | Synthetic coordinate, padding, reconstruction, and restoration checks |

When importing CSVs into Excel, assign `CaseID` and `PatientGroup` text type
before importing to display the leading zeros. The round-trip Dice and IoU
values measure preprocessing fidelity. These outputs record the P1–P99
pilot and its targeted alternatives.
