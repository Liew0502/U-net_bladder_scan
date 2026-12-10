# Report and presentation figure selection

## Methodology

- **UNet_Architecture.png** shows the verified encoder, bottleneck,
  decoder, feature sizes, crop-and-concatenate skips and softmax.
- **Overall_UNet_Workflow.png** connects preprocessing, patient split,
  selected training trajectory, inference and evaluation.
- **Training_Dataset_Distribution.png** and
  **Representative_Training_Augmentation.png** document the training
  set and examples of the actual seeded transformations.

## Results

- **Selected_Training_Learning_Curves.png** follows the selected model
  through the epoch-10-to-11 change in Dice softmax.
- **Validation_Performance.png**, **Test_Performance.png** and
  **Validation_vs_Independent_Test.png** show patient-level original-grid
  outcomes and variability. Use the detailed CSVs for exact numbers.
- **Representative_Test_Overlays.png** shows worst, median-ranked and
  best patients, with positive-slice disagreements and available
  negative-slice false positives.

## Discussion

- **Training_Stability_Improvement.png** places completed and interrupted
  branches side by side. **Explicit_Softmax_Spike_Replay.png** shows why
  the explicit softmax reduced the Dice-dominated replay spike while a
  CE-dominated spike remained.
- **Over_and_Under_Segmentation.png** and
  **Terminal_Slice_Limitation.png** illustrate measured errors.
- **Representative_Three_Plane.png** and
  **Representative_3D_Surfaces.png** show geometric agreement. The
  coronal and sagittal panels are reconstructed from axial predictions.
- **Test_Inference_Efficiency.png** reports per-patient network and
  segmentation pipeline timings, with model setup outside the pipeline.

## Oral presentation

Use the workflow and architecture for the method, then the selected
learning curve, the validation/test chart and one representative test
overlay. Use the replay or terminal-slice figure when discussing the
limitations. The 2D and 3D patient galleries remain available for
follow-up examples.
