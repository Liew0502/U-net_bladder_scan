function restored = restore_reference_grid(prediction, volume)
% Remove padding predictions and sample the processed mask onto reference.
prediction = reconstruct_axial_masks(prediction,volume);
g = volume.Geometry;
restored = map_reference_mask(prediction,g.ProcessedAffineRAS, ...
    g.OriginalReferenceSize,g.OriginalReferenceAffineRAS);
end
