function [volume, diagnostic] = preprocess_volume(image, labels, ig, mg, cfg)
% Orient by voxel permutation/flips, then resample the acquired plane once.
% This affine composes orientation, center-aligned spacing and zero padding.
assert(ig.AxialAxis==3 && ig.OrderRAS(3)==3 && cfg.NominalSpacing_mm>0);
inputSize = size(image);
ordered = permute(image,ig.OrderRAS);
indexTransform = zeros(4);
indexTransform(4,4) = 1;
for d = 1:3
    originAxis = ig.OrderRAS(d);
    indexTransform(originAxis,d) = 1;
    if ig.FlipRAS(d)
        ordered = flip(ordered,d);
        indexTransform(originAxis,d) = -1;
        indexTransform(originAxis,4) = inputSize(originAxis)-1;
    end
end
orderedAffine = ig.Affine * indexTransform;
orderedSize = size(ordered);
orderedSpacing = vecnorm(orderedAffine(1:3,1:3));
extent = orderedSpacing(1:2).*orderedSize(1:2);
ratio = extent / cfg.NominalSpacing_mm;
nearlyInteger = abs(ratio-round(ratio)) <= 1e-4;
ratio(nearlyInteger) = round(ratio(nearlyInteger));
acquiredSize = ceil(ratio);
assert(all(acquiredSize<=cfg.InputSize), 'Acquired region would not fit on canvas.');

scale = orderedSize(1:2)./acquiredSize;
newToOrdered = diag([scale 1 1]);
newToOrdered(1:2,4) = (scale(:)-1)/2;
acquiredAffine = orderedAffine*newToOrdered;
% imresize maps output pixel centers to exactly this center-aligned grid.
% Its third array dimension is unchanged and each axial slice is independent.
if isequal(acquiredSize,orderedSize(1:2))
    resampled = ordered;
else
    resampled = imresize(ordered,acquiredSize,'bilinear','Antialiasing',true);
end
acquiredMask = map_reference_mask(labels==1,mg.Affine,size(resampled),acquiredAffine);
finite = isfinite(resampled);
assert(any(finite,'all'), 'No finite acquired MRI voxels.');
limits = prctile(resampled(finite),[cfg.LowerPercentile cfg.UpperPercentile]);
assert(limits(2)>limits(1), 'Degenerate intensity window.');
normalized = zeros(size(resampled),'single');
normalized(finite) = single(max(0,min(1,(resampled(finite)-limits(1))/diff(limits))));
padBefore = floor((cfg.InputSize-acquiredSize)/2);
padAfter = cfg.InputSize-acquiredSize-padBefore;
canvasToAcquired = eye(4);
canvasToAcquired(1:2,4) = -padBefore(:);
processedAffine = acquiredAffine*canvasToAcquired;
outputSize = [cfg.InputSize, orderedSize(3)];
px = padBefore(1)+(1:acquiredSize(1));
py = padBefore(2)+(1:acquiredSize(2));
volume = struct;
volume.MRI = zeros(outputSize,'single');
volume.ReferenceMask = false(outputSize);
volume.ValidFOV = false(outputSize);
volume.MRI(px,py,:) = normalized;
volume.ReferenceMask(px,py,:) = acquiredMask;
volume.ValidFOV(px,py,:) = true;
volume.Geometry = struct('OriginalMRISize',inputSize,'OriginalReferenceSize',size(labels), ...
    'ProcessedSize',outputSize,'OriginalMRIAffineRAS',ig.Affine,'OriginalReferenceAffineRAS',mg.Affine, ...
    'ProcessedAffineRAS',processedAffine,'AcquiredAffineRAS',acquiredAffine, ...
    'OriginalMRISpacing_mm',ig.Spacing,'OriginalReferenceSpacing_mm',mg.Spacing, ...
    'ProcessedSpacing_mm',vecnorm(processedAffine(1:3,1:3)),'AcquiredSize',size(resampled), ...
    'PadBefore',padBefore,'PadAfter',padAfter,'AcquiredFOV_mm',extent, ...
    'ProcessedToOriginalMRI',ig.Affine\processedAffine, ...
    'OriginalMRIToProcessed',processedAffine\ig.Affine, ...
    'ProcessedToOriginalReference',mg.Affine\processedAffine, ...
    'OriginalReferenceToProcessed',processedAffine\mg.Affine, ...
    'OrderedToOriginalMRI',indexTransform,'AcquiredToOrderedMRI',newToOrdered);
volume.Normalization = struct('Percentiles',[cfg.LowerPercentile cfg.UpperPercentile], ...
    'IntensityLimits',limits,'FiniteAcquiredVoxels',nnz(finite));
diagnostic = struct('OrderedMRI',ordered,'OrderedSpacing_mm',orderedSpacing, ...
    'OrderedAffineRAS',orderedAffine,'ResampledMRI',resampled,'NormalizedMRI',normalized, ...
    'OriginalInvalidVoxels',nnz(~isfinite(image)), 'AcquiredInvalidVoxels',nnz(~finite));
end
