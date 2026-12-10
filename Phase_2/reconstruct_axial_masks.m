function mask = reconstruct_axial_masks(slices, volume)
% Stack one binary prediction per processed axial index. Clear padded pixels.
if iscell(slices)
    assert(isvector(slices) && numel(slices)==size(volume.ValidFOV,3));
    expected = [size(volume.ValidFOV,1),size(volume.ValidFOV,2)];
    assert(all(cellfun(@(s) isequal(size(s),expected),slices)));
    slices = cat(3,slices{:});
end
assert(isequal(size(slices),size(volume.ValidFOV)));
assert(islogical(slices) || all(slices==0 | slices==1,'all'), 'Expected binary predictions.');
mask = logical(slices) & volume.ValidFOV;
end
