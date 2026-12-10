function [image, labels, ig, mg] = load_original_pair(source, row)
% Load unmodified NIfTI arrays and resolve the original voxel-center affines.
ih = niftiinfo(fullfile(source,row.ImagePath));
mh = niftiinfo(fullfile(source,row.MaskPath));
ig = nifti_geometry(ih);
mg = nifti_geometry(mh);
image = scaled_intensities(niftiread(ih),ih);
labels = scaled_intensities(niftiread(mh),mh);
assert(all(isfinite(ig.Affine),'all') && all(isfinite(mg.Affine),'all'));
assert(isequal(size(image),size(labels)) && all(isfinite(image),'all'));
assert(any(labels==1,'all') && all(ismember(labels(:),0:8)));
assert(ig.AxialAxis==3 && ig.ThroughAxis==3 && mg.AxialAxis==3);
end
