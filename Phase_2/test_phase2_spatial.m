function test_phase2_spatial()
% Test known coordinate mappings without using any study cases.
source = false(9,8,4);
source(4,5,2) = true;
target = eye(4);
target(1,4) = 1;
shifted = map_reference_mask(source,eye(4),size(source),target);
assert(nnz(shifted)==1 && shifted(3,5,2));

source(2,2,4) = true; % preserve a disconnected voxel on the axial boundary
affine = diag([-1,-1,3,1]);
affine(1:3,4) = [20;25;8];
g = struct('Affine',affine,'OrderRAS',[1 2 3],'FlipRAS',[true;true;false], ...
    'AxialAxis',3,'Spacing',[1 1 3]);
image = reshape(1:numel(source),size(source));
cfg = struct('NominalSpacing_mm',1,'InputSize',[16 16],'LowerPercentile',1,'UpperPercentile',99);
[v,d] = preprocess_volume(image,double(source),g,g,cfg);
assert(isequal(v.Geometry.PadBefore,[3 4]) && isequal(v.Geometry.PadAfter,[4 4]));
assert(v.ReferenceMask(9,8,2) && v.ReferenceMask(11,11,4) && nnz(v.ReferenceMask)==2);
assert(nnz(v.ValidFOV)==numel(source) && isequal(v.Geometry.ProcessedSpacing_mm,[1 1 3]));
assert(isequal(d.OrderedMRI,flip(flip(image,1),2)));
assert(isequal(restore_reference_grid(v.ReferenceMask,v),source));
corrupted = v.ReferenceMask | ~v.ValidFOV;
assert(isequal(restore_reference_grid(corrupted,v),source));
[slice, support, label] = extract_axial_slice(v,4);
assert(isequal(size(slice),[16 16]) && nnz(support)==72 && nnz(label)==1);
slices = arrayfun(@(i) v.ReferenceMask(:,:,i),1:4,'UniformOutput',false);
assert(isequal(reconstruct_axial_masks(slices,v),v.ReferenceMask));

affine = diag([0.5,0.5,2.5,1]);
source = false(10,8,4);
source(3:6,3:6,2) = true;
g = struct('Affine',affine,'OrderRAS',[1 2 3],'FlipRAS',[false;false;false], ...
    'AxialAxis',3,'Spacing',[.5 .5 2.5]);
image = reshape(1:numel(source),size(source));
v = preprocess_volume(image,double(source),g,g,cfg);
assert(isequal(v.Geometry.AcquiredSize,[5 4 4]));
assert(isequal(v.Geometry.AcquiredFOV_mm,[5 4]));
assert(isequal(restore_reference_grid(v.ReferenceMask,v),source));
assert(max(abs(v.Geometry.OriginalReferenceToProcessed*v.Geometry.ProcessedToOriginalReference-eye(4)),[],'all')<1e-12);
fprintf('Spatial tests passed (translation, flips, padding, downsampling, restoration).\n');
end
