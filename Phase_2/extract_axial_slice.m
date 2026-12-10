function [mri, validFOV, reference] = extract_axial_slice(volume, index)
% Return one native-order axial plane after canonical axis orientation.
validateattributes(index,{'numeric'},{'scalar','integer','>=',1,'<=',size(volume.MRI,3)});
mri = volume.MRI(:,:,index);
validFOV = volume.ValidFOV(:,:,index);
reference = [];
if isfield(volume,'ReferenceMask'), reference = volume.ReferenceMask(:,:,index); end
end
