function volume = load_processed_mri(path, includeReference)
% Load inference inputs. Pass true for labeled development and QC work.
arguments
    path (1,1) string
    includeReference (1,1) logical = false
end
vars = ["MRI","ValidFOV","Geometry","Normalization","CaseID","Split","Variant"];
if includeReference, vars(end+1) = "ReferenceMask"; end
volume = load(path,vars{:});
assert(isequal(size(volume.MRI),size(volume.ValidFOV),volume.Geometry.ProcessedSize));
end
