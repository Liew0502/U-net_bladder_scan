function [values, slope, intercept] = scaled_intensities(stored, info)
% Convert stored NIfTI voxels to physical intensity with the header scaling.
slope = double(info.raw.scl_slope);
intercept = double(info.raw.scl_inter);
if slope == 0 || ~isfinite(slope)
    slope = 1;
    intercept = 0;
end
values = double(stored) .* slope + intercept;
end
