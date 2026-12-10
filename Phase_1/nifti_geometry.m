function g = nifti_geometry(info)
% Return zero-based voxel-center-to-RAS affine. Prefer coded sform over qform.
% The lecturer MRI headers omit spatial units. Treat unknown as mm provisionally.
r = info.raw;
g.QCode = double(r.qform_code);
g.SCode = double(r.sform_code);
spacing = abs(double(r.pixdim(2:4)));
assert(all(isfinite(spacing) & spacing > 0), 'Invalid NIfTI pixdim.');
g.Units = string(info.SpaceUnits);
switch lower(g.Units)
    case "meter", toMM = 1000;
    case "micron", toMM = 0.001;
    otherwise, toMM = 1;
end
sform = double([r.srow_x; r.srow_y; r.srow_z; 0 0 0 1]);
qform = eye(4);
if g.QCode > 0
    q = double([r.quatern_b r.quatern_c r.quatern_d]);
    if norm(q) > 1, q = q / norm(q); end
    b = q(1); c = q(2); d = q(3);
    a = sqrt(max(0, 1 - dot(q,q)));
    R = [a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c); ...
         2*(b*c+a*d), a*a+c*c-b*b-d*d, 2*(c*d-a*b); ...
         2*(b*d-a*c), 2*(c*d+a*b), a*a+d*d-b*b-c*c];
    qSpacing = spacing;
    if r.pixdim(1) < 0, qSpacing(3) = -qSpacing(3); end
    qform(1:3,1:3) = R * diag(qSpacing);
    qform(1:3,4) = double([r.qoffset_x; r.qoffset_y; r.qoffset_z]);
end
g.Form = "none";
g.Affine = nan(4);
if g.SCode > 0
    g.Form = "sform";
    g.Affine = sform;
elseif g.QCode > 0
    g.Form = "qform";
    g.Affine = qform;
end
g.Affine(1:3,:) = g.Affine(1:3,:) * toMM;
g.DualFormDelta = NaN;
if g.QCode > 0 && g.SCode > 0
    g.DualFormDelta = toMM * grid_corner_delta(sform, qform, double(info.ImageSize));
end
g.Spacing = spacing * toMM;
g.SpacingHeaderDelta = NaN;
g.AxisCodes = "";
g.AffineText = "";
g.Plane = "unknown";
g.ThroughAxis = NaN;
g.AxialAxis = NaN;
g.AxialObliquity = NaN;
g.ThroughObliquity = NaN;
g.OrderRAS = [];
g.FlipRAS = [];
if g.Form == "none", return; end
axesRAS = g.Affine(1:3,1:3);
assert(all(isfinite(g.Affine), 'all') && abs(det(axesRAS)) > 1e-12, ...
    'Invalid NIfTI spatial transform.');
g.AffineText = strjoin(compose("%.12g", reshape(g.Affine.', 1, [])), " ");
g.Spacing = vecnorm(axesRAS);
g.SpacingHeaderDelta = max(abs(g.Spacing - spacing*toMM));
directions = axesRAS ./ g.Spacing;
% Find a one-to-one orientation for the closest anatomical axes.
orders = perms(1:3);
scores = zeros(size(orders,1),1);
for k = 1:size(orders,1)
    scores(k) = sum(abs(diag(directions(:,orders(k,:)))));
end
[~, best] = max(scores);
g.OrderRAS = orders(best,:);
dominant = diag(directions(:,g.OrderRAS));
g.FlipRAS = dominant < 0;
positiveCodes = 'RAS';
negativeCodes = 'LPI';
codes = '   ';
for k = 1:3
    if g.FlipRAS(k), codes(g.OrderRAS(k)) = negativeCodes(k);
    else, codes(g.OrderRAS(k)) = positiveCodes(k); end
end
g.AxisCodes = string(codes);
% Use the NIfTI slice_dim field when present. Otherwise infer native
% through-plane sampling from the coarsest spacing if it is unique.
dimInfo = uint8(r.dim_info);
% R2024b represents a zero dim_info byte as a blank character in raw.
if ischar(r.dim_info) && r.dim_info == ' ', dimInfo = uint8(0); end
sliceDim = bitand(bitshift(dimInfo, -4), uint8(3));
if sliceDim > 0
    g.ThroughAxis = double(sliceDim);
else
    [sortedSpacing, indices] = sort(g.Spacing, 'descend');
    if sortedSpacing(1) > sortedSpacing(2)*1.05, g.ThroughAxis = indices(1); end
end
% A plane normal uses the other two affine axes, including any shear.
axial = g.OrderRAS(3);
normal = sliceNormal(axesRAS, axial);
g.AxialObliquity = acosd(min(1, abs(normal(3))));
if g.AxialObliquity <= 15, g.AxialAxis = axial; end
if isfinite(g.ThroughAxis)
    normal = sliceNormal(axesRAS, g.ThroughAxis);
    [magnitude, axisIndex] = max(abs(normal));
    g.ThroughObliquity = acosd(min(1, magnitude));
    planes = ["sagittal","coronal","axial"];
    if g.ThroughObliquity <= 15, g.Plane = planes(axisIndex);
    else, g.Plane = "oblique"; end
end
end

function normal = sliceNormal(axesRAS, fixedAxis)
other = setdiff(1:3, fixedAxis);
normal = cross(axesRAS(:,other(1)), axesRAS(:,other(2)));
normal = normal / norm(normal);
end
