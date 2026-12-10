function delta = grid_corner_delta(first, second, dims)
% Maximum Euclidean separation of corresponding voxel centers at 8 corners.
[x,y,z] = ndgrid([0 dims(1)-1], [0 dims(2)-1], [0 dims(3)-1]);
corners = [x(:) y(:) z(:) ones(8,1)]';
displacement = (first(1:3,:) - second(1:3,:)) * corners;
delta = max(vecnorm(displacement));
end
