function mapped = map_reference_mask(source, sourceAffine, outputSize, outputAffine)
% Sample a label volume from a target lattice in physical RAS coordinates.
% Affines map zero-based voxel centers to mm. Samples beyond source support
% are background; chunking by slice limits memory.
arguments
    source
    sourceAffine (4,4) double
    outputSize (1,3) double {mustBeInteger,mustBePositive}
    outputAffine (4,4) double
end
inverse = sourceAffine \ outputAffine;
[x,y] = ndgrid(0:outputSize(1)-1,0:outputSize(2)-1);
base = inverse(1:3,1:2)*[x(:) y(:)]' + inverse(1:3,4);
mapped = zeros(outputSize,'like',source);
sourceSize = [size(source,1),size(source,2),size(source,3)];
for k = 1:outputSize(3)
    xyz = round(base+inverse(1:3,3)*(k-1))+1;
    valid = all(xyz>=1 & xyz<=sourceSize',1);
    xyz = xyz(:,valid);
    indices = sub2ind(sourceSize,xyz(1,:),xyz(2,:),xyz(3,:));
    plane = zeros(outputSize(1:2),'like',source);
    plane(valid) = source(indices);
    mapped(:,:,k) = plane;
end
end
