function [image,target,valid,audit] = augment_unet_slice(x,y,m,stream,c)
% Draw a centered affine in intrinsic coordinates. Rotation uses x=column
% and y=row; anatomical L/R reversal is a reflection of y (array dim 1).
R = imref2d([256 256]);
center = [128.5 128.5];
[br,bc] = find(y);
for attempt=1:c.AugmentationAttempts
    degrees = (2*rand(stream)-1)*c.RotationDegrees;
    offset = (2*rand(stream,1,2)-1)*c.TranslationPixels;
    scale = c.ScaleInterval(1)+diff(c.ScaleInterval)*rand(stream);
    flipLR = rand(stream)<c.LeftRightFlipProbability;
    A = scale*[cosd(degrees) sind(degrees);-sind(degrees) cosd(degrees)];
    if flipLR, A=diag([1 -1])*A; end
    t = center+offset-center*A;
    tf = affine2d([A [0;0];t 1]);
    if ~isempty(br)
        p = [bc br]*A+t;
        lost = mean(any(p<.5 | p>256.5,2));
        if lost>c.MaxBladderCenterLoss, continue; end
    else
        lost = 0;
    end
    labels = imwarp(uint8(cat(3,y,m)),tf,'nearest','OutputView',R,'FillValues',0);
    valid = logical(labels(:,:,2));
    target = logical(labels(:,:,1)) & valid;
    % Also reject unexpected raster loss beyond a conservative 15% area
    % tolerance, with two pixels allowed for discretization of tiny regions.
    if ~isempty(br) && (nnz(target)==0 || nnz(target)<.85*scale^2*numel(br)-2), continue; end
    image = imwarp(x,tf,'linear','OutputView',R,'FillValues',0);
    image = min(single(1),max(single(0),image));
    image(~valid)=0;
    audit = [degrees offset scale double(flipLR) lost attempt-1 0];
    return;
end
image=x; target=y; valid=m;
audit=[0 0 0 1 0 0 c.AugmentationAttempts 1];
end
