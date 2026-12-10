function [processed,original,probability,time] = predict_test_volume(net,volume,cfg,device)
% Reference-free inference with native axial ordering and a frozen threshold.
shape=volume.Geometry.ProcessedSize;
probability=zeros(shape,'single');
networkSeconds=0;
transferSeconds=0;
for first=1:cfg.BatchSize:shape(3)
    take=first:min(first+cfg.BatchSize-1,shape(3));
    timer=tic;
    x=dlarray(gpuArray(reshape(volume.MRI(:,:,take),256,256,1,[])),'SSCB');
    wait(device);
    transferSeconds=transferSeconds+toc(timer);
    timer=tic;
    twoClasses=predict(net,x);
    wait(device);
    networkSeconds=networkSeconds+toc(timer);
    timer=tic;
    p=gather(extractdata(twoClasses));
    transferSeconds=transferSeconds+toc(timer);
    assert(size(p,3)==2 && size(p,4)==numel(take) && isa(p,'single') && ...
        all(isfinite(p) & p>=0 & p<=1,'all') && max(abs(sum(p,3)-1),[],'all')<=2e-7);
    probability(:,:,take)=reshape(p(:,:,cfg.BladderChannel,:),256,256,[]);
end
timer=tic;
processed=reconstruct_axial_masks(probability>=cfg.Threshold,volume);
probability(~volume.ValidFOV)=0;
thresholdSeconds=toc(timer);
timer=tic;
original=restore_reference_grid(processed,volume);
restorationSeconds=toc(timer);
time=struct('NetworkInference_s',networkSeconds,'GPUTransfer_s',transferSeconds, ...
    'ThresholdReconstruction_s',thresholdSeconds,'OriginalGridRestoration_s',restorationSeconds);
end
