function [x,y,m] = unet_gpu_batch(images,targets,support)
% Move a cache selection to GPU and explicitly tag spatial/channel/batch axes.
n = size(images,3);
x = dlarray(gpuArray(reshape(images,256,256,1,n)),'SSCB');
y = dlarray(gpuArray(reshape(single(targets),256,256,1,n)),'SSCB');
m = dlarray(gpuArray(reshape(single(support),256,256,1,n)),'SSCB');
end
