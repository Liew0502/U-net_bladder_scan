function net = build_pilot_unet(c)
% Construct the installed MATLAB dlnetwork with one terminal softmax.
net = unet(c.InputSize,2,EncoderDepth=c.EncoderDepth, ...
    NumFirstEncoderFilters=c.FirstFilters,FilterSize=c.Kernel,ConvolutionPadding="same");
name = net.InputNames{1};
net = replaceLayer(net,name,imageInputLayer(c.InputSize,Name=name,Normalization="none"));
if ~net.Initialized, net=initialize(net); end
assert(sum(arrayfun(@(l) isa(l,'nnet.cnn.layer.SoftmaxLayer'),net.Layers))==1);
end
