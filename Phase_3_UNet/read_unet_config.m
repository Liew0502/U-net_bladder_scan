function c = read_unet_config()
here=fileparts(mfilename('fullpath'));
c=jsondecode(fileread(fullfile(here,'UNet_Config.json')));
c.InputSize=reshape(c.InputSize,1,[]);
c.Kernel=reshape(c.Kernel,1,[]);
c.ScaleInterval=reshape(c.ScaleInterval,1,[]);
c.NormalizationPercentiles=reshape(c.NormalizationPercentiles,1,[]);
c.PreprocessingVariant=string(c.PreprocessingVariant);
assert(ismember(c.ActualBatchSize,[1 2 4]));
end
