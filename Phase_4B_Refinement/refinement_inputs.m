function [out,p4,c,train,val,refs,manifest,hash]=refinement_inputs()
out=fileparts(mfilename('fullpath'));
base=fileparts(out);
p4=fullfile(base,'Phase_4_UNet_Training');
p3=fullfile(base,'Phase_3_UNet');
addpath(p3,p4,fullfile(base,'Phase_3E_Stability'));
c=read_unet_config();
[train,val,manifest,hash,source,inventory]=load_unet_development(c);
assert(strcmp(hash,refinement_file_sha(fullfile(p3,'Frozen_Split_Manifest.csv'))) && ...
    height(train.Members)==30 && height(train.Index)==1071 && ...
    height(val.Members)==10 && height(val.Index)==351);
refs=prepare_unet_validation_refs(source,inventory,val,out);
end
