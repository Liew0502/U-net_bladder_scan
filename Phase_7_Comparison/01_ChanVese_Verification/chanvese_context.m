function [here,a,source,phase2,I]=chanvese_context()
here=fileparts(mfilename('fullpath'));
a=fileparts(fileparts(here));
source=fullfile(here,'Supplied_Archive','CHAN-VESE','RESULTS');
phase2=fullfile(a,'Phase_2');
addpath(phase2,fullfile(a,'Phase_3_UNet'),fullfile(a,'Phase_1'), ...
    fullfile(a,'Phase_4B_Refinement'),fullfile(a,'Phase_5_UNet_Test','Evaluation'));
I=fullfile(a,'Phase_5_UNet_Test','Inference');
end
