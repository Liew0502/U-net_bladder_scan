function x=comparison_context()
x.Out=fileparts(fileparts(mfilename('fullpath')));
x.Assignment=fileparts(fileparts(x.Out));
a=x.Assignment;
x.CV=fullfile(fileparts(x.Out),'01_ChanVese_Verification');
x.Supplied=fullfile(x.CV,'Supplied_Archive','CHAN-VESE','RESULTS');
x.Inference=fullfile(a,'Phase_5_UNet_Test','Inference');
x.Evaluation=fullfile(a,'Phase_5_UNet_Test','Evaluation');
x.Refinement=fullfile(a,'Phase_4B_Refinement');
x.Phase2=fullfile(a,'Phase_2');
x.Data=fullfile(x.Phase2,'Final_Preprocessed_Data');
x.FinalUNet=fullfile(a,'UNet_Final_Results');
addpath(fullfile(a,'Phase_1'),x.Phase2,fullfile(a,'Phase_3_UNet'),x.Refinement,x.Evaluation,x.CV);
x.Folders=["01_Performance_Metrics","02_Statistical_Analysis","03_Performance_Graphs","04_Computational_Efficiency", ...
    "05_ChanVese_Ablation","06_Validation_Comparison","07_Patient_Segmentation","08_Three_Plane_Reconstruction", ...
    "09_3D_Reconstruction","10_Error_Analysis","11_Methodology_Workflows","12_Report_and_Presentation_Figures","13_Documentation"];
for d=x.Folders, if ~isfolder(fullfile(x.Out,d)),mkdir(fullfile(x.Out,d));end,end
end
