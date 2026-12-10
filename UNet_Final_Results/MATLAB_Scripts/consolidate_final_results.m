function consolidate_final_results()
[root,a]=final_location();
d=fullfile(root,'08_Documentation'); report=fullfile(root,'07_Report_and_Presentation_Figures');
M=read_eval_table(fullfile(d,'All_Patient_Original_Grid_Metrics.csv'));
S=read_eval_table(fullfile(d,'Processed_Axial_Slice_Metrics.csv'));
I=read_eval_table(fullfile(d,'Patient_Segmentation_Inventory.csv'));
[ok,k]=ismember(S.CaseID,I.CaseID); assert(all(ok));
relative=replace(I.RelativeFolder(k),string(filesep),"/")+"/Axial_Slices";
if ~isequal(S.RelativeFolder,relative)
    S.RelativeFolder=relative;
    writetable(S,fullfile(d,'Processed_Axial_Slice_Metrics.csv'));
end
final_architecture(root,a); final_training(root,a,M,S); final_performance(root,a,M,S);
copied=archive(root,a);
final_report_figures(root,a);
files=[...
    "01_Network_Architecture/UNet_Architecture.png"
    "02_Training_Results/Dataset_Distribution/Training_Dataset_Distribution.png"
    "02_Training_Results/Data_Augmentation/Representative_Training_Augmentation.png"
    "02_Training_Results/Learning_Curves/Selected_Training_Learning_Curves.png"
    "03_Training_Stability_Experiments/Phase_4B_Refinement/Explicit_Softmax_Spike_Replay.png"
    "04_Validation_Results/Performance_Graphs/Validation_Performance.png"
    "05_Independent_Test_Results/Performance_Graphs/Test_Performance.png"
    "05_Independent_Test_Results/Patient_Segmentation/Representative_Test_Overlays.png"
    "05_Independent_Test_Results/Three_Plane_Reconstruction/Representative_Three_Plane.png"
    "05_Independent_Test_Results/3D_Reconstruction/Representative_3D_Surfaces.png"
    "05_Independent_Test_Results/Computational_Efficiency/Test_Inference_Efficiency.png"];
for source=files'
    [~,name,ext]=fileparts(source); target=name+ext;
    copyfile(fullfile(root,source),fullfile(report,target),'f');
    old=copied(copied.Destination==source,:);
    origin="Consolidated final package";
    src=source;
    if ~isempty(old), origin=old.SourcePhase; src=old.SourcePath; end
    copied=[copied;copyRow("07_Report_and_Presentation_Figures/"+target,src,origin)]; %#ok<AGROW>
end
writetable(copied,fullfile(d,'Copied_Figure_Provenance.csv'));
end

function C=archive(root,a)
C=table('Size',[0 3],'VariableTypes',{'string','string','string'}, ...
    'VariableNames',{'Destination','SourcePath','SourcePhase'});
p3="Phase_3_UNet"; p3e="Phase_3E_Stability"; p4="Phase_4_UNet_Training"; p4b="Phase_4B_Refinement";
e="Phase_5_UNet_Test/Evaluation"; i="Phase_5_UNet_Test/Inference";
training="02_Training_Results";
b="03_Training_Stability_Experiments";
v="04_Validation_Results"; t="05_Independent_Test_Results";
add(p3,training+"/Tiny_Subset_Training",p3,"Tiny_Subset_*");
add(p3,training+"/Data_Augmentation",p3,["Augmentation_Preview.png","Training_Data_Summary.csv"]);
for p=["Initial_Clamped_Pilot","Unclipped_LogDomain_Pilot","Gradient_Capped_Pilot"]
    source=p3;
    if p~="Gradient_Capped_Pilot", source=p3+"/"+p; end
    add(source,b+"/Phase_3_Initial_Pilot/"+p,p3,["Pilot_*.png","Pilot_*.csv","Pilot_*Report.txt","Loss_Function_Test_Report.txt"]);
end
add(p3,b+"/Phase_3_Initial_Pilot",p3,"Loss_Stability_Diagnosis.txt");
add(p3e+"/Figures",b+"/Phase_3E_Stability",p3e,"*.png");
add(p3e,b+"/Phase_3E_Stability",p3e,["Experiment_Comparison.csv","Gradient_Batch_Group_Summary.csv", ...
    "Layer_Gradient_Diagnostics.csv","Stability_Investigation_Report.txt","Stability_Spike_Replay.txt"]);
for arm=["A","B","B_seed137","C"]
    add(p3e+"/Experiment_"+arm,b+"/Phase_3E_Stability/Experiment_"+arm,p3e, ...
        ["Validation_Overlays.png","Epoch_History.csv","Run_Status.json","Activation_Ranges.csv"]);
end
add(p4+"/Figures",b+"/Phase_4_Extended_Training",p4,"*.png");
add(p4,b+"/Phase_4_Extended_Training",p4,["Full_Training_History.csv","Full_Training_Report.txt","Training_Stability_Report.txt","Stop_Batch_Replay.txt"]);
add(p4b+"/Figures",b+"/Phase_4B_Refinement",p4b,"*.png");
add(p4b,b+"/Phase_4B_Refinement",p4b,["Refinement_Experiment_Comparison.csv","Spike_Replay_Comparison.txt", ...
    "Softmax_Gradient_Verification.txt","Final_Model_Selection_Report.txt"]);
for arm=["E","F"]
    add(p4b+"/Experiment_"+arm,b+"/Phase_4B_Refinement/Experiment_"+arm,p4b,["Epoch_History*.csv","Run_Status.json","Activation_Ranges*.csv"]);
end
add(p4b,v+"/Performance_Metrics",p4b,["Selected_Validation_Metrics.csv","Inference_Probability_Verification.csv"]);
add(p4b,v+"/Error_Analysis",p4b,["Missed_Positive_Slices.csv","Missed_Positive_Slices.png"]);
add(p4b,v+"/Patient_Segmentation",p4b,"Final_Selected_Validation_Overlays.png");
add(e,t+"/Performance_Metrics",e,["UNet_Test_Patient_Metrics.csv","UNet_Test_Statistical_Summary.csv","UNet_Test_Evaluation_Report.txt"]);
add(e,t+"/Error_Analysis",e,["UNet_Test_Missed_Positive_Slices.csv","UNet_Test_Slice_Error_Analysis.csv"]);
add(e,t+"/Computational_Efficiency",e,"UNet_Test_Processing_Time_Summary.csv");
add(i,t+"/Computational_Efficiency",i,["Test_Inference_Timing.csv","Test_Inference_Report.txt"]);
add(e+"/Figures",t+"/Performance_Graphs",e,["Patient_*.png","Dice_IoU_Boxplots.png","Bladder_Volume_Comparison.png"]);
add(e+"/Figures",t+"/Patient_Segmentation",e,"Representative_Test_Overlays.png");
add(e+"/Figures",t+"/Three_Plane_Reconstruction",e,"Three_Plane_Reconstruction.png","Representative_Three_Plane.png");
add(e+"/Figures",t+"/3D_Reconstruction",e,"Bladder_Surfaces_3D.png","Representative_3D_Surfaces.png");
add(e+"/Figures",t+"/Error_Analysis",e,["Missed_Positive_Slices*.png","Negative_Slice_False_Positives*.png"]);
add(i,"08_Documentation",i,["Frozen_Test_Prediction_Manifest.csv","Test_Prediction_Checksums.csv"]);
add(p3,"08_Documentation",p3,"Frozen_Split_Manifest.csv");
    function add(source,dest,phase,patterns,renamed)
        if ~isfolder(fullfile(root,dest)), mkdir(fullfile(root,dest)); end
        for pattern=patterns
            listing=dir(fullfile(a,source,pattern));
            for f=reshape(listing,1,[])
                if f.isdir || endsWith(f.name,'.mat'), continue; end
                name=string(f.name);
                if nargin==5, name=renamed; end
                relative=dest+"/"+name;
                copyfile(fullfile(f.folder,f.name),fullfile(root,relative),'f');
                if endsWith(name,'.png'), C=[C;copyRow(relative,source+"/"+f.name,phase)]; end %#ok<AGROW>
            end
        end
    end
end

function t=copyRow(dest,source,phase)
t=table(dest,source,phase,'VariableNames',{'Destination','SourcePath','SourcePhase'});
end
