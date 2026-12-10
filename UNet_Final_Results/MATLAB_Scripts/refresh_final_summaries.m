function refresh_final_summaries()
% Refresh summary layout using archived masks, without running inference.
[root,a]=final_location();
d=fullfile(root,'08_Documentation');
I=read_eval_table(fullfile(d,'Patient_Segmentation_Inventory.csv'));
M=read_eval_table(fullfile(d,'All_Patient_Original_Grid_Metrics.csv'));
assert(isequal(I.CaseID,M.CaseID));
for k=1:height(I)
    id=I.CaseID(k); subset=I.Subset(k);
    v=load_processed_mri(string(fullfile(a,'Phase_2','Final_Preprocessed_Data',subset,id+".mat")));
    p=load(fullfile(root,'06_Final_Segmentation_Masks',subset,id+".mat"), ...
        'ProcessedReferenceMask','ProcessedPrediction','CaseID','Geometry');
    assert(v.CaseID==id && p.CaseID==id && isequal(v.Geometry,p.Geometry));
    patient=fullfile(root,I.RelativeFolder(k));
    final_patient_panels(root,"",patient,subset,id,v.MRI,p.ProcessedReferenceMask,p.ProcessedPrediction, ...
        v.ValidFOV,[M.Dice(k) M.IoU(k)],v.Geometry,[],[],true);
end
end
