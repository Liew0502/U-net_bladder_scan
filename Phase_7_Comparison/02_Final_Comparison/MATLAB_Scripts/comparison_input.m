function [facts,D,U,C,stages,validation]=comparison_input(x)
[frozen,cases,stamp]=verify_frozen_test_inputs(x.Inference,x.Assignment);
old=jsondecode(fileread(fullfile(x.CV,'ChanVese_Run_Metadata.json')));
for field=string(fieldnames(stamp))'
    assert(strcmp(stamp.(field),old.InferenceStamp.(field)));
end
f=read_eval_table(fullfile(x.CV,'ChanVese_Original_Artifact_Checksums.csv'));
for k=1:height(f)
    assert(strcmp(f.SHA256(k),refinement_file_sha(fullfile(x.Supplied,f.Filename(k)))));
end
facts=stamp;
facts.StagePredictions=strings(20,1);
facts.ValidationPredictions=strings(10,1);
facts.SuppliedDigests=f.SHA256;
facts.SharedPreprocessing=string(refinement_file_sha(fullfile(x.Phase2,'Final_Reports','Final_Preprocessing_Config.json')));
vh=read_eval_table(fullfile(x.Refinement,'Selected_Prediction_Checksums.csv'));
for k=1:height(vh)
    file=fullfile(x.Refinement,'Selected_Checkpoint_Validation','Validation_Predictions','Epoch_20',vh.CaseID(k)+".mat");
    facts.ValidationPredictions(k)=string(refinement_file_sha(file));
    assert(facts.ValidationPredictions(k)==vh.SHA256(k));
end
names=["Initial_Mask","Raw_Contour","Postprocessed"];
stages=cell(1,3);
for k=1:3
    stages{k}=read_eval_table(fullfile(x.CV,"ChanVese_"+names(k)+"_Metrics.csv"));
end
for j=1:2
    tags=["Validation","Test"]; tag=tags(j);
    key=stages{3}.CaseID(stages{3}.Subset==tag);
    assert(numel(key)==10 && numel(unique(key))==10);
    for k=1:10
        facts.StagePredictions((j-1)*10+k)=string(refinement_file_sha(fullfile(x.CV,'Reproduced_Masks',tag,key(k)+".mat")));
    end
end
U=select(read_eval_table(fullfile(x.Evaluation,'UNet_Test_Patient_Metrics.csv')),cases.CaseID);
C=select(read_eval_table(fullfile(x.CV,'ChanVese_Verified_Test_Metrics.csv')),cases.CaseID);
if nargout==1, return; end
supplied=load(fullfile(x.Supplied,'chanvese_test_predictions.mat'),'ids','predOrig','pBest');
assert(isequal(sort(supplied.ids.Test),sort(cases.CaseID)) && ...
    isequal([supplied.pBest.iter supplied.pBest.smooth supplied.pBest.bias],[25 0 -.2]));
[raw,inventory]=phase2_inputs();
assert(numel(unique(inventory.Institution))==1 && height(inventory)==50);
D=cell(10,1);
for k=1:10
    id=cases.CaseID(k);
    r=load(fullfile(x.Data,'Test_References',id+".mat"));
    u=load(fullfile(x.Inference,frozen.OriginalGridFile(k)));
    c=load(fullfile(x.CV,'Reproduced_Masks','Test',id+".mat"));
    p=supplied.predOrig{supplied.ids.Test==id};
    R=r.OriginalReferenceMask; A=r.OriginalReferenceAffineRAS;
    assert(all([u.CaseID r.CaseID c.CaseID]==id) && isequal(size(R),size(p),size(u.OriginalGridPrediction),r.OriginalReferenceSize) && ...
        isequal(p,c.OriginalGridMasks{3}) && isequal(A,u.OriginalGridAffineRAS,c.Geometry.OriginalReferenceAffineRAS) && ...
        size(R,3)==cases.AxialSlices(k));
    assert(nnz(R)==U.TP(k)+U.FN(k) && nnz(R)==C.TP(k)+C.FN(k));
    for j=1:2
        preds={u.OriginalGridPrediction,p}; tab={U,C}; g=tab{j};
        m=test_segmentation_metrics(preds{j},R,A);
        for col=string(fieldnames(m))'
            assert(abs(m.(col)-g.(col)(k))<1e-9);
        end
    end
    % Inspect the already saved intermediate masks independently.
    for j=1:3
        q=c.OriginalGridMasks{j}; s=stages{j};
        row=s(s.CaseID==id & s.Subset=="Test",:);
        assert(islogical(q) && isequal(size(q),size(R)) && nnz(q & R)==row.TP && ...
            nnz(q & ~R)==row.FP && nnz(~q & R)==row.FN);
    end
    d=inventory(inventory.CaseID==id,:);
    D{k}=struct('ID',id,'R',R,'U',u.OriginalGridPrediction,'C',p,'A',A,'Stages',{c.OriginalGridMasks}, ...
        'Geometry',c.Geometry,'RawMRI',fullfile(raw,d.ImagePath),'RowU',U(k,:),'RowC',C(k,:));
end
v=read_eval_table(fullfile(x.Refinement,'Selected_Validation_Metrics.csv'));
f=read_eval_table(fullfile(x.CV,'ChanVese_Validation_Metrics.csv'));
f=f(f.Stage=="Postprocessed",:); f=select(f,v.CaseID);
assert(all(v.Epoch==20) && all(v.OriginalReferencePixels==f.TP+f.FN));
validation=table(v.CaseID,v.Dice,f.Dice,v.Dice-f.Dice,v.IoU,f.IoU,v.IoU-f.IoU, ...
    'VariableNames',{'CaseID','UNet_Dice','ChanVese_Dice','Difference_Dice','UNet_IoU','ChanVese_IoU','Difference_IoU'});
end

function t=select(t,ids)
[ok,k]=ismember(ids,t.CaseID);
assert(all(ok) && height(t)==numel(ids) && numel(unique(k))==numel(ids));
t=t(k,:);
end
