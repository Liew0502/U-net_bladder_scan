function run_final_patient_gallery()
% Inference is restricted to training cases; saved validation and test masks
% are reused and authenticated, including test probabilities.
[root,a]=final_location();
p4b=fullfile(a,'Phase_4B_Refinement');
phase5=fullfile(a,'Phase_5_UNet_Test');
infer=fullfile(phase5,'Inference');
[frozen,~,stamp]=verify_frozen_test_inputs(infer,a);
[split,splitHash]=phase3_manifest();
assert(strcmp(stamp.FrozenSplitManifestSHA256,splitHash));
[raw,inventory]=phase2_inputs();
cfg=jsondecode(fileread(fullfile(p4b,'Final_UNet_Inference_Config.json')));
assert(strcmp(cfg.SelectedArm,'F') && cfg.Epoch==20 && cfg.Threshold==.5 && ...
    cfg.BladderChannel==2 && ~cfg.AnatomicalPostprocessing);
s=load(fullfile(p4b,cfg.ModelFile),'Network','epoch');
assert(s.epoch==20 && s.Network.Initialized);
net=dlupdate(@gpuArray,s.Network);
valHash=read_eval_table(fullfile(p4b,'Selected_Prediction_Checksums.csv'));
valMetrics=read_eval_table(fullfile(p4b,'Selected_Validation_Metrics.csv'));
testMetrics=read_eval_table(fullfile(phase5,'Evaluation','UNet_Test_Patient_Metrics.csv'));
p2=fullfile(a,'Phase_2','Final_Preprocessed_Data');
info=cell(50,1); allMetrics=cell(50,1); sliceRows=cell(50,1);
resultFolders=["02_Training_Results","04_Validation_Results","05_Independent_Test_Results"];
for k=1:height(split)
    row=split(k,:); CaseID=row.CaseID;
    idx=find(["train","validation","test"]==row.Split);
    Subset=["Train","Validation","Test"]; Subset=Subset(idx);
    resultFolder=fullfile(root,resultFolders(idx));
    patient=fullfile(resultFolder,'Patient_Segmentation',CaseID);
    mkdir(patient); mkdir(fullfile(patient,'Axial_Slices'));
    m=inventory(inventory.CaseID==CaseID,:);
    path=fullfile(p2,Subset,CaseID+".mat");
    names=string({whos('-file',path).name});
    assert(ismember("ReferenceMask",names)==(idx~=3));
    v=load_processed_mri(string(path),idx~=3);
    Geometry=v.Geometry; ValidFOV=v.ValidFOV;
    assert(v.CaseID==CaseID && v.Split==row.Split && v.Variant==cfg.PreprocessingVariant && ...
        size(v.MRI,3)==row.AxialSlices && all(isfinite(v.MRI),'all'));
    n=row.AxialSlices;
    if idx==1
        maskPath=fullfile(raw,m.MaskPath);
        assert(strcmp(refinement_file_sha(maskPath),m.MaskSHA256));
        header=niftiinfo(maskPath); geo=nifti_geometry(header);
        OriginalReferenceMask=scaled_intensities(niftiread(header),header)==1;
        assert(max(abs(geo.Affine-Geometry.OriginalReferenceAffineRAS),[],'all')<1e-8);
        BladderProbability=trainProbability(net,v,cfg);
        ProcessedPrediction=reconstruct_axial_masks(BladderProbability>=cfg.Threshold,v);
        OriginalGridPrediction=restore_reference_grid(ProcessedPrediction,v);
        provenance="New frozen-model inference on training data";
    elseif idx==2
        path=fullfile(p4b,'Selected_Checkpoint_Validation','Validation_Predictions','Epoch_20',CaseID+".mat");
        assert(strcmp(refinement_file_sha(path),valHash.SHA256(valHash.CaseID==CaseID)));
        w=loadExact(path,["CaseID","Geometry","OriginalGridPrediction","ProcessedPrediction"]);
        g=loadExact(fullfile(p4b,'Validation_References',CaseID+".mat"), ...
            ["CaseID","OriginalReferenceMask","OriginalReferenceAffineRAS"]);
        assert(w.CaseID==CaseID && g.CaseID==CaseID && isequal(w.Geometry,Geometry) && ...
            isequal(g.OriginalReferenceAffineRAS,Geometry.OriginalReferenceAffineRAS));
        ProcessedPrediction=w.ProcessedPrediction;
        OriginalGridPrediction=w.OriginalGridPrediction; OriginalReferenceMask=g.OriginalReferenceMask;
        BladderProbability=[];
        provenance="Verified Phase 4B validation masks";
    else
        f=frozen(frozen.CaseID==CaseID,:);
        q=loadExact(fullfile(infer,f.ProcessedFile),["CaseID","ProcessedPrediction","ProcessedAffineRAS","AxialSliceIndices"]);
        w=loadExact(fullfile(infer,f.OriginalGridFile),["CaseID","OriginalGridPrediction","OriginalGridAffineRAS"]);
        b=loadExact(fullfile(infer,f.ProbabilityFile),["CaseID","BladderProbability","ProcessedAffineRAS","AxialSliceIndices"]);
        g=loadExact(fullfile(p2,'Test_References',CaseID+".mat"), ...
            ["CaseID","Split","OriginalReferenceAffineRAS","OriginalReferenceMask","OriginalReferenceSize"]);
        assert(all([q.CaseID w.CaseID b.CaseID g.CaseID]==CaseID) && g.Split=="test" && ...
            isequal(q.AxialSliceIndices,b.AxialSliceIndices,1:n) && ...
            isequal(q.ProcessedAffineRAS,b.ProcessedAffineRAS,Geometry.ProcessedAffineRAS) && ...
            isequal(w.OriginalGridAffineRAS,g.OriginalReferenceAffineRAS,Geometry.OriginalReferenceAffineRAS));
        ProcessedPrediction=q.ProcessedPrediction; OriginalGridPrediction=w.OriginalGridPrediction;
        OriginalReferenceMask=g.OriginalReferenceMask; BladderProbability=b.BladderProbability;
        provenance="Frozen Phase 5A test arrays; source files preserved";
    end
    assert(isequal(size(OriginalReferenceMask),size(OriginalGridPrediction),Geometry.OriginalReferenceSize) && ...
        islogical(OriginalReferenceMask) && islogical(OriginalGridPrediction) && any(OriginalReferenceMask,'all'));
    assert(islogical(ProcessedPrediction) && isequal(size(ProcessedPrediction),size(v.MRI),size(ValidFOV)) && ...
        ~any(ProcessedPrediction(~ValidFOV)));
    if ~isempty(BladderProbability)
        assert(isa(BladderProbability,'single') && all(isfinite(BladderProbability),'all') && ...
            isequal((BladderProbability>=.5)&ValidFOV,ProcessedPrediction));
    end
    if idx==3
        ProcessedReferenceMask=map_reference_mask(OriginalReferenceMask,Geometry.OriginalReferenceAffineRAS, ...
            Geometry.ProcessedSize,Geometry.ProcessedAffineRAS)&ValidFOV;
    else
        ProcessedReferenceMask=v.ReferenceMask;
    end
    assert(islogical(ProcessedReferenceMask) && ~any(ProcessedReferenceMask(~ValidFOV)));
    native=overlap(OriginalReferenceMask,OriginalGridPrediction);
    if idx~=1
        if idx==2, saved=valMetrics; else, saved=testMetrics; end
        expected=saved(saved.CaseID==CaseID,:);
        assert(max(abs(native-[expected.Dice expected.IoU]))<1e-12);
    end
    vox=abs(det(Geometry.OriginalReferenceAffineRAS(1:3,1:3)))/1000;
    ModelSHA256=stamp.ModelSHA256;
    MaskUnits=m.MaskUnits;
    disk=fullfile(root,'06_Final_Segmentation_Masks',Subset,CaseID+".mat");
    save(disk,'CaseID','Subset','ModelSHA256','Geometry','ValidFOV','MaskUnits','ProcessedReferenceMask', ...
        'ProcessedPrediction','OriginalReferenceMask','OriginalGridPrediction','BladderProbability','provenance','-v7');
    reopened=load(disk,'CaseID','Geometry','ProcessedReferenceMask','ProcessedPrediction','OriginalReferenceMask','OriginalGridPrediction');
    assert(reopened.CaseID==CaseID && isequal(reopened.Geometry,Geometry) && ...
        isequal(reopened.ProcessedReferenceMask,ProcessedReferenceMask) && isequal(reopened.ProcessedPrediction,ProcessedPrediction) && ...
        isequal(reopened.OriginalReferenceMask,OriginalReferenceMask) && isequal(reopened.OriginalGridPrediction,OriginalGridPrediction));
    [sliceRows{k},info{k}]=final_patient_panels(root,resultFolder,patient,Subset,CaseID,v.MRI, ...
        ProcessedReferenceMask,ProcessedPrediction,ValidFOV,native,Geometry,OriginalReferenceMask,OriginalGridPrediction);
    hit=nnz(OriginalReferenceMask & OriginalGridPrediction);
    rvox=nnz(OriginalReferenceMask); pvox=nnz(OriginalGridPrediction);
    allMetrics{k}=table(CaseID,Subset,n,native(1),native(2),hit/rvox,hit/max(pvox,1),rvox*vox,pvox*vox, ...
        'VariableNames',{'CaseID','Subset','AxialSlices','Dice','IoU','Sensitivity','Precision','ReferenceVolume_mL','PredictedVolume_mL'});
    fprintf('%s %s | %d slices | native Dice %.4f\n',Subset,CaseID,n,native(1));
end
I=vertcat(info{:}); M=vertcat(allMetrics{:}); S=vertcat(sliceRows{:});
assert(isequal(counts(I),[30 1071;10 351;10 372]) && height(S)==1794);
[frozenAfter,~,after]=verify_frozen_test_inputs(infer,a);
assert(isequal(stamp,after) && isequal(frozen,frozenAfter));
d=fullfile(root,'08_Documentation');
writetable(I,fullfile(d,'Patient_Segmentation_Inventory.csv'));
writetable(M,fullfile(d,'All_Patient_Original_Grid_Metrics.csv'));
writetable(S,fullfile(d,'Processed_Axial_Slice_Metrics.csv'));
end

function s=loadExact(path,expected)
names=string({whos('-file',path).name});
assert(isequal(sort(names),sort(expected)),'MAT schema mismatch: %s',path);
s=load(path,expected{:});
end

function p=trainProbability(net,v,c)
n=size(v.MRI,3); p=zeros(size(v.MRI),'single');
for first=1:4:n
    j=first:min(first+3,n);
    x=dlarray(gpuArray(reshape(v.MRI(:,:,j),256,256,1,[])),'SSCB');
    y=predict(net,x);
    p(:,:,j)=reshape(gather(extractdata(y(:,:,c.BladderChannel,:))),256,256,[]);
end
p(~v.ValidFOV)=0;
assert(all(isfinite(p)&p>=0&p<=1,'all'));
end

function x=overlap(r,p)
h=nnz(r&p); x=[2*h/(nnz(r)+nnz(p)) h/nnz(r|p)];
end

function n=counts(T)
n=zeros(3,2); j=0;
for key=["Train","Validation","Test"]
    j=j+1; selected=T.Subset==key;
    n(j,:)=[nnz(selected),sum(T.AxialSlices(selected))];
end
end
