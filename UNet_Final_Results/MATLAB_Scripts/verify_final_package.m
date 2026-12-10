function verify_final_package()
[root,a]=final_location();
doc=fullfile(root,'08_Documentation');
[frozen,cases,stamp]=verify_frozen_test_inputs(fullfile(a,'Phase_5_UNet_Test','Inference'),a);
phase5=fullfile(a,'Phase_5_UNet_Test','Evaluation');
prior=jsondecode(fileread(fullfile(phase5,'Evaluation_Config.json')));
for k=string(fieldnames(stamp))'
    assert(strcmp(stamp.(k),prior.Provenance.(k)),'Frozen provenance changed: %s',k);
end
p4b=fullfile(a,'Phase_4B_Refinement');
sourceConfig=jsondecode(fileread(fullfile(p4b,'Final_UNet_Inference_Config.json')));
[split,hash]=phase3_manifest();
I=read_eval_table(fullfile(doc,'Patient_Segmentation_Inventory.csv'));
S=read_eval_table(fullfile(doc,'Processed_Axial_Slice_Metrics.csv'));
M=read_eval_table(fullfile(doc,'All_Patient_Original_Grid_Metrics.csv'));
assert(height(I)==50 && height(M)==50 && height(S)==1794 && numel(unique(I.CaseID))==50 && ...
    isequal(I.CaseID,split.CaseID,M.CaseID) && isequal(lower(I.Subset),split.Split) && ...
    isequal(I.AxialSlices,split.AxialSlices) && all(I.PatientSummary & I.ContactSheet));
expected=[30 1071;10 351;10 372]; subsets=["Train","Validation","Test"];
for k=1:3
    b=I.Subset==subsets(k);
    assert(isequal([nnz(b),sum(I.SliceFigures(b))],expected(k,:)));
end
vHash=read_eval_table(fullfile(p4b,'Selected_Prediction_Checksums.csv'));
for k=1:height(I)
    id=I.CaseID(k); subset=I.Subset(k);
    disk=fullfile(root,'06_Final_Segmentation_Masks',subset,id+".mat");
    p=load(disk);
    assert(p.CaseID==id && p.Subset==subset && strcmp(p.ModelSHA256,stamp.ModelSHA256));
    assert(islogical(p.ProcessedReferenceMask) && islogical(p.ProcessedPrediction) && ...
        islogical(p.OriginalReferenceMask) && islogical(p.OriginalGridPrediction));
    r=p.ProcessedReferenceMask; q=p.ProcessedPrediction;
    assert(isequal(size(r),size(q),size(p.ValidFOV),p.Geometry.ProcessedSize) && ...
        isequal(size(p.OriginalReferenceMask),size(p.OriginalGridPrediction),p.Geometry.OriginalReferenceSize));
    assert(~any(r(~p.ValidFOV)) && ~any(q(~p.ValidFOV)));
    s=S(S.CaseID==id,:);
    assert(isequal(s.AxialIndex,(1:I.AxialSlices(k))') && all(s.Subset==subset) && ...
        all(s.Filename==compose("UNet_%s_%s_Axial_%03d_of_%03d.png",subset,id,s.AxialIndex,I.AxialSlices(k))));
    assert(all(s.ReferencePixels==reshape(sum(r,[1 2]),[],1)) && all(s.PredictionPixels==reshape(sum(q,[1 2]),[],1)));
    hits=reshape(sum(r&q,[1 2]),[],1); total=s.ReferencePixels+s.PredictionPixels;
    empty=total==0; use=~empty;
    assert(all(isnan(s.SliceDice(empty))) && all(isnan(s.SliceIoU(empty))) && ...
        max(abs(s.SliceDice(use)-2*hits(use)./total(use)))<1e-12 && ...
        max(abs(s.SliceIoU(use)-hits(use)./(total(use)-hits(use))))<1e-12);
    h=nnz(p.OriginalReferenceMask&p.OriginalGridPrediction);
    assert(abs(M.Dice(k)-2*h/(nnz(p.OriginalReferenceMask)+nnz(p.OriginalGridPrediction)))<1e-12 && ...
        abs(M.IoU(k)-h/nnz(p.OriginalReferenceMask|p.OriginalGridPrediction))<1e-12);
    for z=[1 height(s)]
        sample=imfinfo(fullfile(root,s.RelativeFolder(z),s.Filename(z)));
        assert(sample.Width>1000 && sample.Height>300 && sample.XResolution==5906);
    end
    if subset=="Validation"
        x=fullfile(p4b,'Selected_Checkpoint_Validation','Validation_Predictions','Epoch_20',id+".mat");
        assert(strcmp(refinement_file_sha(x),vHash.SHA256(vHash.CaseID==id)));
        source=load(x,'OriginalGridPrediction','ProcessedPrediction','Geometry');
        assert(isequal(source.Geometry,p.Geometry,source.Geometry) && ...
            isequal(source.ProcessedPrediction,q) && isequal(source.OriginalGridPrediction,p.OriginalGridPrediction));
        assert(isempty(p.BladderProbability));
    elseif subset=="Test"
        f=frozen(frozen.CaseID==id,:);
        assert(height(f)==1 && ismember(id,cases.CaseID));
        infer=fullfile(a,'Phase_5_UNet_Test','Inference');
        u=load(fullfile(infer,f.ProcessedFile),'ProcessedPrediction');
        w=load(fullfile(infer,f.OriginalGridFile),'OriginalGridPrediction');
        prob=load(fullfile(infer,f.ProbabilityFile),'BladderProbability');
        assert(isequal(u.ProcessedPrediction,q) && isequal(w.OriginalGridPrediction,p.OriginalGridPrediction) && ...
            isequal(prob.BladderProbability,p.BladderProbability));
    end
end
for folder=["04_Validation_Results","05_Independent_Test_Results"]
    for category=["Three_Plane_Reconstruction","3D_Reconstruction"]
        rel=fullfile(root,folder,category);
        assert(numel(dir(fullfile(rel,'00*.png')))==10);
    end
end
images=dir(fullfile(root,'**','*.png'));
full=string(fullfile({images.folder}',{images.name}'));
relative=replace(extractAfter(full,strlength(string(root))+1),string(filesep),"/");
images=dir(fullfile(root,'**','*.png'));
assert(nnz(contains(relative,"/Axial_Slices/"))==1794 && ...
    nnz(endsWith(relative,"/Patient_Summary.png"))==50 && nnz(endsWith(relative,"/Axial_Contact_Sheet.png"))==50);
assert(numel(dir(fullfile(root,'06_Final_Segmentation_Masks','**','*.mat')))==50);
copies=readtable(fullfile(doc,'Copied_Figure_Provenance.csv'),'TextType','string');
F=figureIndex(relative,copies);
writetable(F,fullfile(doc,'Figure_Index.csv'));
files=dir(fullfile(root,'**','*')); folderCount=nnz([files.isdir] & ~ismember(string({files.name}),[".",".."]));
bytes=sum([files(~[files.isdir]).bytes]);
test=read_eval_table(fullfile(phase5,'UNet_Test_Patient_Metrics.csv'));
timing=read_eval_table(fullfile(phase5,'UNet_Test_Processing_Time_Summary.csv'));
t=timing(timing.Statistic=="Patient",:);
val=read_eval_table(fullfile(p4b,'Selected_Validation_Metrics.csv'));
cfg=struct('Inference',sourceConfig,'Provenance',stamp,'Architecture', ...
    struct('InputSize',[256 256 1],'EncoderDepth',4,'InitialFilters',32,'Parameters',7759554), ...
    'Training',struct('Optimizer',"Adam",'LearningRate',1e-4,'BatchSize',4,'GlobalL2Cap',1, ...
    'SelectedTrajectory',"B seed 42 epochs 1–10, F explicit Dice softmax epochs 11–20", ...
    'ConditionalLoss',"Foreground: half Dice and half CE; all-negative: CE only"), ...
    'TrainingPatients',30,'TrainingSlices',1071,'ValidationPatients',10,'ValidationSlices',351,'TestPatients',10,'TestSlices',372, ...
    'FrozenSplitManifestSHA256',hash);
write(fullfile(doc,'Final_UNet_Configuration.json'),jsonencode(cfg,'PrettyPrint',true));
rep=sprintf(['KIB4027 | FINAL U-NET RESULTS\n\n' ...
    'Frozen 2D U-Net, Experiment F epoch 20. Training B seed 42 epochs 1–10, followed by F epochs 11–20.\n' ...
    'Validation, n=10: original-grid Dice %.6f +/- %.6f, IoU %.6f +/- %.6f.\n' ...
    'Independent test, n=10: original-grid Dice %.6f +/- %.6f, IoU %.6f +/- %.6f.\n' ...
    'Test sensitivity %.6f +/- %.6f, precision %.6f +/- %.6f, HD95 %.6f +/- %.6f mm.\n' ...
    'Phase 5A test segmentation %.6f s total, %.6f +/- %.6f s per patient.\n' ...
    'Negative and positive slices are all represented. Processed-grid slice metrics and original-grid patient metrics are distinct.\n' ...
    'The missed first-positive slices in 002030 and 002040 each contained that patient''s smallest positive reference area. The worst test case 002011 was retained.\n' ...
    'Test physical measurements for 002010 and 002011 use the Phase 2 millimetre convention because their source unit fields are unspecified.\n' ...
    'Training gallery scores describe fitted data. The tiny subset is an implementation check.\n' ...
    'The tiny-subset archive contains the initial measured loss and Dice and the final mask panels. Initial binary mask images were never saved.\n' ...
    'Validation probabilities were not saved by Phase 4B. No validation inference was rerun to supply them.\n' ...
    'No Chan–Vese comparison is included.\n'],mean(val.Dice),std(val.Dice),mean(val.IoU),std(val.IoU), ...
    mean(test.Dice),std(test.Dice),mean(test.IoU),std(test.IoU),mean(test.Sensitivity),std(test.Sensitivity), ...
    mean(test.Precision),std(test.Precision),mean(test.HD95_mm),std(test.HD95_mm),sum(t.Pipeline_s),mean(t.Pipeline_s),std(t.Pipeline_s));
write(fullfile(doc,'Final_UNet_Results_Summary.txt'),rep);
write(fullfile(doc,'Final_Results_Verification.txt'),sprintf([ ...
    '30 train / 10 validation / 10 test patients. Verified 1071 / 351 / 372 axial figures (1794 total).\n' ...
    'Verified 50 patient summaries, 50 contact sheets, 20 individual three-plane views and 20 individual 3D figures.\n' ...
    'Verified 50 numerical MAT packages, original-grid overlap and processed-grid slice calculations.\n' ...
    'Frozen split, model, inference configurations, manifest and all 30 frozen test prediction SHA-256 checks match pre-consolidation records.\n' ...
    'All validation and test arrays match their saved source masks. Training inference used the frozen model.\n' ...
    'PNG totals: %d new and %d copied (%d total), with %d subfolders. Package storage at inventory pass: %d bytes.\n' ...
    'No anatomical post-processing applied. Dashed contours and padded visual surfaces are display conventions only.\n'], ...
    nnz(F.Status=="Generated"),nnz(F.Status=="Copied"),height(F),folderCount,bytes));
fprintf('Consolidation verified | %d generated and %d copied PNGs | 50 masks | %d subfolders\n', ...
    nnz(F.Status=="Generated"),nnz(F.Status=="Copied"),folderCount);
end

function T=figureIndex(paths,copies)
n=numel(paths); rows=cell(n,1);
for i=1:n
    path=paths(i); [d,name,xt]=fileparts(path); filename=name+xt;
    [~,id]=fileparts(d); slice=NaN; subset=""; grid="N/A"; source="Final consolidation";
    model="F epoch 20"; status="Generated"; sourcePath="";
    group=extractBefore(path,"/");
    if startsWith(group,"02_Training"), subset="Train"; end
    if startsWith(group,"04_Validation"), subset="Validation"; end
    if startsWith(group,"05_Independent"), subset="Test"; end
    desc=replace(name,"_"," "); category=extractAfter(group,3);
    if contains(path,"/Axial_Slices/")
        bits=regexp(char(filename),'UNet_(Train|Validation|Test)_(\d{6})_Axial_(\d+)_of_(\d+)','tokens','once');
        assert(~isempty(bits)); subset=string(bits{1}); id=string(bits{2}); slice=str2double(bits{3});
        desc="MRI, reference, prediction, overlay and segmentation error map";
        category="Individual axial slice"; grid="Shared processed grid";
    elseif endsWith(path,["Patient_Summary.png","Axial_Contact_Sheet.png"])
        grid="Shared processed grid"; category="Patient segmentation";
    elseif contains(path,"Three_Plane")
        grid="Shared processed grid"; category="Reconstructed planes"; id=name;
    elseif contains(path,"3D_Reconstruction")
        grid="Original reference grid"; category="Physical 3D surfaces"; id=name;
    elseif contains(path,["Performance_Graphs","Validation_vs_Independent"])
        grid="Original reference grid";
    elseif contains(path,["Overlays","Error_Analysis","Terminal_Slice","Over_and_Under"])
        grid="Shared processed grid";
    end
    if ~matches(id,regexpPattern('[0-9]{6}')), id=""; end
    copy=copies(copies.Destination==path,:);
    if ~isempty(copy)
        assert(height(copy)==1);
        status="Copied"; source=copy.SourcePhase; sourcePath=copy.SourcePath;
    end
    if startsWith(group,"03_Training")
        if source=="Final consolidation", source=extractBefore(extractAfter(path,"/"),"/"); end
        model="Historical branch, see phase";
    elseif contains(path,"Tiny_Subset")
        model="Tiny-subset debugging run"; grid="Shared processed grid for overlays";
    elseif contains(path,"Selected_Training") || contains(path,"Selected_Activation")
        source="Phase 3E B seed 42 + Phase 4B F"; model="Selected epoch 20 trajectory";
    elseif subset=="Train" && grid=="Shared processed grid"
        source="Frozen-model training inference";
    elseif subset=="Validation" && status=="Generated"
        source="Phase 4B selected-checkpoint masks";
    elseif subset=="Test" && status=="Generated"
        source="Frozen Phase 5A masks and Phase 5B evaluation";
    end
    rows{i}=table(filename,d,subset,id,slice,category,desc,source,grid,model,status,sourcePath, ...
        'VariableNames',{'FigureFilename','RelativeFolder','Subset','CaseID','SliceIndex','Category','Description','SourcePhase','Grid','ModelCheckpoint','Status','CopiedFrom'});
end
T=vertcat(rows{:});
end

function write(path,content)
f=fopen(path,'wt','n','UTF-8'); assert(f>=0); c=onCleanup(@() fclose(f));
fprintf(f,'%s\n',content);
end
