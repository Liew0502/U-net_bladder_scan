function comparison_documentation(x,D,P,S,B,G,A,E,Q,T,J,stamp)
doc=fullfile(x.Out,x.Folders(13));
selected=[
    "11_Methodology_Workflows/Shared_Preprocessing.png"
    "11_Methodology_Workflows/Parallel_UNet_ChanVese_Workflow.png"
    "11_Methodology_Workflows/Verified_UNet_Architecture.png"
    "11_Methodology_Workflows/ChanVese_Workflow.png"
    "11_Methodology_Workflows/Shared_Original_Grid_Evaluation.png"
    "06_Validation_Comparison/UNet_Selected_Training_Learning_Curves.png"
    "06_Validation_Comparison/ChanVese_Validation_Optimization.png"
    "06_Validation_Comparison/Validation_versus_Test.png"
    "03_Performance_Graphs/Test_Overlap_Means.png"
    "03_Performance_Graphs/Individual_and_Paired_Overlap.png"
    "03_Performance_Graphs/Paired_Dice_Differences.png"
    "02_Statistical_Analysis/Paired_Confidence_Intervals.png"
    "05_ChanVese_Ablation/ChanVese_Stagewise_Overlap.png"
    "05_ChanVese_Ablation/ChanVese_Postprocessing_Voxel_Changes.png"
    "04_Computational_Efficiency/Computational_Efficiency.png"
    "10_Error_Analysis/Examples/002011_U-Net_negative_slice_false_positive.png"
    "10_Error_Analysis/Examples/002018_Frozen_ChanVese_Stages.png"
    "08_Three_Plane_Reconstruction/002020_Sagittal.png"
    "09_3D_Reconstruction/002011.png"
    ];
curated=fullfile(x.Out,x.Folders(12));
for file=selected'
    [~,stem,ext]=fileparts(file);
    copyfile(fullfile(x.Out,file),fullfile(curated,stem+ext),'f');
    vector=extractBefore(file,".png")+".pdf";
    if isfile(fullfile(x.Out,vector)),copyfile(fullfile(x.Out,vector),fullfile(curated,stem+".pdf"),'f');end
end

w=summary(G,"Dice"); v=summary(G,"IoU"); se=summary(G,"Sensitivity"); pr=summary(G,"Precision"); hd=summary(G,"HD95_mm");
vS=Q(Q.Subset=="Validation",:);
dice=S(S.Metric=="Dice",:); iou=S(S.Metric=="IoU",:); ss=S(S.Metric=="Sensitivity",:);
ci=B(B.Metric=="Dice",:); ic=B(B.Metric=="IoU",:);
tU=T.Pipeline_s(T.Method=="U-Net"); tC=T.Pipeline_s(T.Method=="Chan–Vese");
cv=jsondecode(fileread(fullfile(x.CV,'ChanVese_Run_Metadata.json')));
un=jsondecode(fileread(fullfile(x.Inference,'Test_Inference_Config.json')));
final=A(A.Subset=="Test" & A.Stage=="Postprocessed",:); raw=A(A.Subset=="Test" & A.Stage=="RawContour",:);
init=A(A.Subset=="Test" & A.Stage=="Initial",:);
vraw=A(A.Subset=="Validation" & A.Stage=="RawContour",:); vf=A(A.Subset=="Validation" & A.Stage=="Postprocessed",:);
change=E(E.Subset=="Test" & E.Change=="Postprocessed minus Raw",:);
vind=E(E.Subset=="Validation" & E.Change=="Postprocessed minus Raw",:);
j=change(change.CaseID=="002018",:); k=change(change.CaseID=="002011",:);
docfile=fullfile(doc,'Final_Comparison_Report.txt');
f=fopen(docfile,'wt','n','UTF-8');assert(f>=0); autoclose=onCleanup(@()fclose(f));
fprintf(f,'KIB4027 | FINAL PAIRED COMPARISON\n\n');
fprintf(f,'Frozen U-Net Experiment F epoch 20 versus the original supplied postprocessed 3D Chan–Vese. Ten held-out patients are the paired units. Patient metrics use the original reference grid.\n\n');
printMetric(f,'Dice',w);
printMetric(f,'IoU',v);
printMetric(f,'Sensitivity',se);
printMetric(f,'Precision',pr);
printMetric(f,'HD95 (mm)',hd);
fprintf(f,'\nDice mean paired difference %+.6f (95%% percentile bootstrap %.6f to %.6f), %d/%d favoured U-Net. Exact p %.8f, Holm p %.8f, rank-biserial %.4f.\n', ...
    dice.Mean_UNetMinusChanVese,ci.Percentile95Lower,ci.Percentile95Upper,dice.UNetBetter,dice.ValidPairs,dice.ExactP,dice.HolmAdjustedP,dice.RankBiserial_FavoursUNet);
fprintf(f,'IoU mean difference %+.6f (95%% percentile bootstrap %.6f to %.6f), exact p %.8f, Holm p %.8f.\n', ...
    iou.Mean_UNetMinusChanVese,ic.Percentile95Lower,ic.Percentile95Upper,iou.ExactP,iou.HolmAdjustedP);
fprintf(f,'Only sensitivity met adjusted 0.05 (Holm p %.8f), an exploratory finding. The Dice and IoU tests did not meet the adjusted criterion. Precision favoured Chan–Vese in %d patients despite its lower average.\n', ...
    ss.HolmAdjustedP,S.ChanVeseBetter(S.Metric=="Precision"));
fprintf(f,'Significance tests are two-sided exact conditional signed-rank tests on patient differences. Mean CIs use 20,000 paired percentile resamples, seed 20261214. Resampling and tests are exploratory, with only 10 patients and already-inspected results.\n\n');
fprintf(f,'SUPPLEMENTARY ABLATION\nTest mean Dice initial %.6f ± %.6f, raw %.6f ± %.6f, postprocessed %.6f ± %.6f.\n', ...
    mean(init.Dice),std(init.Dice),mean(raw.Dice),std(raw.Dice),mean(final.Dice),std(final.Dice));
fprintf(f,'Postprocessing reduced Dice in %d/10 test and %d/10 validation cases. Validation raw/final means %.6f/%.6f.\n', ...
    nnz(change.Dice< -1e-12),nnz(vind.Dice< -1e-12),mean(vraw.Dice),mean(vf.Dice));
fprintf(f,'On test, cleanup removed %d true-positive voxels and added %d, while removing %d false positives and adding %d. Net change: %+d FP and %+d FN across ten cases.\n', ...
    sum(change.RemovedTP),sum(change.AddedTP),sum(change.RemovedFP),sum(change.AddedFP),sum(change.FP),sum(change.FN));
fprintf(f,'002018 contributed %+d net false positives after cleanup. 002011 lost %d true positives and removed %d false positives, with Dice %.3f raw and %.3f final. These comparisons cover the entire cleanup sequence. Separate morphology-step outputs are unavailable, so individual operations cannot be identified as the cause.\n', ...
    j.FP,k.RemovedTP,k.RemovedFP,raw.Dice(raw.CaseID=="002011"),final.Dice(final.CaseID=="002011"));
fprintf(f,'For context, U-Net minus raw-contour mean Dice is %+.6f. Raw contour remains a supplementary ablation.\n\n',mean(DiceColumn(P))-mean(raw.Dice));
fprintf(f,'DEVELOPMENT AND VALIDATION\n');
for q=1:height(vS),fprintf(f,'%s validation %s %.6f ± %.6f\n',vS.Method(q),vS.Metric(q),vS.Mean(q),vS.SampleSD(q));end
fprintf(f,'U-Net used supervised training and selected the frozen F checkpoint on validation. Chan–Vese used a training-mask location prior, training sweeps then validation selection. Historical validation shortlist scores are developer-reported, and kept on a separate figure.\n\n');
fprintf(f,'REPRESENTATIVE ERRORS\n');
for id=["002011","002018","002010","002034","002040","002020","002041"]
    a=J(J.CaseID==id & ismember(J.Method,["U-Net","Chan–Vese"]),:);
    for p=1:height(a)
        fprintf(f,'%s %s | Dice %.4f | sensitivity %.4f, precision %.4f | FP %d FN %d | volume error %+.2f mL | HD95 %.2f mm | highest negative FP slice %g | peak FP/FN slices %d/%d | missed positive slices %s\n', ...
            id,a.Method(p),a.Dice(p),a.Sensitivity(p),a.Precision(p),a.FP(p),a.FN(p),a.SignedVolumeError_mL(p),a.HD95_mm(p), ...
            a.LargestNegativeFPSlice(p),a.PeakFPSlice(p),a.PeakFNSlice(p),a.MissedSliceIndices(p));
    end
end
fprintf(f,'Case 002018 stages (initial, raw, final): false positives %d, %d, %d; false negatives %d, %d, %d. These counts show that excess foreground was already present at initialization and grew during evolution and cleanup.\n\n', ...
    init.FP(init.CaseID=="002018"),raw.FP(raw.CaseID=="002018"),final.FP(final.CaseID=="002018"), ...
    init.FN(init.CaseID=="002018"),raw.FN(raw.CaseID=="002018"),final.FN(final.CaseID=="002018"));
fprintf(f,'COMPUTATIONAL EFFICIENCY\nU-Net GPU %.6f ± %.6f s/patient (median %.6f, range %.6f–%.6f, total %.6f).\n',mean(tU),std(tU),median(tU),min(tU),max(tU),sum(tU));
fprintf(f,'Chan–Vese CPU %.6f ± %.6f s/patient after averaging three repeats (median %.6f, range %.6f–%.6f, total %.6f).\n',mean(tC),std(tC),median(tC),min(tC),max(tC),sum(tC));
fprintf(f,'Same course workstation, different devices. CPU %s; GPU %s; MATLAB %s. U-Net model load %.6f s, device setup %.6f s, warm-up %.6f s. Chan–Vese prior construction %.6f s and warm-up %.6f s.\n', ...
    cv.CPU,un.GPU,un.MATLABVersion,un.ModelLoading_s,un.ModelGPUTransfer_s,un.SyntheticWarmup_s,cv.PriorSeconds,cv.WarmupSeconds);
fprintf(f,'Comparable pipeline boundaries include MRI loading, segmentation and final restoration. Setup, prior construction, export and scoring are separate. Chan–Vese manual interaction ~18 s/patient was a developer estimate. CPU U-Net was not benchmarked. This is not a device-matched speed comparison.\n');
clear autoclose

phase7_write_text(fullfile(doc,'Final_Methodology_Differences.txt'),join([ ...
    "Shared preprocessing, frozen patient split, common original-grid metrics and reference files.", ...
    "U-Net: supervised 2D axial, automated at inference, Experiment F at epoch 20, channel 2 ≥0.5, valid FOV, no anatomical postprocessing.", ...
    "Chan–Vese: training-derived spatial prior and MRI-only manual click; intensity-band initialization; 3D ROI, Gaussian smoothing and 25 iterations at SmoothFactor 0, ContractionBias −0.2; original anatomical cleanup.", ...
    "The supplied postprocessed Chan–Vese masks are primary. The exact reproduction supplies the ablation intermediates and supports the geometry checks.", ...
    "The study compares complete implemented pipelines. It does not isolate the segmentation algorithms from dimensionality, supervision, initialization or postprocessing."],newline));
phase7_write_text(fullfile(doc,'Final_Comparison_Limitations.txt'),join([ ...
    "Ten independent held-out patients. All 50 lecturer-provided cases are from one source institution. The study does not establish cross-institution generalization or clinical validity.", ...
    "Automatic 2D supervised U-Net and semi-automatic 3D Chan–Vese differ in dimensionality, operator input and anatomical cleanup.", ...
    "Same workstation, different devices (U-Net GPU versus Chan–Vese CPU). The ~18 s operator time is a developer estimate, not measured patient-level timing.", ...
    "The developer reported MRI-only seed selection. The original operator session was not independently observed.", ...
    "Historical Chan–Vese MRI input hashes and supplied output affine metadata were absent. Current authoritative reproduction geometry was verified and all ten reproduced postprocessed masks matched the supplied masks voxel for voxel.", ...
    "002010 and 002011 have unspecified source reference-header units; physical HD95/volume use the Phase 2 millimetre convention. Unitless overlap is unaffected.", ...
    "Small terminal bladder regions remained difficult for U-Net. U-Net training stability beyond epoch 20 remains uncertain.", ...
    "Tests, effect sizes and bootstrap CIs are exploratory with previously inspected results. Patient-level pairing is used throughout. Confidence intervals are pointwise and unadjusted.", ...
    "Signed rank: omit nonfinite pairs per metric and drop differences ≤1e−12 in absolute value as numerical zero. Average tied absolute ranks and enumerate signs exactly. Rank-biserial is (W+−W−)/(W++W−), positive for U-Net advantage. Higher overlap/precision/sensitivity and lower distance/error are favourable.", ...
    "Per-metric wins for signed volume errors use distance to zero; reference and predicted volumes alone have no winner. Bootstrap intervals describe raw U-Net minus Chan–Vese means."],newline));
figureIndex(x,selected);
[~,~,pts]=verify_frozen_test_inputs(x.Inference,x.Assignment);
for f=string(fieldnames(pts))',assert(strcmp(stamp.(f),pts.(f)));end
g=read_eval_table(fullfile(doc,'Patient_Figure_Inventory.csv'));
assert(height(g)==10 && sum(g.MatchedAxialFiles)==372 && all(g.AxialSlices==g.MatchedAxialFiles));
assert(numel(dir(fullfile(x.Out,x.Folders(8),'*.png')))==30 && numel(dir(fullfile(x.Out,x.Folders(9),'*.png')))==10);
phase7_write_text(fullfile(doc,'Final_Comparison_Verification.txt'),join([ ...
    "Matched ten unique six-character IDs across the frozen split, references, predictions and patient-level tables; all 372 native axial slices included.", ...
    "Both methods were rescored using the same reference masks, with matched dimensions, voxel counts and authoritative affine geometry. Independent metric recomputation agreed with both authoritative CSVs.", ...
    "All ten reproduced Chan–Vese final masks matched the supplied originals, voxel for voxel. Original supplied affines and historical input hashes are not available.", ...
    "Before-and-after hashes match for all 30 frozen U-Net prediction files, both inference configurations, the model and split. Supplied Chan–Vese artifacts, saved validation predictions, shared preprocessing configuration and twenty reproduction packages were checked.", ...
    "Synthetic exact signed-rank sign enumeration and tied-rank/zero handling checks passed. Seven Holm-adjusted exploratory analyses and 20,000 paired bootstrap resamples per metric.", ...
    "Verified all 372 matched axial panels, 10 contact sheets, 30 individual plane figures and 10 physical-coordinate surface figures. No prediction changes or model selection changes."],newline));
phase7_write_text(fullfile(doc,'Final_Protected_Input_Hashes.json'),jsonencode(stamp,'PrettyPrint',true));
end

function z=DiceColumn(P)
z=P.UNet_Dice;
end

function t=summary(G,key)
t=G(G.Metric==key & G.Series~="U-Net minus Chan–Vese",:);
end

function printMetric(f,label,t)
fprintf(f,'%s | U-Net %.6f ± %.6f | Chan–Vese %.6f ± %.6f\n',label,t.Mean(1),t.SampleSD(1),t.Mean(2),t.SampleSD(2));
end

function figureIndex(x,selected)
files=[dir(fullfile(x.Out,'**','*.png'));dir(fullfile(x.Out,'**','*.pdf'))];
rows=cell(numel(files),1);
for k=1:numel(files)
    f=files(k); rel=replace(extractAfter(string(fullfile(f.folder,f.name)),strlength(string(x.Out))+1),string(filesep),"/");
    category=extractBefore(rel,"/"); token=regexp(char(rel),'(?<!\d)\d{6}(?!\d)','match','once');
    id=string(token); if isempty(id),id="";end
    t=regexp(f.name,'_(Axial|Sagittal|Coronal)(?:_(\d+))?','tokens','once');
    plane="";index=NaN;
    if ~isempty(t),plane=string(t{1});if numel(t)>1,index=str2double(t{2});end,end
    origin="Phase 7B"; grid="N/A"; subset="";
    if ismember(category,x.Folders([7 8 9 10])) || strlength(id)==6,grid="Original reference grid";subset="Test";end
    if contains(f.name,'Validation_versus_Test'),subset="Validation and Test";
    elseif contains(f.name,'Validation_Optimization'),origin="Phase 7A / developer-reported validation";subset="Validation";
    elseif contains(f.name,'UNet_Selected_Training'),origin="UNet_Final_Results";subset="Train and Validation";
    elseif contains(f.name,'Verified_UNet_Architecture'),origin="UNet_Final_Results";
    elseif contains(f.name,'Frozen_ChanVese_Stages'),origin="Phase 7A matched original-grid figures";
    elseif category==x.Folders(3)||category==x.Folders(2),grid="Original reference grid";subset="Test";end
    if category==x.Folders(12)
        [~,stem]=fileparts(f.name);
        a=selected(endsWith(selected,"/"+stem+".png")); assert(numel(a)==1);
        origin="Curated copy of "+a;
    end
    rows{k}=table(string(f.name),rel,category,subset,id,plane,index,grid,origin, ...
        'VariableNames',{'Filename','RelativePath','Category','Subset','CaseID','Plane','SliceIndex','Grid','Source'});
end
writetable(vertcat(rows{:}),fullfile(x.Out,x.Folders(13),'Figure_Index.csv'));
end
