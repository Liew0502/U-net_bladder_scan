function run_test_evaluation()
% Evaluate the frozen predictions on the original and processed grids.
out=fileparts(mfilename('fullpath'));
phase5=fileparts(out);
assignment=fileparts(phase5);
inference=fullfile(phase5,'Inference');
p2=fullfile(assignment,'Phase_2');
addpath(p2,fullfile(assignment,'Phase_3_UNet'),fullfile(assignment,'Phase_4B_Refinement'));
assert(~isfile(fullfile(out,'Evaluation_Output_Verification.txt')),'Preserve the existing evaluation.');
totalTimer=tic;
[frozen,cases,before]=verify_frozen_test_inputs(inference,assignment);
verify_test_metric_function(out);
cfg=struct('SelectedExperiment',"F",'Epoch',20,'Threshold',.5,'ReferenceBladderLabel',1, ...
    'PrimaryGrid',"Original reference grid",'AffineAgreementTolerance',1e-8, ...
    'PrimarySummary',"Unweighted patient means and sample SD", ...
    'SecondaryGrid',"Shared processed MRI grid with valid FOV", ...
    'UnitsPolicy',"Source header millimetres where declared; source protocol supports inherited Phase 2 mm convention for 002010 and 002011", ...
    'DatasetProtocol',"https://zenodo.org/records/7013610", ...
    'HD95Convention',"Maximum of directed 95th percentiles between 6-connected boundary voxel centres in physical RAS", ...
    'AnatomicalPostprocessing',false,'Provenance',before,'MATLABVersion',string(version));
writeText(fullfile(out,'Evaluation_Config.json'),jsonencode(cfg,'PrettyPrint',true));
metadata=read_eval_table(fullfile(assignment,'Phase_1','Dataset_Inventory.csv'), ...
    {'CaseID','MaskUnits','MaskAxisCodes','MaskSpacing1_mm','MaskSpacing2_mm','MaskSpacing3_mm','MaskAffineRAS'});
geometry=read_eval_table(fullfile(p2,'Final_Reports','Final_Preprocessing_Inventory.csv'), ...
    {'CaseID','Split','Status','OriginalReferenceDimensions','OriginalReferenceAffineRAS'});
testRoot=fullfile(p2,'Final_Preprocessed_Data');
refRoot=fullfile(testRoot,'Test_References');
assert(isequal(sort(erase(string({dir(fullfile(refRoot,'*.mat')).name})',".mat")),sort(cases.CaseID)));
schema=sort(["CaseID","OriginalReferenceAffineRAS","OriginalReferenceMask","OriginalReferenceSize","Split"]);
refs=strings(height(cases),1);
metrics=cell(height(cases),1); slices=cell(height(cases),1); examples=cell(height(cases),1);
misses={};
deltaDice=0; deltaIoU=0; deltaRelation=0;
computeTimer=tic;
for k=1:height(cases)
    id=cases.CaseID(k);
    f=frozen(k,:);
    p=load(fullfile(inference,f.OriginalGridFile));
    q=load(fullfile(inference,f.ProcessedFile));
    prob=load(fullfile(inference,f.ProbabilityFile));
    v=load_processed_mri(string(fullfile(testRoot,'Test',id+".mat")));
    path=fullfile(refRoot,id+".mat");
    assert(isequal(sort(string({whos('-file',path).name})),schema));
    a=load(path,schema{:});
    R=a.OriginalReferenceMask; P=p.OriginalGridPrediction; A=a.OriginalReferenceAffineRAS;
    g=v.Geometry;
    tol=cfg.AffineAgreementTolerance;
    assert(all([a.CaseID p.CaseID q.CaseID prob.CaseID v.CaseID]==id) && a.Split=="test" && v.Split=="test");
    assert(islogical(R) && any(R,'all') && islogical(P) && ...
        isequal(size(P),size(R),a.OriginalReferenceSize,g.OriginalReferenceSize));
    dims=geometry(geometry.CaseID==id,:);
    native=metadata(metadata.CaseID==id,:);
    assert(height(native)==1 && height(dims)==1 && dims.Split=="test" && dims.Status=="verified" && ...
        isequal(sscanf(dims.OriginalReferenceDimensions,'%f')',size(R)));
    assert(all(isfinite(A),'all') && isequal(size(A),[4 4]) && isequal(A(4,:),[0 0 0 1]) && ...
        rcond(A(1:3,1:3))>1e-9);
    for expected={p.OriginalGridAffineRAS,g.OriginalReferenceAffineRAS,readAffine(dims.OriginalReferenceAffineRAS),readAffine(native.MaskAffineRAS)}
        assert(max(abs(A-expected{1}),[],'all')<tol,'Original affine mismatch for %s.',id);
    end
    spacing=vecnorm(A(1:3,1:3));
    assert(max(abs(spacing-native{1,{'MaskSpacing1_mm','MaskSpacing2_mm','MaskSpacing3_mm'}}))<tol && ...
        max(abs(spacing-g.OriginalReferenceSpacing_mm))<tol && all(spacing>0));
    orient=orientation(A);
    assert(orient==native.MaskAxisCodes);
    unit=native.MaskUnits;
    assert(unit=="Millimeter" || (unit=="Unknown" && ismember(id,["002010","002011"])));
    refs(k)=sprintf('%s | size %s | axis %s | spacing %s | source unit %s | %d original reference voxels | affine verified', ...
        id,mat2str(size(R)),orient,mat2str(spacing,7),unit,nnz(R));
    m=test_segmentation_metrics(P,R,A);
    % Independent index-set implementation on the entire 3D volume.
    ip=find(P); ir=find(R); intersectN=numel(intersect(ip,ir)); unionN=numel(union(ip,ir));
    d=2*intersectN/(numel(ip)+numel(ir)); j=intersectN/unionN;
    deltaDice=max(deltaDice,abs(m.Dice-d));
    deltaIoU=max(deltaIoU,abs(m.IoU-j));
    deltaRelation=max(deltaRelation,abs(m.Dice-2*m.IoU/(1+m.IoU)));
    assert(m.TP+m.FP+m.FN+m.TN==numel(R));
    metrics{k}=[table(id,unit,unit=="Unknown",abs(det(A(1:3,1:3)))/1000, ...
        'VariableNames',{'CaseID','SourceMaskUnits','MillimetreUnitsInferred','VoxelVolume_mL'}),struct2table(m)];

    n=cases.AxialSlices(k);
    Q=q.ProcessedPrediction; probability=prob.BladderProbability;
    assert(isequal(size(Q),size(probability),size(v.MRI),size(v.ValidFOV),[256 256 n]) && ...
        isequal(q.AxialSliceIndices,prob.AxialSliceIndices,1:n) && islogical(Q) && islogical(v.ValidFOV));
    assert(isequal(q.ProcessedAffineRAS,prob.ProcessedAffineRAS,g.ProcessedAffineRAS) && ...
        isa(probability,'single') && all(isfinite(probability) & probability>=0 & probability<=1,'all') && ...
        ~any(probability(~v.ValidFOV)) && isequal(Q,(probability>=cfg.Threshold)&v.ValidFOV));
    % Map a copy for secondary evaluation. R stays on its original grid.
    S=map_reference_mask(R,A,g.ProcessedSize,g.ProcessedAffineRAS) & v.ValidFOV;
    perRef=reshape(sum(S,[1 2]),[],1); perPred=reshape(sum(Q,[1 2]),[],1);
    pos=find(perRef>0); neg=find(perRef==0);
    assert(~isempty(pos));
    missed=pos(perPred(pos)==0); falsePos=neg(perPred(neg)>0);
    denominator=nnz(v.ValidFOV(:,:,neg));
    fpr=NaN;
    if denominator>0, fpr=sum(perPred(neg))/denominator; end
    slices{k}=table(id,n,numel(pos),numel(neg),numel(missed),numel(falsePos), ...
        sum(perPred(neg)),denominator,fpr,pos(1),pos(end), ...
        'VariableNames',{'CaseID','AxialSlices','PositiveSlices','NegativeSlices','MissedPositiveSlices', ...
        'NegativeSlicesWithFalsePositives','NegativeFalsePositivePixels','NegativeValidFOVPixels', ...
        'NegativeSliceFalsePositiveRate','FirstPositiveSlice','LastPositiveSlice'});
    area=norm(cross(g.ProcessedAffineRAS(1:3,1),g.ProcessedAffineRAS(1:3,2)));
    for z=reshape(missed,1,[])
        [xs,ys]=find(S(:,:,z));
        physical=g.ProcessedAffineRAS*[mean(xs)-1;mean(ys)-1;z-1;1];
        probabilitySlice=probability(:,:,z);
        misses{end+1,1}=table(id,z,perRef(z),perRef(z)*area, ...
            max(probabilitySlice(v.ValidFOV(:,:,z))),max(probabilitySlice(S(:,:,z))), ...
            pos(1),pos(end),z-pos(1),pos(end)-z,min(z-pos(1),pos(end)-z), ...
            100*perRef(z)/median(perRef(pos)),1+nnz(perRef(pos)<perRef(z)),physical(1),physical(2),physical(3), ...
            'VariableNames',{'CaseID','AxialSlice','ReferencePixels','ReferenceArea_mm2','MaxBladderProbabilityValidFOV', ...
            'MaxProbabilityInReference','FirstPositiveSlice','LastPositiveSlice','SlicesFromFirst','SlicesFromLast', ...
            'SlicesFromNearestEnd','PercentOfPatientMedianPositiveArea','AreaRankAmongPositiveSlices','CentroidR_mm','CentroidA_mm','CentroidS_mm'}); %#ok<AGROW>
    end
    examples{k}=struct('MRI',v.MRI,'Q',Q,'S',S,'P',P,'R',R,'A',A,'Spacing',g.ProcessedSpacing_mm, ...
        'Positive',pos,'FalsePositive',falsePos,'Missed',missed);
end
metricSeconds=toc(computeTimer);
assert(max([deltaDice,deltaIoU,deltaRelation])<1e-12);
M=vertcat(metrics{:}); S=vertcat(slices{:}); missedTable=vertcat(misses{:});
assert(height(M)==10 && sum(S.AxialSlices)==372);
writeText(fullfile(out,'Test_Reference_Verification.txt'),strjoin([ ...
    "Phase 5A checksum and split gate passed before reference masks were loaded."; ...
    "Observed MAT schema: CaseID, Split, OriginalReferenceMask (logical), OriginalReferenceSize, OriginalReferenceAffineRAS."; ...
    "Phase 2 had already exported bladder label 1 as binary. No original reference was altered for primary evaluation."; ...
    refs; "For 002010 and 002011 the source mask header unit is unknown. The recorded spacing falls in the source protocol's millimetre ranges and inherits the Phase 2 mm convention. Their physical area, distance and volume are conditional on that convention."],newline));
writetable(M,fullfile(out,'UNet_Test_Patient_Metrics.csv'));
writetable(S,fullfile(out,'UNet_Test_Slice_Error_Analysis.csv'));
if ~isempty(missedTable), writetable(missedTable,fullfile(out,'UNet_Test_Missed_Positive_Slices.csv')); end
numeric=M(:,vartype('numeric'));
summary=metricSummary(numeric);
writetable(summary,fullfile(out,'UNet_Test_Statistical_Summary.csv'));
timing=read_eval_table(fullfile(inference,'Test_Inference_Timing.csv'));
assert(isequal(timing.CaseID,M.CaseID) && sum(timing.AxialSlices)==372);
writeTiming(out,timing);
timer=tic;
make_test_evaluation_figures(out,M,examples,missedTable);
figureSeconds=toc(timer);
[afterFrozen,afterCases,after]=verify_frozen_test_inputs(inference,assignment);
assert(isequal(before,after) && isequal(frozen,afterFrozen) && isequal(cases,afterCases));
evalSeconds=toc(totalTimer);
write_test_evaluation_report(out,inference,M,S,missedTable,summary,timing,metricSeconds,figureSeconds,evalSeconds);
writeText(fullfile(out,'Evaluation_Output_Verification.txt'),sprintf( ...
    ['Pre- and post-evaluation SHA-256 checks matched all 30 prediction files, the model, both inference configurations, split, prediction manifest and timing CSV.\n' ...
    'Ten unique patients and all 372 axial slices were included. Six synthetic cases and both-empty conventions passed.\n' ...
    'Independent set-based verification: maximum Dice difference %.12g, IoU difference %.12g, Dice-IoU identity residual %.12g.\n' ...
    'All native predictions and references are aligned within affine tolerance 1e-8. Physical units for 002010 and 002011 follow the documented mm convention.\n' ...
    'No retraining, prediction regeneration, threshold tuning or anatomical post-processing.\n'],deltaDice,deltaIoU,deltaRelation));
fprintf('Verified evaluation | %d patients | Dice %.6f +/- %.6f | IoU %.6f +/- %.6f\n', ...
    height(M),mean(M.Dice),std(M.Dice),mean(M.IoU),std(M.IoU));
end

function A=readAffine(s)
A=reshape(sscanf(s,'%f'),4,4)';
end

function code=orientation(A)
u=A(1:3,1:3)./vecnorm(A(1:3,1:3));
orders=perms(1:3);
scores=zeros(6,1);
for k=1:6, scores(k)=sum(abs(diag(u(:,orders(k,:))))); end
[~,j]=max(scores); order=orders(j,:);
pos='RAS'; neg='LPI'; s='   ';
for k=1:3
    if u(k,order(k))>0, s(order(k))=pos(k); else, s(order(k))=neg(k); end
end
code=string(s);
end

function t=metricSummary(M)
keys=string(M.Properties.VariableNames)';
n=height(M);
a=M{:,:};
valid=sum(isfinite(a),1)';
assert(all(valid<=n));
a(~isfinite(a))=NaN;
t=table(keys,valid,mean(a,1,'omitnan')',std(a,0,1,'omitnan')',median(a,1,'omitnan')', ...
    min(a,[],1,'omitnan')',max(a,[],1,'omitnan')','VariableNames',{'Metric','ValidPatients','Mean','SampleSD','Median','Minimum','Maximum'});
end

function writeTiming(out,T)
A=T(:,{'CaseID','AxialSlices','NetworkInference_s','Pipeline_s'});
A.Statistic=repmat("Patient",height(A),1);
x=A{:,2:4};
new=table(repmat("",3,1),[sum(x(:,1));NaN;NaN], ...
    [sum(x(:,2));mean(x(:,2));std(x(:,2))],[sum(x(:,3));mean(x(:,3));std(x(:,3))], ...
    ["Total";"Mean";"SampleSD"],'VariableNames',A.Properties.VariableNames);
writetable([A;new],fullfile(out,'UNet_Test_Processing_Time_Summary.csv'));
end

function writeText(path,content)
f=fopen(path,'wt','n','UTF-8'); assert(f>=0);
clean=onCleanup(@() fclose(f));
fprintf(f,'%s\n',content);
end
