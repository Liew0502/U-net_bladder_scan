function evaluate_chanvese_reproduction()
[out,a,source,p2,infer]=chanvese_context();
meta=jsondecode(fileread(fullfile(out,'ChanVese_Run_Metadata.json')));
[U,~,stamp]=verify_frozen_test_inputs(infer,a);
check=string(fieldnames(stamp));
for name=check', assert(strcmp(stamp.(name),meta.InferenceStamp.(name))); end
savedPath=fullfile(source,'chanvese_test_predictions.mat');
original=load(savedPath);
assert(isequal(sort(string(fieldnames(original))),["ids";"pBest";"predOrig"]));
old=readLegacy(fullfile(source,'chanvese_test_metrics.csv'));
oldInitial=readLegacy(fullfile(source,'initial_mask_only_test_metrics.csv'));
assert(isequal(sort(string(old.Case)),sort(original.ids.Test(:))) && ...
    isequal(sort(string(oldInitial.Case)),sort(original.ids.Test(:))));
units=read_eval_table(fullfile(a,'Phase_1','Dataset_Inventory.csv'),{'CaseID','MaskUnits'});
stageNames=["Initial","RawContour","Postprocessed"];
root=fullfile(p2,'Final_Preprocessed_Data');
stageRows=cell(20,3); origRows=cell(10,1); compareRows=cell(10,1); valRows=cell(10,1);
primary=cell(10,1); stageData=cell(10,1); refData=cell(10,1);
k=0;
for subset=["Validation","Test"]
    names=original.ids.(subset);
    for j=1:numel(names)
        id=names(j); k=k+1;
        pred=load(fullfile(out,'Reproduced_Masks',subset,id+".mat"));
        v=load_processed_mri(string(fullfile(root,subset,id+".mat")),subset=="Validation");
        g=v.Geometry;
        if subset=="Validation"
            ref=load(fullfile(a,'Phase_4B_Refinement','Validation_References',id+".mat"));
            processedRef=v.ReferenceMask;
        else
            ref=load(fullfile(root,'Test_References',id+".mat"));
            assert(ref.Split=="test");
            processedRef=map_reference_mask(ref.OriginalReferenceMask,ref.OriginalReferenceAffineRAS, ...
                g.ProcessedSize,g.ProcessedAffineRAS)&v.ValidFOV;
        end
        R=ref.OriginalReferenceMask; A=ref.OriginalReferenceAffineRAS;
        u=units.MaskUnits(units.CaseID==id);
        assert(pred.CaseID==id && ref.CaseID==id && v.CaseID==id && pred.Subset==subset && ...
            isequal(pred.Stage,stageNames) && isequal(pred.Geometry,g) && ...
            isequal(pred.ValidFOV,v.ValidFOV) && islogical(R) && any(R,'all') && ...
            isequal(size(R),g.OriginalReferenceSize) && all(isfinite(A),'all') && ...
            max(abs(A-g.OriginalReferenceAffineRAS),[],'all')<1e-8);
        for s=1:3
            Q=pred.OriginalGridMasks{s};
            q=pred.ProcessedMasks{s};
            assert(isequal(size(Q),size(R)) && islogical(q) && ~any(q & ~v.ValidFOV,'all'));
            m=test_segmentation_metrics(Q,R,A);
            d=gridOverlap(q,processedRef);
            stageRows{k,s}=[table(id,subset,stageNames(s),u,d(1),d(2),'VariableNames', ...
                {'CaseID','Subset','Stage','ReferenceHeaderUnits','ProcessedGridDice','ProcessedGridIoU'}),struct2table(m)];
        end
        if subset=="Validation"
            legacy=gridOverlap(pred.legacyFinalProcessed,processedRef);
            valRows{j}=[stageRows{k,3} table(legacy(1),legacy(2),'VariableNames',{'LegacyProcessedDice','LegacyProcessedIoU'})];
        else
            oldMask=original.predOrig{j};
            assert(islogical(oldMask) && isequal(size(oldMask),size(R)));
            m=test_segmentation_metrics(oldMask,R,A);
            origRows{j}=[table(id,u,'VariableNames',{'CaseID','ReferenceHeaderUnits'}),struct2table(m)];
            legacy=old(old.Case==id,:);
            assert(height(legacy)==1);
            delta=[m.Dice-legacy.Dice,m.IoU-legacy.IoU,m.Precision-legacy.Precision, ...
                m.Sensitivity-legacy.Recall,m.RelativeVolumeError_pct-legacy.VolErrPct, ...
                nnz(R)-legacy.GTvoxels];
            discord=nnz(xor(oldMask,pred.OriginalGridMasks{3}));
            q=gridOverlap(pred.OriginalGridMasks{3},oldMask);
            r1=oldInitial(oldInitial.Case==id,:);
            compareRows{j}=table(id,nnz(oldMask),nnz(pred.OriginalGridMasks{3}),discord,discord==0,q(1), ...
                m.Dice,stageRows{k,3}.Dice,delta(1),delta(2),max(abs(delta)),r1.Dice,stageRows{k,1}.Dice, ...
                'VariableNames',{'CaseID','SuppliedForeground','ReproducedForeground','DifferentVoxels','ExactMatch', ...
                'BetweenMasksDice','SuppliedDice','ReproducedDice','SuppliedMinusCSV_Dice','SuppliedMinusCSV_IoU', ...
                'MaximumAbsDiscrepancyWithOriginalMetricsCSV','HistoricalInitialDice','ReproducedInitialDice'});
            primary{j}=oldMask; stageData{j}=pred; refData{j}=R;
        end
    end
end
V=vertcat(valRows{:}); O=vertcat(origRows{:}); D=vertcat(compareRows{:});
writetable(O,fullfile(out,'ChanVese_Verified_Test_Metrics.csv'));
writetable(D,fullfile(out,'ChanVese_Test_Reproduction_Differences.csv'));
dest=["Initial_Mask","Raw_Contour","Postprocessed"];
T=cell(1,3);
for s=1:3
    T{s}=vertcat(stageRows{:,s});
    writetable(T{s},fullfile(out,"ChanVese_"+dest(s)+"_Metrics.csv"));
end
ValAll=vertcat(T{:});
ValAll=ValAll(ValAll.Subset=="Validation",:);
ValAll.LegacyProcessedDice=nan(height(ValAll),1);
ValAll.LegacyProcessedIoU=nan(height(ValAll),1);
[ok,index]=ismember(ValAll.CaseID,V.CaseID); assert(all(ok));
final=ValAll.Stage=="Postprocessed";
ValAll.LegacyProcessedDice(final)=V.LegacyProcessedDice(index(final));
ValAll.LegacyProcessedIoU(final)=V.LegacyProcessedIoU(index(final));
writetable(ValAll,fullfile(out,'ChanVese_Validation_Metrics.csv'));
B=summarizeStages(T);
writetable(B,fullfile(out,'ChanVese_Ablation_Summary.csv'));
phase7_write_text(fullfile(out,'ChanVese_Validation_Reproduction_Report.txt'),sprintf( ...
    ['Complete validation set, saved MRI-only clicks. Developer-reported processed-grid Dice 0.818 (rounded).\n' ...
    'Reproduced legacy processed-grid Dice %.9f ± %.9f. Difference from reported 0.818: %+.9f.\n' ...
    'Reproduced valid-FOV processed-grid Dice %.9f ± %.9f.\n' ...
    'Reproduced original-grid Dice %.9f ± %.9f. The primary comparison uses only original-grid scoring.\n' ...
    'Legacy processed-grid scoring used the raw postprocessing result, before the export support mask. The authoritative validation references were used only after predictions were saved.'], ...
    mean(V.LegacyProcessedDice),std(V.LegacyProcessedDice),mean(V.LegacyProcessedDice)-.818, ...
    mean(V.ProcessedGridDice),std(V.ProcessedGridDice),mean(V.Dice),std(V.Dice)));
leaks=read_eval_table(fullfile(out,'ChanVese_Valid_FOV_Audit.csv'));
assert(height(leaks)==20 && all(leaks.RawContourOutsideAfterFOV==0 & leaks.AnySavedStageOutsideFOV==0));
for k=1:height(D), assert(D.MaximumAbsDiscrepancyWithOriginalMetricsCSV(k)<1e-10); end
figures_chanvese_comparison(out,a,infer,U,original.ids.Test,stageData,refData,primary,O,T);
runtime_report(out,meta);
verifyHash=read_eval_table(fullfile(out,'ChanVese_Original_Artifact_Checksums.csv'));
for k=1:height(verifyHash)
    assert(strcmp(refinement_file_sha(fullfile(source,verifyHash.Filename(k))),verifyHash.SHA256(k)));
end
[Uafter,~,after]=verify_frozen_test_inputs(infer,a);
assert(isequal(U,Uafter) && isequal(stamp,after));
test=cellfun(@(t) mean(t.Dice(t.Subset=="Test")),T);
val=cellfun(@(t) mean(t.Dice(t.Subset=="Validation")),T);
phase7_write_text(fullfile(out,'ChanVese_Reproduction_Report.txt'),sprintf( ...
    ['Supplied final test predictions are the primary Chan–Vese result, with unchanged source hashes.\n' ...
    'Supplied original-grid Dice %.9f ± %.9f, IoU %.9f ± %.9f, n=10. Maximum absolute difference against teammate CSV %.3g over all provided metrics.\n' ...
    'Reproduced final originals exactly match %d/10 supplied masks. Total voxel disagreements %d; largest per case %d. See disagreement CSV.\n' ...
    'Mean reproduced test Dice (initial, raw, final): %.9f, %.9f, %.9f. Evolution change %+.9f; postprocessing change %+.9f.\n' ...
    'Mean reproduced validation Dice (initial, raw, final): %.9f, %.9f, %.9f. Evolution change %+.9f; postprocessing change %+.9f.\n' ...
    'Outside ValidFOV voxel totals before canonical export: initial %d, inserted contour %d, raw after FOV %d, final legacy cleanup %d. Saved processed stages all zero outside support.\n' ...
    'Supplied MAT contains IDs, parameters and masks only. Its output affine cannot be checked directly. All current grids and benchmark repeats passed checks.\n' ...
    'Reference header units for 002010 and 002011 are unspecified; physical measurements inherit the Phase 2 millimetre convention.\n' ...
    'All 30 frozen U-Net outputs and provenance hashes matched before and after. No Phase 7B paired test was run.'], ...
    mean(O.Dice),std(O.Dice),mean(O.IoU),std(O.IoU),max(D.MaximumAbsDiscrepancyWithOriginalMetricsCSV), ...
    nnz(D.ExactMatch),sum(D.DifferentVoxels),max(D.DifferentVoxels),test(1),test(2),test(3),test(2)-test(1),test(3)-test(2), ...
    val(1),val(2),val(3),val(2)-val(1),val(3)-val(2),sum(leaks.InitializationOutsideBeforeExport), ...
    sum(leaks.ContourOutsideBeforeFOV),sum(leaks.RawContourOutsideAfterFOV),sum(leaks.PostprocessedOutsideBeforeExport)));
fprintf('Primary verified Dice %.9f, IoU %.9f | reproduced exact %d/10 | Test stages %.6f %.6f %.6f\n', ...
    mean(O.Dice),mean(O.IoU),nnz(D.ExactMatch),test);
end

function tableOut=readLegacy(path)
o=detectImportOptions(path,'Delimiter',',','TextType','string');
tableOut=readtable(path,setvartype(o,'Case','string'));
end

function d=gridOverlap(q,r)
hit=nnz(q&r); d=[2*hit/(nnz(q)+nnz(r)) hit/nnz(q|r)];
end

function B=summarizeStages(T)
B=table();
for subset=["Validation","Test"]
    for k=1:5
        if k<=3
            S=T{k}(T{k}.Subset==subset,:);
            label=S.Stage(1); data=S(:,vartype('numeric'));
        else
            start=T{k-3}(T{k-3}.Subset==subset,:);
            stop=T{k-2}(T{k-2}.Subset==subset,:);
            assert(isequal(start.CaseID,stop.CaseID));
            cols=["Dice","IoU","Sensitivity","Precision","HD95_mm"];
            data=array2table(stop{:,cols}-start{:,cols},'VariableNames',cellstr(cols));
            labels=["Raw minus Initial","Postprocessed minus Raw"]; label=labels(k-3);
        end
        for measure=string(data.Properties.VariableNames)
            x=data.(measure); x=x(isfinite(x));
            if isempty(x), numbers=nan(1,5);
            else, numbers=[mean(x),std(x),median(x),min(x),max(x)]; end
            B=[B;table(subset,label,measure,numel(x),numbers(1),numbers(2),numbers(3),numbers(4),numbers(5), ...
                'VariableNames',{'Subset','StageOrChange','Metric','ValidPatients','Mean','SampleSD','Median','Minimum','Maximum'})]; %#ok<AGROW>
        end
    end
end
end
