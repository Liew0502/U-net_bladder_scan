function audit_chanvese_archive()
[out,a,source]=chanvese_context();
archive=fullfile(out,'Supplied_Archive');
paths=dir(fullfile(archive,'**','*'));
rows=cell(0,1);
for f=reshape(paths,1,[])
    if f.isdir, continue; end
    path=fullfile(f.folder,f.name);
    rel=replace(extractAfter(string(path),strlength(string(archive))+1),string(filesep),"/");
    fields="";
    if endsWith(rel,".mat")
        w=whos('-file',path);
        fields=strjoin(string({w.name}),"|");
    end
    kind="Supplementary screenshot";
    if contains(rel,"/CODE/"), kind="MATLAB source";
    elseif contains(rel,"parameter_sweep"), kind="Historical training sweep";
    elseif contains(rel,"_metrics.csv"), kind="Historical evaluation";
    elseif endsWith(rel,".mat"), kind="Saved experimental input or output";
    elseif contains(rel,"/RESULTS/") && endsWith(rel,".png"), kind="Historical result figure";
    elseif endsWith(rel,"summary.txt"), kind="Historical summary";
    end
    rows{end+1}=inventoryRow(rel,kind,f.bytes,string(refinement_file_sha(path)),fields,"Supplied", ...
        "Extracted without modification"); %#ok<AGROW>
end
zip=fullfile(a,'CHAN-VESE-20261213T062716Z-1-001.zip');
z=dir(zip);
rows{end+1}=inventoryRow(string(z.name),"Source ZIP",z.bytes,string(refinement_file_sha(zip)),"","Supplied","Original archive");
missing=["Historical shared MRI and geometry volumes","Historical preprocessing export and file checksums", ...
    "Historical per-patient validation predictions and scores","Original elapsed or manual interaction timing logs", ...
    "Historical initial-only test masks","Historical unprocessed contour masks","Affines embedded in original test predictions"];
for item=missing
    rows{end+1}=inventoryRow(item,"Provenance or artifact",NaN,"","","Missing", ...
        "Absent in supplied archive"); %#ok<AGROW>
end
T=vertcat(rows{:}); writetable(T,fullfile(out,'ChanVese_File_Inventory.csv'));

rounds=["first","second","third"];
reported=[.769 .726 .761;.808 .776 .789;.815 .803 .818];
history=table();
params=load(fullfile(source,'chanvese_frozen_params.mat'),'pBest');
for k=1:3
    name="parameter_sweep_train_"+rounds(k)+".csv";
    S=readtable(fullfile(source,name));
    assert(size(unique(S{:,1:3},'rows'),1)==height(S));
    [~,rank]=sort(S.meanDice,'descend'); shortlist=rank(1:3);
    assert(numel(unique(S.meanDice(shortlist)))==3 && S.meanDice(rank(3))>S.meanDice(rank(4)));
    r=zeros(height(S),1); r(rank)=1:height(S);
    history=[history;createRows(k,"TrainingSweep",S{:,1:3},r,S.meanDice,name,"Saved training CSV")]; %#ok<AGROW>
    history=[history;createRows(k,"ValidationShortlist",S{shortlist,1:3},(1:3)',reported(k,:)',name, ...
        "Developer-reported scores; parameter mapping reconstructed from descending training rank in Section 6")]; %#ok<AGROW>
    if k==3
        P=load(fullfile(source,'sweep_progress.mat'));
        D=readtable(fullfile(source,'parameter_sweep_train.csv'));
        p=params.pBest;
        assert(isequal(S,D) && P.kDone==height(S) && isequal(P.combos,S{:,1:3}) && ...
            max(abs(P.scoreTrain-S.meanDice))<1e-12 && isequal(S{shortlist(3),1:3},[p.iter p.smooth p.bias]));
    end
end
writetable(history,fullfile(out,'ChanVese_Optimization_History.csv'));
f=figure('Visible','off','Color','w','Position',[50 50 920 535]);
ax=axes(f); b=bar(ax,reported,'grouped'); hold(ax,'on');
plot(ax,b(3).XEndPoints(3),reported(3,3),'kp','MarkerSize',13,'LineWidth',1.1);
xticks(ax,1:3); xticklabels(ax,["Round 1","Round 2","Round 3"]);
ylim(ax,[0 1]); ylabel(ax,'Processed-grid validation Dice'); grid(ax,'on');
legend(ax,b,{'Candidate 1','Candidate 2','Candidate 3'},'Location','southoutside','Orientation','horizontal');
title(ax,'Historical Chan–Vese validation shortlist');
subtitle(ax,'Developer-reported scores | Star marks the selected 25 iterations, smooth 0, bias −0.2');
exportgraphics(f,fullfile(out,'ChanVese_Validation_Optimization.png'),'Resolution',300); close(f);

phase7_write_text(fullfile(out,'ChanVese_Developer_Clarifications.txt'),join([ ...
    "Developer-confirmed: seeds were selected by inspecting MRI and previewing the initial mask, without viewing test annotations.", ...
    "The source picker accepts MRI, FOV and training location prior; its code agrees with the account. The original interactive session was not independently observed.", ...
    "Developer-confirmed: bladder_chanvese_oneclick.m was used in all three rounds, with Section 6 grids edited manually.", ...
    "Historical validation Dice in candidate order: round 1 = 0.769, 0.726, 0.761; round 2 = 0.808, 0.776, 0.789; round 3 = 0.815, 0.803, 0.818. These were Command Window values provided by the developer.", ...
    "Developer-confirmed: same shared Phase 2 preprocessing. The archive has no historical MRI input files for a byte comparison.", ...
    "Developer-estimated: 1–5 s computational processing per volume and about 15 min for seed selection across 50 scans (~18 s per patient). No controlled operator times were recorded."],newline));
phase7_write_text(fullfile(out,'ChanVese_Implementation_Audit.txt'),join([ ...
    "Main implementation: CODE/bladder_chanvese_oneclick.m. Section 4 builds a two-dimensional prior from axial projections of all 30 training masks and dilates the >0.05 ROI by five pixels.", ...
    "Section 5 uses an MRI-only seed picker with preview confirmation. The implementation combines replicated-padding 3D Gaussian smoothing [1 1 0.5], a 7-by-7 local median, intensity band 0.08, the prior and FOV.", ...
    "Initialization uses per-slice disc opening radius 2, seed-connected selection, hole filling, constrained propagation, and final disc erosion radius 2 with fallback. Propagation rejects regions under 30 px or above max(1.5× previous area, previous area+300).", ...
    "The contour is evolved in a clipped 3D ROI with [20 20 3] margins after Gaussian [1 1 0.5] smoothing. The frozen configuration specifies 25 iterations, smooth 0 and contraction bias −0.2.", ...
    "Original cleanup: fill holes, sphere opening radius 1, sphere closing radius 2, largest 26-connected component, fill holes. Raw contour masks are FOV-masked before cleanup. Reproduction records any cleanup expansion before export masking.", ...
    "Original dependencies: MATLAB R2024b Image Processing Toolbox and Statistics and Machine Learning Toolbox; authoritative Phase 2 load_processed_mri, reconstruct_axial_masks, restore_reference_grid and map_reference_mask. Interactive previews also use extract_axial_slice and plotting helpers.", ...
    "CODE/make_test_references.m is a separate reference-building helper, not required for or executed during reproduction. The original evaluation/visualization helpers are local functions in the main script.", ...
    "Historical sweep grids: round 1 36 settings, iterations 100/200/300; round 2 16 settings, 25/50/75/100; round 3 16 settings, 10/15/25/35. Full smoothness/bias combinations are in the history CSV.", ...
    "The current default full grid agrees with round 1. The developer manually changed Section 6 between rounds; round 3 CSV exactly matches the generic CSV and all 16 completed entries in sweep_progress.mat.", ...
    "Historical candidate-to-parameter mapping follows the main code's descending training Dice sort, with no tie for any shortlist. Validation scores are developer-reported; no historical validation log is supplied.", ...
    "The final selected setting is third-ranked on round 3 training Dice and agrees with the reported highest validation score (0.818) and both frozen MAT structures.", ...
    "Historical code checks membership globally, while the reproduction verifies exact per-subset membership. Historical input images, affine metadata for original predictions, intermediate test masks, independent validation logs and operator timing are absent.", ...
    "The original saved postprocessed test masks are primary. Reproduction is a supplementary frozen-stage ablation, with no new clicks, no tuning and no test-driven corrections."],newline));
end

function r=inventoryRow(path,role,bytes,sha,fields,status,note)
r=table(path,role,bytes,sha,fields,status,note,'VariableNames', ...
    {'ArchivePathOrArtifact','Role','Bytes','SHA256','MATVariables','Status','Note'});
end

function T=createRows(index,stage,parameters,rank,score,name,evidence)
n=numel(score); selected=index==3 & stage=="ValidationShortlist" & rank==3;
T=table(repmat(index,n,1),repmat(stage,n,1),rank,parameters(:,1),parameters(:,2),parameters(:,3), ...
    score,selected,repmat(name,n,1),repmat(evidence,n,1),'VariableNames', ...
    {'Round','ScoreType','TrainingRankOrCandidate','Iterations','SmoothFactor','ContractionBias','Dice','Selected','GridSource','Evidence'});
end
