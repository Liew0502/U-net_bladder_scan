function phase4_reports(out,figures,H,P,D,run,cfg,loss)
% Summarize development performance and numerical behavior after verification.
[~,b]=max(H.MeanDice);
best=H(b,:); last=H(end,:);
bestFPR=sum(P.NegativeFalsePixels)/sum(P.NegativeValidPixels);
trainingTime=sum(H.TrainingSeconds);
regularStop=startsWith(run.Outcome,'Early stopping') || startsWith(run.Outcome,'Maximum of');
plotPerformance(H,run.StartEpoch,figures);
A=readtable(fullfile(out,'Activation_Ranges.csv'),'TextType','string','Delimiter',',');
applied=D(D.Status=="applied",:);
plotMonitoring(H,D,A,run.StartEpoch,figures);

f=fopen(fullfile(out,'Full_Training_Report.txt'),'wt','n','UTF-8');
assert(f>=0); closeReport=onCleanup(@() fclose(f));
fprintf(f,'KIB4027 | PHASE 4 FULL U-NET TRAINING AND VALIDATION\n\n');
if cfg.Resumed
    fprintf(f,'Resumed Experiment B seed 42 from the verified epoch-10 network and Adam state. The Phase 4 extension began at epoch %d.\n',run.StartEpoch);
else
    fprintf(f,'Started a fresh Experiment B run with seed 42 because essential continuation state was unavailable.\n');
end
fprintf(f,'Completed %d total epochs. Applied %d Adam updates.\nStopping reason: %s\n', ...
    run.CompletedEpochs,run.AppliedUpdates,run.Outcome);
fprintf(f,'Training-only time %.1f seconds in total, including %.1f seconds in this phase.\n', ...
    trainingTime,sum(H.TrainingSeconds(H.Epoch>=run.StartEpoch)));
if run.AppliedUpdates>268*run.CompletedEpochs
    fprintf(f,'The epoch training sum covers completed epochs. The Phase 4 wall time includes the interrupted epoch.\n');
end
fprintf(f,'Monitored run wall time %.1f seconds including the earlier pilot, of which %.1f seconds elapsed in the Phase 4 training loop. Checkpoint verification and final analysis are outside this timing.\n\n', ...
    run.TotalWallSeconds,run.Phase4WallSeconds);
writeEpoch(f,'Best checkpoint',best);
writeEpoch(f,'Latest completed epoch',last);
fprintf(f,'Independent best-checkpoint inference reproduced every saved binary mask exactly on the processed and native grids, all ten patient metrics and common validation loss %.8g.\n',loss);
fprintf(f,'Best-checkpoint bladder-negative slice rate %.5f%% (%d false-positive pixels / %d valid pixels across %d negative slices). %d negative slices contained a false positive.\n\n', ...
    100*bestFPR,sum(P.NegativeFalsePixels),sum(P.NegativeValidPixels),sum(P.NegativeSlices),sum(P.NegativeSlicesWithFalsePositive));

fprintf(f,'VALIDATION CASES\n');
fprintf(f,'Patient Dice ranged from %.5f to %.5f (median %.5f). Patient IoU ranged from %.5f to %.5f (median %.5f).\n', ...
    min(P.Dice),max(P.Dice),median(P.Dice),min(P.IoU),max(P.IoU),median(P.IoU));
fprintf(f,'Native signed volume error (predicted minus reference) ranged from %+.3f to %+.3f mL. Median absolute error %.3f mL.\n', ...
    min(P.VolumeError_mL),max(P.VolumeError_mL),median(abs(P.VolumeError_mL)));
fprintf(f,'Across %d reference-positive axial slices, %d had an empty thresholded prediction.\n',sum(P.PositiveSlices),sum(P.MissedPositiveSlices));
fprintf(f,'Exact native 6-connected boundary voxel overlap Dice ranged from %.5f to %.5f. This exact-voxel statistic is spacing dependent and accompanies the volumetric metrics.\n', ...
    min(P.ExactBoundaryDice),max(P.ExactBoundaryDice));
fprintf(f,'The overlay shows the largest disagreement on a positive slice and the largest prediction on a negative slice for each representative case.\n');
for role=["Worst","Typical","Best"]
    q=P(P.RepresentativeRole==role,:);
    fprintf(f,'%s case %s | Dice %.5f, IoU %.5f, exact boundary Dice %.5f | predicted %.2f mL, reference %.2f mL | false-positive native voxels %d, missed native voxels %d | missed positive slices %d | negative slices with false positives %d.\n', ...
        role,q.CaseID,q.Dice,q.IoU,q.ExactBoundaryDice,q.PredictedVolume_mL,q.ReferenceVolume_mL, ...
        q.FalsePositiveVoxels,q.FalseNegativeVoxels,q.MissedPositiveSlices,q.NegativeSlicesWithFalsePositive);
end
fprintf(f,'\nThe primary baseline uses the fixed 0.5 threshold with valid-FOV masking and shared native-grid restoration. No anatomical post-processing was used.\n');
if sum(P.NegativeSlicesWithFalsePositive)>0
    fprintf(f,'Residual false positives on negative slices provide evidence for an optional separate validation-only component-filtering experiment. Evaluate any removal against missed bladder voxels, preserved volume and patient Dice before considering adoption.\n');
end
if regularStop
    fprintf(f,'The selected checkpoint is ready for a separately authorized independent evaluation at the frozen threshold. Phase 4 used only training and validation data.\n');
else
    fprintf(f,'The selected checkpoint passed independent validation reproduction and is available as the frozen fallback candidate. The attempted extension did not demonstrate long-run stability. Review the numerical report before authorizing Phase 5.\n');
end
fprintf(f,'Architecture, preprocessing, optimizer settings, loss, augmentation and case allocation followed the selected configuration. The continuation audit records random-state and precision details.\n');
clear closeReport

f=fopen(fullfile(out,'Training_Stability_Report.txt'),'wt','n','UTF-8');
assert(f>=0); closeStability=onCleanup(@() fclose(f));
fprintf(f,'KIB4027 | PHASE 4 NUMERICAL MONITORING\n\n');
fprintf(f,'Outcome: %s\n',run.Outcome);
fprintf(f,'Applied updates in this phase %d, flagged attempted updates %d.\n',height(applied),nnz(D.Status~="applied"));
fprintf(f,'Finite losses, logits and raw gradients were required before Adam. Finite parameter and moment magnitudes were required before accepting candidate updates. The applied gradient L2 cap was %.1f.\n',cfg.Cap);
fprintf(f,'First crossings of raw norm %s captured pre-update model, optimizer, augmented batch and RNG. Feature inspection values at or above %.0f captured snapshots.\n', ...
    mat2str(cfg.SnapshotLevels),cfg.ActivationWatchLevel);
fprintf(f,'The run stops on nonfinite checks, three raw norms at or above %.0f within a 20-batch window in one epoch, or consecutive high feature inspections with a raw norm at or above %.0f on the second inspection.\n', ...
    cfg.SustainedGradientLevel,cfg.SnapshotLevels(1));
if ~isempty(applied)
    g=applied.RawGradientNorm;
    q=prctile(g,[50 95 99]);
    fprintf(f,'Raw gradient median %.6g, P95 %.6g, P99 %.6g, maximum %.6g. Clipped %.3f%%. Maximum applied norm %.8g.\n', ...
        q,max(g),100*mean(applied.ClipFactor<1),max(applied.PostClipNorm));
    fprintf(f,'Maximum absolute training logit %.6g, parameter %.6g, first Adam moment %.6g, second Adam moment %.6g.\n', ...
        max(applied.MaxAbsLogit),max(applied.PostParameterMax),max(applied.PostFirstMomentMax),max(applied.PostSecondMomentMax));
    fprintf(f,'Feature inspection rows %d across %d updates. Maximum inspected activation magnitude %.6g.\n', ...
        height(A),numel(unique(A.Update)),max(A.MaxAbs));
    fprintf(f,'Phase 3E B seed 42 had a maximum raw gradient norm of %.6g in epochs 1–10.\n', ...
        max(H.GradientMax(H.Epoch<=10)));
    fprintf(f,'Phase 4 raw gradient count at or above 1e3 / 1e6 / 1e9: %d / %d / %d.\n', ...
        nnz(g>=1e3),nnz(g>=1e6),nnz(g>=1e9));
    for k=1:2
        if k==1
            group="All-negative"; select=applied.ReferencePixels==0;
        else
            group="Foreground-containing"; select=applied.ReferencePixels>0;
        end
        x=applied(select,:);
        if isempty(x), continue; end
        q=prctile(x.RawGradientNorm,[50 95 99]);
        fprintf(f,'%s | %d batches | gradient median/P95/P99 %.6g / %.6g / %.6g | maximum %.6g | clipped %.3f%% | mean Dice term %.6g | mean CE %.6g | mean objective %.6g.\n', ...
            group,height(x),q,max(x.RawGradientNorm),100*mean(x.ClipFactor<1),mean(x.DiceLoss),mean(x.CELoss),mean(x.TotalLoss));
    end
    empty=applied.ReferencePixels==0;
    expected=0.5*(applied.DiceLoss+applied.CELoss);
    expected(empty)=applied.CELoss(empty);
    % The recorded objective and its two terms were formed separately in FP32.
    assert(all(abs(applied.TotalLoss-expected)<=double(eps('single'))*max(1,abs(expected))));
    fprintf(f,'Verified the conditional objective from every applied Phase 4 update.\n');
end
if regularStop
    assert(all(D.Status=="applied"));
    fprintf(f,'The run reached its normal stopping condition with no rejected updates and no sustained numerical deterioration under these monitoring criteria.\n');
else
    bad=D(D.Status~="applied",:);
    for k=1:height(bad)
        fprintf(f,'Rejected epoch %d batch %d (update %d) before applying Adam. It contained %d valid reference bladder pixels. Raw norm %.8g, max absolute logit %.8g, Dice term %.8g, CE %.8g. Parameter peak before the update %.8g.\n', ...
            bad.Epoch(k),bad.Batch(k),bad.Update(k),bad.ReferencePixels(k),bad.RawGradientNorm(k), ...
            bad.MaxAbsLogit(k),bad.DiceLoss(k),bad.CELoss(k),bad.PreParameterMax(k));
    end
    high=A(A.MaxAbs>=cfg.ActivationWatchLevel,:);
    for update=reshape(unique(high.Update),1,[])
        rows=high(high.Update==update,:);
        [v,k]=max(rows.MaxAbs);
        fprintf(f,'Feature inspection update %d | maximum %.8g at %s.\n',update,v,rows.Layer(k));
    end
    fprintf(f,'Across applied and rejected attempts, %d all-negative and %d foreground-containing batches had raw gradient norm at or above %.0f.\n', ...
        nnz(D.RawGradientNorm>=cfg.SnapshotLevels(1) & D.ReferencePixels==0), ...
        nnz(D.RawGradientNorm>=cfg.SnapshotLevels(1) & D.ReferencePixels>0),cfg.SnapshotLevels(1));
    fprintf(f,'The latest completed checkpoint retains epoch %d, while the incomplete epoch state and captured batches remain as diagnostics.\n',run.CompletedEpochs);
    replay=fullfile(out,'Stop_Batch_Replay.txt');
    if isfile(replay)
        fprintf(f,'\nSTOP BATCH REPLAY\n%s',fileread(replay));
    end
end
end

function writeEpoch(f,label,row)
fprintf(f,'%s | epoch %d | Dice %.5f +/- %.5f | IoU %.5f +/- %.5f | common loss %.8g | negative-slice FPR %.5f%%.\n', ...
    label,row.Epoch,row.MeanDice,row.SDDice,row.MeanIoU,row.SDIoU,row.CommonValidationLoss,100*row.NegativeFPR);
end

function plotPerformance(H,start,folder)
names=["Dice","IoU"];
color=[0.07 0.38 0.58];
for metric=names
    f=figureForPlot();
    ax=axes(f);
    errorbar(ax,H.Epoch,H.("Mean"+metric),H.("SD"+metric),'-o', ...
        'Color',color,'LineWidth',1.1,'MarkerSize',4,'MarkerFaceColor',color);
    markResume(ax,start);
    [peak,k]=max(H.("Mean"+metric));
    hold(ax,'on'); plot(ax,H.Epoch(k),peak,'p','MarkerSize',12, ...
        'MarkerFaceColor',[0.88 0.42 0.18],'MarkerEdgeColor',[0.51 0.18 0.02]);
    xlabel(ax,'Epoch'); ylabel(ax,char(metric)); ylim(ax,[0 1.02]); grid(ax,'on');
    title(ax,"Original-grid validation "+metric+" | patient mean ± SD");
    exportPlot(f,folder,"Validation_"+metric+".png");
end
f=figureForPlot(); ax=axes(f); hold(ax,'on');
plot(ax,H.Epoch,H.TrainLoss,'-','LineWidth',1.4,'DisplayName','Training objective (conditional)');
plot(ax,H.Epoch,H.CommonValidationLoss,'-','LineWidth',1.4,'DisplayName','Common validation loss');
markResume(ax,start);
xlabel(ax,'Epoch'); ylabel(ax,'Loss'); grid(ax,'on');
legend(ax,'Location','best'); title(ax,'Training and validation loss');
exportPlot(f,folder,"Training_Validation_Loss.png");
end

function plotMonitoring(H,D,A,start,folder)
f=figureForPlot(); L=tiledlayout(f,2,1,'TileSpacing','compact');
ax=nexttile(L); hold(ax,'on');
fields=["GradientMedian","GradientP99","GradientMax"]; labels=["Median","P99","Maximum"];
for k=1:numel(fields)
    semilogy(ax,H.Epoch,max(H.(fields(k)),realmin),'-','LineWidth',1.2,'DisplayName',labels(k));
end
set(ax,'YScale','log');
markResume(ax,start); grid(ax,'on'); xlabel(ax,'Epoch'); ylabel(ax,'Raw gradient L2');
legend(ax,'Location','best'); title(ax,'Gradient summaries per epoch');
ax=nexttile(L); hold(ax,'on');
for type=1:2
    if type==1
        t=D(D.ReferencePixels==0,:); name='All-negative'; color=[0.87 0.43 0.16];
    else
        t=D(D.ReferencePixels>0,:); name='Foreground-containing'; color=[0.13 0.44 0.63];
    end
    scatter(ax,t.Update,max(t.RawGradientNorm,realmin),5,color,'filled','DisplayName',name);
end
set(ax,'YScale','log'); grid(ax,'on'); xlabel(ax,'Global Adam iteration'); ylabel(ax,'Raw gradient L2');
legend(ax,'Location','best'); title(ax,'Per-update monitoring by transformed reference');
exportPlot(f,folder,"Gradient_Monitoring.png");

f=figureForPlot(); ax=axes(f); hold(ax,'on');
for layer=unique(A.Layer,'stable')'
    t=A(A.Layer==layer,:);
    semilogy(ax,t.Update,max(t.MaxAbs,realmin),'.-','LineWidth',0.9,'DisplayName',layer);
end
set(ax,'YScale','log'); grid(ax,'on'); xlabel(ax,'Global Adam iteration');
ylabel(ax,'Maximum absolute activation'); title(ax,'Selected pre-update training activations');
legend(ax,'Location','best','Interpreter','none'); exportPlot(f,folder,"Activation_Monitoring.png");
end

function markResume(ax,start)
if start>1
    xline(ax,start-0.5,'--','Resumed','LabelVerticalAlignment','middle','HandleVisibility','off');
end
end

function f=figureForPlot()
f=figure('Visible','off','Color','w','Position',[50 50 1060 650]);
end

function exportPlot(f,folder,name)
exportgraphics(f,fullfile(folder,name),'Resolution',300);
close(f);
end
