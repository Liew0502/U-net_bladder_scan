function final_report_figures(root,a)
report=fullfile(root,'07_Report_and_Presentation_Figures');
dest=fullfile(root,'03_Training_Stability_Experiments');
historyPaths=["Initial_Clamped_Pilot/Pilot_Training_History.csv","Unclipped_LogDomain_Pilot/Pilot_Training_History.csv","Pilot_Training_History.csv"];
labels=["Probability-floor pilot","Unclipped log-domain pilot","Gradient-capped log-domain pilot"];
f=canvas(1100,800); l=tiledlayout(f,2,2,'TileSpacing','compact');
metrics=["TrainLoss","ValidationLoss","MeanPatientDice","MeanPatientIoU"];
titles=["Training objective","Validation loss","Original-grid validation Dice","Original-grid validation IoU"];
for j=1:4
    ax=nexttile(l); hold(ax,'on');
    for k=1:3
        t=readtable(fullfile(a,'Phase_3_UNet',historyPaths(k)));
        plot(ax,t.Epoch,t.(metrics(j)),'-o','DisplayName',labels(k));
    end
    if j>=3, ylim(ax,[0 1.02]); end
    title(ax,titles(j)); xlabel(ax,'Pilot epoch'); grid(ax,'on'); legend(ax,'Location','best','FontSize',8);
end
sgtitle(l,'Phase 3 | Pilot branches for numerical diagnosis');
saveP(f,fullfile(dest,'Phase_3_Initial_Pilot','Phase_3_Pilot_Comparison.png'));

p4b=fullfile(a,'Phase_4B_Refinement');
replay=fileread(fullfile(p4b,'Spike_Replay_Comparison.txt'));
tok=regexp(replay,'Update (\d+) \| reference \d+ \| explicit ([01]) \| logged total .*? \| replay total ([\d.eE+-]+) \| Dice ([\d.eE+-]+) \| CE ([\d.eE+-]+)','tokens');
assert(numel(tok)==4);
nums=zeros(4,5);
for k=1:4, nums(k,:)=str2double(tok{k}); end
f=canvas(1100,550); l=tiledlayout(f,1,2,'TileSpacing','compact');
for j=1:2
    ax=nexttile(l); take=nums(:,1)==nums(2*j,1);
    bar(ax,nums(take,3:5)'); set(ax,'YScale','log'); grid(ax,'on');
    xticklabels(ax,["Combined","Dice","CE"]); ylabel(ax,'Raw gradient L2');
    title(ax,string(sprintf('Saved update %d',nums(2*j,1))));
    legend(ax,{'Built-in','Explicit'},'Location','best');
end
sgtitle(l,'Phase 4B | Matched softmax replay of two Phase 4 spike batches');
saveP(f,fullfile(dest,'Phase_4B_Refinement','Explicit_Softmax_Spike_Replay.png'));

p3e=readtable(fullfile(a,'Phase_3E_Stability','Experiment_Comparison.csv'),'TextType','string');
p4=jsondecode(fileread(fullfile(a,'Phase_4_UNet_Training','Run_Status.json')));
d4=readtable(fullfile(a,'Phase_4_UNet_Training','Per_Update_Diagnostics.csv'),'TextType','string','Delimiter',',');
t=readtable(fullfile(p4b,'Refinement_Experiment_Comparison.csv'),'TextType','string');
e=t(t.Experiment=="E",:); ff=t(t.Experiment=="F",:);
B=p3e(p3e.Experiment=="B",:);
names=["3E A","3E B","3E B seed137","3E C","Phase 4 extension","4B E","4B F"];
order=["A","B","B_seed137","C"];
[ok,idx]=ismember(order,p3e.Experiment); assert(all(ok));
values=[p3e.RawGradientMax(idx);max(d4.RawGradientNorm,[],'omitnan');e.MaxAttemptedRawGradient;ff.MaxAttemptedRawGradient];
f=canvas(1150,560); ax=axes(f); bar(ax,values,'FaceColor',[.19 .45 .57]);
set(ax,'YScale','log'); xticklabels(ax,names); xtickangle(ax,24); grid(ax,'on');
ylabel(ax,'Maximum attempted raw gradient L2'); title(ax,sprintf( ...
    'Numerical stability branches | Phase 4 stopped at Adam update %d',p4.LastAttemptedUpdate));
subtitle(ax,sprintf('3E B completed 10 epochs (max %.1f) | 4B F completed through epoch %d (max %.1f)', ...
    B.RawGradientMax,ff.CompletedEpoch,ff.MaxAttemptedRawGradient));
saveP(f,fullfile(report,'Training_Stability_Improvement.png'));

f=canvas(1200,430);
entries={["Shared MRI preprocessing";"P1–P99.9 normalization";"Axial 256 × 256 with valid FOV"], ...
    ["Frozen patient split";"30 train / 10 validation / 10 test";"1,071 / 351 / 372 slices"], ...
    ["2D U-Net training";"B epochs 1–10 → F epochs 11–20";"Conditional Dice + CE"], ...
    ["Frozen inference";"Bladder probability ≥ 0.5";"Valid FOV and original-grid restore"], ...
    ["Patient-level evaluation";"Original-grid Dice and IoU";"Slice errors on processed grid"]};
for k=1:5
    x=.025+(k-1)*.195;
    annotation(f,'textbox',[x .35 .17 .32],'String',entries{k},'FontSize',10,'EdgeColor',[.28 .45 .5], ...
        'BackgroundColor',[.92 .96 .98],'HorizontalAlignment','center','VerticalAlignment','middle','Margin',4);
    if k<5, annotation(f,'arrow',[x+.17 x+.195],[.51 .51],'Color',[.22 .40 .47]); end
end
annotation(f,'textbox',[.07 .74 .86 .15],'String','U-Net workflow for bladder segmentation on pelvic MRI', ...
    'EdgeColor','none','FontSize',16,'HorizontalAlignment','center');
saveP(f,fullfile(report,'Overall_UNet_Workflow.png'));

% Retain measured areas and comparisons from each phase.
val=read_eval_table(fullfile(p4b,'Missed_Positive_Slices.csv'));
test=read_eval_table(fullfile(a,'Phase_5_UNet_Test','Evaluation','UNet_Test_Missed_Positive_Slices.csv'));
f=canvas(1010,570); ax=axes(f); hold(ax,'on');
values=[val.ReferenceAreaPercentOfPatientMedian;test.PercentOfPatientMedianPositiveArea];
bar(ax,values,'FaceColor',[.28 .58 .63]);
xticks(ax,1:numel(values)); xticklabels(ax,["Val "+val.CaseID;"Test "+test.CaseID]); xtickangle(ax,32);
ylabel(ax,'Reference area (% of patient median positive area)');
grid(ax,'on'); title(ax,'Terminal-slice limitation | All five validation and two test misses');
subtitle(ax,'Every missed positive slice was the first or last annotated positive slice');
saveP(f,fullfile(report,'Terminal_Slice_Limitation.png'));
end

function f=canvas(w,h)
f=figure('Visible','off','Color','w','Position',[45 45 w h]);
end

function saveP(f,path)
exportgraphics(f,path,'Resolution',300); close(f);
end
