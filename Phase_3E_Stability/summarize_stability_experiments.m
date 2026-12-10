function [S,G] = summarize_stability_experiments()
% Aggregate actual saved diagnostic rows and produce comparison figures.
here=fileparts(mfilename('fullpath'));
folders=dir(fullfile(here,'Experiment_*'));
folders=folders([folders.isdir]);
assert(~isempty(folders));
names=strings(0,1); histories={}; logs={}; layerRows={}; groupRows={}; comparison={};
for f=folders'
    out=fullfile(f.folder,f.name);
    statusPath=fullfile(out,'Run_Status.json');
    if ~isfile(statusPath), continue; end
    p=jsondecode(fileread(fullfile(out,'Experiment_Config.json')));
    state=jsondecode(fileread(statusPath));
    H=table();
    if isfile(fullfile(out,'Epoch_History.csv')), H=readtable(fullfile(out,'Epoch_History.csv')); end
    path=fullfile(out,'Per_Update_Diagnostics.csv');
    opts=detectImportOptions(path,'TextType','string','Delimiter',',','NumHeaderLines',0);
    t=readtable(path,opts);
    applied=t(t.Status=="applied",:);
    assert(height(applied)==state.AppliedUpdates);
    assert(all(isfinite(applied.TotalLoss) & isfinite(applied.RawGradientNorm) & ...
        isfinite(applied.PostParameterMax) & isfinite(applied.PostFirstMomentMax) & ...
        isfinite(applied.PostSecondMomentMax)));
    assert(all(applied.PostClipNorm<=1.00001));
    if ~isempty(applied), assert(isequal(applied.Update,(1:height(applied))')); end
    assert(height(H)==state.CompletedEpochs);
    names(end+1,1)=string(p.Name); histories{end+1}=H; logs{end+1}=applied; %#ok<AGROW>
    comparison{end+1,1}=summaryRow(p,state,H,applied); %#ok<AGROW>
    for group=["all-negative","foreground-present"]
        match=group=="all-negative" & applied.ReferencePixels==0 | ...
            group=="foreground-present" & applied.ReferencePixels>0;
        T=applied(match,:);
        cut=percentiles(T.RawGradientNorm);
        groupRows{end+1,1}=struct('Experiment',string(p.Name),'BatchGroup',group, ...
            'Updates',height(T),'Median',cut(1),'P95',cut(2),'P99',cut(3),'Maximum',cut(4), ...
            'Above1e3',nnz(T.RawGradientNorm>=1e3),'Above1e6',nnz(T.RawGradientNorm>=1e6), ...
            'Above1e9',nnz(T.RawGradientNorm>=1e9),'ClipFraction',mean(T.ClipFactor<1)); %#ok<AGROW>
    end
    vars=string(applied.Properties.VariableNames);
    for var=vars(startsWith(vars,"Grad_"))
        q=percentiles(applied.(var));
        layerRows{end+1,1}=struct('Experiment',string(p.Name),'Layer',extractAfter(var,5), ...
            'Median',q(1),'P95',q(2),'P99',q(3),'Maximum',q(4)); %#ok<AGROW>
    end
end
assert(~isempty(comparison),'No finished experiments.');
S=struct2table(vertcat(comparison{:}));
G=struct2table(vertcat(groupRows{:}));
L=struct2table(vertcat(layerRows{:}));
writetable(S,fullfile(here,'Experiment_Comparison.csv'));
writetable(G,fullfile(here,'Gradient_Batch_Group_Summary.csv'));
writetable(L,fullfile(here,'Layer_Gradient_Diagnostics.csv'));
drawCurves(here,names,histories,logs,G,L);
end

function row=summaryRow(p,state,H,t)
row=struct('Experiment',string(p.Name),'Seed',p.Seed,'LearningRate',p.LearningRate, ...
    'EmptyBatchCEOnly',p.EmptyCEOnly,'Epochs',state.CompletedEpochs,'Updates',state.AppliedUpdates, ...
    'Status',string(state.Outcome),'BestEpoch',state.BestEpoch,'BestDice',NaN,'BestDiceSD',NaN, ...
    'BestIoU',NaN,'BestIoUSD',NaN,'BestEpochCommonLoss',NaN,'BestEpochNegativeFPR',NaN, ...
    'LastDice',NaN,'LastIoU',NaN,'LastCommonLoss',NaN,'LastNegativeFPR',NaN, ...
    'Epoch6To10MeanDice',NaN,'Epoch6To10DiceMin',NaN,'Epoch6To10DiceSD',NaN, ...
    'Epoch6To10MeanIoU',NaN,'Epoch6To10MeanCommonLoss',NaN,'Epoch6To10MeanNegativeFPR',NaN, ...
    'ClipFraction',mean(t.ClipFactor<1),'RawGradientMedian',NaN,'RawGradientP95',NaN, ...
    'RawGradientP99',NaN,'RawGradientMax',NaN,'LateRawGradientP99',NaN,'LateRawGradientMax',NaN, ...
    'RawAtLeast1e3',nnz(t.RawGradientNorm>=1e3),'RawAtLeast1e6',nnz(t.RawGradientNorm>=1e6), ...
    'RawAtLeast1e9',nnz(t.RawGradientNorm>=1e9),'MaxAbsLogit',NaN, ...
    'MaximumPostMoment',NaN,'TrainingSeconds',0,'WallSeconds',state.WallSeconds);
if ~isempty(t)
    q=percentiles(t.RawGradientNorm);
    row.RawGradientMedian=q(1); row.RawGradientP95=q(2);
    row.RawGradientP99=q(3); row.RawGradientMax=q(4);
    q=percentiles(t.RawGradientNorm(t.Epoch>=6));
    row.LateRawGradientP99=q(3); row.LateRawGradientMax=q(4);
    row.MaxAbsLogit=max(t.MaxAbsLogit);
    row.MaximumPostMoment=max([t.PostFirstMomentMax;t.PostSecondMomentMax]);
end
if isempty(H), return; end
best=H(H.Epoch==state.BestEpoch,:);
row.BestDice=best.MeanDice; row.BestDiceSD=best.SDDice;
row.BestIoU=best.MeanIoU; row.BestIoUSD=best.SDIoU;
row.BestEpochCommonLoss=best.CommonValidationLoss; row.BestEpochNegativeFPR=best.NegativeFPR;
row.LastDice=H.MeanDice(end); row.LastIoU=H.MeanIoU(end);
row.LastCommonLoss=H.CommonValidationLoss(end); row.LastNegativeFPR=H.NegativeFPR(end);
late=H(H.Epoch>=6,:);
if ~isempty(late)
    row.Epoch6To10MeanDice=mean(late.MeanDice);
    row.Epoch6To10DiceMin=min(late.MeanDice);
    row.Epoch6To10DiceSD=std(late.MeanDice);
    row.Epoch6To10MeanIoU=mean(late.MeanIoU);
    row.Epoch6To10MeanCommonLoss=mean(late.CommonValidationLoss);
    row.Epoch6To10MeanNegativeFPR=mean(late.NegativeFPR);
end
row.TrainingSeconds=sum(H.TrainingSeconds);
end

function q=percentiles(x)
if isempty(x), q=nan(1,4); else, q=[prctile(x,[50 95 99]) max(x)]; end
end

function drawCurves(here,names,H,T,G,L)
folder=fullfile(here,'Figures');
if ~isfolder(folder), mkdir(folder); end
p3=fullfile(fileparts(here),'Phase_3_UNet');
pilot=readtable(fullfile(p3,'Pilot_Training_History.csv'));
colors=lines(numel(names));
for metric=["Dice","IoU"]
    f=nf(920,540); ax=axes(f); hold(ax,'on');
    for k=1:numel(names)
        d=H{k};
        if isempty(d), continue; end
        errorbar(ax,d.Epoch,d.("Mean"+metric),d.("SD"+metric),'-o', ...
            'Color',colors(k,:),'DisplayName',names(k),'LineWidth',1.2);
    end
    plot(ax,pilot.Epoch,pilot.("MeanPatient"+metric),'k:','DisplayName','Phase 3 cap-1 pilot');
    xlabel(ax,'Epoch'); ylabel(ax,"Original-grid patient "+metric);
    title(ax,"Validation "+metric+" | patient mean ± SD"); xticks(ax,1:10); ylim(ax,[0 1]);
    grid(ax,'on'); legend(ax,'Location','best','Interpreter','none');
    savefig(f,folder,"Validation_"+metric);
end
f=nf(1080,500); tiledlayout(f,1,2,'TileSpacing','compact');
for metric=["TrainLoss","CommonValidationLoss"]
    ax=nexttile; hold(ax,'on');
    for k=1:numel(names)
        d=H{k};
        if ~isempty(d), semilogy(ax,d.Epoch,max(d.(metric),1e-15),'-o','Color',colors(k,:), ...
                'DisplayName',names(k),'LineWidth',1.2); end
    end
    set(ax,'YScale','log'); xlabel(ax,'Epoch'); ylabel(ax,'Loss'); xticks(ax,1:10);
    if metric=="TrainLoss", title(ax,'Training objective by configuration');
    else, title(ax,'Common validation Dice + CE'); end
    grid(ax,'on'); legend(ax,'Location','best','Interpreter','none');
end
savefig(f,folder,'Comparative_Loss');

f=nf(1050,535); ax=axes(f); hold(ax,'on');
for k=1:numel(names)
    d=T{k};
    semilogy(ax,d.Update,max(d.RawGradientNorm,1e-20),'Color',colors(k,:),'DisplayName',names(k));
end
yline(ax,1,'k:','Clip cap','HandleVisibility','off');
set(ax,'YScale','log'); xlabel(ax,'Optimizer update');
ylabel(ax,'Raw global gradient L2 norm'); title(ax,'Gradient monitoring | before clipping');
grid(ax,'on'); legend(ax,'Location','best','Interpreter','none');
savefig(f,folder,'Raw_Gradient_Curves');

f=nf(1030,550); ax=axes(f);
if isempty(G)
    axis(ax,'off');
else
    boxX=[]; boxY=[]; textGroups=strings(0,1);
    for k=1:numel(names)
        d=T{k};
        for category=1:2
            g=(d.ReferencePixels>0)==(category==2);
            boxX=[boxX;repmat(2*k-2+category,nnz(g),1)]; %#ok<AGROW>
            boxY=[boxY;log10(max(d.RawGradientNorm(g),1e-20))]; %#ok<AGROW>
        end
        textGroups(end+1:end+2)=[names(k)+" empty",names(k)+" foreground"];
    end
    if isempty(boxY)
        axis(ax,'off');
    else
        boxchart(ax,boxX,boxY); xticks(ax,1:numel(textGroups)); xticklabels(ax,textGroups); xtickangle(ax,25);
        ax.TickLabelInterpreter = 'none';
        ylabel(ax,'log10(raw gradient L2 norm)'); title(ax,'All-negative versus foreground mini-batches');
        grid(ax,'on');
    end
end
savefig(f,folder,'Gradient_By_Batch_Group');

f=nf(1200,620); ax=axes(f);
layers=unique(L.Layer,'stable');
matrix=nan(numel(names),numel(layers));
for k=1:numel(names)
    part=L(L.Experiment==names(k),:);
    [found,j]=ismember(layers,part.Layer);
    matrix(k,found)=log10(max(1e-20,part.P99(j(found))));
end
imagesc(ax,matrix); colorbar(ax); colormap(ax,parula);
xticks(ax,1:numel(layers)); xticklabels(ax,replace(layers,"_"," ")); xtickangle(ax,55);
yticks(ax,1:numel(names)); yticklabels(ax,names); ax.TickLabelInterpreter = 'none';
title(ax,'Layer-wide P99 of per-update absolute gradient maxima, log10');
savefig(f,folder,'Layer_Gradient_P99');

f=nf(1120,485); tiledlayout(f,1,2,'TileSpacing','compact');
for layer=["LatentNetwork-Bridge-ReLU-2","Decoder-Stage-4-ReLU-2"]
    ax=nexttile; hold(ax,'on');
    for k=1:numel(names)
        path=fullfile(here,"Experiment_"+names(k),'Activation_Ranges.csv');
        d=readtable(path,'TextType','string','Delimiter',',');
        d=d(d.Layer==layer,:);
        semilogy(ax,d.Update,max(d.MaxAbs,1e-20),'-o','Color',colors(k,:), ...
            'DisplayName',names(k),'MarkerSize',3);
    end
    set(ax,'YScale','log'); xlabel(ax,'Optimizer update');
    ylabel(ax,'Measured maximum absolute activation');
    title(ax,replace(layer,'-',' ')); grid(ax,'on'); legend(ax,'Location','best','Interpreter','none');
end
savefig(f,folder,'Feature_Activation_Curves');
end

function f=nf(w,h)
f=figure('Visible','off','Color','w','Position',[40 40 w h]);
end

function savefig(f,folder,name)
exportgraphics(f,fullfile(folder,string(name)+".png"),'Resolution',300);
close(f);
end
