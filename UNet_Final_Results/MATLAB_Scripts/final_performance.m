function final_performance(root,a,M,S)
ev=fullfile(a,'Phase_5_UNet_Test','Evaluation');
time=read_eval_table(fullfile(ev,'UNet_Test_Processing_Time_Summary.csv'));
time=time(time.Statistic=="Patient",:);
V=M(M.Subset=="Validation",:);
T=read_eval_table(fullfile(ev,'UNet_Test_Patient_Metrics.csv'));
report=fullfile(root,'07_Report_and_Presentation_Figures');
for k=1:2
    if k==1
        q=V; subset="Validation"; base=fullfile(root,'04_Validation_Results');
        q.SignedVolumeError_mL=q.PredictedVolume_mL-q.ReferenceVolume_mL;
        q.AbsoluteVolumeError_mL=abs(q.SignedVolumeError_mL);
        q.RelativeVolumeError_pct=100*q.SignedVolumeError_mL./q.ReferenceVolume_mL;
        q.AbsoluteRelativeVolumeError_pct=abs(q.RelativeVolumeError_pct);
        writetable(q,fullfile(base,'Performance_Metrics','Final_Validation_Original_Grid_Metrics.csv'));
    else
        q=T; subset="Test"; base=fullfile(root,'05_Independent_Test_Results');
    end
    place=fullfile(base,'Performance_Graphs');
    f=canvas(1250,780); l=tiledlayout(f,2,2,'TileSpacing','compact');
    ax=nexttile(l); bars(ax,q,[q.Dice q.IoU],{'Dice','IoU'},'Original-grid overlap'); ylim(ax,[0 1.02]);
    ax=nexttile(l); hold(ax,'on'); score=[q.Dice;q.IoU]; j=(1:height(q))';
    boxchart(ax,repelem([1;2],height(q)),score,'MarkerStyle','none');
    scatter(ax,[1+j*.016-.08;2+j*.016-.08],score,30,[.86 .43 .18],'filled');
    xticks(ax,1:2); xticklabels(ax,["Dice","IoU"]); ylim(ax,[0 1.02]); grid(ax,'on'); title(ax,'One point per patient');
    ax=nexttile(l); bars(ax,q,[q.Sensitivity q.Precision],{'Sensitivity','Precision'},'Voxel ratios'); ylim(ax,[0 1.02]);
    ax=nexttile(l); hold(ax,'on');
    lim=1.08*max([q.ReferenceVolume_mL;q.PredictedVolume_mL]);
    plot(ax,[0 lim],[0 lim],'--','Color',[.5 .5 .5]);
    scatter(ax,q.ReferenceVolume_mL,q.PredictedVolume_mL,50,[.16 .43 .60],'filled');
    axis(ax,'square'); xlim(ax,[0 lim]); ylim(ax,[0 lim]); grid(ax,'on');
    xlabel(ax,'Reference volume (mL)'); ylabel(ax,'Predicted volume (mL)');
    title(ax,'Bladder volume agreement');
    sgtitle(l,subset+" | Experiment F epoch 20 | Original reference grid");
    finish(f,fullfile(place,subset+"_Performance.png"));

    f=canvas(1210,650); l=tiledlayout(f,2,2,'TileSpacing','compact');
    quantities=["SignedVolumeError_mL","AbsoluteVolumeError_mL","RelativeVolumeError_pct","AbsoluteRelativeVolumeError_pct"];
    labels=["Signed error (mL)","Absolute error (mL)","Signed relative error (%)","Absolute relative error (%)"];
    for j=1:4
        ax=nexttile(l); bars(ax,q,q.(quantities(j)),[],labels(j)); yline(ax,0);
    end
    sgtitle(l,subset+" | Predicted minus reference bladder volume");
    finish(f,fullfile(place,subset+"_Volume_Errors.png"));
    if k==2
        f=canvas(1030,500); ax=axes(f);
        bars(ax,q,q.HD95_mm,[],'Independent test | Original-grid HD95');
        ylabel(ax,'Physical distance (mm)');
        finish(f,fullfile(place,'Test_HD95.png'));
    end
end
f=canvas(880,540); ax=axes(f); hold(ax,'on');
means=[mean(V.Dice) mean(V.IoU);mean(T.Dice) mean(T.IoU)];
sd=[std(V.Dice) std(V.IoU);std(T.Dice) std(T.IoU)];
b=bar(ax,means,'grouped');
for j=1:2, errorbar(ax,b(j).XEndPoints,means(:,j),sd(:,j),'k.','LineWidth',1.1); end
xticks(ax,1:2); xticklabels(ax,["Validation (n=10)","Independent test (n=10)"]);
ylim(ax,[0 1.12]); grid(ax,'on'); ylabel(ax,'Original-grid patient mean ± SD');
legend(ax,b,{'Dice','IoU'},'Location','southoutside','Orientation','horizontal');
title(ax,'Frozen U-Net | Validation and independent test performance');
finish(f,fullfile(report,'Validation_vs_Independent_Test.png'));

f=canvas(1100,520); ax=axes(f);
bars(ax,time,[time.NetworkInference_s time.Pipeline_s],{'Synchronized network','Complete segmentation pipeline'}, ...
    sprintf('RTX 3060 Laptop GPU | Pipeline mean %.3f s/patient',mean(time.Pipeline_s)));
ylabel(ax,'Seconds per patient');
finish(f,fullfile(root,'05_Independent_Test_Results','Computational_Efficiency','Test_Inference_Efficiency.png'));

% Evaluation-only panels reuse the raster gallery, with all metrics embedded.
valid=S(S.Subset=="Validation" & S.ReferencePixels==0 & S.PredictionPixels>0,:);
[~,best]=sort(valid.PredictionPixels,'descend'); valid=valid(best,:);
[~,u]=unique(valid.CaseID,'stable'); valid=valid(u,:);
if ~isempty(valid)
    galleryStrip(root,valid(1:min(4,end),:),"Validation | Largest false positive per affected patient", ...
        fullfile(root,'04_Validation_Results','Error_Analysis','Validation_Negative_False_Positives.png'));
end
vp=V.PredictedVolume_mL-V.ReferenceVolume_mL;
tp=T.PredictedVolume_mL-T.ReferenceVolume_mL;
pool=[V(:,{'CaseID','Subset'});table(T.CaseID,repmat("Test",height(T),1),'VariableNames',{'CaseID','Subset'})];
all=[vp;tp]; [~,over]=max(all); [~,under]=min(all);
sel=S([],:);
for j=[over under]
    d=S(S.CaseID==pool.CaseID(j),:);
    if j==over, [~,z]=max(d.PredictionPixels-d.ReferencePixels);
    else, [~,z]=max(d.ReferencePixels-d.PredictionPixels); end
    sel=[sel;d(z,:)]; %#ok<AGROW>
end
galleryStrip(root,sel,"Representative over- and under-segmentation | Largest signed slice imbalance in selected cases", ...
    fullfile(report,'Over_and_Under_Segmentation.png'));
end

function galleryStrip(root,r,titleText,path)
f=canvas(1250,310*height(r)); l=tiledlayout(f,height(r),1,'Padding','loose','TileSpacing','compact');
for k=1:height(r)
    ax=nexttile(l);
    im=imread(fullfile(root,r.RelativeFolder(k),r.Filename(k)));
    image(ax,im); axis(ax,'image','off');
end
sgtitle(l,titleText); finish(f,path);
end

function bars(ax,q,y,l,t)
bar(ax,1:height(q),y);
xticks(ax,1:height(q)); xticklabels(ax,q.CaseID); xtickangle(ax,40); grid(ax,'on');
title(ax,t);
if ~isempty(l), legend(ax,l,'Location','best'); end
end

function f=canvas(w,h)
f=figure('Visible','off','Color','w','Position',[45 45 w h]);
end

function finish(f,path)
exportgraphics(f,path,'Resolution',300); close(f);
end
