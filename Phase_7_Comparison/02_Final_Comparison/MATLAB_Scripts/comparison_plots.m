function comparison_plots(x,D,U,C,S,B,Q,T,A,E)
% Publication figures based on the verified patient-level tables.
blue=[.10 .42 .73]; orange=[.94 .43 .11]; cyan=[.0 .71 .80];
graphs=fullfile(x.Out,x.Folders(3));
colors=[blue;orange];
metrics=["Dice","IoU"];
N=height(U);
values=[U.Dice C.Dice U.IoU C.IoU];
f=fig(970,540); ax=axes(f);
m=reshape(mean(values),2,2)'; sd=reshape(std(values),2,2)';
group=bar(ax,m,.7); style(group,colors); hold(ax,'on');
for k=1:2,errorbar(ax,group(k).XEndPoints,m(:,k),sd(:,k),'k.','LineWidth',1.3);end
xticks(ax,1:2);xticklabels(ax,metrics);ylim(ax,[0 1.12]);ylabel(ax,'Original-grid patient mean ± sample SD');format(ax);
legend(ax,group,{'U-Net','Chan–Vese'},'Location','southoutside','Orientation','horizontal');
title(ax,'Independent test overlap | 10 held-out patients');
saveplot(f,graphs,"Test_Overlap_Means",true);

f=fig(1270,700);l=tiledlayout(f,2,2,'TileSpacing','compact');
for k=1:2
    field=metrics(k); y=[U.(field) C.(field)];
    ax=nexttile(l,k); group=bar(ax,y);style(group,colors);
    ids(ax,U.CaseID);ylim(ax,[0 1.02]);ylabel(ax,field);title(ax,field+" per patient");
    if k==1,legend(ax,group,{'U-Net','Chan–Vese'},'Location','southoutside','Orientation','horizontal');end
    ax=nexttile(l,k+2);hold(ax,'on');
    for j=1:N,plot(ax,1:2,y(j,:),'-','Color',[.66 .69 .72]);end
    scatter(ax,ones(N,1),y(:,1),42,blue,'filled');scatter(ax,2*ones(N,1),y(:,2),42,orange,'filled');
    xlim(ax,[.6 2.4]);ylim(ax,[0 1.02]);xticks(ax,1:2);xticklabels(ax,["U-Net","Chan–Vese"]);format(ax);
    ylabel(ax,field);title(ax,"Paired "+field+" observations");
end
sgtitle(l,'Patient-level overlap on the original reference grid');
saveplot(f,graphs,"Individual_and_Paired_Overlap",true);

f=fig(1050,530);l=tiledlayout(f,1,2,'TileSpacing','compact');
for k=1:2
    ax=nexttile(l);hold(ax,'on'); q=[U.(metrics(k));C.(metrics(k))];
    boxchart(ax,repelem([1;2],N),q,'MarkerStyle','none','BoxFaceColor',[.34 .38 .46]);
    jitter=linspace(-.08,.08,N)';
    scatter(ax,1+jitter,U.(metrics(k)),29,blue,'filled');
    scatter(ax,2+jitter,C.(metrics(k)),29,orange,'filled');
    xticks(ax,1:2);xticklabels(ax,["U-Net","Chan–Vese"]);ylim(ax,[0 1.02]);xlim(ax,[.55 2.45]);format(ax);
    title(ax,metrics(k)+" distribution");
end
sgtitle(l,'Independent test overlap | One point per patient');
saveplot(f,graphs,"Overlap_Boxplots",true);

f=fig(1100,480);ax=axes(f);
d=U.Dice-C.Dice; g=bar(ax,d,'FaceColor','flat');
g.CData=repmat(blue,N,1);g.CData(d<0,:)=repmat(orange,nnz(d<0),1);
ids(ax,U.CaseID);yline(ax,0);ylabel(ax,'Dice difference (U-Net − Chan–Vese)');title(ax,'Paired test Dice differences');
saveplot(f,graphs,"Paired_Dice_Differences",true);

f=fig(1220,760);l=tiledlayout(f,2,2,'TileSpacing','compact');
for field=["Sensitivity","Precision","HD95_mm"]
    ax=nexttile(l);g=bar(ax,[U.(field) C.(field)]);style(g,colors);ids(ax,U.CaseID);
    title(ax,replace(field,"_mm"," (mm)"));
    if field~="HD95_mm",ylim(ax,[0 1.02]);end
end
ax=nexttile(l); hold(ax,'on');
lim=1.06*max([U.PredictedVolume_mL;C.PredictedVolume_mL;U.ReferenceVolume_mL]);
r=plot(ax,[0 lim],[0 lim],'--','Color',cyan,'LineWidth',1.8);
p=scatter(ax,U.ReferenceVolume_mL,U.PredictedVolume_mL,43,blue,'filled');
q=scatter(ax,C.ReferenceVolume_mL,C.PredictedVolume_mL,43,orange,'filled');
xlim(ax,[0 lim]);ylim(ax,[0 lim]);axis(ax,'square');
xlabel(ax,'Reference (mL)');ylabel(ax,'Predicted (mL)');title(ax,'Bladder volume agreement');
legend(ax,[p q r],{'U-Net','Chan–Vese','Reference identity'},'Location','best');format(ax);
sgtitle(l,'Independent test sensitivity, precision, boundary distance and volume');
saveplot(f,graphs,"Secondary_Metrics_and_Volume",true);

f=fig(1180,690);l=tiledlayout(f,2,2,'TileSpacing','compact');
labels=["Signed volume error (mL)","Absolute volume error (mL)","Signed relative error (%)","Absolute relative error (%)"];
k=0;
for field=["SignedVolumeError_mL","AbsoluteVolumeError_mL","RelativeVolumeError_pct","AbsoluteRelativeVolumeError_pct"]
    k=k+1;ax=nexttile(l);g=bar(ax,[U.(field) C.(field)]);style(g,colors);ids(ax,U.CaseID);
    yline(ax,0);title(ax,labels(k));if k==1,legend(ax,g,{'U-Net','Chan–Vese'},'Location','best');end
end
sgtitle(l,'Original-grid bladder volume errors');
saveplot(f,graphs,"Signed_and_Absolute_Volume_Errors",true);

f=fig(1200,730);l=tiledlayout(f,2,4,'TileSpacing','compact');
names=["Dice","IoU","Sensitivity","Precision","HD95 (mm)","Absolute volume error (mL)","Absolute relative error (%)"];
for k=1:height(B)
    ax=nexttile(l); m=B.Mean_UNetMinusChanVese(k); low=B.Percentile95Lower(k);high=B.Percentile95Upper(k);
    hold(ax,'on'); plot(ax,[low high],[1 1],'-','Color',[.35 .46 .54],'LineWidth',2.5);scatter(ax,m,1,43,blue,'filled');
    xline(ax,0,'--'); ylim(ax,[.6 1.4]);yticks(ax,[]);format(ax);title(ax,names(k));
    xlabel(ax,sprintf('Holm p = %.4f',S.HolmAdjustedP(k)));
end
ax=nexttile(l);axis(ax,'off');text(ax,.03,.9,{'U-Net minus Chan–Vese','Paired mean and percentile 95% CI', ...
    '20,000 patient-level resamples','Two-sided exact signed rank','Seven tests with Holm correction','Exploratory | n = 10'},'VerticalAlignment','top','FontSize',10);
sgtitle(l,'Exploratory paired differences | Original reference grid');
saveplot(f,fullfile(x.Out,x.Folders(2)),"Paired_Confidence_Intervals",true);

f=fig(1170,720);l=tiledlayout(f,2,2,'TileSpacing','compact');
for j=1:2
    split=["Validation","Test"]; key=split(j);
    for k=1:2
        ax=nexttile(l,2*(j-1)+k);hold(ax,'on'); y=zeros(N,3);
        for m=1:3
            labels=["Initial","RawContour","Postprocessed"];
            z=A(A.Subset==key & A.Stage==labels(m),:);
            y(:,m)=z.(metrics(k));
        end
        for q=1:N,plot(ax,1:3,y(q,:),'-','Color',[.72 .73 .73]);end
        errorbar(ax,1:3,mean(y),std(y),'o-','Color',orange,'LineWidth',1.8);
        xticks(ax,1:3);xticklabels(ax,["Initial","Raw contour","Postprocessed"]);ylim(ax,[0 1.02]);format(ax);
        title(ax,key+" "+metrics(k));
    end
end
sgtitle(l,'Supplementary frozen Chan–Vese ablation | Mean ± patient SD');
saveplot(f,fullfile(x.Out,x.Folders(5)),"ChanVese_Stagewise_Overlap",true);

f=fig(1120,500);l=tiledlayout(f,1,2,'TileSpacing','compact');
for k=1:2
    ax=nexttile(l);
    g=E(E.Subset=="Test" & E.Change=="Postprocessed minus Raw",:);
    h=bar(ax,[g.FP g.FN]);style(h,[.74 .22 .17;.20 .44 .73]);
    if k==1
        ids(ax,g.CaseID); title(ax,'Test: cleanup minus raw contour');
    else
        g=E(E.Subset=="Validation" & E.Change=="Postprocessed minus Raw",:);
        h(1).YData=g.FP; h(2).YData=g.FN;
        ids(ax,g.CaseID);title(ax,'Validation: cleanup minus raw contour');
    end
    yline(ax,0);ylabel(ax,'Original-grid voxel count change');
    legend(ax,h,{'False positives','False negatives'},'Location','best');
end
saveplot(f,fullfile(x.Out,x.Folders(5)),"ChanVese_Postprocessing_Voxel_Changes",true);

f=fig(1030,525);l=tiledlayout(f,1,2,'TileSpacing','compact');
for k=1:2
    ax=nexttile(l); q=Q(Q.Metric==metrics(k),:);
    mu=reshape(q.Mean,2,2)';sd=reshape(q.SampleSD,2,2)';
    h=bar(ax,mu);style(h,colors);hold(ax,'on');
    for j=1:2,errorbar(ax,h(j).XEndPoints,mu(:,j),sd(:,j),'k.');end
    xticks(ax,1:2);xticklabels(ax,["Validation","Test"]);ylim(ax,[0 1.12]);format(ax);
    ylabel(ax,metrics(k)+" | mean ± sample SD");
    legend(ax,h,{'U-Net','Chan–Vese'},'Location','southoutside','Orientation','horizontal');
end
sgtitle(l,'Original-grid development and independent test outcomes');
saveplot(f,fullfile(x.Out,x.Folders(6)),"Validation_versus_Test",true);

f=fig(1080,480);l=tiledlayout(f,1,2,'TileSpacing','compact');
ax=nexttile(l);u=T(T.Method=="U-Net",:);c=T(T.Method=="Chan–Vese",:);
g=bar(ax,[u.Pipeline_s c.Pipeline_s]);style(g,colors);ids(ax,u.CaseID);
title(ax,'Per-patient segmentation pipeline');ylabel(ax,'Seconds');legend(ax,g,{'U-Net GPU','Chan–Vese CPU'},'Location','best');
ax=nexttile(l);
columns=["MRILoad_s","SeedInit_s","ROICrop_s","ROISmooth_s","NetworkOrEvolution_s","GPUTransfer_s","MaskAndCleanup_s","Restore_s"];
g=bar(ax,[mean(u{:,columns},1);mean(c{:,columns},1)],'stacked');
xticks(ax,1:2);xticklabels(ax,["U-Net GPU","Chan–Vese CPU"]);format(ax);
ylabel(ax,'Mean seconds per patient');title(ax,'Measured component times');
legend(ax,g,{'MRI read','Seed init','ROI','Smoothing','Network / evolution','GPU transfer','Mask / cleanup','Restore'},'Location','eastoutside','FontSize',8);
sgtitle(l,'Computational efficiency | Manual interaction and setup reported separately');
saveplot(f,fullfile(x.Out,x.Folders(4)),"Computational_Efficiency",true);

copyfile(fullfile(x.CV,'ChanVese_Validation_Optimization.png'),fullfile(x.Out,x.Folders(6),'ChanVese_Validation_Optimization.png'),'f');
copyfile(fullfile(x.CV,'ChanVese_Optimization_History.csv'),fullfile(x.Out,x.Folders(6),'ChanVese_Optimization_History.csv'),'f');
copyfile(fullfile(x.FinalUNet,'02_Training_Results','Learning_Curves','Selected_Training_Learning_Curves.png'), ...
    fullfile(x.Out,x.Folders(6),'UNet_Selected_Training_Learning_Curves.png'),'f');
make_workflows(x);
select_examples(x,D);
end

function select_examples(x,D)
% Report-ready selections based on literal measured errors and paired outcomes.
dest=fullfile(x.Out,x.Folders(10),'Examples');
if ~isfolder(dest),mkdir(dest);end
for id=["002011","002018","002010","002034","002040","002020","002041"]
    k=find(cellfun(@(d)d.ID==id,D),1); d=D{k};
    r=reshape(sum(d.R,[1 2]),[],1); cvFP=reshape(sum(d.C&~d.R,[1 2]),[],1);unFP=reshape(sum(d.U&~d.R,[1 2]),[],1);
    fn=reshape(sum((d.R&~d.C)|(d.R&~d.U),[1 2]),[],1);
    if id=="002011", score=unFP;score(r>0)=0; type="U-Net_negative_slice_false_positive";
    elseif id=="002018",score=cvFP;type="ChanVese_excess_foreground";
    elseif ismember(id,["002034","002040"]),score=fn;type="Missed_reference_area";
    else,score=r;type="Largest_reference_area";end
    [~,j]=max(score);
    name=sprintf('%s_Axial_%03d_of_%03d.png',id,j,size(d.R,3));
    copyfile(fullfile(x.Out,x.Folders(7),id,'Axial_Slices',name),fullfile(dest,id+"_"+type+".png"),'f');
    if ismember(id,["002011","002018"])
        copyfile(fullfile(x.CV,'Comparative_Figures',id+"_Original_Grid_Comparison.png"), ...
            fullfile(dest,id+"_Frozen_ChanVese_Stages.png"),'f');
    end
end
end

function f=fig(w,h)
f=figure('Visible','off','Color','w','Position',[45 45 w h]);
end

function style(b,colors)
for j=1:numel(b),b(j).FaceColor=colors(j,:);end
end

function format(ax)
grid(ax,'on'); ax.FontSize=10;
end

function ids(ax,keys)
xticks(ax,1:numel(keys));xticklabels(ax,keys);xtickangle(ax,38);format(ax);
end

function saveplot(f,folder,name,vector)
exportgraphics(f,fullfile(folder,name+".png"),'Resolution',300);
if vector,exportgraphics(f,fullfile(folder,name+".pdf"),'ContentType','vector');end
close(f);
end
