function make_test_evaluation_figures(out,M,examples,misses)
% Figures use either original-grid metrics or co-located processed arrays.
folder=fullfile(out,'Figures');
if ~isfolder(folder), mkdir(folder); end
ids=M.CaseID; order=1:height(M);
[~,rank]=sort(M.Dice);
choice=rank([1 ceil(height(M)/2) end]);
roles=["Worst","Median-ranked","Best"];

f=canvas(1080,630);
layout=tiledlayout(f,2,1,'TileSpacing','compact');
metrics=["Dice","IoU"];
for name=metrics
    ax=nexttile(layout);
    bar(ax,order,M.(name),'FaceColor',[.17 .45 .63]);
    xticks(ax,order); xticklabels(ax,ids); ylabel(ax,name); ylim(ax,[0 1.02]);
    grid(ax,'on'); title(ax,"Volumetric "+name);
end
sgtitle(layout,'Independent test patients | Original reference grid');
exportPlot(f,folder,'Patient_Dice_IoU.png');

f=canvas(750,590); ax=axes(f); hold(ax,'on');
scores=[M.Dice;M.IoU];
boxchart(ax,repelem([1;2],height(M)),scores,'MarkerStyle','none','BoxFaceColor',[.22 .49 .65]);
jitter=linspace(-.075,.075,height(M))';
scatter(ax,[1+jitter;2+jitter],scores,35,[.82 .37 .13],'filled');
xticks(ax,[1 2]); xticklabels(ax,metrics); ylabel(ax,'Volume overlap');
title(ax,'Original-grid distributions | One point per patient'); grid(ax,'on');
ylim(ax,[max(0,min(scores)-.04) 1.015]); xlim(ax,[.5 2.5]);
exportPlot(f,folder,'Dice_IoU_Boxplots.png');

f=canvas(1060,630); layout=tiledlayout(f,1,2,'TileSpacing','compact');
ax=nexttile(layout); hold(ax,'on');
limit=max([M.ReferenceVolume_mL;M.PredictedVolume_mL])*1.1;
plot(ax,[0 limit],[0 limit],'--','Color',[.36 .36 .36]);
scatter(ax,M.ReferenceVolume_mL,M.PredictedVolume_mL,48,[.13 .44 .62],'filled');
xlim(ax,[0 limit]); ylim(ax,[0 limit]); axis(ax,'square'); grid(ax,'on');
xlabel(ax,'Reference volume (mL)'); ylabel(ax,'Predicted volume (mL)'); title(ax,'Volumes and identity line');
ax=nexttile(layout);
bar(ax,order,M.RelativeVolumeError_pct,'FaceColor',[.74 .35 .17]);
xticks(ax,order); xticklabels(ax,ids); xtickangle(ax,45); grid(ax,'on');
yline(ax,0,'Color',[.3 .3 .3]); ylabel(ax,'Signed relative volume error (%)');
title(ax,'Predicted minus reference');
sgtitle(layout,'Original-grid bladder volume comparison');
exportPlot(f,folder,'Bladder_Volume_Comparison.png');

f=canvas(1000,540); ax=axes(f);
bar(ax,order,[M.Sensitivity M.Precision],'grouped');
xticks(ax,order); xticklabels(ax,ids); ylabel(ax,'Score'); ylim(ax,[0 1.02]); grid(ax,'on');
legend(ax,{'Sensitivity','Precision'},'Location','southoutside','Orientation','horizontal');
title(ax,'Original-grid patient sensitivity and precision');
exportPlot(f,folder,'Patient_Sensitivity_Precision.png');

f=canvas(1200,970); layout=tiledlayout(f,3,3,'Padding','compact','TileSpacing','compact');
for col=1:3
    k=choice(col); e=examples{k};
    q=sliceCounts(e.Q); r=sliceCounts(e.S);
    [~,middle]=max(r(e.Positive));
    errorPixels=sliceCounts(xor(e.Q,e.S));
    [~,disagreement]=max(errorPixels(e.Positive));
    axialPanel(nexttile(layout,col),e,e.Positive(middle), ...
        [patientLabel(M,k,roles(col));"Representative positive"]);
    axialPanel(nexttile(layout,col+3),e,e.Positive(disagreement), ...
        [patientLabel(M,k,roles(col));"Largest positive-slice disagreement"]);
    ax=nexttile(layout,col+6);
    if isempty(e.FalsePositive)
        axis(ax,'off'); title(ax,[patientLabel(M,k,roles(col));"No false positive on a negative slice"],'Interpreter','none');
    else
        [~,idx]=max(q(e.FalsePositive));
        axialPanel(ax,e,e.FalsePositive(idx),[patientLabel(M,k,roles(col));"False-positive negative slice"]);
    end
end
sgtitle(layout,["Processed axial grid | Original-grid patient scores";"Solid cyan reference and dashed orange prediction"]);
exportPlot(f,folder,'Representative_Test_Overlays.png');

f=canvas(1200,900); layout=tiledlayout(f,3,3,'Padding','loose','TileSpacing','compact');
layout.OuterPosition=[.01 .015 .98 .88];
names=["Sagittal","Coronal","Axial"];
for col=1:3
    k=choice(col); e=examples{k};
    for row=1:3
        ax=nexttile(layout,3*(row-1)+col);
        dim=names(row);
        others=setdiff(1:3,row,'stable');
        [~,index]=max(reshape(sum(e.S,others),[],1));
        a=plane(e.MRI,row,index); r=plane(e.S,row,index); q=plane(e.Q,row,index);
        label=[patientLabel(M,k,roles(col));dim+" index "+index];
        unet_prediction_panel(ax,a,r,q,label);
        daspect(ax,[1./e.Spacing(others) 1]);
    end
end
annotation(f,'textbox',[.02 .90 .96 .085],'String', ...
    {'Processed grid | Sagittal and coronal are reconstructed from axial predictions', ...
    'Solid cyan reference and dashed orange prediction'},'HorizontalAlignment','center', ...
    'VerticalAlignment','middle','FontSize',12,'EdgeColor','none');
exportPlot(f,folder,'Three_Plane_Reconstruction.png');

if ~isempty(misses)
    for first=1:9:height(misses)
        rows=first:min(first+8,height(misses));
        [f,layout]=sliceCanvas(numel(rows));
        for j=rows
            m=misses(j,:); k=find(ids==m.CaseID); e=examples{k};
            label=[patientLabel(M,k,"");string(sprintf('Reference %.0f mm² | Max p %.3g',m.ReferenceArea_mm2,m.MaxBladderProbabilityValidFOV))];
            axialPanel(nexttile(layout),e,m.AxialSlice,label);
        end
        sgtitle(layout,"Missed positive slices | Processed axial grid | Solid cyan reference");
        exportPlot(f,folder,pageName("Missed_Positive_Slices",numel(rows),height(misses),first));
    end
end
falses=find(cellfun(@(e) ~isempty(e.FalsePositive),examples));
if ~isempty(falses)
    for first=1:9:numel(falses)
        selected=falses(first:min(first+8,numel(falses)));
        [f,layout]=sliceCanvas(numel(selected));
        for k=reshape(selected,1,[])
            e=examples{k}; counts=sliceCounts(e.Q);
            [peak,i]=max(counts(e.FalsePositive));
            axialPanel(nexttile(layout),e,e.FalsePositive(i), ...
                [patientLabel(M,k,"");string(sprintf('%d predicted pixels',peak))]);
        end
        sgtitle(layout,"Highest false-positive negative slice per affected case | Processed axial grid");
        exportPlot(f,folder,pageName("Negative_Slice_False_Positives",numel(selected),numel(falses),first));
    end
end

f=canvas(1150,600); layout=tiledlayout(f,1,3,'Padding','compact','TileSpacing','compact');
for col=1:3
    k=choice(col); e=examples{k};
    ax=nexttile(layout); hold(ax,'on');
    drawSurface(ax,e.R,e.A,[0 .72 .83],.44);
    drawSurface(ax,e.P,e.A,[.98 .48 .09],.31);
    axis(ax,'equal'); axis(ax,'vis3d'); axis(ax,'tight'); view(ax,3); grid(ax,'on');
    xlabel(ax,'R (mm)'); ylabel(ax,'A (mm)'); zlabel(ax,'S (mm)');
    title(ax,patientLabel(M,k,roles(col)),'Interpreter','none');
    camlight(ax,'headlight'); lighting(ax,'gouraud');
end
sgtitle(layout,'Original-grid reconstructed bladder surfaces | Cyan reference and orange prediction');
exportPlot(f,folder,'Bladder_Surfaces_3D.png');
end

function drawSurface(ax,binary,A,color,alpha)
if ~any(binary,'all'), return; end
[i,j,k]=ind2sub(size(binary),find(binary));
ix=min(i):max(i); iy=min(j):max(j); iz=min(k):max(k);
data=padarray(single(binary(ix,iy,iz)),[1 1 1],0);
p=isosurface(data,.5);
ijk=p.vertices(:,[2 1 3])+[ix(1) iy(1) iz(1)]-3;
xyz=ijk*A(1:3,1:3)'+A(1:3,4)';
patch(ax,'Faces',p.faces,'Vertices',xyz,'FaceColor',color,'FaceAlpha',alpha,'EdgeColor','none');
end

function s=pageName(stem,count,total,first)
if count==total, s=stem+".png";
else, s=stem+sprintf('_%02d.png',ceil(first/9)); end
end

function [f,layout]=sliceCanvas(count)
cols=min(3,count); rows=ceil(count/cols);
f=canvas(max(480,400*cols),max(420,340*rows));
layout=tiledlayout(f,rows,cols,'Padding','compact','TileSpacing','compact');
end

function label=patientLabel(M,k,role)
label=strtrim(role+" "+M.CaseID(k))+sprintf(' | Dice %.3f | IoU %.3f',M.Dice(k),M.IoU(k));
end

function axialPanel(ax,e,k,caption)
unet_prediction_panel(ax,e.MRI(:,:,k),e.S(:,:,k),e.Q(:,:,k),[caption;"Axial index "+k]);
daspect(ax,[1./e.Spacing(1:2) 1]);
end

function a=plane(v,dim,k)
i={':',':',':'}; i{dim}=k;
a=squeeze(v(i{:}));
end

function n=sliceCounts(v)
n=reshape(sum(v,[1 2]),[],1);
end

function f=canvas(width,height)
f=figure('Visible','off','Color','w','Position',[45 45 width height]);
end

function exportPlot(f,folder,name)
exportgraphics(f,fullfile(folder,name),'Resolution',300);
close(f);
end
