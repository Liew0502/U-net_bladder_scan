function figures_chanvese_comparison(out,a,inference,manifest,ids,stages,refs,primary,O,T)
destination=fullfile(out,'Comparative_Figures');
if ~isfolder(destination), mkdir(destination); end
data=fullfile(a,'Phase_2','Final_Preprocessed_Data','Test');
[source,inventory]=phase2_inputs();
for id=["002011","002018","002010","002020","002041","002034"]
    i=find(ids==id,1); record=manifest(manifest.CaseID==id,:);
    assert(~isempty(i) && height(record)==1);
    u=load(fullfile(inference,record.OriginalGridFile));
    up=load(fullfile(inference,record.ProcessedFile));
    v=load_processed_mri(string(fullfile(data,id+".mat")));
    g=v.Geometry; s=stages{i};
    assert(isequal(g,s.Geometry) && isequal(g.ProcessedAffineRAS,up.ProcessedAffineRAS) && ...
        isequal(g.OriginalReferenceAffineRAS,u.OriginalGridAffineRAS));
    R=refs{i};
    [~,z]=max(reshape(sum(R,[1 2]),[],1));
    MRI=readNativeMRI(source,inventory(inventory.CaseID==id,:),g,v.Normalization.IntensityLimits,z);
    masks={R(:,:,z),s.OriginalGridMasks{1}(:,:,z),s.OriginalGridMasks{2}(:,:,z),primary{i}(:,:,z),u.OriginalGridPrediction(:,:,z)};
    score=patientScore(O,T,id,R,u.OriginalGridPrediction,g.OriginalReferenceAffineRAS,true);
    render(destination,id,"Original",z,MRI,masks,true(size(MRI)),score);

    processedR=map_reference_mask(R,g.OriginalReferenceAffineRAS,g.ProcessedSize,g.ProcessedAffineRAS)&v.ValidFOV;
    mapped=g.OriginalReferenceToProcessed*[floor(size(R,1)/2);floor(size(R,2)/2);z-1;1];
    z=min(size(v.MRI,3),max(1,round(mapped(3))+1));
    masks={processedR(:,:,z),s.ProcessedMasks{1}(:,:,z),s.ProcessedMasks{2}(:,:,z), ...
        s.ProcessedMasks{3}(:,:,z),up.ProcessedPrediction(:,:,z)};
    score=patientScore(O,T,id,R,u.OriginalGridPrediction,g.OriginalReferenceAffineRAS,false);
    render(destination,id,"Processed",z,v.MRI(:,:,z),masks,v.ValidFOV(:,:,z),score);
end
end

function image=readNativeMRI(root,row,g,limits,z)
info=niftiinfo(fullfile(root,row.ImagePath));
ig=nifti_geometry(info);
V=scaled_intensities(niftiread(info),info);
assert(isequal(size(V),g.OriginalMRISize) && max(abs(ig.Affine-g.OriginalMRIAffineRAS),[],'all')<1e-8);
A=g.OriginalReferenceAffineRAS;
[x,y]=ndgrid(0:g.OriginalReferenceSize(1)-1,0:g.OriginalReferenceSize(2)-1);
xyz=ig.Affine\A*[x(:)';y(:)';repmat(z-1,1,numel(x));ones(1,numel(x))]+[1;1;1;0];
val=interpn(double(V),xyz(1,:),xyz(2,:),xyz(3,:),'linear',limits(1));
image=reshape(max(0,min(1,(val-limits(1))/diff(limits))),size(x));
end

function score=patientScore(O,T,id,ref,unet,A,isOriginal)
score=strings(1,4);
for k=1:3
    row=T{k}(T{k}.CaseID==id & T{k}.Subset=="Test",:);
    if k==3 && isOriginal, row=O(O.CaseID==id,:); end
    score(k)=sprintf('3D Dice %.3f | IoU %.3f',row.Dice,row.IoU);
end
m=test_segmentation_metrics(unet,ref,A);
score(4)=sprintf('3D Dice %.3f | IoU %.3f',m.Dice,m.IoU);
end

function render(folder,id,grid,z,MRI,parts,valid,score)
f=figure('Visible','off','Color','w','Position',[50 50 1450 680]);
l=tiledlayout(f,2,6,'Padding','loose','TileSpacing','compact');
l.OuterPosition=[.02 .08 .96 .80];
r=parts{1};
titles=["MRI","Reference","Initial Chan–Vese","Raw Chan–Vese","Postprocessed Chan–Vese","U-Net"];
if grid=="Original", label="Supplied primary final";
else, label="Reproduced final"; end
for j=1:6
    ax=nexttile(l,j);
    imagesc(ax,MRI',[0 1]); colormap(ax,gray); axis(ax,'image','off'); hold(ax,'on');
    if j>=2 && any(r,'all')
        contour(ax,double(r'),[.5 .5],'LineWidth',1,'Color',[0 .83 .93]);
    end
    if j>=3
        q=parts{j-1};
        if any(q,'all'), contour(ax,double(q'),[.5 .5],'LineStyle','--','LineWidth',1.2,'Color',[1 .45 .06]); end
        txt={char(titles(j)),char(score(j-2))};
        if j==5, txt{end+1}=char(label); end
        title(ax,txt,'FontSize',9);
        ax=nexttile(l,j+6);
        image(ax,errorRGB(r,q,valid)); axis(ax,'image','off');
        title(ax,'Pixel disagreement','FontSize',9);
    elseif j==2
        title(ax,'Reference contour','FontSize',9);
        ax=nexttile(l,j+6); imagesc(ax,r',[0 1]); colormap(ax,gray); axis(ax,'image','off');
        title(ax,'Binary reference','FontSize',9);
    else
        title(ax,'MRI','FontSize',9);
    end
end
annotation(f,'textbox',[.04 .89 .92 .09],'String', ...
    sprintf('%s | %s grid | Axial slice %d | Metrics on original grid',id,grid,z), ...
    'HorizontalAlignment','center','VerticalAlignment','middle','FontSize',14,'EdgeColor','none');
annotation(f,'textbox',[.02 .005 .96 .07],'String', ...
    'Solid cyan reference | Dashed orange prediction | Green TP | Red FP | Blue FN | Black TN', ...
    'HorizontalAlignment','center','FontSize',11,'EdgeColor','none');
exportgraphics(f,fullfile(folder,id+"_"+grid+"_Grid_Comparison.png"),'Resolution',300);
close(f);
end

function rgb=errorRGB(r,q,F)
rgb=uint8(cat(3,235*(~r&q&F)',200*(r&q&F)',245*(r&~q&F)'));
end
