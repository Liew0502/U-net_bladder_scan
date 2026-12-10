function final_patient_surfaces(path,base,R,P,score,g)
f=figure('Visible','off','Color','w','Position',[40 40 1270 630]);
l=tiledlayout(f,1,3,'Padding','loose','TileSpacing','compact');
l.OuterPosition=[0 .06 1 .78];
affine=g.OriginalReferenceAffineRAS;
cyan=[0 .66 .80]; orange=[1 .46 .11];
[fr,vr]=mesh(R,affine); [fp,vp]=mesh(P,affine);
all=[vr;vp]; ranges=[min(all,[],1)-3;max(all,[],1)+3];
for i=1:3
    ax=nexttile(l); hold(ax,'on');
    if i~=2
        patch(ax,'Faces',fr,'Vertices',vr,'FaceColor',cyan,'FaceAlpha',.54,'EdgeColor','none');
    end
    if i~=1 && ~isempty(fp)
        patch(ax,'Faces',fp,'Vertices',vp,'FaceColor',orange,'FaceAlpha',.42,'EdgeColor','none');
    end
    xlim(ax,ranges(:,1)'); ylim(ax,ranges(:,2)'); zlim(ax,ranges(:,3)');
    daspect(ax,[1 1 1]); view(ax,-39,23); grid(ax,'on'); box(ax,'on');
    xlabel(ax,'R (mm)'); ylabel(ax,'A (mm)'); zlabel(ax,'S (mm)');
    titles=["Reference","Prediction","Combined"]; title(ax,titles(i));
    camlight(ax,'headlight'); lighting(ax,'gouraud');
end
ml=abs(det(affine(1:3,1:3)))/1000;
annotation(f,'textbox',[0 .85 1 .14],'String',{base, ...
    sprintf('Original reference grid | Patient Dice %.3f | IoU %.3f | Reference %.2f mL | Predicted %.2f mL',score,nnz(R)*ml,nnz(P)*ml)}, ...
    'EdgeColor','none','HorizontalAlignment','center','VerticalAlignment','middle','FontSize',12);
annotation(f,'textbox',[0 .01 1 .05],'String','Zero-padding closes surfaces at array boundaries for rendering only.', ...
    'EdgeColor','none','HorizontalAlignment','center','FontSize',10);
exportgraphics(f,path,'Resolution',300); close(f);
end

function [F,V]=mesh(mask,A)
if ~any(mask,'all'), F=[]; V=zeros(0,3); return; end
[i,j,k]=ind2sub(size(mask),find(mask));
x=min(i):max(i); y=min(j):max(j); z=min(k):max(k);
p=isosurface(padarray(single(mask(x,y,z)),[1 1 1],0),.5);
ijk=p.vertices(:,[2 1 3])+[x(1) y(1) z(1)]-3;
V=ijk*A(1:3,1:3)'+A(1:3,4)'; F=p.faces;
end
