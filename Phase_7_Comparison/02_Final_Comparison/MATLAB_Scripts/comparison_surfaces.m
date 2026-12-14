function comparison_surfaces(path,d)
f=figure('Visible','off','Color','w','Position',[40 40 1450 610]);
t=tiledlayout(f,1,5,'Padding','compact','TileSpacing','compact');
t.OuterPosition=[.015 .09 .97 .73];
colors={[0 .72 .83],[.98 .48 .12],[.10 .43 .77]};
M={mesh(d.R,d.A),mesh(d.C,d.A),mesh(d.U,d.A)};
w=[M{1}.V;M{2}.V;M{3}.V];
range=[min(w,[],1)-2;max(w,[],1)+2];
titles=["Reference","Chan–Vese","U-Net","Reference + Chan–Vese","Reference + U-Net"];
sets={1,2,3,[1 2],[1 3]};
for k=1:5
    ax=nexttile(t); hold(ax,'on');
    for m=sets{k}
        patch(ax,'Faces',M{m}.F,'Vertices',M{m}.V,'FaceColor',colors{m},'FaceAlpha',.55,'EdgeColor','none');
    end
    xlim(ax,range(:,1)');ylim(ax,range(:,2)');zlim(ax,range(:,3)');
    view(ax,-39,23); daspect(ax,[1 1 1]); box(ax,'on');grid(ax,'on');
    xlabel(ax,'R (mm)');ylabel(ax,'A (mm)');zlabel(ax,'S (mm)'); title(ax,titles(k)); 
    camlight(ax,'headlight');lighting(ax,'gouraud');
end
annotation(f,'textbox',[.02 .82 .96 .15],'String',{sprintf('%s | Independent test | Original-reference-grid 3D volumes',d.ID), ...
    sprintf('Chan–Vese Dice %.3f / IoU %.3f | U-Net Dice %.3f / IoU %.3f',d.RowC.Dice,d.RowC.IoU,d.RowU.Dice,d.RowU.IoU), ...
    sprintf('Reference %.2f mL | Chan–Vese %.2f mL | U-Net %.2f mL',d.RowC.ReferenceVolume_mL,d.RowC.PredictedVolume_mL,d.RowU.PredictedVolume_mL)}, ...
    'EdgeColor','none','HorizontalAlignment','center','VerticalAlignment','middle','FontSize',12);
annotation(f,'textbox',[.02 .005 .96 .06],'String','Cyan reference | Orange Chan–Vese | Blue U-Net | Surface closure at array boundaries is for display.', ...
    'EdgeColor','none','HorizontalAlignment','center','FontSize',10);
exportgraphics(f,path,'Resolution',300);close(f);
end

function s=mesh(R,A)
[i,j,k]=ind2sub(size(R),find(R));
x=min(i):max(i);y=min(j):max(j);z=min(k):max(k);
p=isosurface(padarray(single(R(x,y,z)),[1 1 1],0),.5);
ijk=p.vertices(:,[2 1 3])+[x(1) y(1) z(1)]-3;
s=struct('F',p.faces,'V',ijk*A(1:3,1:3)'+A(1:3,4)');
end
