function overlay_mri(ax, img, mask, spacing, window, caption)
% Plot a transposed native plane with physical pixel aspect ratio.
x = ((1:size(img,2))-0.5)*spacing(1);
y = ((1:size(img,1))-0.5)*spacing(2);
imagesc(ax,x,y,img);
colormap(ax,gray(256));
if window(2)>window(1), clim(ax,window); end
axis(ax,'image');
set(ax,'XTick',[],'YTick',[],'YDir','normal');
hold(ax,'on');
if any(mask,'all')
    contour(ax,x,y,double(mask),[.5 .5],'Color',[0 .9 .95],'LineWidth',1);
end
title(ax,caption,'Interpreter','none');
end
