function unet_prediction_panel(ax,x,ref,pred,caption)
imagesc(ax,x',[0 1]); colormap(ax,gray(256)); axis(ax,'image','off'); hold(ax,'on');
if any(ref,'all'), contour(ax,double(ref'),[.5 .5],'Color',[0 .88 .95],'LineWidth',1.3); end
if any(pred,'all'), contour(ax,double(pred'),[.5 .5],'Color',[1 .52 .1],'LineStyle','--','LineWidth',1.1); end
title(ax,caption,'Interpreter','none');
end
