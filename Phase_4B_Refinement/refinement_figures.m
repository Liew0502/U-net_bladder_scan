function refinement_figures(out,curves,summary)
folder=fullfile(out,'Figures');
if ~isfolder(folder), mkdir(folder); end
for metric=["Dice","IoU"]
    [f,ax]=axesForPlot();
    scores=summary.("Best"+metric);
    yline(ax,scores(1),'--','Color',[.30 .30 .30],'DisplayName','Epoch-10 fallback');
    for arm=curves
        errorbar(ax,arm.H.Epoch,arm.H.("Mean"+metric),arm.H.("SD"+metric),'-o', ...
            'MarkerSize',4,'LineWidth',1.1,'DisplayName',arm.Name);
    end
    xlabel(ax,'Epoch'); ylabel(ax,metric);
    title(ax,"Original-grid validation "+metric+" | patient mean ± SD");
    ylim(ax,[0 1.02]);
    writePlot(f,ax,folder,"Validation_"+metric+".png");
end

[f,ax]=axesForPlot();
colors=lines(numel(curves));
k=0;
for arm=curves
    k=k+1;
    plot(ax,arm.H.Epoch,arm.H.TrainLoss,'-','Color',colors(k,:), ...
        'LineWidth',1.4,'DisplayName',arm.Name+" training");
    plot(ax,arm.H.Epoch,arm.H.CommonValidationLoss,'--','Color',colors(k,:), ...
        'LineWidth',1.4,'DisplayName',arm.Name+" common validation");
end
xlabel(ax,'Epoch'); ylabel(ax,'Loss'); title(ax,'Training and common validation loss');
writePlot(f,ax,folder,"Training_Validation_Loss.png");

[f,ax]=axesForPlot();
for arm=curves
    g=arm.D.RawGradientNorm;
    plot(ax,arm.D.Update,max(g,1e-8),'.','MarkerSize',4,'DisplayName',arm.Name);
    bad=arm.D.Status~="applied";
    if any(bad)
        scatter(ax,arm.D.Update(bad),arm.D.RawGradientNorm(bad),40,'kx','LineWidth',1.5, ...
            'DisplayName',arm.Name+" rejected");
    end
end
set(ax,'YScale','log'); xlabel(ax,'Adam iteration'); ylabel(ax,'Raw gradient L2');
title(ax,'Per-update gradient norms | display floor 10^{-8}'); writePlot(f,ax,folder,"Gradient_Monitoring.png");

[f,ax]=axesForPlot();
for arm=curves
    [update,~,group]=unique(arm.A.Update);
    peak=splitapply(@max,arm.A.MaxAbs,group);
    plot(ax,update,max(peak,realmin),'.-','LineWidth',1.2,'DisplayName',arm.Name);
end
set(ax,'YScale','log'); xlabel(ax,'Adam iteration'); ylabel(ax,'Maximum absolute activation');
title(ax,'Maximum across inspected feature layers'); writePlot(f,ax,folder,"Activation_Monitoring.png");
end

function [f,ax]=axesForPlot()
f=figure('Visible','off','Color','w','Position',[50 50 1080 620]);
ax=axes(f); hold(ax,'on');
end

function writePlot(f,ax,folder,name)
grid(ax,'on'); legend(ax,'Location','best','Interpreter','none');
exportgraphics(f,fullfile(folder,name),'Resolution',300); close(f);
end
