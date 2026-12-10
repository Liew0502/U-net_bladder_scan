function plot_intensity_alternatives(volumes,metrics,folder)
% Match slice, axes, and normalized display limits across clipping rules.
first = volumes{1};
[~,z] = max(reshape(sum(first.ReferenceMask,[1 2]),[],1));
g = first.Geometry;
x = g.PadBefore(1)+(1:g.AcquiredSize(1));
y = g.PadBefore(2)+(1:g.AcquiredSize(2));
f = figure('Visible','off','Color','white','Position',[40 40 1240 780]);
tiledlayout(f,2,3,'TileSpacing','compact','Padding','compact');
for k = 1:numel(volumes)
    v = volumes{k};
    caption = sprintf('P1–P%g | %.2f%% bladder upper clip', ...
        metrics(k).UpperPercentile,metrics(k).BladderUpperSaturation_pct);
    overlay_mri(nexttile,v.MRI(x,y,z)',v.ReferenceMask(x,y,z)', ...
        g.ProcessedSpacing_mm(1:2),[0 1],caption);
end
axesList = gobjects(1,numel(volumes));
for k = 1:numel(volumes)
    v = volumes{k};
    ax = nexttile;
    axesList(k) = ax;
    histogram(ax,v.MRI(v.ReferenceMask),linspace(0,1,61), ...
        'Normalization','probability','FaceColor',[.19 .44 .69]);
    xlabel(ax,'Normalized bladder intensity');
    ylabel(ax,'Voxel fraction per bin');
    title(ax,sprintf('Bladder P5–P95 span %.3f',metrics(k).BladderIntensityP05ToP95));
end
linkaxes(axesList,'xy');
xlim(axesList(1),[0 1]);
sgtitle(f,{sprintf('%s | Development-only clipping comparison',first.CaseID), ...
    'Identical axial slice, reference contour, and grayscale display limits.'});
exportgraphics(f,fullfile(folder,"Intensity_Review_"+first.CaseID+".png"),'Resolution',300);
close(f);
end
