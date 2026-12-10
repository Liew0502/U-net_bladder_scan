function plot_preprocessing_pilot(v,d,labels,restored,metric,folder)
% Diagnostic figure on acquired physical axes. HU-style absolute units are
% not implied; MRI values are arbitrary before normalization.
g = v.Geometry;
rawRef = map_reference_mask(labels==1,g.OriginalReferenceAffineRAS, ...
    size(d.OrderedMRI),d.OrderedAffineRAS);
displayRestored = map_reference_mask(restored,g.OriginalReferenceAffineRAS, ...
    size(d.OrderedMRI),d.OrderedAffineRAS);
[~,z] = max(reshape(sum(rawRef,[1 2]),[],1));
px = g.PadBefore(1)+(1:g.AcquiredSize(1));
py = g.PadBefore(2)+(1:g.AcquiredSize(2));
stageMask = v.ReferenceMask(px,py,z);
lohi = v.Normalization.IntensityLimits;
original = d.OrderedMRI(:,:,z)';
sp = d.OrderedSpacing_mm(1:2);
ps = g.ProcessedSpacing_mm(1:2);
f = figure('Visible','off','Color','white','Position',[40 40 1260 1090]);
tiledlayout(f,3,3,'TileSpacing','compact','Padding','compact');
overlay_mri(nexttile,original,rawRef(:,:,z)',sp,lohi,'Original MRI and bladder contour');
overlay_mri(nexttile,d.ResampledMRI(:,:,z)',stageMask',ps,lohi,'In-plane resampling');
overlay_mri(nexttile,d.NormalizedMRI(:,:,z)',stageMask',ps,[0 1],'After percentile normalization');
ax = nexttile;
overlay_mri(ax,v.MRI(:,:,z)',v.ReferenceMask(:,:,z)',ps,[0 1],'Padded 256 x 256');
rectangle(ax,'Position',[g.PadBefore.*ps, g.AcquiredSize(1:2).*ps], ...
    'EdgeColor',[.95 .72 .15],'LineWidth',1.3,'LineStyle','--');
overlay_mri(nexttile,original,displayRestored(:,:,z)',sp,lohi,'Restored reference on original MRI');
ax = nexttile;
overlay_mri(ax,original,rawRef(:,:,z)',sp,lohi,'Reference round-trip differences');
lost = rawRef(:,:,z) & ~displayRestored(:,:,z);
gained = ~rawRef(:,:,z) & displayRestored(:,:,z);
[lx,ly] = find(lost); [gx,gy] = find(gained);
plot(ax,(lx-.5)*sp(1),(ly-.5)*sp(2),'.','Color',[1 .28 .2],'MarkerSize',9);
plot(ax,(gx-.5)*sp(1),(gy-.5)*sp(2),'.','Color',[.9 .35 1],'MarkerSize',9);
if isempty(lx) && isempty(gx)
    subtitle(ax,'No changed voxels on this slice');
else
    subtitle(ax,'Orange: lost. Purple: gained.');
end

nexttile;
histogram(d.OrderedMRI(:),80,'Normalization','probability','FaceColor',[.19 .44 .69]);
hold on; xline(lohi(1),'--'); xline(lohi(2),'--');
xlabel('Original MRI intensity'); ylabel('Voxel fraction per bin');
title('Original volume intensity');
nexttile;
histogram(v.MRI(v.ValidFOV),linspace(0,1,81),'Normalization','probability','FaceColor',[.19 .44 .69]);
xlabel('Normalized MRI intensity'); ylabel('Voxel fraction per bin');
title('Normalized acquired intensity');
ax = nexttile; axis(ax,'off');
text(ax,.04,.91,{
    sprintf('Native axial index %d',z)
    sprintf('Acquired matrix %d x %d',g.AcquiredSize(1:2))
    sprintf('In-plane spacing %.3f x %.3f mm',ps)
    sprintf('Original bladder volume %.2f mL',metric.OriginalBladderVolume_mL)
    sprintf('Processed volume change %+.2f%%',metric.VolumeChange_pct)
    sprintf('Round-trip Dice %.4f | IoU %.4f',metric.RoundtripDice,metric.RoundtripIoU)
    sprintf('Bladder at upper clip %.2f%%',metric.BladderUpperSaturation_pct)
    },'Units','normalized','VerticalAlignment','top','FontSize',10);
phaseCaption = "shared preprocessing pilot";
if startsWith(v.Variant,"final_")
    p = v.Normalization.Percentiles;
    phaseCaption = sprintf('final shared preprocessing | P%g–P%g',p(1),p(2));
end
sgtitle(f,{sprintf('%s | %s | %s',v.CaseID,v.Split,phaseCaption), ...
    'Cyan: reference bladder contour. Dashed yellow: acquired field of view.'});
exportgraphics(f,fullfile(folder,"Pilot_"+v.CaseID+".png"),'Resolution',300);
close(f);
end
