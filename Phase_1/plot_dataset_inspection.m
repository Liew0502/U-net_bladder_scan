function plot_dataset_inspection(T, datasetRoot, outputDir)
% Render diagnostic plots. Data windows and orientation are display-only.
plotDir = fullfile(outputDir, 'Figures');
if ~isfolder(plotDir), mkdir(plotDir); end
valid = T.ImageRead;
paired = find(T.ImageRead & T.MaskRead & T.GridMatch & T.HasBladder);

f = newFigure(1100, 500);
tiledlayout(f,1,2,'TileSpacing','compact','Padding','compact');
nexttile; hold on;
for field = ["Spacing1_mm","Spacing2_mm","Spacing3_mm"]
    histogram(T.(field)(valid), 0:0.1:4, 'DisplayName', field);
end
xlabel('Voxel spacing (mm, inferred where units are absent)');
ylabel('MRI volumes'); title('Spacing by array axis'); legend('Interpreter','none');
nexttile; histogram(T.ThroughToInPlane(valid), 'BinWidth',0.5);
xlabel('Through-plane / mean in-plane spacing'); ylabel('MRI volumes');
title('Voxel anisotropy');
saveFigure(f, plotDir, '01_Voxel_Spacing');

f = newFigure(1100, 500);
tiledlayout(f,1,2,'TileSpacing','compact','Padding','compact');
nexttile; histogram(T.Dim1(valid),'BinWidth',10);
xlabel('Pixels along array axis 1'); ylabel('MRI volumes');
title('In-plane dimensions (square in this subset)');
nexttile; histogram(T.SliceCount(valid),'BinWidth',2);
xlabel('Native slices per volume'); ylabel('MRI volumes'); title('Slice counts');
saveFigure(f, plotDir, '02_Image_Dimensions');

f = newFigure(1100, 500);
tiledlayout(f,1,2,'TileSpacing','compact','Padding','compact');
nexttile; histogram(T.BladderVolume_mL(T.MaskRead), 'NumBins',12);
xlabel('Reference bladder volume (mL)'); ylabel('Masks');
title('Bladder volume');
nexttile; histogram(T.ForegroundPercent(T.MaskRead), 'NumBins',12);
xlabel('Reference bladder voxels (% of scan)'); ylabel('Masks');
title('Bladder class prevalence');
saveFigure(f, plotDir, '03_Bladder_Distributions');

if isempty(paired), return; end
[~, order] = sort(T.BladderVolume_mL(paired));
ordered = paired(order);
examples = ordered([1, ceil(numel(ordered)/2), end]);
category = ["Small","Typical","Large"];
f = newFigure(1200, 1080);
tiledlayout(f,3,3,'TileSpacing','compact','Padding','compact');
for k = 1:3
    r = T(examples(k),:);
    [mri, bladder, spacing] = loadForDisplay(r, datasetRoot);
    axial = peakSlice(bladder, 3);
    coronal = peakSlice(bladder, 2);
    sagittal = peakSlice(bladder, 1);
    header = sprintf('%s | %s | %.1f mL', category(k), r.CaseID, r.BladderVolume_mL);
    drawOverlay(nexttile, mri(:,:,axial)', bladder(:,:,axial)', spacing([1 2]), header + " | axial");
    drawOverlay(nexttile, squeeze(mri(:,coronal,:))', squeeze(bladder(:,coronal,:))', spacing([1 3]), "Coronal");
    drawOverlay(nexttile, squeeze(mri(sagittal,:,:))', squeeze(bladder(sagittal,:,:))', spacing([2 3]), "Sagittal");
end
sgtitle(f,{'Reference bladder contours on MRI', ...
    'RAS-oriented native views, approximating anatomical planes in tilted scans'});
saveFigure(f, plotDir, '04_Bladder_Examples_Three_Planes');

r = T(examples(2),:);
[mri, bladder, spacing] = loadForDisplay(r, datasetRoot);
positive = reshape(any(bladder,[1 2]),[],1);
[~, peak] = max(reshape(sum(bladder,[1 2]),[],1));
negatives = find(~positive);
if ~isempty(negatives)
    [~, nearest] = min(abs(negatives-peak));
    negative = negatives(nearest);
    f = newFigure(900, 470);
    tiledlayout(f,1,2,'TileSpacing','compact','Padding','compact');
    drawOverlay(nexttile, mri(:,:,peak)', bladder(:,:,peak)', spacing([1 2]), ...
        sprintf('%s | Axial %d | Bladder-positive', r.CaseID, peak));
    drawOverlay(nexttile, mri(:,:,negative)', bladder(:,:,negative)', spacing([1 2]), ...
        sprintf('%s | Axial %d | Bladder-negative', r.CaseID, negative));
    saveFigure(f, plotDir, '05_Positive_and_Negative_Slices');
end

f = newFigure(1100, 930);
tiledlayout(f,3,2,'TileSpacing','compact','Padding','compact');
[~, low] = min(T.P99, [], 'omitnan');
[~, middle] = min(abs(T.P99-median(T.P99,'omitnan')), [], 'omitnan');
[~, high] = max(T.P99, [], 'omitnan');
for k = [low middle high]
    r = T(k,:);
    info = niftiinfo(fullfile(datasetRoot, r.ImagePath));
    values = scaled_intensities(niftiread(info),info);
    values = values(isfinite(values));
    nexttile; histogram(values, 80, 'Normalization','probability');
    xlabel('MRI intensity'); ylabel('Voxel fraction per bin');
    title(sprintf('%s | Full range | %.1f%% exact zeros', r.CaseID, r.ZeroPercent));
    nexttile; histogram(values, linspace(r.P005,r.P995,81), 'Normalization','count');
    xlabel('MRI intensity'); ylabel('Voxel count per bin');
    title(sprintf('%s | Displayed range P0.5–P99.5', r.CaseID));
end
saveFigure(f, plotDir, '06_Intensity_Histograms');

% For each usable pair, review one peak-area slice and an orthogonal view.
for first = 1:12:numel(paired)
    selected = paired(first:min(first+11, numel(paired)));
    if isempty(selected), continue; end
    f = newFigure(1450, 350*ceil(numel(selected)/3));
    layout = tiledlayout(f,ceil(numel(selected)/3),6,'TileSpacing','compact','Padding','compact');
    for index = selected'
        r = T(index,:);
        [mri, bladder, spacing] = loadForDisplay(r, datasetRoot);
        z = peakSlice(bladder,3);
        y = peakSlice(bladder,2);
        drawOverlay(nexttile(layout), mri(:,:,z)', bladder(:,:,z)', spacing([1 2]), r.CaseID + " axial");
        drawOverlay(nexttile(layout), squeeze(mri(:,y,:))', squeeze(bladder(:,y,:))', spacing([1 3]), "Coronal");
    end
    sgtitle(f,'Alignment review | Label 1 contours at peak bladder area');
    saveFigure(f, plotDir, sprintf('07_Alignment_Review_%02d', ceil(first/12)));
end

% Keep header-discrepant pairs visible for manual review. These panels
% deliberately use matched indices and do not claim world-space agreement.
discrepant = find(T.ImageRead & T.MaskRead & ~T.GridMatch & T.HasBladder & ...
    isfinite(T.CornerDelta_mm) & T.CornerDelta_maskVoxels < 0.5);
if ~isempty(discrepant)
    f = newFigure(1030, 390*numel(discrepant));
    layout = tiledlayout(f,numel(discrepant),2,'TileSpacing','compact','Padding','compact');
    for index = discrepant'
        r = T(index,:);
        [mri, bladder, spacing] = loadForDisplay(r, datasetRoot);
        z = peakSlice(bladder,3);
        y = peakSlice(bladder,2);
        label = sprintf('%s | %.3f mm corner offset', r.CaseID, r.CornerDelta_mm);
        drawOverlay(nexttile(layout), mri(:,:,z)', bladder(:,:,z)', spacing([1 2]), label + " | axial");
        drawOverlay(nexttile(layout), squeeze(mri(:,y,:))', squeeze(bladder(:,y,:))', spacing([1 3]), "Coronal");
    end
    sgtitle(f,{'Header discrepancies | Diagnostic overlays', ...
        'Same voxel indices shown, with no spatial correction'});
    saveFigure(f, plotDir, '08_Header_Discrepancy_Review');
end
end

function [mri, bladder, spacing] = loadForDisplay(row, root)
info = niftiinfo(fullfile(root,row.ImagePath));
maskInfo = niftiinfo(fullfile(root,row.MaskPath));
g = nifti_geometry(info);
mri = permute(scaled_intensities(niftiread(info),info), g.OrderRAS);
bladder = permute(scaled_intensities(niftiread(maskInfo),maskInfo) == 1, g.OrderRAS);
for dim = find(g.FlipRAS(:))'
    mri = flip(mri,dim);
    bladder = flip(bladder,dim);
end
spacing = g.Spacing(g.OrderRAS);
end

function index = peakSlice(mask, dim)
[~, index] = max(reshape(sum(mask,setdiff(1:3,dim)),[],1));
end

function drawOverlay(ax, image, mask, spacing, label)
x = (0:size(image,2)-1)*spacing(1);
y = (0:size(image,1)-1)*spacing(2);
window = prctile(image(isfinite(image)),[1 99.5]);
imagesc(ax,x,y,image);
if window(1) < window(2), clim(ax,window); end
colormap(ax,gray(256)); axis(ax,'image','off');
set(ax,'YDir','normal');
hold(ax,'on');
if any(mask,'all'), contour(ax,x,y,double(mask),[0.5 0.5],'Color',[0.1 0.95 0.9],'LineWidth',1); end
title(ax,label,'Interpreter','none');
end

function f = newFigure(width,height)
f = figure('Visible','off','Color','w','Position',[50 50 width height]);
end

function saveFigure(f, folder, name)
exportgraphics(f,fullfile(folder,name + ".png"),'Resolution',300);
close(f);
end
