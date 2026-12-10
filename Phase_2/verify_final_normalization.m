function C = verify_final_normalization(renderFigures)
% Compare P1-P99.9 against saved P1-P99 results for the same 11 pilot cases.
arguments
    renderFigures (1,1) logical = true
end
here = fileparts(mfilename('fullpath'));
[source,cases] = phase2_inputs();
manifest = phase2c_manifest(cases);
selection = readCaseTable(fullfile(here,'Pilot_Case_Selection.csv'));
baseline = readCaseTable(fullfile(here,'Preprocessing_Roundtrip_Metrics.csv'));
baseline = baseline(baseline.Variant=="baseline_1mm_P99",:);
assert(height(selection)==11 && height(baseline)==11 && ...
    numel(unique(selection.CaseID))==11 && numel(unique(baseline.CaseID))==11);

cfg = jsondecode(fileread(fullfile(here,'Preprocessing_Config.json')));
cfg.InputSize = reshape(cfg.InputSize,1,[]);
cfg.UpperPercentile = 99.9;
cfg.Variant = "final_1mm_P99p9";
criteria = struct('SaturationMax_pct',5,'AcquiredSpanRetentionMin',.80, ...
    'LocalContrastAbsoluteDrop',.05,'LocalContrastRelativeRetention',.80, ...
    'MeaningfulContrastForReversal',.05,'AffineExplanationResidualMax',.002);
reports = fullfile(here,'Final_Reports');
figures = fullfile(here,'Final_Figures','Normalization');
if ~isfolder(reports), mkdir(reports); end
if ~isfolder(figures), mkdir(figures); end

for k = 1:height(selection)
    r = selection(k,:);
    assert(ismember(r.Split,["train","validation"]));
    assert(manifest.Split(manifest.CaseID==r.CaseID)==r.Split);
    current = cases(cases.CaseID==r.CaseID,:);
    [image,labels,i,m] = load_original_pair(source,current);
    b = load_processed_mri(fullfile(here,'Pilot_MAT',r.CaseID+".mat"),true);
    c = preprocess_volume(image,labels,i,m,cfg);
    assert(isequal(b.ValidFOV,c.ValidFOV) && isequal(b.ReferenceMask,c.ReferenceMask) && ...
        isequal(b.Geometry.ProcessedAffineRAS,c.Geometry.ProcessedAffineRAS));
    ring = surroundingRing(b.ReferenceMask,b.ValidFOV,b.Geometry.ProcessedSpacing_mm(1:2));
    old = measure(b,ring);
    new = measure(c,ring);
    previous = baseline(baseline.CaseID==r.CaseID,:);
    assert(height(previous)==1);
    oldValues = [old.UpperBladder_pct,old.LowerBladder_pct,old.AcquiredSpan,old.BladderSpan];
    existing = [previous.BladderUpperSaturation_pct,previous.BladderLowerSaturation_pct, ...
        previous.AcquiredIntensityP05ToP95,previous.BladderIntensityP05ToP95];
    assert(max(abs(oldValues-existing))<1e-6,'Saved baseline does not match the pilot table.');
    spanRetention = new.AcquiredSpan / old.AcquiredSpan;
    scale = diff(b.Normalization.IntensityLimits)/diff(c.Normalization.IntensityLimits);
    contrastResidual = abs(new.Contrast-scale*old.Contrast);
    spanResidual = abs(new.AcquiredSpan-scale*old.AcquiredSpan);
    ringResidual = abs(new.RingIQR-scale*old.RingIQR);
    contrastDrop = abs(old.Contrast)-abs(new.Contrast);
    contrastFlag = (contrastDrop>criteria.LocalContrastAbsoluteDrop && ...
        abs(new.Contrast)<criteria.LocalContrastRelativeRetention*abs(old.Contrast)) || ...
        (abs(old.Contrast)>=criteria.MeaningfulContrastForReversal && old.Contrast*new.Contrast<0);
    saturationFlag = max(new.UpperBladder_pct,new.LowerBladder_pct)>criteria.SaturationMax_pct;
    spanFlag = spanRetention<criteria.AcquiredSpanRetentionMin;
    reasons = strings(0,1);
    if saturationFlag, reasons(end+1)="bladder saturation"; end
    if spanFlag, reasons(end+1)="acquired contrast compression"; end
    if contrastFlag, reasons(end+1)="local contrast loss or reversal"; end
    if new.Invalid>0 || new.OutOfRange>0, reasons(end+1)="invalid or out-of-range signal"; end
    % Follow up a compression flag using actual normalization limits.
    % If contrast, global span and annulus dispersion follow the predicted
    % affine scale, the provisional flag still warrants visual review but
    % the measured compression is explained without local contrast loss.
    affineExplained = ~isempty(reasons) && ~saturationFlag && new.Invalid==0 && new.OutOfRange==0 && ...
        old.Contrast*new.Contrast>0 && ...
        max([contrastResidual,spanResidual,ringResidual])<=criteria.AffineExplanationResidualMax;
    rows(k) = struct('CaseID',r.CaseID,'Split',r.Split,'Trial',r.Trial, ...
        'BaselineUpperBladder_pct',old.UpperBladder_pct,'FinalUpperBladder_pct',new.UpperBladder_pct, ...
        'BaselineLowerBladder_pct',old.LowerBladder_pct,'FinalLowerBladder_pct',new.LowerBladder_pct, ...
        'BaselineAcquiredP05ToP95',old.AcquiredSpan,'FinalAcquiredP05ToP95',new.AcquiredSpan, ...
        'AcquiredSpanRetention',spanRetention,'BaselineBladderP05ToP95',old.BladderSpan, ...
        'FinalBladderP05ToP95',new.BladderSpan,'BaselineBladderMedian',old.BladderMedian, ...
        'FinalBladderMedian',new.BladderMedian,'BaselineSurroundMedian',old.RingMedian, ...
        'FinalSurroundMedian',new.RingMedian,'BaselineSignedMedianContrast',old.Contrast, ...
        'FinalSignedMedianContrast',new.Contrast,'AbsoluteContrastDrop',contrastDrop, ...
        'BaselineAnnulusIQR',old.RingIQR,'FinalAnnulusIQR',new.RingIQR, ...
        'PredictedAffineScale',scale,'LocalContrastAffineResidual',contrastResidual, ...
        'AcquiredSpanAffineResidual',spanResidual,'AnnulusIQRAffineResidual',ringResidual, ...
        'RingVoxels',nnz(ring),'BaselineInvalid',old.Invalid,'FinalInvalid',new.Invalid, ...
        'BaselineOutOfRange',old.OutOfRange,'FinalOutOfRange',new.OutOfRange, ...
        'ReviewFlags',strjoin(reasons," | "),'PassNumericalGate',isempty(reasons), ...
        'CompressionExplainedByAffineScale',affineExplained, ...
        'ReadyForVisualApproval',isempty(reasons) || affineExplained);
    if renderFigures
        drawNormalization(b,c,ring,rows(k),figures);
    else
        assert(isfile(fullfile(figures,"Normalization_"+r.CaseID+".png")));
    end
    fprintf('%s | saturation %.2f%% -> %.2f%% | acquired span retained %.1f%% | contrast %.3f -> %.3f\n', ...
        r.CaseID,old.UpperBladder_pct,new.UpperBladder_pct,100*spanRetention,old.Contrast,new.Contrast);
end
C = struct2table(rows);
writetable(C,fullfile(reports,'Final_Normalization_Comparison.csv'));
writeReview(fullfile(reports,'Final_Normalization_Review.txt'),C,criteria);
end

function r = readCaseTable(path)
opts = detectImportOptions(path,'TextType','string','Delimiter',',','NumHeaderLines',0);
r = readtable(path,setvartype(opts,'CaseID','string'));
end

function ring = surroundingRing(mask,valid,spacing)
% Annulus across axial planes with bladder. Convert nearest pixel offsets
% to mm using the two effective spacings. The 1 mm grid is near-isotropic.
ring = false(size(mask));
for z = find(reshape(any(mask,[1 2]),1,[]))
    [~,nearest] = bwdist(mask(:,:,z));
    [x,y] = ndgrid(1:size(mask,1),1:size(mask,2));
    [nx,ny] = ind2sub(size(mask,[1 2]),double(nearest));
    distance = hypot((x-nx)*spacing(1),(y-ny)*spacing(2));
    ring(:,:,z) = distance>=3 & distance<=8 & valid(:,:,z);
end
assert(any(ring,'all'),'No acquired surrounding annulus.');
end

function s = measure(v,ring)
acquired = v.MRI(v.ValidFOV);
bladder = v.MRI(v.ReferenceMask);
surround = v.MRI(ring);
s.Invalid = nnz(~isfinite(v.MRI));
s.OutOfRange = nnz(v.MRI<0 | v.MRI>1);
s.UpperBladder_pct = 100*nnz(bladder==1)/numel(bladder);
s.LowerBladder_pct = 100*nnz(bladder==0)/numel(bladder);
s.AcquiredSpan = double(diff(prctile(acquired(:),[5 95])));
s.BladderSpan = double(diff(prctile(bladder(:),[5 95])));
s.BladderMedian = double(median(bladder));
s.RingMedian = double(median(surround));
s.RingIQR = double(diff(prctile(surround(:),[25 75])));
s.Contrast = s.BladderMedian-s.RingMedian;
end

function drawNormalization(b,c,ring,r,folder)
g = b.Geometry;
[~,z] = max(reshape(sum(b.ReferenceMask,[1 2]),[],1));
x = g.PadBefore(1)+(1:g.AcquiredSize(1));
y = g.PadBefore(2)+(1:g.AcquiredSize(2));
sp = g.ProcessedSpacing_mm(1:2);
mask = b.ReferenceMask(x,y,z)';
local = ring(x,y,z)';
f = figure('Visible','off','Color','w','Position',[40 40 1050 850]);
tiledlayout(f,2,2,'TileSpacing','compact','Padding','compact');
windows = {b,c};
captions = [string(sprintf('P1–P99 | bladder upper clip %.2f%%',r.BaselineUpperBladder_pct)), ...
    string(sprintf('P1–P99.9 | bladder upper clip %.2f%%',r.FinalUpperBladder_pct))];
for k = 1:2
    ax = nexttile;
    w = windows{k};
    overlay_mri(ax,w.MRI(x,y,z)',mask,sp,[0 1],captions(k));
    rx = ((1:size(local,2))-.5)*sp(1);
    ry = ((1:size(local,1))-.5)*sp(2);
    contour(ax,rx,ry,double(local),[.5 .5],'Color',[1 .75 .22],'LineStyle',':','LineWidth',.8);
end
axs = gobjects(1,2);
for k = 1:2
    w = windows{k};
    ax = nexttile; axs(k)=ax;
    edges = linspace(0,1,51);
    histogram(ax,w.MRI(w.ReferenceMask),edges,'Normalization','probability', ...
        'FaceColor',[.02 .54 .65],'DisplayName','Bladder');
    hold(ax,'on');
    histogram(ax,w.MRI(ring),edges,'Normalization','probability', ...
        'FaceColor',[.86 .53 .16],'DisplayName','Surrounding annulus');
    xlabel(ax,'Normalized intensity');
    ylabel(ax,'Fraction of ROI voxels per bin');
    legend(ax,'Location','northwest');
end
linkaxes(axs,'xy'); xlim(axs(1),[0 1]);
sgtitle(f,{sprintf('%s | Native axial slice %d | Matched [0,1] display limits',r.CaseID,z), ...
    'Cyan: bladder. Dotted yellow: 3–8 mm surrounding annulus.'});
exportgraphics(f,fullfile(folder,"Normalization_"+r.CaseID+".png"),'Resolution',300);
close(f);
end

function writeReview(path,C,rule)
f = fopen(path,'wt','n','UTF-8'); assert(f>=0);
cleanup=onCleanup(@() fclose(f));
fprintf(f,'KIB4027 | FINAL NORMALIZATION DEVELOPMENT REVIEW\n\n');
fprintf(f,'Compared existing P1–P99 MATs and CSV values with P1–P99.9 on the same %d development cases. The binary masks and acquired geometry matched exactly.\n',height(C));
fprintf(f,'Saturation counts voxels reaching 0 or 1 inside the bladder. The intensity span is P95 minus P5. Local contrast is the signed difference between the bladder median and the median of a 3–8 mm in-plane acquired annulus, aggregated over bladder-positive slices.\n');
fprintf(f,'Provisional review screens: either bladder clipping endpoint above %.1f%%, acquired P5–P95 span retention below %.0f%%, local contrast loss above %.2f and retention below %.0f%%, or contrast sign reversal with baseline magnitude at least %.2f. These are engineering checks for this pilot.\n', ...
    rule.SaturationMax_pct,100*rule.AcquiredSpanRetentionMin,rule.LocalContrastAbsoluteDrop, ...
    100*rule.LocalContrastRelativeRetention,rule.MeaningfulContrastForReversal);
fprintf(f,'Candidate upper bladder saturation range %.3f–%.3f%%; lower %.3f–%.3f%%.\n', ...
    min(C.FinalUpperBladder_pct),max(C.FinalUpperBladder_pct),min(C.FinalLowerBladder_pct),max(C.FinalLowerBladder_pct));
fprintf(f,'Acquired P5–P95 span retention min/median/max %.2f%% / %.2f%% / %.2f%%.\n', ...
    100*min(C.AcquiredSpanRetention),100*median(C.AcquiredSpanRetention),100*max(C.AcquiredSpanRetention));
fprintf(f,'Maximum absolute local contrast drop %.4f. Invalid values %d; out-of-range values %d.\n\n', ...
    max(C.AbsoluteContrastDrop),sum(C.FinalInvalid),sum(C.FinalOutOfRange));
fprintf(f,'%-7s %19s %20s %20s %s\n','Case','Upper clip %','Bladder P5–P95','Local contrast','Flags');
for k = 1:height(C)
    fprintf(f,'%-7s %8.3f -> %7.3f %8.3f -> %7.3f %8.3f -> %7.3f %s\n', ...
        C.CaseID(k),C.BaselineUpperBladder_pct(k),C.FinalUpperBladder_pct(k), ...
        C.BaselineBladderP05ToP95(k),C.FinalBladderP05ToP95(k), ...
        C.BaselineSignedMedianContrast(k),C.FinalSignedMedianContrast(k),C.ReviewFlags(k));
end
fprintf(f,'\nInitial numerical screens: %d of %d cases passed without flags.\n',nnz(C.PassNumericalGate),height(C));
fprintf(f,'For flagged compression, the expected scale is the baseline clipping-window width divided by the candidate width. Compare observed contrast, acquired intensity span and annulus IQR against their expected scaled values. A residual at most %.3f of the full output scale supports uniform scaling rather than a measurable loss of local separation.\n',rule.AffineExplanationResidualMax);
for k = find(~C.PassNumericalGate)'
    fprintf(f,'  %s | span retained %.2f%% | predicted scale %.4f | residual (local, acquired, annulus) %.6f, %.6f, %.6f | explained %d.\n', ...
        C.CaseID(k),100*C.AcquiredSpanRetention(k),C.PredictedAffineScale(k), ...
        C.LocalContrastAffineResidual(k),C.AcquiredSpanAffineResidual(k),C.AnnulusIQRAffineResidual(k), ...
        C.CompressionExplainedByAffineScale(k));
end
fprintf(f,'Numerically eligible for visual approval: %d of %d. Review the matched-window figures before authorizing final export.\n',nnz(C.ReadyForVisualApproval),height(C));
end
