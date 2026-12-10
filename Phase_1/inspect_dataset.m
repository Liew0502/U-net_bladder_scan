function inventory = inspect_dataset(datasetRoot, outputDir)
% Inspect lecturer-provided NIfTI data in place. Run inspect_dataset from here.
% Paths in the CSV are relative to datasetRoot. No data files are written.
here = fileparts(mfilename('fullpath'));
if nargin < 1
    datasetRoot = fullfile(fileparts(here), 'dataAndMask-20261129T064325Z-1-001');
end
if nargin < 2
    outputDir = here;
end
assert(isfolder(datasetRoot), 'Dataset folder not found: %s', datasetRoot);
if ~isfolder(outputDir), mkdir(outputDir); end
datasetRoot = char(java.io.File(char(datasetRoot)).getCanonicalPath());
outputDir = char(java.io.File(char(outputDir)).getCanonicalPath());
assert(~strcmpi(outputDir, datasetRoot) && ...
    ~startsWith(lower(outputDir), lower([datasetRoot filesep])), ...
    'Choose an output folder outside the original data tree.');

files = dir(fullfile(datasetRoot, '**', '*'));
files = files(~[files.isdir]);
names = string({files.name})';
tokens = regexp(cellstr(names), '^(\d+)_(img|mask)\.nii$', 'tokens', 'once');
paths = string(fullfile({files.folder}, {files.name}))';
relativePaths = extractAfter(paths, strlength(string(datasetRoot)) + 1);
ids = strings(size(names));
roles = strings(size(names));
for k = find(~cellfun(@isempty, tokens))'
    ids(k) = tokens{k}{1};
    roles(k) = tokens{k}{2};
end
caseIDs = unique(ids(ids ~= ""));
assert(~isempty(caseIDs), 'No files match <id>_img.nii or <id>_mask.nii.');
rows = repmat(emptyRow(), numel(caseIDs), 1);
for k = 1:numel(caseIDs)
    row = emptyRow();
    row.CaseID = caseIDs(k);
    row.FilenamePrefix = extractBefore(row.CaseID, 4);
    % Cross-check of these exact 50 IDs against both Zenodo v1 index files.
    number = str2double(row.CaseID);
    if strlength(row.CaseID) == 6 && ismember(number, [1000:1006 2000 2002:2043])
        row.InstitutionCode = 1;
        row.TrialCode = floor(number / 1000);
    end
    im = find(ids == row.CaseID & roles == "img");
    mk = find(ids == row.CaseID & roles == "mask");
    row.ImageFiles = numel(im);
    row.MaskFiles = numel(mk);
    row.ImagePath = strjoin(relativePaths(im), " | ");
    row.MaskPath = strjoin(relativePaths(mk), " | ");
    if numel(im) == 1
        try
            [image, imageInfo, imageGeo, row.ImageSHA256, row.ImagePayloadSHA256] = readVolume(paths(im));
            row = imageStatistics(row, image, imageInfo, imageGeo);
            row.ImageRead = true;
        catch err
            row = flag(row, "MRI read or analysis failed: " + err.message);
        end
    else
        row = flag(row, "MRI file count: " + numel(im));
    end
    if numel(mk) == 1
        try
            [labels, maskInfo, maskGeo, row.MaskSHA256, row.MaskPayloadSHA256] = readVolume(paths(mk));
            row = maskStatistics(row, labels, maskInfo, maskGeo);
            row.MaskRead = true;
        catch err
            row = flag(row, "Mask read or analysis failed: " + err.message);
        end
    else
        row = flag(row, "Mask file count: " + numel(mk));
    end
    if row.ImageRead && row.MaskRead
        row = compareGrids(row, image, imageGeo, scaled_intensities(labels, maskInfo), maskGeo);
    end
    rows(k) = row;
    fprintf('%s (%d/%d)\n', row.CaseID, k, numel(caseIDs));
end

inventory = struct2table(rows);
inventory = flagOutliers(inventory);
writetable(inventory, fullfile(outputDir, 'Dataset_Inventory.csv'));
write_phase1_reports(inventory, relativePaths(ids == ""), datasetRoot, outputDir);
plot_dataset_inspection(inventory, datasetRoot, outputDir);
end

function r = emptyRow()
r = struct;
textFields = ["CaseID","FilenamePrefix","ImagePath","MaskPath","ImageSHA256", ...
    "MaskSHA256","ImagePayloadSHA256","MaskPayloadSHA256","ImageType","MaskType","ImageForm","MaskForm","ImageUnits", ...
    "MaskUnits","ImageAxisCodes","MaskAxisCodes","ImageAffineRAS","MaskAffineRAS", ...
    "AcquisitionPlane","MaskPlane","Labels","Flags"];
for field = textFields, r.(field) = ""; end
logicalFields = ["ImageRead","MaskRead","GridMatch","HasBladder","ConstantMRI"];
for field = logicalFields, r.(field) = false; end
numericFields = ["ImageFiles","MaskFiles","InstitutionCode","TrialCode","Dim1","Dim2","Dim3","Spacing1_mm", ...
    "Spacing2_mm","Spacing3_mm","FOV1_mm","FOV2_mm","FOV3_mm", ...
    "InPlaneMin_mm","InPlaneMax_mm","ThroughPlane_mm","ThroughToInPlane", ...
    "ThroughAxis","AxialAxis","AxialObliquity_deg","AcquisitionObliquity_deg","SliceCount", ...
    "AxialSlices","ImageQFormCode","ImageSFormCode","MaskQFormCode","MaskSFormCode", ...
    "MaskDim1","MaskDim2","MaskDim3","MaskSpacing1_mm","MaskSpacing2_mm", ...
    "MaskSpacing3_mm","CornerDelta_mm","CornerDelta_maskVoxels","OriginDelta_mm", ...
    "MRIInvalid","MRIMin","MRIMax","MRIMean", ...
    "MRISD","P005","P01","P05","P50","P95","P99","P995","NonzeroP01","NonzeroP99", ...
    "ZeroPercent","NegativePercent","CornerMedian","CornerZeroPercent","ScaleSlope", ...
    "ScaleIntercept","MaskInvalid","BladderVoxels","BladderVolume_mL","MaskAxialSlices", ...
    "PositiveAxialSlices","NegativeAxialSlices","ForegroundPercent","ForegroundToBackground", ...
    "Components26","LargestComponentPercent","SecondComponentVoxels","SmallComponentCount", ...
    "BladderTouchesArrayEdge","BladderTouchesAxialEnd","FirstAxialSliceBladderVoxels", ...
    "LastAxialSliceBladderVoxels","BladderInsideMRIExactZeroPercent", ...
    "PatientCoverageX_mm","PatientCoverageY_mm","PatientCoverageZ_mm"];
for field = numericFields, r.(field) = NaN; end
end

function [volume, header, geo, sha, payloadSHA] = readVolume(path)
header = niftiinfo(path);
volume = niftiread(header);
assert(ndims(volume) == 3, 'Expected a three-dimensional volume.');
assert(isequal(size(volume), double(header.ImageSize)), 'Header and payload sizes disagree.');
geo = nifti_geometry(header);
% File fingerprints detect byte-identical copies across different case IDs.
fid = fopen(path, 'rb');
assert(fid >= 0, 'Cannot open NIfTI file for fingerprinting.');
cleanup = onCleanup(@() fclose(fid));
bytes = fread(fid, Inf, '*uint8');
offset = double(header.raw.vox_offset);
payloadSize = numel(volume) * double(header.BitsPerPixel) / 8;
assert(offset >= 352 && offset + payloadSize <= numel(bytes), 'Truncated or invalid NIfTI payload.');
sha = sha256(bytes);
payloadSHA = sha256(bytes(offset + (1:payloadSize)));
end

function hex = sha256(bytes)
digest = java.security.MessageDigest.getInstance('SHA-256');
result = typecast(digest.digest(typecast(bytes, 'int8')), 'uint8');
hex = string(lower(reshape(dec2hex(result, 2).', 1, [])));
end

function r = imageStatistics(r, volume, info, g)
r.ImageType = string(class(volume));
r.ImageForm = g.Form;
r.ImageUnits = g.Units;
r.ImageAxisCodes = g.AxisCodes;
r.ImageAffineRAS = g.AffineText;
r.ImageQFormCode = g.QCode;
r.ImageSFormCode = g.SCode;
s = size(volume);
r.Dim1 = s(1); r.Dim2 = s(2); r.Dim3 = s(3);
r.Spacing1_mm = g.Spacing(1); r.Spacing2_mm = g.Spacing(2); r.Spacing3_mm = g.Spacing(3);
fov = s .* g.Spacing;
r.FOV1_mm = fov(1); r.FOV2_mm = fov(2); r.FOV3_mm = fov(3);
coverage = abs(g.Affine(1:3,1:3)) * s';
r.PatientCoverageX_mm = coverage(1);
r.PatientCoverageY_mm = coverage(2);
r.PatientCoverageZ_mm = coverage(3);
r.AcquisitionPlane = g.Plane;
r.ThroughAxis = g.ThroughAxis;
r.AxialAxis = g.AxialAxis;
r.AxialObliquity_deg = g.AxialObliquity;
r.AcquisitionObliquity_deg = g.ThroughObliquity;
if isfinite(g.ThroughAxis)
    inPlane = g.Spacing(setdiff(1:3, g.ThroughAxis));
    r.InPlaneMin_mm = min(inPlane);
    r.InPlaneMax_mm = max(inPlane);
    r.ThroughPlane_mm = g.Spacing(g.ThroughAxis);
    r.ThroughToInPlane = r.ThroughPlane_mm / mean(inPlane);
    r.SliceCount = s(g.ThroughAxis);
end
if isfinite(g.AxialAxis), r.AxialSlices = s(g.AxialAxis); end
if g.Form == "none", r = flag(r, "No coded MRI spatial transform"); end
if g.DualFormDelta > 0.01, r = flag(r, "MRI qform and sform disagree"); end
if g.SpacingHeaderDelta > 0.01, r = flag(r, "MRI transform and pixdim spacing disagree"); end

% Apply NIfTI scaling explicitly to niftiread's stored voxel values.
[v, r.ScaleSlope, r.ScaleIntercept] = scaled_intensities(volume, info);
finite = isfinite(v);
r.MRIInvalid = nnz(~finite);
x = v(finite);
if r.MRIInvalid > 0, r = flag(r, "Nonfinite MRI voxels"); end
if isempty(x), r = flag(r, "MRI has no finite voxels"); return; end
r.MRIMin = min(x); r.MRIMax = max(x);
r.MRIMean = mean(x); r.MRISD = std(x);
r.ConstantMRI = r.MRIMin == r.MRIMax;
if r.ConstantMRI, r = flag(r, "Constant MRI"); end
p = prctile(x, [0.5 1 5 50 95 99 99.5]);
r.P005 = p(1); r.P01 = p(2); r.P05 = p(3); r.P50 = p(4);
r.P95 = p(5); r.P99 = p(6); r.P995 = p(7);
r.ZeroPercent = 100 * nnz(x == 0) / numel(x);
r.NegativePercent = 100 * nnz(x < 0) / numel(x);
nonzero = x(x ~= 0);
if ~isempty(nonzero)
    p = prctile(nonzero, [1 99]);
    r.NonzeroP01 = p(1); r.NonzeroP99 = p(2);
end
% Four 5%-width in-plane corners across all native slices, a background proxy.
if isfinite(g.ThroughAxis)
    v = permute(v, [setdiff(1:3, g.ThroughAxis), g.ThroughAxis]);
    n = max(1, floor(size(v,1) * 0.05));
    m = max(1, floor(size(v,2) * 0.05));
    corners = v([1:n, end-n+1:end], [1:m, end-m+1:end], :);
    corners = corners(isfinite(corners));
    if ~isempty(corners)
        r.CornerMedian = median(corners);
        r.CornerZeroPercent = 100 * nnz(corners == 0) / numel(corners);
    end
end
end

function r = maskStatistics(r, labels, info, g)
r.MaskType = string(class(labels));
r.MaskForm = g.Form;
r.MaskUnits = g.Units;
r.MaskAxisCodes = g.AxisCodes;
r.MaskAffineRAS = g.AffineText;
r.MaskPlane = g.Plane;
r.MaskQFormCode = g.QCode;
r.MaskSFormCode = g.SCode;
s = size(labels);
r.MaskDim1 = s(1); r.MaskDim2 = s(2); r.MaskDim3 = s(3);
r.MaskSpacing1_mm = g.Spacing(1); r.MaskSpacing2_mm = g.Spacing(2); r.MaskSpacing3_mm = g.Spacing(3);
if g.Form == "none", r = flag(r, "No coded mask spatial transform"); end
if g.DualFormDelta > 0.01, r = flag(r, "Mask qform and sform disagree"); end
if g.SpacingHeaderDelta > 0.01, r = flag(r, "Mask transform and pixdim spacing disagree"); end
labels = scaled_intensities(labels, info);
values = unique(labels(:));
r.Labels = strjoin(string(values'), "|");
r.MaskInvalid = nnz(~isfinite(labels));
if any(~ismember(values, 0:8)), r = flag(r, "Unexpected mask labels"); end
b = labels == 1;
r.HasBladder = any(b, 'all');
r.BladderVoxels = nnz(b);
r.BladderVolume_mL = r.BladderVoxels * abs(det(g.Affine(1:3,1:3))) / 1000;
r.ForegroundPercent = 100 * r.BladderVoxels / numel(b);
r.ForegroundToBackground = r.BladderVoxels / (numel(b) - r.BladderVoxels);
if isfinite(g.AxialAxis)
    axial = permute(b, [setdiff(1:3, g.AxialAxis), g.AxialAxis]);
    positive = reshape(any(axial,[1 2]), [], 1);
    r.MaskAxialSlices = numel(positive);
    r.PositiveAxialSlices = nnz(positive);
    r.NegativeAxialSlices = numel(positive) - nnz(positive);
    r.FirstAxialSliceBladderVoxels = nnz(axial(:,:,1));
    r.LastAxialSliceBladderVoxels = nnz(axial(:,:,end));
    r.BladderTouchesAxialEnd = positive(1) || positive(end);
    if r.BladderTouchesAxialEnd, r = flag(r, "Bladder reaches first or last axial slice"); end
end
r.BladderTouchesArrayEdge = any(b([1 end],:,:), 'all') || ...
    any(b(:,[1 end],:), 'all') || any(b(:,:,[1 end]), 'all');
if r.BladderTouchesArrayEdge && ~isequal(r.BladderTouchesAxialEnd, 1)
    r = flag(r, "Bladder reaches an in-plane image edge");
end
components = bwconncomp(b, 26);
r.Components26 = components.NumObjects;
if ~r.HasBladder
    r = flag(r, "No label 1 bladder voxels");
    return;
end
counts = sort(cellfun(@numel, components.PixelIdxList), 'descend');
r.LargestComponentPercent = 100 * counts(1) / r.BladderVoxels;
r.SecondComponentVoxels = 0;
r.SmallComponentCount = nnz(counts(2:end) < 10);
if numel(counts) > 1
    r.SecondComponentVoxels = counts(2);
    r = flag(r, "Disconnected bladder regions (26-connectivity)");
end
end

function r = compareGrids(r, image, imageGeo, labels, maskGeo)
if ~isequal(size(image), size(labels))
    r = flag(r, "MRI and mask dimensions differ");
    return;
end
if imageGeo.Form == "none" || maskGeo.Form == "none"
    r = flag(r, "Cannot establish physical grid agreement");
    return;
end
r.CornerDelta_mm = grid_corner_delta(imageGeo.Affine, maskGeo.Affine, size(image));
r.OriginDelta_mm = norm(imageGeo.Affine(1:3,4)-maskGeo.Affine(1:3,4));
r.CornerDelta_maskVoxels = grid_corner_delta(maskGeo.Affine \ imageGeo.Affine, ...
    eye(4), size(image));
r.GridMatch = r.CornerDelta_mm <= 0.01;
if ~r.GridMatch
    r = flag(r, "MRI and mask affine mismatch over voxel-center corners");
end
if r.GridMatch && r.HasBladder && r.MaskInvalid == 0
    % Exact-zero support uses the same scaling for test and statistics.
    roi = image(labels == 1);
    r.BladderInsideMRIExactZeroPercent = 100 * ...
        nnz(double(roi)*r.ScaleSlope + r.ScaleIntercept == 0) / numel(roi);
end
end

function inventory = flagOutliers(inventory)
for field = ["ImageSHA256","MaskSHA256","ImagePayloadSHA256","MaskPayloadSHA256"]
    hashes = inventory.(field);
    for hash = unique(hashes(hashes ~= ""))'
        hits = find(hashes == hash);
        if numel(hits) > 1
            for k = hits'
                inventory.Flags(k) = appendFlag(inventory.Flags(k), "Duplicate " + field);
            end
        end
    end
end
% Compare positive measurements on a log scale (MRI scales vary markedly).
% With MAD zero, leave that variable unflagged instead of dividing by zero.
for field = ["MRIMax","MRIMean","MRISD","P99","BladderVolume_mL"]
    x = inventory.(field);
    ok = isfinite(x) & x > 0;
    y = log(x(ok));
    center = median(y);
    scale = 1.4826 * median(abs(y-center));
    if ~isfinite(scale) || scale == 0, continue; end
    out = find(ok);
    for k = out(abs(y-center) > 3.5*scale)'
        inventory.Flags(k) = appendFlag(inventory.Flags(k), "Robust log-scale outlier: " + field);
    end
end
end

function r = flag(r, message)
r.Flags = appendFlag(r.Flags, message);
end

function value = appendFlag(value, message)
if value == "", value = message; else, value = value + " | " + message; end
end
