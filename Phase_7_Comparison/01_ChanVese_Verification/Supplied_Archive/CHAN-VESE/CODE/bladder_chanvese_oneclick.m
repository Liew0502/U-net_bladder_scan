%% ========================================================================
%  KIB4027 Phase 2 - Chan-Vese bladder segmentation  (ONE-CLICK START, semi-automatic)
%  ------------------------------------------------------------------------
%  YOU ONLY NEED TO EDIT ONE LINE:  cfg.phaseDir  (Section 0)
%
%  Folder layout expected inside cfg.phaseDir:
%     load_processed_mri.m  extract_axial_slice.m  reconstruct_axial_masks.m
%     restore_reference_grid.m  map_reference_mask.m  overlay_mri.m
%     Split_Manifest.csv  Split_Summary.csv  Preprocessing_Config.json
%     Final_Preprocessed_Data\Train | Validation | Test | Test_References
%
%  RULES FOLLOWED
%   * Frozen split: Train 30 / Validation 10 / Test 10 (Split_Manifest.csv).
%   * Train + Validation -> parameter optimisation only.
%   * Test -> predicted ONCE with frozen parameters; Test_References is opened
%     only AFTER predictions are saved (Section 9).
%   * Final metrics on the ORIGINAL reference grid (restore_reference_grid).
%
%  HOW TO RUN
%   First time: run section by section (Ctrl+Enter) and read what is printed.
%   Later: the Run button (F5) runs everything; Section 6 prints a time
%   estimate before the slow sweep (press Ctrl+C to stop if too long).
%   Requires: Image Processing Toolbox, Statistics and Machine Learning Toolbox.
% ========================================================================

%% 0. CONFIG  <<< edit cfg.phaseDir, nothing else is required
clear; clc; close all;

cfg.phaseDir = 'C:\Users\USER\Downloads\Phase 2 Chan-Vese';   % <<< = the Current Folder. Set Current Folder to your project folder FIRST.
                      %     (or type the path yourself, e.g. 'C:\Users\Me\Downloads\Phase 2 Chan-Vese'
                      %      on desktop, or '/MATLAB Drive/Phase 2 Chan-Vese' on MATLAB Online)
cfg.gridMode = 'full';        % 'full' = 36 parameter combos | 'quick' = 4 combos (dry run)
cfg.reuseFrozen = false;      % true = skip tuning, reuse results_chanvese\chanvese_frozen_params.mat

cfg.root   = fullfile(cfg.phaseDir, 'Final_Preprocessed_Data');
cfg.outDir = fullfile(cfg.phaseDir, 'results_chanvese');
if ~exist(cfg.outDir, 'dir'), mkdir(cfg.outDir); end
addpath(cfg.phaseDir);

needed = {'load_processed_mri', 'extract_axial_slice', 'reconstruct_axial_masks', 'restore_reference_grid'};
for k = 1:numel(needed)
    assert(exist(needed{k}, 'file') == 2, ...
        'Helper %s.m not found. Check cfg.phaseDir (the folder that holds the helper files).', needed{k});
end

% --- one-click (semi-automatic) initial mask ---
cfg.priorThr  = 0.05;         % ROI: where >= 5% of training bladders appear
cfg.priorDil  = 5;            % grow ROI (pixels)
cfg.initSigma = [1 1 0.5];
cfg.seedOpen  = 2;            % cuts thin bridges to neighbouring tissue (pixels)
cfg.maxGrowth = 1.5;          % stop if the area jumps by more than this between slices
cfg.initErode = 2;            % start contour safely INSIDE the bladder
cfg.seedFile  = fullfile(cfg.outDir, 'seed_clicks.mat');   % your clicks are saved here
% --- Chan-Vese run ---
cfg.margin  = [20 20 3];      % crop = init bounding box + margin [rows cols slices]
cfg.cvSigma = [1 1 0.5];
cfg.openR   = 1;              % post-processing radii (sphere)
cfg.closeR  = 2;

%% 1. CHECK THE FROZEN SPLIT + PREFLIGHT ON ONE CASE  (Task 1)
ids.Train      = listCaseIDs(fullfile(cfg.root, 'Train'));
ids.Validation = listCaseIDs(fullfile(cfg.root, 'Validation'));
ids.Test       = listCaseIDs(fullfile(cfg.root, 'Test'));
fprintf('Cases -> Train %d | Validation %d | Test %d  (README: 30 / 10 / 10)\n', ...
        numel(ids.Train), numel(ids.Validation), numel(ids.Test));
if ~(numel(ids.Train)==30 && numel(ids.Validation)==10 && numel(ids.Test)==10)
    warning('Case counts differ from the frozen 30/10/10 split - check your folders!');
end
allIDs = [ids.Train; ids.Validation; ids.Test];
assert(numel(unique(allIDs)) == numel(allIDs), 'A case ID appears in more than one split!');

mf = fullfile(cfg.phaseDir, 'Split_Manifest.csv');
if isfile(mf)
    opts = detectImportOptions(mf);
    opts = setvartype(opts, intersect({'CaseID','PatientGroup'}, opts.VariableNames), 'string');
    manifest = readtable(mf, opts);
    disp(manifest.Properties.VariableNames);
    if ismember('CaseID', manifest.Properties.VariableNames)
        extra = allIDs(~ismember(str2double(allIDs), str2double(string(manifest.CaseID))));
        assert(isempty(extra), 'These case folders are NOT in the frozen manifest: %s', strjoin(extra', ', '));
        disp('Folders match Split_Manifest.csv.');
    end
else
    warning('Split_Manifest.csv not found in cfg.phaseDir - skipped manifest check.');
end
% DO NOT regenerate the split or edit the manifest (it is checksum-protected).

% ---- preflight: does every helper behave the way this script assumes? ----
v = load_processed_mri(fullfile(cfg.root, 'Train', ids.Train(1) + ".mat"), true);
disp('Fields returned by load_processed_mri:'); disp(fieldnames(v)');
V = getMRI(v);  G = getRef(v);
fprintf('MRI %s (%s), range [%.3f, %.3f] | reference voxels: %d\n', ...
        mat2str(size(V)), class(V), min(V(:)), max(V(:)), nnz(G));
g = getGeom(v);  disp(g);
sp = guessSpacing(g);
if isempty(sp)
    sp = [1 1 3];  disp('Could not find voxel spacing in Geometry -> using placeholder [1 1 3]. Edit cfg.spacing.');
else
    fprintf('Voxel spacing found in Geometry: %s mm\n', mat2str(sp, 4));
end
cfg.spacing = sp;                                       % used only for figure aspect ratio

[s1, f1] = extract_axial_slice(v, 1);
fprintf('extract_axial_slice(v,1): slice %s, FOV %s -> axial = dimension 3? %d\n', ...
        mat2str(size(s1)), mat2str(size(f1)), isequal(size(s1), size(V, [1 2])));
Pchk = reconstruct_axial_masks(G, v);
Qchk = restore_reference_grid(Pchk, v);
fprintf('Round trip: processed %s -> original grid %s (%d voxels)\n', ...
        mat2str(size(Pchk)), mat2str(size(Qchk)), nnz(Qchk));
clear V G g sp s1 f1 Pchk Qchk

%% 2. SHOW AXIAL / CORONAL / SAGITTAL VIEWS  (Task 1)
showThreePlanes(getMRI(v), getRef(v), cfg.spacing);
exportgraphics(gcf, fullfile(cfg.outDir, 'fig_three_planes.png'), 'Resolution', 300);
% If the anatomy looks flipped/mirrored, add flipud()/fliplr() in showThreePlanes.

%% 3. LOAD ALL CASES
data.Train      = loadSplit(cfg.root, 'Train',      ids.Train,      true);
data.Validation = loadSplit(cfg.root, 'Validation', ids.Validation, true);
data.Test       = loadSplit(cfg.root, 'Test',       ids.Test,       false);   % NO reference
nSl = cellfun(@(s) sum(arrayfun(@(c) size(getMRI(c.v), 3), data.(s))), {'Train','Validation','Test'});
fprintf('Axial slices: %s  (README: 1071 351 372)\n', mat2str(nSl));

%% 4. LOCATION PRIOR FROM TRAINING MASKS (tells the algorithm WHERE to look)
prior = zeros(size(getMRI(data.Train(1).v), [1 2]));
for i = 1:numel(data.Train)
    prior = prior + any(getRef(data.Train(i).v), 3);
end
prior  = prior / numel(data.Train);
roi2d  = imdilate(prior > cfg.priorThr, strel('disk', cfg.priorDil));
figure; imagesc(prior); axis image; colorbar; title('Bladder location prior (TRAINING only)');

%% 5. ONE-CLICK INITIAL MASK  (semi-automatic: one click inside each bladder)
% Only the MRI is shown while clicking, never the reference mask.
% Clicks are saved after every case, so you can stop and continue later.
splits = {'Train', 'Validation', 'Test'};
seeds  = struct('id', strings(0,1), 'rcz', zeros(0,3));
if isfile(cfg.seedFile)
    S_ = load(cfg.seedFile);  seeds = S_.seeds;
    fprintf('Loaded %d saved clicks.\n', numel(seeds.id));
end
for k = 1:3
    sp = splits{k};
    for i = 1:numel(data.(sp))
        c = data.(sp)(i);
        if any(seeds.id == c.name), continue; end
        label = sprintf('%s case %d of %d (%s)', sp, i, numel(data.(sp)), c.name);
        rcz = pickSeed(getMRI(c.v), getFOV(c.v), roi2d, cfg, label);
        seeds.id(end+1, 1)  = c.name;
        seeds.rcz(end+1, :) = rcz;
        save(cfg.seedFile, 'seeds');
    end
end
close(findall(0, 'Type', 'figure', 'Tag', 'seedPicker'));
disp('All clicks done. Building the starting masks...');

bands = [0.04 0.06 0.08 0.12 0.16];     % allowed intensity difference from the click
bandScore = zeros(size(bands));  bandPrec = zeros(size(bands));
for b = 1:numel(bands)
    d = zeros(numel(data.Train), 1);  pr = d;
    for i = 1:numel(data.Train)
        c  = data.Train(i);  G = getRef(c.v);
        M0 = seedInit(getMRI(c.v), getFOV(c.v), roi2d, getSeed(seeds, c.name), cfg, bands(b));
        d(i)  = diceScore(M0, G);
        pr(i) = nnz(M0 & G) / max(nnz(M0), 1);
    end
    bandScore(b) = mean(d);  bandPrec(b) = mean(pr);
    fprintf('initBand %.2f -> init-only Dice %.3f | precision (inside bladder) %.3f\n', ...
            bands(b), bandScore(b), bandPrec(b));
end
[~, ib] = max(bandScore);
cfg.initBand = bands(ib);
fprintf('Chosen initBand = %.2f\n', cfg.initBand);

for k = 1:3
    sp = splits{k};
    for i = 1:numel(data.(sp))
        c = data.(sp)(i);
        data.(sp)(i).M0 = seedInit(getMRI(c.v), getFOV(c.v), roi2d, getSeed(seeds, c.name), cfg, cfg.initBand);
    end
    nEmpty = sum(arrayfun(@(c) ~any(c.M0(:)), data.(sp)));
    if nEmpty > 0, warning('%s: %d case(s) got an EMPTY initial mask.', sp, nEmpty); end
end
dv = arrayfun(@(c) diceScore(c.M0, getRef(c.v)), data.Validation);
fprintf('Initial mask only, validation Dice: %.3f +/- %.3f\n', mean(dv), std(dv));
if bandPrec(ib) < 0.6
    warning(['Initial masks often fall OUTSIDE the bladder (precision %.2f). ' ...
             'Check the figure below before tuning.'], bandPrec(ib));
end

c = data.Train(1);  G = getRef(c.v);  Vc0 = getMRI(c.v);
[~, zs] = max(squeeze(sum(sum(G, 1), 2)));
figure; imshow(labeloverlay(rot90(mat2gray(Vc0(:,:,zs))), ...
    rot90(uint8(G(:,:,zs)) + 2*uint8(c.M0(:,:,zs))), ...
    'Colormap', [1 0 0; 1 1 0; 1 0.5 0], 'Transparency', 0.6));
title('Red = missed | Yellow = extra | Orange = correct');
clear c G Vc0 zs

%% 6. TUNE CHAN-VESE PARAMETERS  (Train sweep -> Validation decides)
frozenFile = fullfile(cfg.outDir, 'chanvese_frozen_params.mat');
if cfg.reuseFrozen && isfile(frozenFile)
    F_ = load(frozenFile);  pBest = F_.pBest;
    disp('Reusing frozen parameters:'); disp(pBest);
else
    switch cfg.gridMode
        case 'quick'
            grid.iter = [100 200];      grid.smooth = [0.5 1];        grid.bias = 0;
        otherwise
            grid.iter = [100 200 300];  grid.smooth = [0 0.5 1 2];    grid.bias = [-0.1 0 0.1];
    end
    [I_, S_, B_] = ndgrid(grid.iter, grid.smooth, grid.bias);
    combos  = [I_(:) S_(:) B_(:)];
    tuneIdx = 1:3:numel(data.Train);      % every 3rd training case (10 cases); use 1:30 if time allows

    tic; runCV(data.Train(1), comboToP([200 1 0]), cfg); tOne = toc;
    nRuns = size(combos, 1) * numel(tuneIdx) + 3 * numel(data.Validation);
    fprintf('One Chan-Vese run takes %.1f s -> estimated tuning time: %.0f min (%d runs)\n', ...
            tOne, nRuns * tOne / 60, nRuns);

    % The sweep saves progress after every combination, so if the session dies
    % (e.g. MATLAB Online idle time-out) just re-run Sections 0-5 and this one:
    % it resumes where it stopped. Delete sweep_progress.mat to start from scratch.
    progFile   = fullfile(cfg.outDir, 'sweep_progress.mat');
    scoreTrain = zeros(size(combos, 1), 1);  kStart = 1;
    startSig   = arrayfun(@(c) nnz(c.M0), data.Train(tuneIdx));   % changes if clicks change
    if isfile(progFile)
        P_ = load(progFile);
        if isequal(P_.combos, combos) && isequal(P_.tuneIdx, tuneIdx) ...
                && isfield(P_, 'startSig') && isequal(P_.startSig, startSig)
            scoreTrain = P_.scoreTrain;  kStart = P_.kDone + 1;
            fprintf('Resuming sweep from combination %d of %d\n', kStart, size(combos, 1));
        end
    end
    for k = kStart:size(combos, 1)
        p = comboToP(combos(k, :));
        d = zeros(numel(tuneIdx), 1);
        for j = 1:numel(tuneIdx)
            c = data.Train(tuneIdx(j));
            d(j) = diceScore(runCV(c, p, cfg), getRef(c.v));
        end
        scoreTrain(k) = mean(d);
        kDone = k;
        save(progFile, 'scoreTrain', 'combos', 'tuneIdx', 'kDone', 'startSig');
        fprintf('[%2d/%d] iter=%d smooth=%.1f bias=%.1f -> train Dice %.3f\n', ...
                k, size(combos, 1), combos(k,:), scoreTrain(k));
    end
    sweepTable = array2table([combos scoreTrain], 'VariableNames', {'iter','smooth','bias','meanDice'});
    writetable(sweepTable, fullfile(cfg.outDir, 'parameter_sweep_train.csv'));

    [~, order] = sort(scoreTrain, 'descend');
    topK = order(1:min(3, numel(order)));          % best on train -> validation chooses
    scoreVal = zeros(numel(topK), 1);
    for t = 1:numel(topK)
        p = comboToP(combos(topK(t), :));
        d = zeros(numel(data.Validation), 1);
        for i = 1:numel(data.Validation)
            c = data.Validation(i);
            d(i) = diceScore(runCV(c, p, cfg), getRef(c.v));
        end
        scoreVal(t) = mean(d);
        fprintf('Candidate %d (iter=%d smooth=%.1f bias=%.1f): validation Dice %.3f\n', ...
                t, combos(topK(t),:), scoreVal(t));
    end
    [~, bt] = max(scoreVal);
    pBest = comboToP(combos(topK(bt), :));
    initBand = cfg.initBand;
    save(frozenFile, 'pBest', 'initBand', 'cfg');
    disp('FROZEN parameters (do not change after this point):'); disp(pBest);
end

%% 7. DEVELOPMENT-SET PERFORMANCE WITH FROZEN PARAMETERS (processed grid)
devSplits = {'Train', 'Validation'};
for k = 1:2
    sp = devSplits{k};  n = numel(data.(sp));
    devPred.(sp) = cell(n, 1);  devDice.(sp) = zeros(n, 1);
    for i = 1:n
        c = data.(sp)(i);
        devPred.(sp){i} = runCV(c, pBest, cfg);
        devDice.(sp)(i) = diceScore(devPred.(sp){i}, getRef(c.v));
    end
    fprintf('%s: Dice %.3f +/- %.3f\n', sp, mean(devDice.(sp)), std(devDice.(sp)));
end

%% 8. PREDICT THE TEST SET  (no reference is opened here)
nT = numel(data.Test);
predOrig = cell(nT, 1);  initOrig = cell(nT, 1);
for i = 1:nT
    c = data.Test(i);
    P = runCV(c, pBest, cfg);                                          % processed grid, padding cleared
    predOrig{i} = restore_reference_grid(reconstruct_axial_masks(P,    c.v), c.v);
    initOrig{i} = restore_reference_grid(reconstruct_axial_masks(c.M0, c.v), c.v);   % ablation: init only
end
save(fullfile(cfg.outDir, 'chanvese_test_predictions.mat'), 'predOrig', 'ids', 'pBest', '-v7.3');
disp('Test predictions saved. Only now are the references opened.');

%% 9. EVALUATE AGAINST Test_References (ORIGINAL grid)
refDir   = fullfile(cfg.root, 'Test_References');
haveRefs = isfolder(refDir) && numel(dir(fullfile(refDir, '*.mat'))) >= nT;
if ~haveRefs
    warning('Test_References folder missing or incomplete - skipping test evaluation.');
else
    refOrig = cell(nT, 1);
    for i = 1:nT
        R = load(fullfile(refDir, ids.Test(i) + ".mat"));
        assert(string(R.CaseID) == ids.Test(i), 'Case ID mismatch for %s', ids.Test(i));
        ref = (R.OriginalReferenceMask == 1);                          % bladder = label 1
        assert(isequal(size(ref), size(predOrig{i})), 'Size mismatch for %s', ids.Test(i));
        % Affine check (README): compare R.OriginalReferenceAffineRAS with the reference
        % affine stored in data.Test(i).v.Geometry (field name: see Section 1 printout).
        refOrig{i} = ref;
        Mfin(i) = computeMetrics(predOrig{i}, ref);                    %#ok<SAGROW>
        Mini(i) = computeMetrics(initOrig{i}, ref);                    %#ok<SAGROW>
    end
    T  = struct2table(Mfin);  T.Case  = ids.Test;  T  = movevars(T,  'Case', 'Before', 1);
    T0 = struct2table(Mini);  T0.Case = ids.Test;  T0 = movevars(T0, 'Case', 'Before', 1);
    disp(T);
    writetable(T,  fullfile(cfg.outDir, 'chanvese_test_metrics.csv'));
    writetable(T0, fullfile(cfg.outDir, 'initial_mask_only_test_metrics.csv'));
    fprintf('Test Dice: Chan-Vese %.3f vs initial mask only %.3f\n', mean(T.Dice), mean(T0.Dice));
    % Share chanvese_test_predictions.mat + chanvese_test_metrics.csv with the U-Net teammate.
end

%% 10. STATISTICS + GRAPHS  (Task 3)
if haveRefs
    metricNames = {'Dice', 'IoU', 'Precision', 'Recall', 'VolErrPct'};
    for k = 1:numel(metricNames)
        x = T.(metricNames{k});  q = prctile(x, [25 75]);
        fprintf('%-9s mean %.3f +/- %.3f | median %.3f [IQR %.3f - %.3f] | min %.3f max %.3f\n', ...
                metricNames{k}, mean(x), std(x), median(x), q(1), q(2), min(x), max(x));
    end
    figure('Position', [100 100 950 350]); tiledlayout(1, 3, 'TileSpacing', 'compact');
    nexttile; boxchart([T.Dice T.IoU]); xticklabels({'Dice', 'IoU'}); ylim([0 1]);
    ylabel('Score'); title('Overlap metrics (test)'); grid on;
    nexttile; bar(T.Dice); xticks(1:nT); xticklabels(T.Case); xtickangle(45); ylim([0 1]);
    ylabel('Dice'); title('Dice per test case'); grid on;
    nexttile; scatter(T.GTvoxels, T.Dice, 40, 'filled'); xlabel('Reference bladder size (voxels)');
    ylabel('Dice'); title('Bladder size vs accuracy'); grid on;
    exportgraphics(gcf, fullfile(cfg.outDir, 'fig_metrics.png'), 'Resolution', 300);
    % Paired comparison with U-Net (SAME 10 cases, SAME order = sorted CaseID):
    % other = readtable('unet_test_metrics.csv');  p = signrank(T.Dice, other.Dice)
end

%% 11. VISUAL ERROR ANALYSIS  (Task 4)
labels = {'Best', 'Median', 'Worst'};
if haveRefs
    % (a) TEST: test MRI exists only on the processed grid, so the error map
    %     is drawn on the original grid over a black background.
    [~, ord] = sort(T.Dice, 'descend');
    pick = ord([1, ceil(end/2), end]);
    figure('Position', [100 100 1200 420]); tiledlayout(1, 3, 'TileSpacing', 'compact');
    for k = 1:3
        nexttile; i = pick(k);
        errorOverlay([], predOrig{i}, refOrig{i}, ...
            sprintf('%s: %s (Dice %.2f)', labels{k}, ids.Test(i), T.Dice(i)));
    end
    sgtitle('TEST - Green = correct | Red = over-segmentation (FP) | Blue = missed (FN)');
    exportgraphics(gcf, fullfile(cfg.outDir, 'fig_error_test.png'), 'Resolution', 300);
end
% (b) VALIDATION: with the MRI as background
[~, ordV] = sort(devDice.Validation, 'descend');
pickV = ordV([1, ceil(end/2), end]);
figure('Position', [100 100 1200 420]); tiledlayout(1, 3, 'TileSpacing', 'compact');
for k = 1:3
    nexttile; i = pickV(k); c = data.Validation(i);
    errorOverlay(getMRI(c.v), devPred.Validation{i}, getRef(c.v), ...
        sprintf('%s: %s (Dice %.2f)', labels{k}, c.name, devDice.Validation(i)));
end
sgtitle('VALIDATION - Green = correct | Red = FP | Blue = FN');
exportgraphics(gcf, fullfile(cfg.outDir, 'fig_error_validation.png'), 'Resolution', 300);
% TIP: scroll the worst case slice by slice (sliceViewer) to see WHERE it fails
% (dome? bladder neck next to the prostate? low-contrast region?).

%% 12. SUMMARY FILE FOR YOUR REPORT
fid = fopen(fullfile(cfg.outDir, 'chanvese_summary.txt'), 'w');
fprintf(fid, 'Chan-Vese bladder segmentation - summary\n');
fprintf(fid, 'Semi-automatic start: one click per case | band %.2f | prior ROI thr %.2f\n', cfg.initBand, cfg.priorThr);
fprintf(fid, 'Frozen parameters: iterations=%d, SmoothFactor=%.2f, ContractionBias=%.2f\n', pBest.iter, pBest.smooth, pBest.bias);
fprintf(fid, 'Train Dice (processed grid):      %.3f +/- %.3f\n', mean(devDice.Train), std(devDice.Train));
fprintf(fid, 'Validation Dice (processed grid): %.3f +/- %.3f\n', mean(devDice.Validation), std(devDice.Validation));
if haveRefs
    fprintf(fid, 'TEST Dice (original grid):        %.3f +/- %.3f\n', mean(T.Dice), std(T.Dice));
    fprintf(fid, 'TEST IoU  (original grid):        %.3f +/- %.3f\n', mean(T.IoU),  std(T.IoU));
    fprintf(fid, 'Initial mask only, TEST Dice:     %.3f\n', mean(T0.Dice));
end
fclose(fid);
fprintf('Done. All outputs are in %s\n', cfg.outDir);


%% ========================================================================
%  LOCAL FUNCTIONS
% ========================================================================

% ---- tolerant field access (works whatever capitalisation the loader uses) ----
function x = pickField(s, names, what)
    fn = fieldnames(s);
    for k = 1:numel(names)
        j = find(strcmpi(fn, names{k}), 1);
        if ~isempty(j), x = s.(fn{j}); return; end
    end
    error('Could not find %s in the loaded case. Fields available: %s', what, strjoin(fn', ', '));
end

function V = getMRI(v),  V = pickField(v, {'MRI', 'Image', 'Volume'}, 'the MRI volume'); end
function G = getRef(v),  G = (pickField(v, {'ReferenceMask', 'Reference', 'Mask'}, 'the reference mask') == 1); end
function g = getGeom(v), g = pickField(v, {'Geometry'}, 'Geometry'); end

function F = getFOV(v)
    % Logical 3-D mask of the ACQUIRED region (everything else is synthetic padding).
    V  = getMRI(v);
    fn = fieldnames(v);  j = find(strcmpi(fn, 'ValidFOV'), 1);
    F  = [];
    if ~isempty(j), F = logical(v.(fn{j})); end
    if isempty(F) || ~isequal(size(F), size(V))
        if ~isempty(F) && ismatrix(F) && isequal(size(F), size(V, [1 2]))
            F = repmat(F, 1, 1, size(V, 3));
        else                                                             % README fallback: acquired rectangle
            g = getGeom(v);
            rows = g.PadBefore(1) + (1:g.AcquiredSize(1));
            cols = g.PadBefore(2) + (1:g.AcquiredSize(2));
            F = false(size(V));  F(rows, cols, :) = true;
        end
    end
end

function sp = guessSpacing(g)
    % Look for a 3-element numeric field whose name contains "spacing" (prefer "effective").
    sp = [];  fn = fieldnames(g);
    pats = {'effective.*spacing', 'spacing'};
    for q = 1:numel(pats)
        for k = 1:numel(fn)
            val = g.(fn{k});
            if ~isempty(regexpi(fn{k}, pats{q}, 'once')) && isnumeric(val) && numel(val) >= 3
                cand = double(val(:))';
                if all(cand(1:3) > 0 & cand(1:3) < 50), sp = cand(1:3); return; end
            end
        end
    end
end

% ---- data handling ----
function ids = listCaseIDs(folder)
    L = dir(fullfile(folder, '*.mat'));
    assert(~isempty(L), 'No .mat files found in %s', folder);
    ids = sort(string(erase({L.name}, '.mat')))';                       % column of case IDs
end

function out = loadSplit(root, split, ids, withRef)
    out = struct('name', {}, 'v', {});
    for i = 1:numel(ids)
        out(i).name = ids(i);
        out(i).v    = load_processed_mri(fullfile(root, split, ids(i) + ".mat"), withRef);
    end
end

% ---- segmentation ----
function rcz = pickSeed(V, F, roi2d, cfg, label)
    % Show every slice as a tile; one click inside the bladder gives [row col slice].
    [rr, cc] = find(roi2d);
    r1 = max(1, min(rr) - 15);  r2 = min(size(V, 1), max(rr) + 15);
    c1 = max(1, min(cc) - 15);  c2 = min(size(V, 2), max(cc) + 15);
    nz = size(V, 3);
    h = c2 - c1 + 1;  w = r2 - r1 + 1;              % tile size after rot90 (front of body on top)
    nCol = ceil(sqrt(1.8 * nz));  nRow = ceil(nz / nCol);
    sheet = zeros(nRow * h, nCol * w);
    for z = 1:nz
        tr = floor((z - 1) / nCol);  tc = mod(z - 1, nCol);
        sheet(tr*h + (1:h), tc*w + (1:w)) = rot90(V(r1:r2, c1:c2, z));
    end
    while true
        fig = findall(0, 'Type', 'figure', 'Tag', 'seedPicker');
        if isempty(fig), fig = figure('Tag', 'seedPicker', 'WindowState', 'maximized'); end
        figure(fig(1)); clf; imshow(sheet, [0 1], 'InitialMagnification', 'fit'); hold on;
        for z = 1:nz
            tr = floor((z - 1) / nCol);  tc = mod(z - 1, nCol);
            text(tc*w + 4, tr*h + 10, sprintf('%d', z), 'Color', 'y', 'FontSize', 9);
        end
        title([label ' - click ONCE inside the bladder, on the slice where it looks biggest'], ...
              'Interpreter', 'none');
        drawnow;
        [x, y] = ginput(1);
        tc = floor((x - 0.5) / w);  tr = floor((y - 0.5) / h);
        z  = tr * nCol + tc + 1;
        if tc < 0 || tc >= nCol || tr < 0 || z < 1 || z > nz, continue; end
        bj  = min(max(round(x - tc*w), 1), w);        % column inside the tile
        bi  = min(max(round(y - tr*h), 1), h);        % row inside the tile
        rcz = [r1 - 1 + bj, c1 - 1 + (h - bi + 1), z];     % undo rot90 and the crop

        M0 = seedInit(V, F, roi2d, rcz, cfg, 0.08);   % quick preview
        if ~any(M0(:))
            uiwait(msgbox('Nothing grew from that point. Click nearer the middle of the bladder.'));
            continue
        end
        clf; tiledlayout(1, 3, 'TileSpacing', 'compact');
        show = min(max([z - 3, z, z + 3], 1), nz);
        for k = 1:3
            nexttile;
            imshow(labeloverlay(rot90(mat2gray(V(r1:r2, c1:c2, show(k)))), ...
                   rot90(M0(r1:r2, c1:c2, show(k))), 'Colormap', [1 1 0], 'Transparency', 0.6));
            title(sprintf('slice %d', show(k)));
        end
        sgtitle([label ' - preview of the starting mask'], 'Interpreter', 'none');
        answer = questdlg('Is the yellow area on the bladder?', 'Check', ...
                          'Yes, save', 'Click again', 'Stop for now', 'Yes, save');
        if strcmp(answer, 'Yes, save'), return; end
        if ~strcmp(answer, 'Click again')
            error('Stopped. Your clicks are saved - run Section 5 again to continue.');
        end
    end
end

function rcz = getSeed(seeds, name)
    rcz = seeds.rcz(find(seeds.id == name, 1), :);
end

function M0 = seedInit(V, F, roi2d, rcz, cfg, band)
    % Grow slice by slice from the clicked point, keeping similar intensities.
    Vs = imgaussfilt3(V, cfg.initSigma, 'Padding', 'replicate');
    r = rcz(1);  c = rcz(2);  z = rcz(3);
    patch = Vs(max(r-3, 1):min(r+3, end), max(c-3, 1):min(c+3, end), z);
    level = median(patch(:));
    B = abs(Vs - level) < band & repmat(roi2d, 1, 1, size(V, 3)) & F;
    B = imopen(B, strel('disk', cfg.seedOpen));       % a disk acts on each slice separately
    M0 = false(size(V));
    first = bwselect(B(:,:,z), c, r, 8);
    if ~any(first(:)), return; end
    M0(:,:,z) = imfill(first, 'holes');
    for step = [-1 1]
        prev = M0(:,:,z);  k = z + step;
        while k >= 1 && k <= size(V, 3)
            L   = bwlabel(B(:,:,k), 8);
            hit = unique(L(imerode(prev, strel('disk', 3)) & L > 0));
            cur = imfill(ismember(L, hit), 'holes');
            if nnz(cur) < 30 || nnz(cur) > max(cfg.maxGrowth * nnz(prev), nnz(prev) + 300), break; end
            M0(:,:,k) = cur;  prev = cur;  k = k + step;
        end
    end
    if cfg.initErode > 0
        Be = imerode(M0, strel('disk', cfg.initErode));
        if any(Be(:)), M0 = Be; end
    end
end

function P = runCV(c, p, cfg)
    P = segmentFromInit(getMRI(c.v), getFOV(c.v), c.M0, p, cfg);
end

function P = segmentFromInit(V, F, M0, p, cfg)
    % Chan-Vese on a 3-D crop that stays INSIDE the acquired rectangle, then clean-up.
    P = false(size(V));
    if ~any(M0(:)), return; end
    [rr, cc, zz] = ind2sub(size(M0), find(M0));
    fr = find(any(any(F, 3), 2));  fc = find(any(any(F, 3), 1));
    m  = cfg.margin;
    r1 = max(min(fr), min(rr) - m(1));  r2 = min(max(fr), max(rr) + m(1));
    c1 = max(min(fc), min(cc) - m(2));  c2 = min(max(fc), max(cc) + m(2));
    z1 = max(1, min(zz) - m(3));        z2 = min(size(V, 3), max(zz) + m(3));

    % Keep the shared [0,1] normalisation (no per-crop rescaling) so SmoothFactor /
    % ContractionBias mean the same thing for every case.
    Vc  = double(imgaussfilt3(V(r1:r2, c1:c2, z1:z2), cfg.cvSigma, 'Padding', 'replicate'));
    M0c = M0(r1:r2, c1:c2, z1:z2);
    Mc  = activecontour(Vc, M0c, p.iter, 'Chan-Vese', ...
                        'SmoothFactor', p.smooth, 'ContractionBias', p.bias);
    P(r1:r2, c1:c2, z1:z2) = Mc;
    P = P & F;                                      % never predict bladder in padding
    P = postProcess(P, cfg);
end

function M = postProcess(M, cfg)
    M = imfill(M, 'holes');
    M = imopen(M,  strel('sphere', cfg.openR));
    M = imclose(M, strel('sphere', cfg.closeR));
    M = keepLargest(M);
    M = imfill(M, 'holes');
end

function M = keepLargest(M)
    CC = bwconncomp(M, 26);
    if CC.NumObjects <= 1, return; end
    [~, i] = max(cellfun(@numel, CC.PixelIdxList));
    M = false(size(M));  M(CC.PixelIdxList{i}) = true;
end

function p = comboToP(row)
    p = struct('iter', row(1), 'smooth', row(2), 'bias', row(3));
end

% ---- evaluation ----
function d = diceScore(P, G)
    P = logical(P); G = logical(G);
    d = 2 * nnz(P & G) / max(nnz(P) + nnz(G), 1);
end

function m = computeMetrics(P, G)
    % Use this SAME function for both methods (give a copy to your U-Net teammate).
    P = logical(P); G = logical(G);
    TP = nnz(P & G); FP = nnz(P & ~G); FN = nnz(~P & G);
    m.Dice      = 2*TP / max(2*TP + FP + FN, 1);            % = dice(P,G)
    m.IoU       = TP   / max(TP + FP + FN, 1);              % = jaccard(P,G)
    m.Precision = TP   / max(TP + FP, 1);
    m.Recall    = TP   / max(TP + FN, 1);
    m.VolErrPct = 100 * (nnz(P) - nnz(G)) / max(nnz(G), 1);
    m.GTvoxels  = nnz(G);
end

% ---- figures ----
function showThreePlanes(V, G, spacing)
    [r, c, z] = ind2sub(size(G), find(G));
    ctr  = round([mean(r) mean(c) mean(z)]);                 % centre of the bladder
    % front of body at the top (axial); head at the top (coronal, sagittal)
    imgs = {rot90(V(:,:,ctr(3))), rot90(squeeze(V(:,ctr(2),:))), rot90(squeeze(V(ctr(1),:,:)))};
    msks = {rot90(G(:,:,ctr(3))), rot90(squeeze(G(:,ctr(2),:))), rot90(squeeze(G(ctr(1),:,:)))};
    ttl  = {sprintf('Axial (slice %d)', ctr(3)), 'Coronal', 'Sagittal'};
    asp  = {[spacing(2) spacing(1) 1], [spacing(3) spacing(1) 1], [spacing(3) spacing(2) 1]};
    figure('Position', [100 100 1100 600]);
    tiledlayout(2, 3, 'TileSpacing', 'compact');
    for k = 1:3
        nexttile(k);     imshow(imgs{k}, []); title(ttl{k}); daspect(asp{k});
        nexttile(k + 3); imshow(labeloverlay(mat2gray(imgs{k}), msks{k}, ...
                              'Transparency', 0.6, 'Colormap', [1 0 0]));
        title([ttl{k} ' + reference bladder']); daspect(asp{k});
    end
end

function errorOverlay(bg, P, G, titleStr)
    [~, zs] = max(squeeze(sum(sum(G, 1), 2)));              % slice with the largest bladder
    if isempty(bg), I = zeros(size(G, 1), size(G, 2));      % no MRI available -> black background
    else,           I = mat2gray(bg(:,:,zs));
    end
    Pz = P(:,:,zs); Gz = G(:,:,zs);
    L  = uint8(Pz & Gz) + 2*uint8(Pz & ~Gz) + 3*uint8(~Pz & Gz);
    imshow(labeloverlay(I, L, 'Colormap', [0 0.8 0; 1 0 0; 0 0.4 1], 'Transparency', 0.55));
    title(titleStr, 'Interpreter', 'none');
end
