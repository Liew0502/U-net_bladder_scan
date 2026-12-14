%% Build Test_References from the lecturer's original masks
% Run this AFTER the test predictions are saved (Section 8). It only READS
% the original .nii files. It does not use "clear", so your workspace is kept.

phaseDir = 'C:\Users\USER\Downloads\Phase 2 Chan-Vese';
rawDir   = fullfile(getenv('USERPROFILE'), 'Downloads', 'Test_reference', 'dataAndMask');
rootDir  = fullfile(phaseDir, 'Final_Preprocessed_Data');
refOut   = fullfile(rootDir, 'Test_References');
addpath(phaseDir);
assert(isfolder(rawDir), 'Cannot find the original data folder: %s', rawDir);

%% STEP 1: check the alignment on Train and Validation, where the answer is known
score = [];
for s = ["Train", "Validation"]
    L = dir(fullfile(rootDir, s, '*.mat'));
    for i = 1:numel(L)
        id = erase(string(L(i).name), '.mat');
        v  = load_processed_mri(fullfile(rootDir, s, L(i).name), true);
        expected = restore_reference_grid(reconstruct_axial_masks(v.ReferenceMask == 1, v), v) == 1;
        mine     = originalMask(rawDir, id, v.Geometry) == 1;
        score(end+1) = 2*nnz(expected & mine) / max(nnz(expected) + nnz(mine), 1); %#ok<SAGROW>
        fprintf('%-10s %s  alignment Dice %.3f\n', s, id, score(end));
    end
end
fprintf('Alignment check: %d cases, lowest %.3f, mean %.3f\n', numel(score), min(score), mean(score));
assert(~isempty(score) && min(score) > 0.9, ...
    'Alignment check FAILED - no test references were created. Send the printed lines.');

%% STEP 2: create the 10 test reference files
if ~isfolder(refOut), mkdir(refOut); end
L = dir(fullfile(rootDir, 'Test', '*.mat'));
for i = 1:numel(L)
    CaseID = erase(string(L(i).name), '.mat');
    v = load_processed_mri(fullfile(rootDir, 'Test', L(i).name), false);
    OriginalReferenceMask      = originalMask(rawDir, CaseID, v.Geometry);
    OriginalReferenceAffineRAS = v.Geometry.OriginalReferenceAffineRAS;
    assert(any(OriginalReferenceMask(:) == 1), 'No bladder (label 1) found for %s', CaseID);
    save(fullfile(refOut, CaseID + ".mat"), 'CaseID', 'OriginalReferenceMask', 'OriginalReferenceAffineRAS');
end
fprintf('Created %d reference files in %s\nNow run Section 9 of your main script.\n', numel(L), refOut);

%% ---- local function ----
function m = originalMask(rawDir, id, g)
    % Read <id>_mask.nii and sample it onto the original reference grid.
    f = fullfile(rawDir, id + "_mask.nii");
    assert(isfile(f), 'Missing mask file: %s', f);
    info   = niftiinfo(f);
    labels = uint8(niftiread(info));
    if info.raw.sform_code > 0          % NIfTI voxel-to-mm matrix
        A = [double(info.raw.srow_x(:))'; double(info.raw.srow_y(:))'; ...
             double(info.raw.srow_z(:))'; 0 0 0 1];
    elseif isprop(info.Transform, 'A')
        A = double(info.Transform.A);
    else
        A = double(info.Transform.T)';
    end
    m = map_reference_mask(labels, A, g.OriginalReferenceSize, g.OriginalReferenceAffineRAS);
end
