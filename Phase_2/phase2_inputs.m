function [source, cases] = phase2_inputs()
% Resolve input paths and load the checked 50-case inventory and metadata.
here = fileparts(mfilename('fullpath'));
phase1 = fullfile(fileparts(here),'Phase_1');
addpath(phase1);
source = fullfile(fileparts(here),'dataAndMask-20261129T064325Z-1-001');
cases = readWithIDs(fullfile(phase1,'Dataset_Inventory.csv'));
verified = readWithIDs(fullfile(here,'Trial_Case_Verification.csv'));
assert(height(cases)==50 && height(verified)==50 && ...
    numel(unique(cases.CaseID))==50 && numel(unique(verified.CaseID))==50);
assert(all(cases.ImageRead & cases.MaskRead & cases.HasBladder));
assert(all(cases.AxialAxis==3 & cases.ThroughAxis==3 & cases.AcquisitionPlane=="axial"));
[found, location] = ismember(cases.CaseID,verified.CaseID);
assert(all(found) && all(matches(cases.CaseID, regexpPattern('[0-9]{6}'))));
assert(all(string(cases.ImageSHA256)==string(verified.MRI_SHA256(location))));
assert(all(ismember(string(verified.BothCodesMatch(location)),["true","1"])));
cases.Trial = verified.ZenodoTrialCode(location);
cases.Institution = verified.ZenodoInstitutionCode(location);
cases = sortrows(cases,'CaseID');
end

function result = readWithIDs(file)
opts = detectImportOptions(file,'TextType','string');
opts = setvartype(opts,'CaseID','string');
result = readtable(file,opts);
end
