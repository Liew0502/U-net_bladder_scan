function [manifest,hash,sourceHash] = phase3_manifest()
% Preserve the allocation and authenticate its original bytes. If a
% format-only change occurred, recover an independently verified copy.
here = fileparts(mfilename('fullpath'));
p2 = fullfile(fileparts(here),'Phase_2');
path = fullfile(p2,'Split_Manifest.csv');
cfg = jsondecode(fileread(fullfile(p2,'Final_Reports','Final_Preprocessing_Config.json')));
sourceHash = sha256(path);
if strcmp(sourceHash,cfg.FrozenManifestSHA256)
    frozen = path;
else
    frozen = fullfile(here,'Frozen_Split_Manifest.csv');
    if ~isfile(frozen)
        recoverCopy(p2,frozen,cfg.FrozenManifestSHA256);
    end
end
hash = sha256(frozen);
assert(strcmp(hash,cfg.FrozenManifestSHA256),'Original split bytes could not be authenticated.');
manifest = readIDs(frozen);
current = readIDs(path);
export = readIDs(fullfile(p2,'Final_Reports','Final_Preprocessing_Inventory.csv'));
assert(height(manifest)==50 && numel(unique(manifest.CaseID))==50 && ...
    all(matches(manifest.CaseID,regexpPattern('[0-9]{6}'))) && isequal(manifest.PatientGroup,manifest.CaseID));
expected = sortrows(manifest(:,{'CaseID','Split','Trial'}),'CaseID');
assert(all(export.Status=="verified"));
assert(isequal(sortrows(export(:,{'CaseID','Split','Trial'}),'CaseID'),expected));
for field=["CaseID","PatientGroup"]
    numeric = str2double(current.(field));
    assert(all(isfinite(numeric) & numeric==floor(numeric) & numeric>=0 & numeric<=999999));
    current.(field) = compose("%06d",numeric);
end
assert(isequal(current.PatientGroup,current.CaseID));
assert(isequal(sortrows(current(:,{'CaseID','Split','Trial'}),'CaseID'),expected), ...
    'Phase 2 manifest allocation changed; do not train.');
end

function recoverCopy(p2,target,expected)
% Run the original deterministic split generator in a disposable folder.
% It may write there but cannot modify the original Phase_2 manifest.
scratch = tempname;
mkdir(scratch);
copyfile(fullfile(p2,'make_phase2_split.m'),scratch);
addpath(scratch,'-begin');
cleanup = onCleanup(@() rmpath(scratch));
clear make_phase2_split
assert(strcmp(which('make_phase2_split'),fullfile(scratch,'make_phase2_split.m')));
review = readIDs(fullfile(p2,'Alignment_Review.csv'));
make_phase2_split(review);
recovered = fullfile(scratch,'Split_Manifest.csv');
assert(strcmp(sha256(recovered),expected),'Original deterministic split bytes could not be recovered.');
copyfile(recovered,target);
end

function t = readIDs(path)
opt = detectImportOptions(path,'TextType','string','Delimiter',',','NumHeaderLines',0);
cols = intersect({'CaseID','PatientGroup'},opt.VariableNames);
t = readtable(path,setvartype(opt,cols,'string'));
end

function h = sha256(path)
f=fopen(path,'rb');
assert(f>=0);
closeFile=onCleanup(@() fclose(f));
b=fread(f,Inf,'*int8');
d=java.security.MessageDigest.getInstance('SHA-256');
h=lower(reshape(dec2hex(typecast(d.digest(b),'uint8'),2).',1,[]));
end
