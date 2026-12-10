function [manifest, hash] = phase2c_manifest(cases)
% Read only the frozen allocation and verify its identity before use.
here = fileparts(mfilename('fullpath'));
path = fullfile(here,'Split_Manifest.csv');
fid = fopen(path,'rb');
assert(fid>=0,'Frozen split manifest is required.');
cleanup = onCleanup(@() fclose(fid));
bytes = fread(fid,Inf,'*int8');
digest = java.security.MessageDigest.getInstance('SHA-256');
hash = lower(reshape(dec2hex(typecast(digest.digest(bytes),'uint8'),2).',1,[]));
expected = 'ccacbc5c7300fc0a7778f520b921010ebfbf53543ec6a23e4909f96104958dad';
assert(strcmp(hash,expected),'Frozen split manifest checksum differs.');
opts = detectImportOptions(path,'TextType','string','Delimiter',',','NumHeaderLines',0);
manifest = readtable(path,setvartype(opts,{'CaseID','PatientGroup'},'string'));
assert(isequal(cases.CaseID,manifest.CaseID,manifest.PatientGroup));
assert(isequal(cases.Institution,manifest.Institution) && isequal(cases.Trial,manifest.Trial));
assert(numel(unique(manifest.PatientGroup))==50);
expectedCounts = [5 1 1; 25 9 9];
splits = ["train","validation","test"];
for s = 1:3
    part = manifest(manifest.Split==splits(s),:);
    for t = 1:2
        assert(nnz(part.Trial==t)==expectedCounts(t,s));
    end
end
end
