function [train,val,manifest,hash,source,originalInventory,sourceHash] = load_unet_development(c)
% Read only Train/Validation MATs. Test membership is checked as metadata.
here = fileparts(mfilename('fullpath'));
phase2 = fullfile(fileparts(here),'Phase_2');
addpath(phase2);
[source,originalInventory] = phase2_inputs();
[manifest,hash,sourceHash] = phase3_manifest();
assert(isequal(manifest.CaseID,originalInventory.CaseID) && ...
    isequal(manifest.Trial,originalInventory.Trial));
root = fullfile(phase2,'Final_Preprocessed_Data');
train = loadSplit(root,"Train","train",manifest,c,1071);
val = loadSplit(root,"Validation","validation",manifest,c,351);
assert(~any(ismember(train.Index.CaseID,val.Index.CaseID)));
assert(~any(ismember([train.Index.CaseID;val.Index.CaseID],manifest.CaseID(manifest.Split=="test"))));
end

function d = loadSplit(root,folder,split,manifest,c,count)
members = manifest(manifest.Split==split,:);
files = dir(fullfile(root,folder,'*.mat'));
assert(isequal(sort(erase(string({files.name})',".mat")),sort(members.CaseID)));
d.MRI = zeros(256,256,count,'single');
d.Target = false(256,256,count);
d.Support = false(256,256,count);
d.Geometry = cell(height(members),1);
d.Members = members;
ids = strings(count,1); splits = repmat(split,count,1);
axial = zeros(count,1); fg = zeros(count,1); valid = zeros(count,1);
lrCosine = zeros(count,1);
cursor = 0;
for j = 1:height(members)
    row = members(j,:);
    v = load_processed_mri(fullfile(root,folder,row.CaseID+".mat"),true);
    assert(v.CaseID==row.CaseID && v.Split==split && v.Variant==c.PreprocessingVariant);
    assert(isequal(v.Normalization.Percentiles,c.NormalizationPercentiles));
    assert(isequal(size(v.MRI),size(v.ReferenceMask),size(v.ValidFOV),[256 256 row.AxialSlices]));
    assert(isa(v.MRI,'single') && islogical(v.ReferenceMask) && islogical(v.ValidFOV));
    assert(all(isfinite(v.MRI) & v.MRI>=0 & v.MRI<=1,'all'));
    assert(~any(v.ReferenceMask(~v.ValidFOV)) && ~any(v.MRI(~v.ValidFOV)));
    a = v.Geometry.ProcessedAffineRAS(1:3,1:3);
    u = a./vecnorm(a);
    % Array dimension 1 is the RAS rightward axis; dimension 2 is anterior.
    assert(u(1,1)>.95 && u(2,2)>.95 && abs(u(1,2))<.25 && abs(u(1,3))<.25);
    d.Geometry{j} = v.Geometry;
    for k=1:row.AxialSlices
        [x,m,y] = extract_axial_slice(v,k);
        at = cursor+k;
        d.MRI(:,:,at)=x;
        d.Target(:,:,at)=y;
        d.Support(:,:,at)=m;
        ids(at)=row.CaseID; axial(at)=k;
        fg(at)=nnz(y); valid(at)=nnz(m); lrCosine(at)=u(1,1);
    end
    cursor=cursor+row.AxialSlices;
end
assert(cursor==count && all(valid>0));
d.Index = table(ids,splits,axial,fg>0,fg,valid,lrCosine, ...
    'VariableNames',{'CaseID','Split','AxialIndex','BladderPresent','ForegroundPixels','ValidPixels','RightwardAxisCosine'});
assert(height(unique(d.Index(:,{'CaseID','AxialIndex'})))==count);
end
