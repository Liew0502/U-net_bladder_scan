function refs = prepare_unet_validation_refs(source,originalInventory,val,here)
% Load original references strictly for the ten frozen validation cases.
f=fopen(fullfile(here,'Validation_Reference_Verification.txt'),'wt');
cleanup=onCleanup(@() fclose(f));
fprintf(f,'Original binary references from native NIfTI label 1. Processed masks are used only as loss targets.\n');
assert(height(val.Members)==10 && all(val.Members.Split=="validation"));
folder=fullfile(here,'Validation_References');
if ~isfolder(folder), mkdir(folder); end
refs=cell(height(val.Members),1);
for k=1:height(val.Members)
    CaseID=val.Members.CaseID(k);
    row=originalInventory(originalInventory.CaseID==CaseID,:);
    assert(height(row)==1);
    path=fullfile(source,row.MaskPath);
    info=niftiinfo(path);
    g=nifti_geometry(info);
    OriginalReferenceMask=scaled_intensities(niftiread(info),info)==1;
    OriginalReferenceAffineRAS=g.Affine;
    saved=val.Geometry{k};
    assert(isequal(size(OriginalReferenceMask),saved.OriginalReferenceSize));
    delta=norm(OriginalReferenceAffineRAS-saved.OriginalReferenceAffineRAS,'fro');
    assert(delta<1e-9 && any(OriginalReferenceMask,'all'));
    refs{k}=OriginalReferenceMask;
    save(fullfile(folder,CaseID+".mat"),'CaseID','OriginalReferenceMask','OriginalReferenceAffineRAS','-v7');
    fprintf(f,'%s | dimensions %s | affine difference %.9g | %d bladder voxels\n', ...
        CaseID,mat2str(size(OriginalReferenceMask)),delta,nnz(OriginalReferenceMask));
end
assert(numel(dir(fullfile(folder,'*.mat')))==10);
fprintf(f,'10 validation references verified and cached. No held-out test references opened.\n');
end
