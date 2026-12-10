function review = run_alignment_review()
% Compare original-mask index alignment against physical nearest neighbour.
here = fileparts(mfilename('fullpath'));
[source, cases] = phase2_inputs();
figureDir = fullfile(here,'Figures');
if ~isfolder(figureDir), mkdir(figureDir); end
flagged = cases(~cases.GridMatch,:);
assert(isequal(flagged.CaseID,["002014";"002016"]));
for k = 1:height(flagged)
    row = flagged(k,:);
    [mri, labels, ig, mg] = load_original_pair(source,row);
    mapped = map_reference_mask(labels,mg.Affine,size(mri),ig.Affine);
    src = labels==1;
    dst = mapped==1;
    same = nnz(src & dst);
    changed = nnz(mapped~=labels);
    rows(k) = struct('CaseID',row.CaseID,'MRIDimensions',string(mat2str(size(mri))), ...
        'MaskDimensions',string(mat2str(size(labels))),'MRIUnits',ig.Units,'MaskUnits',mg.Units, ...
        'UnitsUsed',"mm (inferred where unspecified)",'MRIActiveForm',ig.Form, ...
        'MaskActiveForm',mg.Form,'MRIAffineRAS',ig.AffineText,'MaskAffineRAS',mg.AffineText, ...
        'MaxCornerDifference_mm',grid_corner_delta(ig.Affine,mg.Affine,size(mri)), ...
        'MaxCornerDifference_maskVoxels',grid_corner_delta(mg.Affine\ig.Affine,eye(4),size(mri)), ...
        'ChangedLabelVoxels',changed,'ChangedBladderVoxels',nnz(src~=dst), ...
        'OriginalBladderVoxels',nnz(src),'MappedBladderVoxels',nnz(dst), ...
        'Dice',2*same/(nnz(src)+nnz(dst)),'IoU',same/nnz(src|dst), ...
        'GridEquivalentAtNearestNeighbour',changed==0);
    drawAlignment(mri,src,dst,ig.Spacing,row.CaseID,figureDir);
end
review = struct2table(rows);
writetable(review,fullfile(here,'Alignment_Review.csv'));
disp(review(:,{'CaseID','MaxCornerDifference_mm','ChangedLabelVoxels','ChangedBladderVoxels','Dice','IoU'}));
end

function drawAlignment(mri,src,dst,spacing,id,folder)
f = figure('Visible','off','Color','white','Position',[50 50 1100 630]);
tiledlayout(f,2,3,'TileSpacing','compact','Padding','compact');
[~,z] = max(reshape(sum(src,[1 2]),[],1));
[~,y] = max(reshape(sum(src,[1 3]),[],1));
[~,x] = max(reshape(sum(src,[2 3]),[],1));
images = {mri(:,:,z)',squeeze(mri(:,y,:))',squeeze(mri(x,:,:))'};
panels = ["Native axial","Coronal array view","Sagittal array view"];
axisDims = {[1 2],[1 3],[2 3]};
for reference = {src,dst}
    mask = reference{1};
    masks = {mask(:,:,z)',squeeze(mask(:,y,:))',squeeze(mask(x,:,:))'};
    for j = 1:3
        ax = nexttile;
        overlay_mri(ax,images{j},masks{j},spacing(axisDims{j}), ...
            prctile(images{j}(:),[1 99.5]),panels(j));
    end
end
sgtitle(f,{char(id)+" | MRI and label 1 alignment", ...
    "Top: original indexed mask. Bottom: reference sampled onto the MRI grid."});
exportgraphics(f,fullfile(folder,"Alignment_"+id+".png"),'Resolution',300);
close(f);
end
