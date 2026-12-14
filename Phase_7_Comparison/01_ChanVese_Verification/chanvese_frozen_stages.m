function [stages,original,timing,outside,legacy] = chanvese_frozen_stages(v,roi,seed,p,c)
% Fixed pipeline, with the supplied seed initializer and anatomical cleanup.
% FOV canonicalization is applied on export, as in reconstruct_axial_masks.
timing=zeros(1,7);
V=v.MRI; F=v.ValidFOV;
t=tic; initial=seedInit(V,F,roi,seed,c,c.initBand); timing(1)=toc(t);
inserted=false(size(V)); raw=inserted; legacy=raw;
if any(initial,'all')
    t=tic;
    [rr,cc,zz]=ind2sub(size(initial),find(initial));
    fr=find(any(any(F,3),2)); fc=find(any(any(F,3),1));
    m=c.margin;
    i=max(min(fr),min(rr)-m(1)):min(max(fr),max(rr)+m(1));
    j=max(min(fc),min(cc)-m(2)):min(max(fc),max(cc)+m(2));
    k=max(1,min(zz)-m(3)):min(size(V,3),max(zz)+m(3));
    image=V(i,j,k); start=initial(i,j,k);
    timing(2)=toc(t);
    t=tic; image=double(imgaussfilt3(image,c.cvSigma,'Padding','replicate')); timing(3)=toc(t);
    t=tic;
    inserted(i,j,k)=activecontour(image,start,p.iter,'Chan-Vese', ...
        'SmoothFactor',p.smooth,'ContractionBias',p.bias);
    raw=inserted & F;
    timing(4)=toc(t);
    t=tic; legacy=postProcess(raw,c); timing(5)=toc(t);
end
t=tic;
finalProcessed=reconstruct_axial_masks(legacy,v);
timing(6)=toc(t);
% The timed production pipeline restores the final mask only.
t=tic; final=restore_reference_grid(finalProcessed,v); timing(7)=toc(t);
% Intermediate restorations are evaluation-only and performed outside timing.
stages={reconstruct_axial_masks(initial,v),raw,finalProcessed};
outside=[nnz(initial & ~F),nnz(inserted & ~F),nnz(raw & ~F),nnz(legacy & ~F)];
original={restore_reference_grid(stages{1},v),restore_reference_grid(stages{2},v),final};
assert(all(cellfun(@(x) islogical(x) && ~any(x & ~F,'all'),stages)));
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


