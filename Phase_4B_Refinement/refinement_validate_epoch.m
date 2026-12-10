function [metrics,loss,check] = refinement_validate_epoch(net,d,refs,c,out,epoch,compare)
if nargin<7, compare=false; end
check=struct('MaximumDifference',0,'NormalizationError',0,'ThresholdDifferences',0,'Count',0);
% Identical validation objective and geometry for every experimental arm.
folder=fullfile(out,'Validation_Predictions',sprintf('Epoch_%02d',epoch));
if ~isfolder(folder), mkdir(folder); end
totals=zeros(1,5);
for k=1:height(d.Members)
    CaseID=d.Members.CaseID(k);
    j=find(d.Index.CaseID==CaseID);
    mask=false(256,256,numel(j));
    for first=1:4:numel(j)
        take=first:min(first+3,numel(j)); ix=j(take);
        [x,y,m]=unet_gpu_batch(d.MRI(:,:,ix),d.Target(:,:,ix),d.Support(:,:,ix));
        [p,z]=predict(net,x,Outputs=[string(net.OutputNames{1}),string(c.LogitLayer)]);
        [~,q]=unet_masked_loss(p,z,y,m,c);
        t=double(gather(extractdata(q)));
        assert(all(isfinite(t)));
        totals=totals+t;
        if compare
            explicit=gather(extractdata(refinement_softmax(z)));
            builtin=gather(extractdata(stripdims(p)));
            check.MaximumDifference=max(check.MaximumDifference,max(abs(explicit-builtin),[],'all'));
            check.NormalizationError=max(check.NormalizationError,max(abs(sum(explicit,3)-1),[],'all'));
            check.ThresholdDifferences=check.ThresholdDifferences+nnz((explicit(:,:,2,:)>=c.Threshold)~=(builtin(:,:,2,:)>=c.Threshold));
            check.Count=check.Count+numel(builtin);
        end
        prob=reshape(gather(extractdata(p(:,:,2,:))),256,256,[]);
        assert(all(isfinite(prob),'all'));
        mask(:,:,take)=prob>=c.Threshold;
    end
    Geometry=d.Geometry{k};
    v=struct('ValidFOV',d.Support(:,:,j),'Geometry',Geometry);
    ProcessedPrediction=reconstruct_axial_masks(mask,v);
    OriginalGridPrediction=restore_reference_grid(ProcessedPrediction,v);
    ref=refs{k};
    intersection=nnz(ref & OriginalGridPrediction);
    negative=~d.Index.BladderPresent(j);
    positive=~negative;
    present=reshape(any(ProcessedPrediction,[1 2]),[],1);
    voxelMl=abs(det(Geometry.OriginalReferenceAffineRAS(1:3,1:3)))/1000;
    rows(k)=struct('Epoch',epoch,'CaseID',CaseID,'Slices',numel(j), ...
        'Dice',2*intersection/(nnz(ref)+nnz(OriginalGridPrediction)), ...
        'IoU',intersection/nnz(ref|OriginalGridPrediction), ...
        'OriginalReferencePixels',nnz(ref),'OriginalPredictionPixels',nnz(OriginalGridPrediction), ...
        'ReferenceVolume_mL',nnz(ref)*voxelMl,'PredictedVolume_mL',nnz(OriginalGridPrediction)*voxelMl, ...
        'PositiveSlices',nnz(positive),'MissedPositiveSlices',nnz(positive & ~present), ...
        'NegativeSlices',nnz(negative),'NegativeFalsePixels',nnz(ProcessedPrediction(:,:,negative)), ...
        'NegativeValidPixels',nnz(v.ValidFOV(:,:,negative)));
    save(fullfile(folder,CaseID+".mat"),'CaseID','Geometry','ProcessedPrediction','OriginalGridPrediction','-v7');
end
metrics=struct2table(rows);
metrics.NegativeFPR=metrics.NegativeFalsePixels./max(1,metrics.NegativeValidPixels);
loss=unet_loss_from_terms(totals,c);
assert(height(metrics)==10 && sum(metrics.Slices)==351 && isfinite(loss));
end
