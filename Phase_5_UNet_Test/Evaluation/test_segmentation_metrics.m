function m=test_segmentation_metrics(pred,ref,affine)
% Measurements on one common original lattice, with RAS in millimetres.
assert(islogical(pred) && islogical(ref) && isequal(size(pred),size(ref)));
A=affine(1:3,1:3);
ml=abs(det(A))/1000;
assert(isfinite(ml) && ml>0);
tp=nnz(pred & ref); fp=nnz(pred & ~ref);
fn=nnz(~pred & ref); tn=nnz(~pred & ~ref);
refN=tp+fn; predN=tp+fp;
if refN==0 && predN==0
    dice=NaN; iou=NaN;
else
    dice=2*tp/(refN+predN); iou=tp/(tp+fp+fn);
end
if refN==0, sensitivity=NaN; relative=NaN;
else, sensitivity=tp/refN; relative=100*(predN-refN)/refN; end
if predN==0, precision=NaN; else, precision=tp/predN; end
if refN==0 || predN==0
    hd=NaN;
else
    x=surfaceCenters(ref,affine); y=surfaceCenters(pred,affine);
    [~,forward]=knnsearch(x,y);
    [~,reverse]=knnsearch(y,x);
    hd=max(prctile(forward,95),prctile(reverse,95));
end
diff=(predN-refN)*ml;
m=struct('TP',tp,'FP',fp,'FN',fn,'TN',tn,'Dice',dice,'IoU',iou,'Sensitivity',sensitivity, ...
    'Precision',precision,'ReferenceVolume_mL',refN*ml,'PredictedVolume_mL',predN*ml, ...
    'SignedVolumeError_mL',diff,'AbsoluteVolumeError_mL',abs(diff), ...
    'RelativeVolumeError_pct',relative,'AbsoluteRelativeVolumeError_pct',abs(relative),'HD95_mm',hd);
end

function points=surfaceCenters(mask,A)
% Six face-neighbours, with outside-array treated as background.
k=zeros(3,3,3,'single');
k(:,2,2)=1; k(2,:,2)=1; k(2,2,:)=1;
surface=mask & convn(single(mask),k,'same')<7;
[i,j,k]=ind2sub(size(mask),find(surface));
points=([i j k]-1)*A(1:3,1:3)'+A(1:3,4)';
end
