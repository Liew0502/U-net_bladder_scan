function [P,S,B,G]=comparison_statistics(x,U,C)
fields=["Dice","IoU","Sensitivity","Precision","HD95_mm","TP","FP","FN","TN","ReferenceVolume_mL","PredictedVolume_mL", ...
    "SignedVolumeError_mL","AbsoluteVolumeError_mL","RelativeVolumeError_pct","AbsoluteRelativeVolumeError_pct"];
direction=[1 1 1 1 -1 1 -1 -1 1 0 0 2 -1 2 -1];
tested=["Dice","IoU","Sensitivity","Precision","HD95_mm","AbsoluteVolumeError_mL","AbsoluteRelativeVolumeError_pct"];
P=U(:,{'CaseID'}); G=table(); S=table(); B=table();
for k=1:numel(fields)
    field=fields(k); a=U.(field); b=C.(field); d=a-b;
    P.("UNet_"+field)=a; P.("ChanVese_"+field)=b; P.("Difference_"+field)=d;
    eligible=isfinite(a)&isfinite(b);
    gain=direction(k)*d;
    if direction(k)==2, gain=abs(b)-abs(a); end
    wins=[nnz(eligible & gain>1e-12),nnz(eligible & gain< -1e-12),nnz(eligible & abs(gain)<=1e-12)];
    if direction(k)==0, wins(:)=NaN; end
    for j=1:3
        values={a,b,d}; z=values{j}(isfinite(values{j}));
        labels=["U-Net","Chan–Vese","U-Net minus Chan–Vese"];
        G=[G;table(field,labels(j),numel(z),mean(z),std(z),median(z),min(z),max(z),wins(1),wins(2),wins(3), ...
            'VariableNames',{'Metric','Series','N','Mean','SampleSD','Median','Minimum','Maximum','UNetBetter','ChanVeseBetter','Ties'})]; %#ok<AGROW>
    end
    if ~ismember(field,tested), continue; end
    q=d(eligible);
    [wp,wn,p,e,n,z]=paired_signed_rank(gain(eligible));
    S=[S;table(field,numel(q),n,z,mean(q),median(q),wins(1),wins(2),wins(3),wp,wn,p,e, ...
        'VariableNames',{'Metric','ValidPairs','NonzeroPairs','ZeroDifferences','Mean_UNetMinusChanVese', ...
        'Median_UNetMinusChanVese','UNetBetter','ChanVeseBetter','Ties','Wplus_FavoursUNet','Wminus_FavoursChanVese','ExactP','RankBiserial_FavoursUNet'})]; %#ok<AGROW>
    stream=RandStream('mt19937ar','Seed',20261214);
    N=20000; q=q(:);
    index=randi(stream,numel(q),numel(q),N);
    resampled=mean(q(index),1);
    ci=prctile(resampled,[2.5 97.5]);
    B=[B;table(field,N,20261214,mean(q),ci(1),ci(2),'VariableNames', ...
        {'Metric','Resamples','Seed','Mean_UNetMinusChanVese','Percentile95Lower','Percentile95Upper'})]; %#ok<AGROW>
end
[p,i]=sort(S.ExactP);
S.HolmAdjustedP(i)=min(1,cummax((height(S):-1:1)'.*p));
assert(height(S)==7 && all(S.HolmAdjustedP>=S.ExactP));
% Manual null distribution with three distinct ranks and complete agreement.
[wp,wn,p,r]=paired_signed_rank([1;2;3;0;NaN]);
assert(isequal([wp wn p r],[6 0 .25 1]));
[wp,wn,p,r]=paired_signed_rank([1;-1;0]);
assert(isequal([wp wn p r],[1.5 1.5 1 0]));
writetable(P,fullfile(x.Out,x.Folders(1),'Paired_Test_Patient_Metrics.csv'));
writetable(G,fullfile(x.Out,x.Folders(1),'Final_Performance_Comparison.csv'));
writetable(S,fullfile(x.Out,x.Folders(2),'Paired_Statistical_Analysis.csv'));
writetable(S(:,{'Metric','NonzeroPairs','Wplus_FavoursUNet','Wminus_FavoursChanVese','RankBiserial_FavoursUNet'}), ...
    fullfile(x.Out,x.Folders(2),'Paired_Effect_Sizes.csv'));
writetable(B,fullfile(x.Out,x.Folders(2),'Bootstrap_Confidence_Intervals.csv'));
end
