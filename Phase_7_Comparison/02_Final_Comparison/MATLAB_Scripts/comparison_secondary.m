function [A,E,Q,T,J]=comparison_secondary(x,D,U,C,stages,validation)
A=vertcat(stages{:});
writetable(A,fullfile(x.Out,x.Folders(5),'ChanVese_Stagewise_Comparison.csv'));
E=changes(stages);
W=table();
effectColumns=["Dice","IoU","FP","FN","Sensitivity","Precision","SignedVolumeError_mL","AbsoluteVolumeError_mL","RelativeVolumeError_pct","AbsoluteRelativeVolumeError_pct","HD95_mm"];
for subset=["Validation","Test"]
    for change=["Raw minus Initial","Postprocessed minus Raw"]
        t=E(E.Subset==subset & E.Change==change,:);
        for col=effectColumns
            d=t.(col); g=d;
            if ismember(col,["FP","FN","AbsoluteVolumeError_mL","AbsoluteRelativeVolumeError_pct","HD95_mm"]), g=-d; end
            improved=nnz(g>1e-12); worsened=nnz(g< -1e-12);
            if ismember(col,["SignedVolumeError_mL","RelativeVolumeError_pct"]), improved=NaN;worsened=NaN; end
            W=[W;table(subset,change,col,mean(d),std(d),median(d),min(d),max(d),improved,worsened, ...
                'VariableNames',{'Subset','Change','Metric','Mean','SampleSD','Median','Minimum','Maximum','Improved','Worsened'})]; %#ok<AGROW>
        end
    end
end
writetable(E,fullfile(x.Out,x.Folders(5),'ChanVese_Postprocessing_Effect.csv'));
writetable(W,fullfile(x.Out,x.Folders(5),'ChanVese_Stage_Change_Summary.csv'));
raw=stages{2}(stages{2}.Subset=="Test",:);
[ok,k]=ismember(U.CaseID,raw.CaseID); assert(all(ok)); raw=raw(k,:);
rawComparison=table(U.CaseID,'VariableNames',{'CaseID'});
for field=["Dice","IoU","Sensitivity","Precision","HD95_mm","AbsoluteVolumeError_mL","AbsoluteRelativeVolumeError_pct"]
    rawComparison.("UNet_"+field)=U.(field); rawComparison.("RawCV_"+field)=raw.(field);
    rawComparison.("Difference_"+field)=U.(field)-raw.(field);
end
writetable(rawComparison,fullfile(x.Out,x.Folders(5),'Supplementary_Raw_ChanVese_Comparison.csv'));
writetable(validation,fullfile(x.Out,x.Folders(6),'Paired_Validation_Metrics.csv'));
Q=table();
for j=1:2
    subset=["Validation","Test"]; subset=subset(j);
    for method=["U-Net","Chan–Vese"]
        for metric=["Dice","IoU"]
            if subset=="Validation"
                if method=="U-Net", z=validation.("UNet_"+metric);else,z=validation.("ChanVese_"+metric);end
            else
                if method=="U-Net",z=U.(metric);else,z=C.(metric);end
            end
            Q=[Q;table(subset,method,metric,numel(z),mean(z),std(z),median(z),min(z),max(z), ...
                'VariableNames',{'Subset','Method','Metric','N','Mean','SampleSD','Median','Minimum','Maximum'})]; %#ok<AGROW>
        end
    end
end
writetable(Q,fullfile(x.Out,x.Folders(6),'Validation_Test_Comparison.csv'));
timing=read_eval_table(fullfile(x.Inference,'Test_Inference_Timing.csv'));
benchmark=read_eval_table(fullfile(x.CV,'ChanVese_Runtime_Benchmark.csv'));
means=read_eval_table(fullfile(x.CV,'ChanVese_Processing_Times.csv'));
T=table();
for k=1:height(U)
    id=U.CaseID(k); a=timing(timing.CaseID==id,:);
    c=means(means.CaseID==id & means.Subset=="Test",:);
    b=benchmark(benchmark.CaseID==id & benchmark.Subset=="Test",:);
    assert(height(a)==1 && height(c)==1 && height(b)==3 && abs(mean(b.Pipeline_s)-c.Pipeline_s)<1e-11);
    for method=["U-Net","Chan–Vese"]
        if method=="U-Net"
            values=[a.MRILoading_s,0,0,0,a.NetworkInference_s,a.GPUTransfer_s,a.ThresholdReconstruction_s,a.OriginalGridRestoration_s,a.Pipeline_s];
            device="GPU"; repeats=1;
        else
            values=[c.MRILoading_s,c.InitialMask_s,c.ROICropping_s,c.ROISmoothing_s,c.ContourEvolution_s,0,c.Postprocessing_s+c.FOVReconstruction_s,c.Restoration_s,c.Pipeline_s];
            device="CPU"; repeats=3;
        end
        row=table(id,method,device,repeats,a.AxialSlices,'VariableNames',{'CaseID','Method','Device','RepeatsAveraged','AxialSlices'});
        T=[T;[row array2table(values,'VariableNames',{'MRILoad_s','SeedInit_s','ROICrop_s','ROISmooth_s','NetworkOrEvolution_s','GPUTransfer_s','MaskAndCleanup_s','Restore_s','Pipeline_s'})]]; %#ok<AGROW>
    end
end
writetable(T,fullfile(x.Out,x.Folders(4),'Computational_Efficiency_Comparison.csv'));
timingSummary=table();
for method=["U-Net","Chan–Vese"]
    a=T(T.Method==method,:);
    for key=string(a.Properties.VariableNames(6:end))
        z=a.(key);
        timingSummary=[timingSummary;table(method,key,numel(z),mean(z),std(z),median(z),min(z),max(z),sum(z), ...
            'VariableNames',{'Method','Stage','Patients','Mean_s','SampleSD_s','Median_s','Minimum_s','Maximum_s','Total_s'})]; %#ok<AGROW>
    end
end
writetable(timingSummary,fullfile(x.Out,x.Folders(4),'Computational_Efficiency_Summary.csv'));
J=table();
for k=1:numel(D)
    d=D{k}; area=norm(cross(d.A(1:3,1),d.A(1:3,2)));
    for method=["U-Net","Chan–Vese","Initial Chan–Vese","Raw Chan–Vese"]
        if method=="U-Net", q=d.U;row=d.RowU;
        elseif method=="Chan–Vese", q=d.C;row=d.RowC;
        elseif method=="Initial Chan–Vese", q=d.Stages{1};row=stages{1}(stages{1}.CaseID==d.ID,:);
        else,q=d.Stages{2};row=stages{2}(stages{2}.CaseID==d.ID,:);end
        rc=count(d.R); qc=count(q); fp=count(q&~d.R); fn=count(~q&d.R);
        positives=find(rc>0); neg=find(rc==0 & qc>0); miss=find(rc>0 & qc==0);
        [~,i]=max(fp); [~,j]=max(fn);
        negTop=NaN; negArea=NaN;
        if ~isempty(neg),[p,k2]=max(fp(neg));negTop=neg(k2);negArea=p*area;end
        J=[J;table(d.ID,method,row.Dice,row.IoU,row.Sensitivity,row.Precision,row.HD95_mm,row.FP,row.FN,row.ReferenceVolume_mL, ...
            row.PredictedVolume_mL,row.SignedVolumeError_mL,sum(fp(neg)),numel(neg),negTop,negArea,numel(miss),list(miss), ...
            list(rc(miss)*area),i,fp(i)*area,j,fn(j)*area,positives(1),positives(end), ...
            'VariableNames',{'CaseID','Method','Dice','IoU','Sensitivity','Precision','HD95_mm','FP','FN','ReferenceVolume_mL','PredictedVolume_mL', ...
            'SignedVolumeError_mL','NegativeSliceFPVoxels','NegativeSlicesWithFP','LargestNegativeFPSlice','LargestNegativeFPArea_mm2', ...
            'CompletelyMissedPositiveSlices','MissedSliceIndices','MissedReferenceAreas_mm2','PeakFPSlice','PeakFPArea_mm2','PeakFNSlice','PeakFNArea_mm2', ...
            'FirstReferencePositiveSlice','LastReferencePositiveSlice'})]; %#ok<AGROW>
    end
end
writetable(J,fullfile(x.Out,x.Folders(10),'Comparative_Error_Analysis.csv'));
end

function E=changes(stages)
cols=["Dice","IoU","FP","FN","Sensitivity","Precision","SignedVolumeError_mL","AbsoluteVolumeError_mL","RelativeVolumeError_pct","AbsoluteRelativeVolumeError_pct","HD95_mm"];
E=table();
for k=1:2
    a=stages{k}; b=stages{k+1};
    assert(isequal(a.CaseID,b.CaseID) && isequal(a.Subset,b.Subset));
    label=["Raw minus Initial","Postprocessed minus Raw"];
    z=b{:,cols}-a{:,cols};
    % Inspect physically corresponding masks to separate additions and removals.
    removedTP=zeros(height(a),1); addedTP=removedTP; removedFP=removedTP; addedFP=removedTP;
    x=comparison_context();
    for j=1:height(a)
        p=load(fullfile(x.CV,'Reproduced_Masks',a.Subset(j),a.CaseID(j)+".mat"),'OriginalGridMasks');
        if a.Subset(j)=="Test", r=load(fullfile(x.Data,'Test_References',a.CaseID(j)+".mat"));
        else,r=load(fullfile(x.Refinement,'Validation_References',a.CaseID(j)+".mat"));end
        R=r.OriginalReferenceMask;
        gone=p.OriginalGridMasks{k} & ~p.OriginalGridMasks{k+1};
        added=p.OriginalGridMasks{k+1} & ~p.OriginalGridMasks{k};
        removedTP(j)=nnz(gone & R); addedTP(j)=nnz(added & R);
        removedFP(j)=nnz(gone & ~R); addedFP(j)=nnz(added & ~R);
    end
    assert(isequal(addedFP-removedFP,b.FP-a.FP) && isequal(removedTP-addedTP,b.FN-a.FN));
    keys=table(a.CaseID,a.Subset,repmat(label(k),height(a),1),removedTP,addedTP,removedFP,addedFP, ...
        'VariableNames',{'CaseID','Subset','Change','RemovedTP','AddedTP','RemovedFP','AddedFP'});
    E=[E;[keys array2table(z,'VariableNames',cellstr(cols))]]; %#ok<AGROW>
end
end

function y=count(x)
y=reshape(sum(x,[1 2]),[],1);
end

function y=list(x)
y=join(string(x(:)'),"|");
if isempty(x),y="";end
end
