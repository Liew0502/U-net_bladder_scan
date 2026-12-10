function stability_overlay(out,d,P,epoch)
[~,rank]=sort(P.Dice);
chosen=rank([1,ceil(height(P)/2),end]);
f=figure('Visible','off','Color','w','Position',[40 40 1100 700]);
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');
for row=1:2
    for k=reshape(chosen,1,[])
        id=P.CaseID(k); j=find(d.Index.CaseID==id);
        path=fullfile(out,'Validation_Predictions',sprintf('Epoch_%02d',epoch),id+".mat");
        S=load(path,'ProcessedPrediction');
        if row==1
            [~,z]=max(d.Index.ForegroundPixels(j));
        else
            neg=find(~d.Index.BladderPresent(j));
            sums=reshape(sum(S.ProcessedPrediction(:,:,neg),[1 2]),[],1);
            [~,t]=max(sums); z=neg(t);
        end
        q=j(z);
        unet_prediction_panel(nexttile,d.MRI(:,:,q),d.Target(:,:,q),S.ProcessedPrediction(:,:,z), ...
            sprintf('%s | axial %d | native Dice %.3f',id,z,P.Dice(k)));
    end
end
[~,name]=fileparts(out);
sgtitle(sprintf('%s | best epoch %d | cyan reference, orange prediction',replace(name,'_',' '),epoch));
exportgraphics(f,fullfile(out,'Validation_Overlays.png'),'Resolution',300);
close(f);
end
