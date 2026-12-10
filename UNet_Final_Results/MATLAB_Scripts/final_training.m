function final_training(root,a,M,S)
groups=fullfile(root,'02_Training_Results');
train=M(M.Subset=="Train",:);
pos=zeros(height(train),1); neg=pos; fg=pos; bg=pos;
for k=1:height(train)
    q=S(S.CaseID==train.CaseID(k),:);
    pos(k)=nnz(q.ReferencePixels>0); neg(k)=height(q)-pos(k); fg(k)=sum(q.ReferencePixels);
    v=load_processed_mri(string(fullfile(a,'Phase_2','Final_Preprocessed_Data','Train',train.CaseID(k)+".mat")));
    bg(k)=nnz(v.ValidFOV)-fg(k);
end
d=fullfile(groups,'Dataset_Distribution');
writetable(table(train.CaseID,pos,neg,train.ReferenceVolume_mL,fg,bg, ...
    'VariableNames',{'CaseID','PositiveSlices','NegativeSlices','ReferenceVolume_mL','ForegroundValidPixels','BackgroundValidPixels'}), ...
    fullfile(d,'Training_Dataset_Distribution.csv'));
f=canvas(1250,690); l=tiledlayout(f,2,2,'TileSpacing','compact');
ax=nexttile(l,[1 2]); bar(ax,[pos neg],'stacked'); grid(ax,'on');
xticks(ax,1:height(train)); xticklabels(ax,train.CaseID); xtickangle(ax,45);
ylabel(ax,'Axial slices'); legend(ax,{'Reference-positive','Reference-negative'},'Location','best');
title(ax,sprintf('%d training patients | %d positive and %d negative slices',height(train),sum(pos),sum(neg)));
ax=nexttile(l); histogram(ax,train.ReferenceVolume_mL,9,'FaceColor',[.17 .47 .65]);
xlabel(ax,'Original-grid reference bladder volume (mL)'); ylabel(ax,'Patients'); grid(ax,'on');
ax=nexttile(l); pie(ax,[sum(fg) sum(bg)],{sprintf('Bladder %.2f%%',100*sum(fg)/sum(fg+bg)), ...
    sprintf('Background %.2f%%',100*sum(bg)/sum(fg+bg))});
title(ax,'Pixels within the valid field of view');
plotSave(f,fullfile(d,'Training_Dataset_Distribution.png'),false);
augment(fullfile(groups,'Data_Augmentation'),a,train);

pB=fullfile(a,'Phase_3E_Stability','Experiment_B');
pF=fullfile(a,'Phase_4B_Refinement','Experiment_F');
B=readtable(fullfile(pB,'Epoch_History.csv'));
F=readtable(fullfile(pF,'Epoch_History_ExpF.csv'));
assert(isequal(B.Epoch,(1:10)') && isequal(F.Epoch,(10:20)') && ...
    isequal(B.Properties.VariableNames,F.Properties.VariableNames) && ...
    max(abs(B{end,:}-F{1,:}))<1e-9);
cF=jsondecode(fileread(fullfile(pF,'Experiment_Config.json')));
assert(strcmp(refinement_file_sha(fullfile(pB,'Latest.mat')),cF.SourceCheckpointSHA256));
H=[B;F(2:end,:)];
H.TrainingArm=[repmat("B seed 42, built-in Dice softmax",10,1);repmat("F, explicit Dice softmax",10,1)];
d=fullfile(groups,'Learning_Curves');
writetable(H,fullfile(d,'Selected_Training_Trajectory.csv'));
f=canvas(1170,860); l=tiledlayout(f,2,2,'TileSpacing','compact');
ax=nexttile(l); hold(ax,'on'); plot(ax,H.Epoch,H.TrainLoss,'-o','DisplayName','Training objective');
plot(ax,H.Epoch,H.CommonValidationLoss,'-s','DisplayName','Common validation loss'); ylabel(ax,'Loss'); legend(ax,'Location','best'); markings(ax);
for name=["Dice","IoU"]
    ax=nexttile(l);
    errorbar(ax,H.Epoch,H.("Mean"+name),H.("SD"+name),'-o','LineWidth',1.1);
    ylabel(ax,name+" (mean ± patient SD)"); ylim(ax,[0 1.02]); markings(ax);
end
ax=nexttile(l); yyaxis(ax,'left');
semilogy(ax,H.Epoch,H.GradientMax,'-o',H.Epoch,H.GradientP99,'-s'); ylabel(ax,'Raw gradient L2');
yyaxis(ax,'right'); plot(ax,H.Epoch,100*H.ClipFraction,'-^'); ylabel(ax,'Clipped updates (%)'); markings(ax);
legend(ax,{'Maximum','P99','Clipped updates'},'Location','best');
sgtitle(l,'Selected U-Net training trajectory | B seed 42 to F');
plotSave(f,fullfile(d,'Selected_Training_Learning_Curves.png'),true);
A=[readtable(fullfile(pB,'Activation_Ranges.csv'),'TextType','string'); ...
    readtable(fullfile(pF,'Activation_Ranges_ExpF.csv'),'TextType','string')];
layers=unique(A.Layer,'stable');
writetable(A,fullfile(d,'Selected_Activation_Observations.csv'));
f=canvas(1040,590); ax=axes(f); hold(ax,'on');
for layer=layers'
    q=A(A.Layer==layer,:); plot(ax,q.Update,q.MaxAbs,'.-','DisplayName',replace(layer,"-"," "));
end
set(ax,'YScale','log'); grid(ax,'on'); xline(ax,2680.5,'--','Explicit Dice softmax');
xline(ax,5360,':','Epoch 20'); xlabel(ax,'Global Adam update'); ylabel(ax,'Maximum absolute inspected activation');
title(ax,'Selected trajectory | Comparable pre-update activation inspections'); legend(ax,'Location','eastoutside');
plotSave(f,fullfile(d,'Selected_Activation_Monitoring.png'),false);
end

function augment(d,a,train)
id=train.CaseID(1);
v=load_processed_mri(string(fullfile(a,'Phase_2','Final_Preprocessed_Data','Train',id+".mat")),true);
[~,z]=max(reshape(sum(v.ReferenceMask,[1 2]),[],1));
x=v.MRI(:,:,z); r=v.ReferenceMask(:,:,z); q=v.ValidFOV(:,:,z);
c=read_unet_config(); stream=RandStream('mt19937ar','Seed',42);
f=canvas(1140,920); l=tiledlayout(f,3,2,'Padding','loose','TileSpacing','compact');
records=zeros(3,8);
for j=1:3
    wanted=j~=2;
    for trial=1:100
        [im,y,m,rec]=augment_unet_slice(x,r,q,stream,c);
        if logical(rec(5))==wanted && ~rec(8), break; end
    end
    assert(logical(rec(5))==wanted && ~rec(8));
    records(j,:)=rec;
    ax=nexttile(l); showAug(ax,x,r,q,[id+" | Axial "+z;"Rotation 0° | Translation (0, 0) px | Scale 1 | LR no"]);
    lr="no"; if rec(5), lr="yes"; end
    ax=nexttile(l); showAug(ax,im,y,m,[string(sprintf('Rotation %.1f° | Translation (%+.1f, %+.1f) px',rec(1:3))); ...
        string(sprintf('Scale %.3f | LR reflection %s',rec(4),lr))]);
end
sgtitle(l,["Actual seeded training augmentations | Shared processed axial grid"; ...
    "Cyan reference and yellow dashed valid-FOV boundary"]);
plotSave(f,fullfile(d,'Representative_Training_Augmentation.png'),false);
writetable(array2table(records,'VariableNames',{'Rotation_deg','TranslationCol_px','TranslationRow_px','Scale', ...
    'LRReflection','CentresLostFraction','RejectedDraws','IdentityFallback'}),fullfile(d,'Augmentation_Parameters.csv'));
end

function showAug(ax,x,r,v,titleText)
imagesc(ax,x',[0 1]); colormap(ax,gray(256)); axis(ax,'image','off'); hold(ax,'on');
contour(ax,double(r'),[.5 .5],'Color',[0 .88 .95],'LineWidth',1.4);
contour(ax,double(v'),[.5 .5],'--','Color',[1 .82 .23],'LineWidth',1.1);
title(ax,titleText,'Interpreter','none','FontSize',11);
end

function markings(ax)
xline(ax,10.5,'--','Explicit Dice softmax','HandleVisibility','off');
xline(ax,20,':','Selected','HandleVisibility','off');
xlim(ax,[1 20.4]); grid(ax,'on'); xlabel(ax,'Epoch');
end

function f=canvas(w,h)
f=figure('Visible','off','Color','w','Position',[50 50 w h]);
end

function plotSave(f,path,editable)
exportgraphics(f,path,'Resolution',300);
if editable
    [p,n]=fileparts(path);
    exportgraphics(f,fullfile(p,n+".pdf"),'ContentType','vector');
    savefig(f,fullfile(p,n+".fig"));
end
close(f);
end
