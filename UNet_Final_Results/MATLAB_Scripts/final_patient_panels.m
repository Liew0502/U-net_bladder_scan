function [T,I]=final_patient_panels(root,group,patient,subset,id,mri,R,P,V,score,g,nativeR,nativeP,summaryOnly)
% Raster titles and panels are assembled directly for the full 1,794-slice set.
if nargin<14, summaryOnly=false; end
n=size(mri,3); names=strings(n,1); status=strings(n,1);
SDice=nan(n,1); SIoU=nan(n,1);
counts=@(x) reshape(sum(x,[1 2]),[],1);
rc=counts(R); pc=counts(P); dg=counts(xor(R,P)&V);
base=sprintf('U-Net | %s | %s | Experiment F, epoch 20',subset,id);
if subset=="Train", base=[base ' | Training-set inference']; end
patientScore=sprintf('Original-grid patient Dice %.3f | IoU %.3f',score);
contact=cell(n,1);
for z=1:n
    r=R(:,:,z); p=P(:,:,z); v=V(:,:,z);
    h=nnz(r&p);
    if rc(z)+pc(z)==0
        status(z)="Reference-negative, correctly empty";
        overlap="Slice Dice N/A | IoU N/A";
    else
        SDice(z)=2*h/(rc(z)+pc(z)); SIoU(z)=h/(rc(z)+pc(z)-h);
        if rc(z)==0, status(z)="Reference-negative, false positive";
        elseif pc(z)==0, status(z)="Reference-positive, completely missed";
        else, status(z)="Reference-positive";
        end
        overlap=sprintf('Slice Dice %.3f | IoU %.3f',SDice(z),SIoU(z));
    end
    names(z)=sprintf('UNet_%s_%s_Axial_%03d_of_%03d.png',subset,id,z,n);
    if summaryOnly, continue; end
    [gray,reference,prediction,overlay,err]=makePanels(mri(:,:,z),r,p,v);
    labels=["Shared preprocessed MRI","Reference bladder","Predicted bladder","Reference and prediction","Segmentation errors"];
    panelRow=stripPanels({gray,reference,prediction,overlay,err},labels);
    lines=[string(base); string(sprintf('Shared processed grid | Axial %d of %d | %s',z,n,status(z))); ...
        string(overlap)+"   •   "+patientScore; ...
        "Solid cyan reference | Dashed orange prediction | Green TP | Red FP | Blue FN | Black TN and padding"];
    img=header(panelRow,lines,15);
    savePNG(img,fullfile(patient,'Axial_Slices',names(z)),150);
    contact{z}=labeled(imresize(overlay,[132 132]),string(sprintf('%03d',z)),14);
end
positive=find(rc>0); negative=find(rc==0);
[~,peak]=max(rc);
[~,diff]=max(dg);
options={positive(1),peak,positive(ceil(numel(positive)/2)),positive(end),diff, ...
    find(rc>0&pc==0,1),topOne(find(rc==0&pc>0),pc),find(rc==0&pc==0,1)};
criteria=["First positive","Largest reference cross-section","Middle positive","Last positive","Largest disagreement", ...
    "Completely missed positive","Largest negative-slice false positive","Correctly empty negative"];
tiles={}; used=[];
for i=1:numel(options)
    z=options{i};
    if isempty(z), continue; end
    j=find(used==z,1);
    if isempty(j)
        used(end+1)=z; tiles{end+1}=criteria(i); %#ok<AGROW>
    else
        tiles{j}(end+1)=criteria(i);
    end
end
summary=cell(numel(used),1);
top=12+15*(max(cellfun(@numel,tiles))+3);
for j=1:numel(used)
    z=used(j);
    [~,~,~,ov,~]=makePanels(mri(:,:,z),R(:,:,z),P(:,:,z),V(:,:,z));
    lines=[tiles{j}(:);string(sprintf('Axial %d of %d',z,n));status(z);scoreText(SDice(z),SIoU(z))];
    summary{j}=labeled(ov,lines,13,top);
end
notes=[string(base);"Shared processed grid | Solid cyan reference | Dashed orange prediction";string(patientScore)];
columns=min(numel(summary),max(3,ceil(numel(summary)/2)));
savePNG(header(tileGrid(summary,columns),notes,17),fullfile(patient,'Patient_Summary.png'),200);
if summaryOnly, T=[]; I=[]; return; end
savePNG(header(tileGrid(contact,8),[notes;"Axial contact sheet in acquisition-grid order"],16), ...
    fullfile(patient,'Axial_Contact_Sheet.png'),150);
if subset~="Train"
    threePlane(group,id,base,mri,R,P,V,score,g,n);
    final_patient_surfaces(fullfile(group,'3D_Reconstruction',id+".png"),base,nativeR,nativeP,score,g);
end
target=string(fullfile(patient,'Axial_Slices'));
relative=replace(extractAfter(target,strlength(string(root))+1),string(filesep),"/");
T=table(repmat(subset,n,1),repmat(id,n,1),(1:n)',rc,pc,dg,SDice,SIoU,status,repmat(relative,n,1),names, ...
    'VariableNames',{'Subset','CaseID','AxialIndex','ReferencePixels','PredictionPixels','DisagreementPixels','SliceDice','SliceIoU','Status','RelativeFolder','Filename'});
assert(numel(dir(fullfile(patient,'Axial_Slices','*.png')))==n);
I=table(subset,id,n,n,isfile(fullfile(patient,'Patient_Summary.png')),isfile(fullfile(patient,'Axial_Contact_Sheet.png')), ...
    string(fullfile(extractAfter(string(patient),strlength(string(root))+1))), ...
    'VariableNames',{'Subset','CaseID','AxialSlices','SliceFigures','PatientSummary','ContactSheet','RelativeFolder'});
end

function threePlane(group,id,base,mri,R,P,V,score,g,n)
rows=cell(3,1); planes=["Sagittal","Coronal","Axial"];
for dim=1:3
    other=setdiff(1:3,dim,'stable');
    [~,z]=max(reshape(sum(R,other),[],1));
    ij={':',':',':'}; ij{dim}=z;
    [~,r,p,ov,e]=makePanels(squeeze(mri(ij{:})),squeeze(R(ij{:})),squeeze(P(ij{:})),squeeze(V(ij{:})));
    images={ov,r,p,e};
    for j=1:4, images{j}=physicalTile(images{j},g.ProcessedSpacing_mm(other)); end
    labels=[planes(dim)+" "+z+" | Overlay","Reference","Prediction","Disagreement"];
    rows{dim}=stripPanels(images,labels);
end
savePNG(header(vertcat(rows{:}),[string(base); ...
    string(sprintf('Shared processed grid | %d native axial slices | Coronal and sagittal reconstructed from axial segmentation',n)); ...
    string(sprintf('Original-grid patient Dice %.3f | IoU %.3f',score)); ...
    "Physical aspect ratio | Solid cyan reference | Dashed orange prediction | Green TP | Red FP | Blue FN"],15), ...
    fullfile(group,'Three_Plane_Reconstruction',id+".png"),300);
end

function out=physicalTile(im,spacing)
lim=[258 270];
physical=size(im,[1 2]).*fliplr(spacing);
sz=max(1,round(physical*min(lim./physical)));
out=zeros([lim 3],'uint8');
at=floor((lim-sz)/2);
out(at(1)+(1:sz(1)),at(2)+(1:sz(2)),:)=imresize(im,sz,'nearest');
end

function [a,b,c,o,e]=makePanels(im,r,p,v)
% Existing project plotting convention views dimension 1 horizontally.
im=im'; r=r'; p=p'; v=v';
a=repmat(uint8(round(255*im)),1,1,3);
b=repmat(uint8(r)*255,1,1,3); c=repmat(uint8(p)*255,1,1,3);
o=tint(a,imdilate(bwperim(r),ones(2)),[0 230 242]);
dash=false(size(p));
if any(p,'all')
    boundaries=bwboundaries(p,8,'holes');
    for j=1:numel(boundaries)
        q=boundaries{j}; sub=mod((0:size(q,1)-1)',9)<5;
        dash(sub2ind(size(p),q(sub,1),q(sub,2)))=true;
    end
end
o=tint(o,imdilate(dash,ones(2)),[255 130 22]);
e=zeros(size(a),'uint8');
e=tint(e,r&p&v,[39 205 94]); e=tint(e,~r&p&v,[244 57 59]); e=tint(e,r&~p&v,[48 113 255]);
end

function img=tint(img,mask,color)
for j=1:3
    channel=img(:,:,j); channel(mask)=color(j); img(:,:,j)=channel;
end
end

function img=stripPanels(parts,labels)
for i=1:numel(parts), parts{i}=labeled(parts{i},labels(i),15); end
img=tileGrid(parts,numel(parts));
end

function img=labeled(body,lines,font,top)
if nargin<4, top=font+12; end
img=cat(1,repmat(uint8(255),top,size(body,2),3),body);
for k=1:numel(lines)
    img=insertText(img,[size(img,2)/2 2+(k-1)*(font+2)],char(lines(k)), ...
        'AnchorPoint','CenterTop','FontSize',font,'BoxOpacity',0,'TextColor','black');
end
end

function img=header(body,lines,font)
img=labeled(body,lines,font,12+(font+2)*numel(lines));
end

function img=tileGrid(parts,cols)
height=size(parts{1},1); width=size(parts{1},2); gap=8;
rows=ceil(numel(parts)/cols);
img=repmat(uint8(255),rows*(height+gap)+gap,cols*(width+gap)+gap,3);
for j=1:numel(parts)
    y=gap+floor((j-1)/cols)*(height+gap); x=gap+mod(j-1,cols)*(width+gap);
    img(y+(1:height),x+(1:width),:)=parts{j};
end
end

function savePNG(img,path,dpi)
imwrite(img,path,'ResolutionUnit','meter','XResolution',round(dpi/.0254),'YResolution',round(dpi/.0254));
end

function x=topOne(indices,counts)
x=[];
if ~isempty(indices), [~,j]=max(counts(indices)); x=indices(j); end
end

function s=scoreText(d,i)
if isnan(d), s="Slice Dice N/A | IoU N/A";
else, s=string(sprintf('Slice Dice %.3f | IoU %.3f',d,i)); end
end
