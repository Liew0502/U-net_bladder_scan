function comparison_gallery(x,D)
index=table(); choices=table();
for k=1:numel(D)
    d=D{k}; n=size(d.R,3);
    v=load_processed_mri(string(fullfile(x.Data,'Test',d.ID+".mat")));
    MRI=nativeMRI(d.RawMRI,d.Geometry,v.Normalization.IntensityLimits);
    patient=fullfile(x.Out,x.Folders(7),d.ID);
    axial=fullfile(patient,'Axial_Slices'); featured=fullfile(patient,'Representative_Slices');
    if ~isfolder(axial),mkdir(axial);end
    if ~isfolder(featured),mkdir(featured);end
    selected=criteria(d);
    mini=cell(n,1);
    for z=1:n
        if strlength(selected(z))==0, note="Complete axial series"; else,note=selected(z);end
        [im,co,uo]=panel(d,MRI(:,:,z),d.R(:,:,z),d.C(:,:,z),d.U(:,:,z),"Axial",z,n,note,vecnorm(d.A(1:3,1:2)));
        name=sprintf('%s_Axial_%03d_of_%03d.png',d.ID,z,n);
        savePNG(im,fullfile(axial,name));
        if strlength(selected(z))>0
            copyfile(fullfile(axial,name),fullfile(featured,name),'f');
            choices=[choices;table(d.ID,z,selected(z),'VariableNames',{'CaseID','AxialSlice','Criterion'})]; %#ok<AGROW>
        end
        mini{z}=label(cat(2,imresize(co,[95 95]),imresize(uo,[95 95])),sprintf('Axial %03d',z),12,22);
    end
    head=header(d,"Axial",0,n,"Full axial contact sheet | Left: Chan–Vese | Right: U-Net");
    savePNG(titleBlock(grid(mini,6),head),fullfile(patient,'Axial_Contact_Sheet.png'));
    names=["Sagittal","Coronal","Axial"];
    for dim=1:3
        dims=setdiff(1:3,dim,'stable');
        projection=reshape(sum(d.R,dims),[],1);
        [~,sl]=max(projection);
        ix={':',':',':'}; ix{dim}=sl;
        note="Largest reference cross-section in this stored plane";
        if dim~=3,note=note+" | U-Net reconstructed from axial predictions";end
        im=panel(d,squeeze(MRI(ix{:})),squeeze(d.R(ix{:})),squeeze(d.C(ix{:})),squeeze(d.U(ix{:})), ...
            names(dim),sl,size(d.R,dim),note,vecnorm(d.A(1:3,dims)));
        savePNG(im,fullfile(x.Out,x.Folders(8),d.ID+"_"+names(dim)+".png"));
    end
    comparison_surfaces(fullfile(x.Out,x.Folders(9),d.ID+".png"),d);
    index=[index;table(d.ID,n,nnz(strlength(selected)>0),numel(dir(fullfile(axial,'*.png'))), ...
        'VariableNames',{'CaseID','AxialSlices','RepresentativeSlices','MatchedAxialFiles'})]; %#ok<AGROW>
    fprintf('Rendered %s | %d original-grid axial comparisons\n',d.ID,n);
end
assert(height(index)==10 && sum(index.MatchedAxialFiles)==372 && isequal(index.AxialSlices,index.MatchedAxialFiles));
writetable(index,fullfile(x.Out,x.Folders(13),'Patient_Figure_Inventory.csv'));
writetable(choices,fullfile(x.Out,x.Folders(10),'Representative_Slice_Selections.csv'));
end

function reasons=criteria(d)
n=size(d.R,3); reasons=strings(n,1);
count=@(q) reshape(sum(q,[1 2]),[],1);
r=count(d.R); c=count(d.C); u=count(d.U);
pos=find(r>0); neg=find(r==0);
[~,peak]=max(r); [~,between]=max(count(xor(d.C,d.U)));
[~,cDis]=max(count(xor(d.C,d.R))); [~,uDis]=max(count(xor(d.U,d.R)));
reasons=add(reasons,peak,"Largest reference area");
reasons=add(reasons,pos(1),"First positive");
reasons=add(reasons,pos(end),"Last positive");
reasons=add(reasons,between,"Largest between-method disagreement");
reasons=add(reasons,cDis,"Largest Chan–Vese reference disagreement");
reasons=add(reasons,uDis,"Largest U-Net reference disagreement");
if ~isempty(neg)
    [~,q]=max(c(neg)+u(neg)); reasons=add(reasons,neg(q),"Matched reference-negative");
    [cm,j]=max(c(neg));[um,k]=max(u(neg));
    if cm>0,reasons=add(reasons,neg(j),"Most Chan–Vese false-positive pixels on a negative slice");end
    if um>0,reasons=add(reasons,neg(k),"Most U-Net false-positive pixels on a negative slice");end
end
for z=find(r>0 & c==0)',reasons=add(reasons,z,"Completely missed by Chan–Vese");end
for z=find(r>0 & u==0)',reasons=add(reasons,z,"Completely missed by U-Net");end
end

function s=add(s,i,text)
if strlength(s(i))>0,s(i)=s(i)+" | "+text;else,s(i)=text;end
end

function MRI=nativeMRI(path,g,lim)
info=niftiinfo(path); ig=nifti_geometry(info);
p=double(scaled_intensities(niftiread(info),info));
assert(isequal(size(p),g.OriginalMRISize) && max(abs(ig.Affine-g.OriginalMRIAffineRAS),[],'all')<1e-8);
sz=g.OriginalReferenceSize;
if isequal(size(p),sz) && norm(ig.Affine-g.OriginalReferenceAffineRAS,'fro')<1e-8
    MRI=single(max(0,min(1,(p-lim(1))/diff(lim))));
    return
end
[i,j]=ndgrid(0:sz(1)-1,0:sz(2)-1);
A=ig.Affine\g.OriginalReferenceAffineRAS;
sourceSz=size(p)';
base=A(1:3,1:2)*[i(:)';j(:)']+A(1:3,4)+1;
MRI=zeros(sz,'single');
for k=1:sz(3)
    q=base+A(1:3,3)*(k-1);
    for j2=1:3
        v=q(j2,:);
        v(abs(v-1)<1e-7)=1;
        v(abs(v-sourceSz(j2))<1e-7)=sourceSz(j2);
        q(j2,:)=v;
    end
    C=interpn(p,q(1,:),q(2,:),q(3,:),'linear',double(lim(1)));
    MRI(:,:,k)=reshape(single(max(0,min(1,(C-lim(1))/diff(lim)))),sz(1:2));
end
end

function [im,co,uo]=panel(d,mri,r,c,u,plane,z,n,note,spacing)
gray=repmat(uint8(255*mri'),1,1,3);
r=r'; c=c'; u=u';
co=overlay(gray,r,c); uo=overlay(gray,r,u);
mono=@(q) repmat(255*uint8(q),1,1,3);
parts={gray,mono(r),mono(c),mono(u),co,uo,errorImage(r,c),errorImage(r,u)};
names=["MRI","Binary reference","Binary Chan–Vese","Binary U-Net","Chan–Vese overlay","U-Net overlay","Chan–Vese errors","U-Net errors"];
for j=1:8,parts{j}=label(physical(parts{j},spacing),names(j),16,30);end
im=titleBlock(grid(parts,4),header(d,plane,z,n,note));
end

function h=header(d,plane,z,n,note)
if z>0, labelText=sprintf('%s index %d of %d',plane,z,n);
else,labelText=sprintf('%s | %d slices',plane,n);end
words=split(note," | ");
chunks=strings(0,1); line="";
for f=words'
    if strlength(line)==0,line=f;
    elseif strlength(line+" | "+f)<100,line=line+" | "+f;
    else,chunks(end+1,1)=line;line=f;end %#ok<AGROW>
end
chunks(end+1,1)=line;
h=[d.ID+" | Independent test | Original reference grid | "+labelText; ...
    string(sprintf('Volumetric  Chan–Vese Dice %.3f / IoU %.3f     •     U-Net Dice %.3f / IoU %.3f', ...
    d.RowC.Dice,d.RowC.IoU,d.RowU.Dice,d.RowU.IoU));chunks; ...
    "Solid cyan reference | Dashed orange prediction | Green TP | Red FP | Blue FN | Black TN"];
end

function img=physical(im,spacing)
lim=[232 262]; szPhys=size(im,[1 2]).*fliplr(spacing);
sz=max(1,round(szPhys*min(lim./szPhys))); img=zeros([lim 3],'uint8');
at=floor((lim-sz)/2);
img(at(1)+(1:sz(1)),at(2)+(1:sz(2)),:)=imresize(im,sz,'nearest');
end

function o=overlay(I,r,p)
o=tint(I,imdilate(bwperim(r),ones(2)),[0 230 242]);
dash=false(size(p));
if any(p,'all')
    list=bwboundaries(p,8,'holes');
    for j=1:numel(list)
        q=list{j}; t=mod((0:size(q,1)-1)',9)<5;
        dash(sub2ind(size(p),q(t,1),q(t,2)))=true;
    end
end
o=tint(o,imdilate(dash,ones(2)),[255 130 22]);
end

function e=errorImage(r,p)
e=cat(3,uint8(~r&p)*240,uint8(r&p)*205,uint8(r&~p)*250);
end

function o=tint(o,use,colors)
for k=1:3, q=o(:,:,k);q(use)=colors(k);o(:,:,k)=q;end
end

function I=grid(parts,cols)
gap=8; height=size(parts{1},1); width=size(parts{1},2); rows=ceil(numel(parts)/cols);
I=repmat(uint8(255),rows*(height+gap)+gap,cols*(width+gap)+gap,3);
for j=1:numel(parts)
    y=gap+floor((j-1)/cols)*(height+gap); x=gap+mod(j-1,cols)*(width+gap);
    I(y+(1:height),x+(1:width),:)=parts{j};
end
end

function I=titleBlock(I,lines)
I=label(I,lines,16,12+19*numel(lines));
end

function I=label(I,lines,sz,room)
lines=string(lines);
I=cat(1,repmat(uint8(255),room,size(I,2),3),I);
for k=1:numel(lines)
    I=insertText(I,[size(I,2)/2 2+(k-1)*(sz+3)],char(lines(k)), ...
        'AnchorPoint','CenterTop','FontSize',sz,'BoxOpacity',0,'TextColor','black');
end
end

function savePNG(I,path)
imwrite(I,path,'ResolutionUnit','meter','XResolution',11811,'YResolution',11811);
end
