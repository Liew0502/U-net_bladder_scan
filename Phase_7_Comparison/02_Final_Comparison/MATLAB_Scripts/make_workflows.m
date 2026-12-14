function make_workflows(x)
folder=fullfile(x.Out,x.Folders(11));
saveRow(folder,"Shared_Preprocessing","Shared MRI preprocessing", ...
    {["50 paired MRI volumes";"One source institution"],["Native axial series";"Align orientation and geometry"], ...
     ["Nominal 1 mm in-plane";"Preserve native axial spacing"],["P1–P99.9 normalization";"256 × 256 canvas and valid FOV"], ...
     ["Frozen patient split";"30 train · 10 validation · 10 test"]});
saveRow(folder,"ChanVese_Workflow","Frozen semi-automatic 3D Chan–Vese", ...
    {["Training masks";"Build spatial prior"],["MRI-only click";"Seed and intensity band 0.08"], ...
     ["Clip a 3D ROI";"Gaussian smoothing"],["Chan–Vese evolution";"25 iterations · smooth 0 · bias −0.2"], ...
     ["Anatomical cleanup";"Fill, open, close and largest region"],["Final support and geometry";"Restore to original grid"]});
saveRow(folder,"Shared_Original_Grid_Evaluation","Shared original-grid evaluation", ...
    {["Frozen predictions";"Same ten held-out cases"],["Verify geometry";"Match reference IDs and affine"], ...
     ["Original-grid 3D metrics";"Bladder overlap, volume and HD95"], ...
     ["Pair within each patient";"Exact signed rank and bootstrap"], ...
     ["Report effect and uncertainty";"Seven exploratory tests, Holm-adjusted"]});
f=canvas();
headline(f,"Two implemented bladder segmentation pipelines");
node(f,[.055 .65 .40 .19],["U-Net · Automatic 2D axial";"Supervised on training masks";"B epochs 1–10 → F epochs 11–20"],[.89 .94 .99]);
node(f,[.545 .65 .40 .19],["Chan–Vese · Semi-automatic 3D";"Training-mask-derived spatial prior";"MRI-only manual click per case"],[1 .93 .86]);
node(f,[.055 .38 .40 .18],["Frozen F epoch 20";"Bladder probability ≥ 0.5";"Valid FOV, no anatomical cleanup"],[.89 .94 .99]);
node(f,[.545 .38 .40 .18],["Frozen 25-iteration contour";"ROI and Gaussian smoothing";"Original anatomical cleanup"],[1 .93 .86]);
for x0=[.255 .745],annotation(f,'arrow',[x0 x0],[.65 .56]);end
annotation(f,'arrow',[.255 .38],[.38 .25]);annotation(f,'arrow',[.745 .62],[.38 .25]);
node(f,[.30 .065 .40 .185],["Shared original-grid restoration";"Evaluate the same 10 held-out patients"],[.87 .96 .96]);
write(f,folder,"Parallel_UNet_ChanVese_Workflow");
for ext=[".png",".pdf"]
    copyfile(fullfile(x.FinalUNet,'01_Network_Architecture',"UNet_Architecture"+ext),fullfile(folder,"Verified_UNet_Architecture"+ext),'f');
end
end

function saveRow(folder,name,titleText,nodes)
f=canvas(); headline(f,titleText);
step=.94/numel(nodes); width=step-.022;
for i=1:numel(nodes)
    pos=.03+(i-1)*step;
    node(f,[pos .30 width .32],nodes{i},[.90 .956 .966]);
    if i<numel(nodes),annotation(f,'arrow',[pos+width pos+step],[.46 .46]);end
end
write(f,folder,name);
end

function f=canvas()
f=figure('Visible','off','Color','w','Position',[45 45 1390 500]);
end

function headline(f,titleText)
annotation(f,'textbox',[.04 .87 .92 .1],'String',titleText,'EdgeColor','none', ...
    'HorizontalAlignment','center','VerticalAlignment','middle','FontSize',16,'FontWeight','bold');
end

function node(f,rect,lines,color)
annotation(f,'textbox',rect,'String',lines,'BackgroundColor',color,'EdgeColor',[.36 .46 .55], ...
    'HorizontalAlignment','center','VerticalAlignment','middle','FontSize',10,'Margin',4);
end

function write(f,folder,name)
exportgraphics(f,fullfile(folder,name+".png"),'Resolution',300);
exportgraphics(f,fullfile(folder,name+".pdf"),'ContentType','vector');close(f);
end
