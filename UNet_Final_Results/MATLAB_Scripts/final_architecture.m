function final_architecture(root,a)
dest=fullfile(root,'01_Network_Architecture');
p4=fullfile(a,'Phase_4B_Refinement');
c=jsondecode(fileread(fullfile(p4,'Final_UNet_Inference_Config.json')));
s=load(fullfile(p4,c.ModelFile),'Network','Config','epoch');
net=s.Network; layers=net.Layers;
names=string({layers.Name}); connections=net.Connections;
params=sum(cellfun(@numel,net.Learnables.Value));
assert(params==7759554 && s.epoch==20 && numel(layers)==61);
in=layers(names==string(net.InputNames{1}));
assert(isequal(in.InputSize,[256 256 1]) && strcmp(in.Normalization,'none'));
sp=256; encoder=zeros(4,2); decoder=zeros(4,2);
for i=1:4
    enc="Encoder-Stage-"+i; dec="Decoder-Stage-"+i;
    filter=layers(names==enc+"-Conv-1").NumFilters;
    verifyBlock(layers,names,enc,filter);
    pooling=layers(names==enc+"-MaxPool");
    assert(isequal(pooling.PoolSize,[2 2]) && isequal(pooling.Stride,[2 2]));
    encoder(i,:)=[sp filter]; sp=sp/2;
    up=layers(names==dec+"-UpConv");
    assert(isequal(up.FilterSize,[2 2]) && isequal(up.Stride,[2 2]) && ...
        isa(layers(names==dec+"-UpReLU"),'nnet.cnn.layer.ReLULayer'));
    decoder(i,:)=[16*2^i up.NumFilters];
    verifyBlock(layers,names,dec,up.NumFilters);
    source=enc+"-ReLU-2";
    if i==4, source=enc+"-DropOut"; end
    assert(any(string(connections.Source)==source & ...
        string(connections.Destination)=="encoderDecoderSkipConnectionCrop"+i+"/in"));
end
bridge="LatentNetwork-Bridge";
bridgeFilters=layers(names==bridge+"-Conv-1").NumFilters;
verifyBlock(layers,names,bridge,bridgeFilters);
assert(sp==16 && isequal(encoder,[256 32;128 64;64 128;32 256]) && ...
    isequal(decoder,flipud(encoder)) && bridgeFilters==512);
drop=[layers(names=="Encoder-Stage-4-DropOut").Probability layers(names==bridge+"-DropOut").Probability];
assert(isequal(drop,[.5 .5]));
head=layers(names=="encoderDecoderFinalConvLayer");
last=layers(names==string(net.OutputNames{1}));
assert(isequal(head.FilterSize,[1 1]) && head.NumFilters==2 && isa(last,'nnet.cnn.layer.SoftmaxLayer'));

f=figure('Visible','off','Color','w','Position',[40 40 1160 820]);
accent=[.16 .4 .55]; gradient=[.31 .46 .45];
node(f,[.045 .90 .33 .06],"MRI input | 256 × 256 × 1",[.90 .96 .98],13);
node(f,[.625 .89 .33 .075],["1 × 1 convolution | 256 × 256 × 2";"Softmax | Background and bladder"],[.94 .97 .91],12);
for i=1:4
    y=.75-.16*(i-1);
    e=encoder(i,:); d=decoder(5-i,:);
    detail="Two 3 × 3 convolutions + ReLU";
    enc=[string(sprintf('Encoder %d | %d × %d × %d',i,e(1),e(1),e(2)));detail];
    if i==4, enc(end+1)="Dropout 0.5"; end
    node(f,[.045 y .33 .10],enc,[.91 .95 .98],12);
    node(f,[.625 y .33 .10],[string(sprintf('Decoder %d | %d × %d × %d',5-i,d(1),d(1),d(2)));detail],[.91 .96 .94],12);
    annotation(f,'arrow',[.375 .625],[y+.056 y+.056],'Color',gradient,'LineStyle','--');
    label(f,[.38 y+.06 .24 .035],"Crop / concatenate skip",9);
    if i<4
        annotation(f,'arrow',[.21 .21],[y y-.06],'Color',accent);
        annotation(f,'arrow',[.79 .79],[y-.06 y],'Color',accent);
        label(f,[.05 y-.055 .15 .04],"2 × 2 max pool",9);
        label(f,[.80 y-.055 .19 .04],"2 × 2 up-convolution + ReLU",8);
    end
end
annotation(f,'arrow',[.21 .21],[.90 .85],'Color',accent);
annotation(f,'arrow',[.79 .79],[.85 .89],'Color',accent);
node(f,[.345 .057 .31 .12],["Bottleneck | 16 × 16 × 512";"Two 3 × 3 convolutions + ReLU";"Dropout 0.5"],[.98 .94 .87],12);
annotation(f,'arrow',[.21 .345],[.27 .12],'Color',accent);
annotation(f,'arrow',[.655 .79],[.12 .27],'Color',accent);
label(f,[.15 .12 .17 .04],"2 × 2 max pool",9);
label(f,[.69 .11 .20 .04],"2 × 2 up-convolution + ReLU",8);
label(f,[.1 0 .80 .045],"Actual MATLAB dlnetwork | 61 layers | 7,759,554 learnable parameters",11);
exportgraphics(f,fullfile(dest,'UNet_Architecture.png'),'Resolution',300);
exportgraphics(f,fullfile(dest,'UNet_Architecture.pdf'),'ContentType','vector');
savefig(f,fullfile(dest,'UNet_Architecture.fig')); close(f);
classes=string(arrayfun(@class,layers,'UniformOutput',false));
writetable(table((1:numel(layers))',names(:),classes(:), ...
    'VariableNames',{'Number','Layer','MATLABClass'}),fullfile(dest,'Trained_Layers.csv'));
writetable(connections,fullfile(dest,'Trained_Connections.csv'));
fields=["Checkpoint";"Input";"Encoder depth";"Initial filters";"Learnables";"Training optimizer";"Learning rate"; ...
    "Batch size";"Training loss";"Dice softmax";"Gradient cap";"Dropout";"Inference";"Threshold";"Post-processing"];
values=["Experiment F, epoch 20";"256 x 256 x 1";"4";"32";string(params);"Adam";"1e-4";"4"; ...
    "Equal Dice + CE if foreground, CE only for entirely negative batches"; ...
    "Built-in in epochs 1–10, explicit in epochs 11–20";"Global L2 = 1"; ...
    "0.5 after encoder stage 4 and bottleneck";"Built-in terminal softmax, bladder channel 2";">= 0.5";"None"];
writetable(table(fields,values,'VariableNames',{'Setting','Value'}),fullfile(dest,'Final_Hyperparameters.csv'));
end

function verifyBlock(layers,names,stem,K)
for i=1:2
    conv=layers(names==stem+"-Conv-"+i);
    assert(conv.NumFilters==K && isequal(conv.FilterSize,[3 3]) && ...
        isa(layers(names==stem+"-ReLU-"+i),'nnet.cnn.layer.ReLULayer'));
end
end

function node(f,rect,s,color,font)
annotation(f,'textbox',rect,'String',s,'BackgroundColor',color,'EdgeColor',[.34 .46 .51], ...
    'HorizontalAlignment','center','VerticalAlignment','middle','FontSize',font,'Margin',5);
end

function label(f,rect,s,font)
annotation(f,'textbox',rect,'String',s,'EdgeColor','none','HorizontalAlignment','center','FontSize',font);
end
