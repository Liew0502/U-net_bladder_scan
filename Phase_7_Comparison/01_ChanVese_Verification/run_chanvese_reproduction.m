function run_chanvese_reproduction()
[out,a,source,p2,infer]=chanvese_context();
[~,~,stamp]=verify_frozen_test_inputs(infer,a);
[manifest,splitHash]=phase3_manifest();
assert(strcmp(stamp.FrozenSplitManifestSHA256,splitHash));
files=["chanvese_test_predictions.mat","seed_clicks.mat","chanvese_frozen_params.mat","sweep_progress.mat"];
hashes=strings(size(files));
for i=1:numel(files), hashes(i)=string(refinement_file_sha(fullfile(source,files(i)))); end
P=load(fullfile(source,files(1)),'ids','pBest');
F=load(fullfile(source,files(3))); c=F.cfg;
W=load(fullfile(source,files(2)),'seeds'); seeds=W.seeds;
p=F.pBest;
assert(isequal(P.pBest,p) && isequal([p.iter p.smooth p.bias],[25 0 -.2]));
assert(isequal(F.initBand,c.initBand,.08) && c.priorThr==.05 && c.priorDil==5 && ...
    isequal(c.initSigma,[1 1 .5],c.cvSigma) && c.seedOpen==2 && c.initErode==2 && c.maxGrowth==1.5 && ...
    isequal(c.margin,[20 20 3]) && c.openR==1 && c.closeR==2);
assert(height(seeds.id)==50 && numel(unique(seeds.id))==50 && ...
    isequal(sort(seeds.id(:)),sort(manifest.CaseID)) && isequal(size(seeds.rcz),[50 3]) && ...
    all(isfinite(seeds.rcz) & seeds.rcz==round(seeds.rcz),'all'));
root=fullfile(p2,'Final_Preprocessed_Data');
pc=fullfile(p2,'Final_Reports','Final_Preprocessing_Config.json');
preprocess=jsondecode(fileread(pc)); configHash=string(refinement_file_sha(pc));
assert(preprocess.FrozenManifestSHA256==string(splitHash) && isequal(preprocess.InputSize(:)',[256 256]));
split=["Train","Validation","Test"]; ncases=[30 10 10]; nslices=[1071 351 372];
dataset=cell(50,1); j=0; prior=zeros(256);
priorTime=0;
for k=1:numel(split)
    key=split(k);
    subset=manifest(manifest.Split==lower(key),:);
    ids=P.ids.(key)(:);
    assert(numel(ids)==ncases(k) && isequal(sort(ids),sort(subset.CaseID)) && ...
        sum(subset.AxialSlices)==nslices(k));
    d=dir(fullfile(root,key,'*.mat'));
    assert(isequal(sort(erase(string({d.name})',".mat")),sort(ids)));
    for id=ids'
        src=fullfile(root,key,id+".mat");
        v=load_processed_mri(string(src));
        n=subset.AxialSlices(subset.CaseID==id);
        assert(v.CaseID==id && v.Split==lower(key) && v.Variant==string(preprocess.Variant) && ...
            isequal(size(v.MRI),[256 256 n],size(v.ValidFOV),v.Geometry.ProcessedSize) && ...
            isequal(v.Normalization.Percentiles,[preprocess.LowerPercentile preprocess.UpperPercentile]) && ...
            isa(v.MRI,'single') && all(isfinite(v.MRI) & v.MRI>=0 & v.MRI<=1,'all'));
        g=v.Geometry; T=g.OriginalReferenceToProcessed;
        assert(isequal(size(T),[4 4]) && abs(det(T))>0 && all(isfinite(T),'all') && ...
            norm(g.ProcessedAffineRAS*T-g.OriginalReferenceAffineRAS,'fro')<1e-8 && ...
            norm(T*g.ProcessedToOriginalReference-eye(4),'fro')<1e-8);
        seed=seeds.rcz(seeds.id==id,:);
        assert(all(seed>=1 & seed<=size(v.MRI)) && v.ValidFOV(seed(1),seed(2),seed(3)));
        if k==1
            timer=tic;
            m=load(src,'ReferenceMask');
            assert(islogical(m.ReferenceMask) && isequal(size(m.ReferenceMask),size(v.MRI)) && ~any(m.ReferenceMask & ~v.ValidFOV,'all'));
            prior=prior+any(m.ReferenceMask,3);
            priorTime=priorTime+toc(timer);
        end
        j=j+1;
        dataset{j}=table(id,key,n,string(refinement_file_sha(src)),v.Variant,seed(1),seed(2),seed(3), ...
            'VariableNames',{'CaseID','Subset','AxialSlices','AuthoritativeInputSHA256','Variant','SeedRow','SeedColumn','SeedSlice'});
    end
end
t=tic;
prior=prior/ncases(1);
roi=imdilate(prior>c.priorThr,strel('disk',c.priorDil));
priorTime=priorTime+toc(t);
dataset=vertcat(dataset{:});
writetable(dataset,fullfile(out,'ChanVese_Dataset_Inputs.csv'));
phase7_write_text(fullfile(out,'ChanVese_Dataset_Verification.txt'),join([ ...
    "Frozen split SHA-256: "+splitHash, ...
    "Teammate recorded Train/Validation/Test membership exactly matches the frozen 30/10/10 split.", ...
    "Authoritative MRI dimensions 256x256; totals 1071/351/372 axial slices. All 50 seeds are integer, in bounds and inside ValidFOV.", ...
    "Authoritative Phase 2 config SHA-256: "+configHash+". Variant final_1mm_P99p9; axial, nominal 1 mm in-plane and P1–P99.9.", ...
    "Every authoritative input hash is recorded. The archive lacks the teammate's historical MRI files, historical preprocessing export and historical input hashes.", ...
    "Same preprocessing is developer-confirmed. Absolute historical byte identity and historical per-case input dimensions remain unverified.", ...
    "Current masks can be checked against authoritative geometry. The supplied prediction MAT has no output affine metadata; its original-grid affine cannot be independently authenticated."],newline));

warm=tic;
v=load_processed_mri(string(fullfile(root,'Validation',P.ids.Validation(1)+".mat")));
chanvese_frozen_stages(v,roi,seeds.rcz(seeds.id==v.CaseID,:),p,c);
warmSeconds=toc(warm);
waitRows=cell(60,1); n=0;
auditRows=cell(20,1); k=0;
for key=split(2:3)
    dest=fullfile(out,'Reproduced_Masks',key);
    if ~isfolder(dest), mkdir(dest); end
    for id=P.ids.(key)(:)'
        src=fullfile(root,key,id+".mat");
        seed=seeds.rcz(seeds.id==id,:);
        for run=1:3
            t=tic; v=load_processed_mri(string(src)); loadSeconds=toc(t);
            assert(~isfield(v,'ReferenceMask'));
            [processed,original,timings,leak,legacy]=chanvese_frozen_stages(v,roi,seed,p,c);
            if run==1
                baseProcessed=processed; baseOriginal=original; baseOutside=leak;
                legacyFinalProcessed=legacy;
            else
                assert(isequal(processed,baseProcessed) && isequal(original,baseOriginal) && isequal(leak,baseOutside) && ...
                    isequal(legacy,legacyFinalProcessed),'Repeat differed for %s.',id);
            end
            n=n+1;
            waitRows{n}=table(id,key,run,size(v.MRI,3),loadSeconds,timings(1),timings(2),timings(3),timings(4), ...
                timings(5),timings(6),timings(7),loadSeconds+sum(timings), ...
                'VariableNames',{'CaseID','Subset','Repeat','AxialSlices','MRILoading_s','InitialMask_s','ROICropping_s', ...
                'ROISmoothing_s','ContourEvolution_s','Postprocessing_s','FOVReconstruction_s','Restoration_s','Pipeline_s'});
        end
        k=k+1;
        auditRows{k}=table(id,key,baseOutside(1),baseOutside(2),baseOutside(3),baseOutside(4),0, ...
            'VariableNames',{'CaseID','Subset','InitializationOutsideBeforeExport','ContourOutsideBeforeFOV', ...
            'RawContourOutsideAfterFOV','PostprocessedOutsideBeforeExport','AnySavedStageOutsideFOV'});
        CaseID=id; Subset=key; Stage=["Initial","RawContour","Postprocessed"];
        Geometry=v.Geometry; ValidFOV=v.ValidFOV;
        ProcessedMasks=baseProcessed; OriginalGridMasks=baseOriginal;
        save(fullfile(dest,id+".mat"),'CaseID','Subset','Stage','Geometry','ValidFOV','ProcessedMasks','OriginalGridMasks','legacyFinalProcessed','-v7');
        fprintf('%s %s | %.3f s last repeat | %d final foreground voxels\n',key,id,loadSeconds+sum(timings),nnz(original{3}));
    end
end
assert(n==60 && k==20);
writetable(vertcat(waitRows{:}),fullfile(out,'ChanVese_Runtime_Benchmark.csv'));
writetable(vertcat(auditRows{:}),fullfile(out,'ChanVese_Valid_FOV_Audit.csv'));
cpu=getenv('PROCESSOR_IDENTIFIER');
if ispc
    cpu=strtrim(winqueryreg('HKEY_LOCAL_MACHINE','HARDWARE\DESCRIPTION\System\CentralProcessor\0','ProcessorNameString'));
end
meta=struct('MATLAB',version,'CPU',cpu,'ExecutionDevice',"CPU", ...
    'PriorSeconds',priorTime,'WarmupSeconds',warmSeconds,'Repeats',3,'InferenceStamp',stamp);
if gpuDeviceCount>0
    device=gpuDevice; meta.AvailableGPU=string(device.Name);
else
    meta.AvailableGPU="Unavailable";
end
writetable(table(files',hashes','VariableNames',{'Filename','SHA256'}),fullfile(out,'ChanVese_Original_Artifact_Checksums.csv'));
phase7_write_text(fullfile(out,'ChanVese_Run_Metadata.json'),jsonencode(meta,'PrettyPrint',true));
end
