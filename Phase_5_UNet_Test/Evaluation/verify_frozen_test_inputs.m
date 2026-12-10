function [frozen,cases,stamp]=verify_frozen_test_inputs(inference,assignment)
% Fail closed before the evaluation entry point opens any reference files.
p4=fullfile(assignment,'Phase_4B_Refinement');
p3=fullfile(assignment,'Phase_3_UNet');
frozen=read_eval_table(fullfile(inference,'Frozen_Test_Prediction_Manifest.csv'));
assert(height(frozen)==10 && numel(unique(frozen.CaseID))==10 && ...
    all(matches(frozen.CaseID,regexpPattern('[0-9]{6}'))));
splitPath=fullfile(p3,'Frozen_Split_Manifest.csv');
configPath=fullfile(p4,'Final_UNet_Inference_Config.json');
runPath=fullfile(inference,'Test_Inference_Config.json');
stamp=struct('ModelSHA256',string(refinement_file_sha(fullfile(p4,'Final_Selected_UNet_Model.mat'))), ...
    'SourceInferenceConfigSHA256',string(refinement_file_sha(configPath)), ...
    'TestInferenceConfigSHA256',string(refinement_file_sha(runPath)), ...
    'FrozenSplitManifestSHA256',string(refinement_file_sha(splitPath)), ...
    'PredictionManifestSHA256',string(refinement_file_sha(fullfile(inference,'Frozen_Test_Prediction_Manifest.csv'))), ...
    'InferenceTimingSHA256',string(refinement_file_sha(fullfile(inference,'Test_Inference_Timing.csv'))));
for key=["ModelSHA256","SourceInferenceConfigSHA256","TestInferenceConfigSHA256","FrozenSplitManifestSHA256"]
    assert(all(frozen.(key)==stamp.(key)),'Frozen checksum mismatch for %s.',key);
end
source=jsondecode(fileread(configPath)); cfg=jsondecode(fileread(runPath));
assert(strcmp(source.ModelSHA256,stamp.ModelSHA256) && strcmp(cfg.FrozenManifestSHA256,stamp.FrozenSplitManifestSHA256) && ...
    source.Epoch==20 && strcmp(source.SelectedArm,'F') && source.Threshold==.5 && cfg.Threshold==.5 && ...
    source.UseValidFOV && ~source.AnatomicalPostprocessing);
[split,hash]=phase3_manifest();
assert(strcmp(hash,stamp.FrozenSplitManifestSHA256));
cases=split(split.Split=="test",:);
assert(isequal(sort(cases.CaseID),sort(frozen.CaseID)) && sum(cases.AxialSlices)==372 && ...
    ~any(ismember(cases.PatientGroup,split.PatientGroup(split.Split~="test"))));
[~,ix]=ismember(frozen.CaseID,cases.CaseID);
cases=cases(ix,:);
files=["Processed","OriginalGrid","Probability"];
folders=["Processed","Original_Grid","Probabilities"];
for type=1:numel(files)
    key=files(type);
    names=frozen.(key+"File");
    paths=folders(type)+"/"+frozen.CaseID+".mat";
    assert(isequal(paths,names));
    for k=1:height(frozen)
        assert(strcmp(refinement_file_sha(fullfile(inference,names(k))),frozen.(key+"SHA256")(k)), ...
            'Frozen prediction checksum mismatch for %s.',names(k));
    end
end
ticRows=read_eval_table(fullfile(inference,'Test_Inference_Timing.csv'));
assert(isequal(ticRows.CaseID,cases.CaseID) && isequal(ticRows.AxialSlices,cases.AxialSlices));
end
