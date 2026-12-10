function manifest = make_phase2_split(review)
% Make the only split used by both methods. An existing manifest is frozen.
here = fileparts(mfilename('fullpath'));
[~, cases] = phase2_inputs();
assert(isequal(string(review.CaseID),cases.CaseID(~cases.GridMatch)) && ...
    all(review.GridEquivalentAtNearestNeighbour) && all(review.ChangedLabelVoxels==0), ...
    'Finish the alignment review before freezing the split.');
file = fullfile(here,'Split_Manifest.csv');
native = compose("%dx%d",cases.Dim1,cases.Dim2);
spacing = compose("%.3f x %.3f",cases.Spacing1_mm,cases.Spacing2_mm);
intensity = repmat("lower (P99 <= 1)",height(cases),1);
intensity(cases.P99>1) = "higher (P99 > 1)";
resolution = repmat("~1 mm",height(cases),1);
resolution(cases.InPlaneMin_mm<.99) = "<0.99 mm";
expected = [5 1 1; 25 9 9];
splitLabels = ["train" "validation" "test"];
groups = [native spacing cases.ImageType intensity resolution];
strata = [groups, compose("%d | %s | %s",cases.Trial,resolution,intensity)];
balances = [];
weights = [1 1 1 2 2 1];
for col = 1:size(strata,2)
    levels = unique(strata(:,col));
    bits = double(strata(:,col)==levels');
    balances = [balances bits*sqrt(weights(col))]; %#ok<AGROW>
end
if isfile(file)
    opts = detectImportOptions(file,'TextType','string','Delimiter',',','NumHeaderLines',0);
    opts = setvartype(opts,{'CaseID','PatientGroup'},'string');
    manifest = readtable(file,opts);
    assert(isequal(manifest.CaseID,cases.CaseID) && isequal(manifest.Trial,cases.Trial) && ...
        isequal(manifest.Institution,cases.Institution) && ...
        isequal(manifest.PatientGroup,cases.CaseID));
else
    % Seeded fixed-size candidate search. Compare each stratum's allocated
    % counts with proportional counts. Each marginal group contributes an
    % inverse-frequency weighted squared error. Stable first minimum wins.
    stream = RandStream('mt19937ar','Seed',42);
    joint = double(cases.Trial==[1 2]);
    target = zeros(3,size(balances,2));
    % All trial quotas are exact; use quota-aware targets for each feature.
    for t = 1:2
        target = target + ...
            (expected(t,:)'/sum(expected(t,:)))*sum(balances(logical(joint(:,t)),:),1);
    end
    divisor = max(1,sum(balances>0,1));
    best = Inf;
    bestAssign = zeros(height(cases),1);
    for attempt = 1:4096
        assigned = zeros(height(cases),1);
        for t = 1:2
            indices = find(joint(:,t));
            ids = indices(randperm(stream,numel(indices)));
            assigned(ids) = repelem(1:3,expected(t,:));
        end
        allocated = double(assigned==1:3)'*balances;
        score = sum((allocated-target).^2./divisor,'all');
        if score < best-1e-12
            best = score;
            bestAssign = assigned;
        end
    end
    splits = reshape(splitLabels(bestAssign),[],1);
    manifest = table(cases.CaseID,cases.CaseID,cases.Institution,cases.Trial,splits, ...
        native,spacing,cases.SliceCount,cases.Spacing1_mm,cases.Spacing2_mm, ...
        cases.ThroughPlane_mm,cases.ImageType,cases.P99,intensity,resolution, ...
        'VariableNames',{'CaseID','PatientGroup','Institution','Trial','Split', ...
        'NativeMatrix','InPlaneSpacingText_mm','AxialSlices','Spacing1_mm','Spacing2_mm', ...
        'ThroughPlane_mm','StoredType','P99','IntensityScale','ResolutionGroup'});
end

assert(all(ismember(manifest.Split,splitLabels)) && numel(unique(manifest.PatientGroup))==50);
for t = 1:2
    for s = 1:3
        assert(nnz(manifest.Trial==t & manifest.Split==splitLabels(s))==expected(t,s));
    end
end
if ~isfile(file), writetable(manifest,file); end
writeSummary(manifest,splitLabels,here);
end

function writeSummary(M,splitLabels,folder)
rows = struct('Category',{},'Level',{},'Train',{},'Validation',{},'Test',{},'Total',{});
rows = append(rows,"Total","Patients",true(height(M),1),M,splitLabels);
for t = 1:2
    rows = append(rows,"Trial",string(t),M.Trial==t,M,splitLabels);
end
for field = ["NativeMatrix","InPlaneSpacingText_mm","StoredType","IntensityScale","ResolutionGroup"]
    for level = unique(string(M.(field)))'
        rows = append(rows,field,level,string(M.(field))==level,M,splitLabels);
    end
end
axial = arrayfun(@(s) sum(M.AxialSlices(M.Split==s)),splitLabels);
rows(end+1) = struct('Category',"Total",'Level',"Native axial slices",'Train',axial(1), ...
    'Validation',axial(2),'Test',axial(3),'Total',sum(axial));
writetable(struct2table(rows),fullfile(folder,'Split_Summary.csv'));
end

function rows = append(rows,category,level,match,M,splits)
counts = arrayfun(@(s) nnz(match & M.Split==s),splits);
rows(end+1) = struct('Category',category,'Level',level,'Train',counts(1), ...
    'Validation',counts(2),'Test',counts(3),'Total',sum(counts));
end
