function t=read_eval_table(path,columns)
% Do not coerce six-character patient identifiers into numbers.
opts=detectImportOptions(path,'TextType','string','Delimiter',',');
if ismember('CaseID',opts.VariableNames), opts=setvartype(opts,'CaseID','string'); end
if nargin>1, opts.SelectedVariableNames=columns; end
t=readtable(path,opts);
end
