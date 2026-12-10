function t=read_phase4_metrics(path)
% Read patient identifiers as strings to preserve leading zeroes.
o=detectImportOptions(path,'TextType','string','Delimiter',',','NumHeaderLines',0);
t=readtable(path,setvartype(o,'CaseID','string'));
end
