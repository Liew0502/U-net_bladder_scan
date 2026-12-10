function value=stability_tensor_peak(t)
% One reduction per state collection; NaN and Inf propagate to the host.
if isempty(t), value=0; return; end
parts=cellfun(@(v) reshape(extractdata(v),[],1),t.Value,'UniformOutput',false);
value=double(gather(max(abs(vertcat(parts{:})),[],'all','includemissing')));
end
