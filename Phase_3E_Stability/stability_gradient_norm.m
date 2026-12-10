function [value,tensorMax] = stability_gradient_norm(g)
% An infinity-aware global L2 norm. Squaring is done only after scaling
% values to at most one; the final large multiplication is on CPU double.
values=cellfun(@(v) reshape(extractdata(v),[],1),g.Value,'UniformOutput',false);
flat=vertcat(values{:});
maxima=zeros(1,numel(values),'like',flat);
for k=1:numel(values)
    maxima(k)=max(abs(values{k}),[],'all','includemissing');
end
peak=max(maxima,[],'includemissing');
% Use a unit denominator only for zero. It avoids narrowing nonzero small
% gradients and avoids division by zero without a CPU round-trip.
safe=peak+(peak==0);
normalized=sqrt(sum((flat./safe).^2,'all'));
small=double(gather([peak normalized maxima]));
value=small(1)*small(2);
tensorMax=small(3:end);
end
