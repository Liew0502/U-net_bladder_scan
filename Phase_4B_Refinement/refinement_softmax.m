function p=refinement_softmax(logits)
% Compute two-class probabilities once from logits, retaining autodiff.
z=stripdims(logits);
shift=max(z,[],3);
e=exp(z-shift);
p=e./sum(e,3);
end
