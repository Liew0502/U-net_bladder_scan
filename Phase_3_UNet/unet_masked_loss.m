function [loss,terms] = unet_masked_loss(probability,logits,target,valid,c)
% Probability is already softmax output, SSCB with background then bladder.
% Target and support are numeric binary 256x256x1xB (or synthetic size).
p = stripdims(probability);
y = stripdims(target);
m = stripdims(valid);
fg = p(:,:,2,:);
z = stripdims(logits);
bgLogit=z(:,:,1,:);
fgLogit=z(:,:,2,:);
shift=max(bgLogit,fgLogit);
a=bgLogit-shift;
b=fgLogit-shift;
intersection = sum(m.*fg.*y,'all');
positive = sum(m.*fg,'all');
observed = sum(m.*y,'all');
% Stable categorical CE. This is -log(softmax(logits) for the true
% class) evaluated in the log domain, with no probability floor.
ce = sum(m.*(log(exp(a)+exp(b)) - ((1-y).*a+y.*b)),'all');
support = sum(m,'all');
terms = [intersection positive observed ce support];
loss = unet_loss_from_terms(terms,c);
end
