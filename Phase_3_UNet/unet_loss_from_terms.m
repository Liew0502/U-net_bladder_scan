function loss = unet_loss_from_terms(t,c)
dice = 1-(2*t(1)+c.DiceEpsilon)/(t(2)+t(3)+c.DiceEpsilon);
ce = t(4)/max(t(5),1);
loss = c.DiceWeight*dice+c.CEWeight*ce;
end
