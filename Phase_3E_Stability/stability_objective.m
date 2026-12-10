function [loss,t,parts] = stability_objective(p,z,y,m,c,emptyCE)
% Reuse Phase 3 log-domain CE and the foreground Dice sufficient statistics.
[baseline,t]=unet_masked_loss(p,z,y,m,c);
dice=1-(2*t(1)+c.DiceEpsilon)/(t(2)+t(3)+c.DiceEpsilon);
ce=t(4)/max(t(5),1);
loss=baseline;
if emptyCE
    % Keep data-dependent selection as an array operation under dlaccelerate.
    loss=baseline+(t(3)==0).*(ce-baseline);
end
parts=[dice ce];
end
