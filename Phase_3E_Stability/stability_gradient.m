function [loss,g,state,stats,p] = stability_gradient(net,x,y,m,c,emptyCE,acceleration,component)
% One training-mode forward call supplies the softmax and the original logits.
[p,z,state]=forward(net,x,Outputs=[string(net.OutputNames{1}),string(c.LogitLayer)], ...
    Acceleration=acceleration);
[loss,t,parts]=stability_objective(p,z,y,m,c,emptyCE);
if component=="dice", loss=parts(1); end
g=dlgradient(loss,net.Learnables);
stats=[t parts max(abs(stripdims(z)),[],'all','includemissing')];
end
