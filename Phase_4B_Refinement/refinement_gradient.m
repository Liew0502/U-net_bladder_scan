function [loss,g,state,stats] = refinement_gradient(net,x,y,m,c,explicit,component)
% The explicit Dice branch bypasses the terminal built-in softmax.
if explicit
    [z,state]=forward(net,x,Outputs=string(c.LogitLayer));
    p=refinement_softmax(z);
else
    [p,z,state]=forward(net,x,Outputs=[string(net.OutputNames{1}),string(c.LogitLayer)]);
end
[loss,t,parts]=stability_objective(p,z,y,m,c,true);
switch component
    case "dice", loss=parts(1);
    case "ce", loss=parts(2);
end
g=dlgradient(loss,net.Learnables);
stats=[t parts max(abs(stripdims(z)),[],'all','includemissing')];
end
