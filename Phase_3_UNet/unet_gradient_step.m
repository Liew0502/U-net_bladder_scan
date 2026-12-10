function [loss,grad,state] = unet_gradient_step(net,x,y,m,c)
[p,z,state] = forward(net,x,Outputs=[string(net.OutputNames{1}),string(c.LogitLayer)]);
loss = unet_masked_loss(p,z,y,m,c);
grad = dlgradient(loss,net.Learnables);
end
