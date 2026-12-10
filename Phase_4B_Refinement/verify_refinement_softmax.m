function verify_refinement_softmax(c,out)
% Check native softmax and the explicit path against an analytical oracle.
f=fopen(fullfile(out,'Softmax_Gradient_Verification.txt'),'wt'); assert(f>=0);
closeReport=onCleanup(@() fclose(f));
fprintf(f,'FP32 CPU and GPU checks. Forward tolerance 3e-7, normalization 2e-7. Gradient tolerance 3e-7 plus 3e-6 times the maximum analytical gradient magnitude.\n');
fprintf(f,'Phase 3E measured a built-in softmax backward value near eps(single) at saturated probabilities. This audit checks the resulting loss gradient against the analytical logit derivative.\n');
labels=["empty","mixed","tiny","extreme-correct","extreme-incorrect","padding"];
for onGPU=[false true]
    for name=labels
        fg=reshape(single(linspace(-5,5,24)),4,3,1,2);
        bg=zeros(size(fg),'single');
        y=zeros(size(fg),'single'); m=ones(size(fg),'single');
        m(1,1,:,:)=0;
        switch name
            case "mixed"
                y(2:4,1:2,1,1)=1;
                fg(4,3,1,2)=0;
            case "tiny"
                y(3,2,1,2)=1;
            case "extreme-correct"
                y(3,2:3,1,2)=1; fg=1000*(2*y-1);
            case "extreme-incorrect"
                y(3,2:3,1,2)=1; fg=-1000*(2*y-1);
            case "padding"
                fg(1,1,:,:)=reshape(single([-1000 1000]),1,1,1,2);
                y(1,1,:,:)=1;
        end
        finiteLogits=cat(3,bg,fg);
        z=finiteLogits; yy=y; mm=m;
        if onGPU, z=gpuArray(z); yy=gpuArray(yy); mm=gpuArray(mm); end
        z=dlarray(z,'SSCB'); yy=dlarray(yy,'SSCB'); mm=dlarray(mm,'SSCB');
        explicit=arrayData(refinement_softmax(z));
        builtin=arrayData(softmax(z));
        delta=max(abs(explicit-builtin),[],'all');
        normalization=max(abs(sum(explicit,3)-1),[],'all');
        assert(delta<=3e-7 && normalization<=2e-7);
        [a,b,total]=analytical(finiteLogits,y,m,c);
        worstGradient=0;
        builtinDice=NaN;
        for component=["dice","ce","total"]
            switch component
                case "dice", expected=a;
                case "ce", expected=b;
                otherwise, expected=total;
            end
            [value,g]=dlfeval(@toy,z,yy,mm,c,component,true);
            g=arrayData(g);
            err=max(abs(g-expected),[],'all');
            assert(all(isfinite(g),'all') && isfinite(arrayData(value)) && ...
                err<=3e-7+3e-6*max(abs(expected),[],'all'));
            assert(all(g(repmat(m==0,1,1,2,1))==0));
            worstGradient=max(worstGradient,err);
            if name=="extreme-incorrect" && component=="ce"
                assert(norm(g(:))>0.1,'Wrong saturated class needs a corrective CE gradient.');
            end
            if name=="extreme-correct"
                assert(norm(g(:))==0,'Correct saturated gradients should vanish.');
            end
            if component=="dice"
                [~,original]=dlfeval(@toy,z,yy,mm,c,component,false);
                q=arrayData(original);
                builtinDice=max(abs(q-expected),[],'all');
            end
        end
        fprintf(f,'GPU %d | %s | probability delta %.8g | normalization error %.8g | explicit analytical gradient max error %.8g | built-in Dice analytical max error %.8g\n', ...
            onGPU,name,delta,normalization,worstGradient,builtinDice);
    end
end
fprintf(f,'All mathematical and numerical gates passed. Correct saturated gradients vanish. Incorrect saturated logits retain their corrective CE gradient. Padding gradients are zero.\n');
end

function [a,b,total]=analytical(z,y,m,c)
z=double(z); y=double(y); m=double(m);
e=exp(z-max(z,[],3)); p=e./sum(e,3); fg=p(:,:,2,:);
den=sum(m.*fg,'all')+sum(m.*y,'all')+c.DiceEpsilon;
num=2*sum(m.*fg.*y,'all')+c.DiceEpsilon;
dp=m.*(num-2*y*den)/(den^2);
aFG=dp.*fg.*p(:,:,1,:);
bFG=m.*(fg-y)/nnz(m);
a=cat(3,-aFG,aFG); b=cat(3,-bFG,bFG);
if nnz(m.*y)==0, total=b; else, total=(a+b)*0.5; end
end

function [l,g]=toy(z,y,m,c,which,explicit)
if explicit, p=refinement_softmax(z); else, p=softmax(z); end
[l,~,parts]=stability_objective(p,z,y,m,c,true);
switch which
    case "dice", l=parts(1);
    case "ce", l=parts(2);
end
g=dlgradient(l,z);
end

function x=arrayData(a)
x=gather(extractdata(a));
end
