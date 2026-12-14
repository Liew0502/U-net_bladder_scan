function [wp,wn,p,r,n,zerosRemoved]=paired_signed_rank(d)
% Exact conditional sign randomization on the observed average absolute ranks.
d=d(isfinite(d)); d(abs(d)<=1e-12)=0;
zerosRemoved=nnz(d==0); d=d(d~=0); n=numel(d);
if n==0, wp=0; wn=0; p=1; r=NaN; return; end
assert(n<=20);
rank=tiedrank(abs(d));
wp=sum(rank(d>0)); wn=sum(rank(d<0));
signs=2*double(dec2bin(0:2^n-1,n)-'0')-1;
p=mean(abs(signs*rank(:))>=abs(wp-wn)-1e-12);
r=(wp-wn)/(wp+wn);
end
