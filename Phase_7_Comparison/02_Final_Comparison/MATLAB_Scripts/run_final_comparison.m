function run_final_comparison(part)
arguments
    part (1,1) string="all"
end
x=comparison_context();
[before,D,U,C,stages,V]=comparison_input(x);
[P,S,B,G]=comparison_statistics(x,U,C);
[A,E,Q,T,J]=comparison_secondary(x,D,U,C,stages,V);
if part=="all" || part=="figures"
    comparison_gallery(x,D);
    comparison_plots(x,D,U,C,S,B,Q,T,A,E);
end
after=comparison_input(x);
assert(isequal(before,after));
if part=="all" || part=="figures" || part=="package"
    comparison_documentation(x,D,P,S,B,G,A,E,Q,T,J,before);
end
disp(S(:,{'Metric','Mean_UNetMinusChanVese','UNetBetter','ChanVeseBetter','ExactP','HolmAdjustedP'}));
end
