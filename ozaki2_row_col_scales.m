function [h,g,hx,gy]=ozaki2_row_col_scales(A,B)
% Exact power-of-two binade scales, excluding zero rows and columns.
    a=max(abs(A),[],2); b=max(abs(B),[],1);
    hx=a>0; gy=b>0; h=ones(size(a));g=ones(size(b));
    [~,e]=log2(a(hx)); h(hx)=2.^(e-1);
    [~,e]=log2(b(gy)); g(gy)=2.^(e-1);
end
