function [Hraw,low]=ozaki2_auxiliary_bound(A,B,h,g,kind)
% One normalized FP16/FP32 GEMM, shared by LU reference and CRT bound.
% Hraw is the actual rescaled product (NOT a lower bound).
% For signed CRT, Hraw is not used as a componentwise reference.
    X=bsxfun(@rdivide,A,h); Y=bsxfun(@rdivide,B,g);
    if strcmp(kind,'gemm')
        X=abs(X);Y=abs(Y);
    else
        assert(strcmp(kind,'signed'),'Unknown auxiliary GEMM kind.');
    end
    [Z,E,F]=sim_half_single_gemm(X,Y);
    u=F.uHalf; gamma=F.gamma32;
    relativeOK=all(abs(X(:)-F.Ah(:))<=u*abs(X(:))) && ...
               all(abs(Y(:)-F.Bh(:))<=u*abs(Y(:)));
    if strcmp(kind,'signed')
        if relativeOK
            delta=(1+u)^2*(1+gamma)-1;
            Zub=abs(Z)+delta*(sqrt(sum(X.^2,2))*sqrt(sum(Y.^2,1)));
        else
            Zub=abs(Z)+E; % actual conversion errors, including subnormals
        end
    else
        if relativeOK
            Zub=Z/((1-u)^2*(1-gamma));
        else
            Zub=Z+E; % multiplicative upper bound invalid for underflow
        end
    end
    % Report actual input round-up factor for the nonnegative history.
    % This permits an a posteriori bound even outside the theorem's
    % relative FP16 input model. No downward adjustment of S is applied.
    ra=ones(size(X));rb=ones(size(Y));
    mask=X~=0; ra(mask)=abs(F.Ah(mask)./X(mask));
    mask=Y~=0; rb(mask)=abs(F.Bh(mask)./Y(mask));
    factor=max(1,max(ra(:)))*max(1,max(rb(:)))*(1+gamma);
    Zub=Zub*(1+64*size(X,2)*eps(1));
    Hraw=bsxfun(@times,bsxfun(@times,Z,h),g);
    low=struct('kind',kind,'Zub',Zub,'Z',Z,'E',E, ...
        'relativeModelOK',relativeOK,'inputUpperFactor',factor);
end
