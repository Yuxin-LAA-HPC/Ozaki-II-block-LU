function [Zlo,Zhi,Z,E,H] = sim_nonnegative_half_gemm_bounds(A,B)
%SIM_NONNEGATIVE_HALF_GEMM_BOUNDS  Positive FP16/FP32 GEMM lower/upper bounds.
% [Zlo,Zhi,Z,E,H] = sim_nonnegative_half_gemm_bounds(A,B)
% A,B must be NONNEGATIVE double matrices. The simulated operation rounds
% each input to IEEE binary16 (ties to even), multiplies exactly in FP32,
% and accumulates in FP32, as in sim_half_single_gemm.
%
% Zlo <= A*B <= Zhi (entrywise, under the usual FP32 rounding model).
% Zlo is MULTIPLICATIVE (no Z-E subtraction); Zhi uses the existing
% additive error certificate, because underflowed FP16 inputs can make
% Z=0 even when A*B>0 (so a finite purely multiplicative upper bound
% based only on Z would be invalid).
%
% For normal FP16 input conversions a conservative lower bound is
%       Zlo = Z / max(1+k*uHalf, (1+uHalf)^2*(1+gamma32)).
% For subnormal FP16 conversion there is no uniform relative-uHalf
% model. We instead compute input round-UP ratios for each A row/B column:
%   rhoA_r >= max_l Ah(r,l)/A(r,l),  rhoB_t >= max_l Bh(l,t)/B(l,t).
% Then Z_rt <= (1+gamma32)*rhoA_r*rhoB_t*(A*B)_rt.
% The formula below takes the maximum of this factor and 1+k*uHalf.
%
% This is a numerical research certificate: FP64 reduction/scaling
% rounding is padded heuristically, not formally directed-rounded.

    A=double(A); B=double(B);
    assert(all(isfinite(A(:))) && all(isfinite(B(:))) && ...
           all(A(:)>=0) && all(B(:)>=0), ...
           'Inputs must be finite nonnegative matrices.');
    [m,k]=size(A);[k2,n]=size(B);
    assert(k==k2,'Incompatible GEMM dimensions.');
    [Z,E,H]=sim_half_single_gemm(A,B);
    assert(all(Z(:)>=0),'Nonnegative GEMM returned a negative output.');

    rA=ones(size(A));
    maskA=(A>0) & (H.Ah>0);
    rA(maskA)=H.Ah(maskA)./A(maskA);
    rhoA=max(1,max(rA,[],2));

    rB=ones(size(B));
    maskB=(B>0) & (H.Bh>0);
    rB(maskB)=H.Bh(maskB)./B(maskB);
    rhoB=max(1,max(rB,[],1));

    factor=bsxfun(@times,rhoA,rhoB)*(1+H.gamma32);
    % Requested simple 1+k*uHalf factor is valid only when it dominates
    % input-conversion + accumulator errors. Enforce that explicitly.
    factor=max(factor,1+k*H.uHalf);
    factor=factor*(1+64*eps(1));
    Zlo=Z./factor;  % LOWER reference: divide, do not multiply.
    Zhi=Z+E;        % UPPER reference: must allow input underflow.

    H.rhoA=rhoA;
    H.rhoB=rhoB;
    H.lowerFactor=factor;
end
