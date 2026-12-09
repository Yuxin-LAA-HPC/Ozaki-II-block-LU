function [Z, err, H] = sim_half_single_gemm(A, B)
%SIM_HALF_SINGLE_GEMM  FP16 input/product, FP32 sequential accumulation.
% [Z,err,H] = sim_half_single_gemm(A,B)
% Z    : simulated low-precision GEMM, returned in double.
% err  : entrywise ABSOLUTE error certificate |Z-A*B| <= err.
% H    : details, including rounded FP16 operands.
%
% Pure MATLAB, no half datatype / toolbox required. Products of two FP16
% numbers are exact in FP32; additions are carried out in FP32.
% We do not assume normal FP16 inputs: conversion errors are measured from
% the actual rounded inputs, so subnormal entries and zeros are covered.
% Do not use this function with FP16 overflow or FP32 overflow/underflow.

    A = double(A); B = double(B);
    [m,k] = size(A); [k2,n] = size(B);
    assert(k == k2, 'Incompatible GEMM dimensions.');
    Ah = local_round_half(A);
    Bh = local_round_half(B);
    assert(all(isfinite(Ah(:))) && all(isfinite(Bh(:))), ...
        'FP16 input overflow: rescale before calling this routine.');

    % Explicit sequential additions, each in IEEE FP32.
    acc = zeros(m,n,'single');
    aa = single(Ah); bb = single(Bh);
    for ell = 1:k
        prod = aa(:,ell)*bb(ell,:);   % exact FP16 x FP16 product in FP32
        acc = single(acc + prod);     % FP32 addition
    end
    Z = double(acc);
    assert(all(isfinite(Z(:))), 'FP32 accumulator overflow.');

    % |AB - Ah*Bh| <= |A-Ah||B| + |Ah||B-Bh|.
    % Each term is bounded by the appropriate row/column 2-norm product.
    eA = A-Ah; eB = B-Bh;
    eAr = sqrt(sum(eA.^2,2));
    Br  = sqrt(sum(B.^2,1));
    Ahr = sqrt(sum(Ah.^2,2));
    eBc = sqrt(sum(eB.^2,1));
    Bhc = sqrt(sum(Bh.^2,1));
    u32 = 2^(-24);
    assert(k*u32<0.5,'FP32 gamma_k must be smaller than one.');
    gamma = k*u32/(1-k*u32);
    err = eAr*Br + Ahr*eBc + gamma*(Ahr*Bhc);
    err = err*(1+64*k*eps(1)) + realmin('double');
    % This FP64 padding is for reproducible simulation; a formal certified
    % implementation should use directed rounding for all reductions.

    H = struct('Ah',Ah,'Bh',Bh,'gamma32',gamma,'uHalf',2^(-11), ...
               'uSingle',u32,'multiplies',m*n*k);
end

function y = local_round_half(x)
% Round an FP64 vector/matrix to binary16 (ties to even), returned in FP64.
% Binary16: 11 significant bits; normal exponents -14,...,15;
%          subnormal quantum 2^-24; maximum finite value 65504.
    a = abs(x); y = zeros(size(a));
    assert(all(isfinite(x(:))), 'Input contains Inf or NaN.');
    normal = (a >= 2^(-14)) & (a < 65520);
    if any(normal(:))
        v = a(normal);
        [~,ex] = log2(v);
        ex = ex-1;
        step = 2.^(ex-10);
        t = v./step;
        q = local_round_even(t);
        y(normal) = q.*step;
    end
    sub = (a > 0) & (a < 2^(-14));
    if any(sub(:))
        y(sub) = local_round_even(a(sub)*2^24)*2^(-24);
    end
    y(a >= 65520) = Inf;
    y = sign(x).*y;
end

function q = local_round_even(z)
    q = floor(z);
    f = z-q;
    q = q + double(f > 0.5) + double((f == 0.5) & (mod(q,2) == 1));
end
