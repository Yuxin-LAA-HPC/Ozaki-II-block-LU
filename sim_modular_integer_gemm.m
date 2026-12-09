function [H, detail] = sim_modular_integer_gemm(Q,W,moduli)
%SIM_MODULAR_INTEGER_GEMM  Modular GEMMs and exact signed CRT reconstruction.
% [H,detail]=sim_modular_integer_gemm(Q,W,[256,255,253,...])
%
% Q and W are EXACTLY represented integer-valued IEEE doubles. This is
% sufficient for Ozaki-II power-of-two scaling of FP64 input matrices.
% Each modular product is exact in FP64 for k*(max(p)-1)^2 < 2^53.
% CRT uses base-2^16 limbs: all CRT additions and subtractions are exact;
% H is converted to double ONCE at the end (may lose low bits, as a normal
% FP64 final conversion would). No Symbolic Toolbox / Java is needed.
%
% This is a transparent research simulator, not an optimized INT8 kernel.
    Q=double(Q); W=double(W); moduli=double(moduli(:).');
    [m,k]=size(Q); [kw,n]=size(W);
    assert(k==kw && ~isempty(moduli),'Incorrect dimensions/moduli.');
    assert(all(isfinite(Q(:))) && all(isfinite(W(:))) && ...
           all(Q(:)==fix(Q(:))) && all(W(:)==fix(W(:))), ...
           'Inputs must be finite integer-valued doubles.');
    assert(k*(max(moduli)-1)^2 < 2^53, 'Modular dot product may exceed exact FP64 range.');
    assert(all(moduli>=2 & moduli<=256 & moduli==fix(moduli)), 'Modulus outside 2..256.');
    for j=1:numel(moduli)
        for h=1:j-1
            assert(gcd(moduli(j),moduli(h))==1,'Moduli must be pairwise coprime.');
        end
    end

    base=65536;
    ndigit=ceil(sum(log2(moduli))/16)+1;
    digits=zeros(m,n,ndigit);
    P=zeros(1,ndigit); P(1)=1;
    for j=1:numel(moduli)
        p=moduli(j);
        qr=local_exact_rem(Q,p);
        wr=local_exact_rem(W,p);
        residue=mod(qr*wr,p);    % exact products/sums before mod

        % Compute H mod p and P_previous mod p from their binary limbs.
        hr=zeros(m,n); pr=0;
        for d=ndigit:-1:1
            hr=mod(hr*base+digits(:,:,d),p);
            pr=mod(pr*base+P(d),p);
        end
        [g, invP]=gcd(pr,p);
        assert(g==1,'CRT moduli are not coprime.');
        correction=mod((residue-hr)*mod(invP,p),p);

        % H <- H + correction*P_previous, exactly in base 2^16.
        carry=zeros(m,n);
        for d=1:ndigit
            v=digits(:,:,d)+correction*P(d)+carry;
            digits(:,:,d)=mod(v,base);
            carry=floor(v/base);
        end
        assert(~any(carry(:)),'CRT limb capacity exhausted.');

        % P <- p*P, exact base-2^16 long multiplication.
        carryP=0;
        for d=1:ndigit
            v=p*P(d)+carryP;
            P(d)=mod(v,base);
            carryP=floor(v/base);
        end
        assert(carryP==0,'Modulus-product limb capacity exhausted.');
    end

    % Signed CRT: compare 2H with P, convert entries H>P/2 to H-P.
    halfP=zeros(1,ndigit); carry=0;
    for d=ndigit:-1:1
        v=carry*base+P(d);
        halfP(d)=floor(v/2);
        carry=mod(v,2);
    end
    neg=false(m,n); undecided=true(m,n);
    for d=ndigit:-1:1
        a=digits(:,:,d);
        neg(undecided & a>halfP(d))=true;
        undecided(undecided & a~=halfP(d))=false;
    end
    % At the tie H=P/2 (possible only for even P), choose the negative
    % representative, as required by the half-open interval [-P/2,P/2).
    if mod(P(1),2)==0
        neg(undecided)=true;
    end

    if any(neg(:))
        borrow=zeros(m,n);
        for d=1:ndigit
            a=digits(:,:,d);
            diff=P(d)-a-borrow;
            borrow=double(diff<0);
            positivePart=mod(diff,base);
            a(neg)=positivePart(neg);
            digits(:,:,d)=a;
        end
    end

    % Round the exact integer once to binary64 (nearest, ties to even).
    % Horner conversion of all limbs can round repeatedly; retain the top
    % 53 bits exactly and use the discarded guard and sticky bits instead.
    bits=zeros(m,n);
    for d=1:ndigit
        a=digits(:,:,d); nonzero=a>0;
        bits(nonzero)=16*(d-1)+floor(log2(a(nonzero)))+1;
    end
    shift=max(bits-53,0);
    H=zeros(m,n); guard=false(m,n); sticky=false(m,n);
    for d=1:ndigit
        a=digits(:,:,d); offset=16*(d-1);
        H=H+floor(pow2(a,offset-shift));
        pos=shift-1-offset;
        mask=pos>=0 & pos<16;
        guard(mask)=mod(floor(pow2(a(mask),-pos(mask))),2)~=0;
        lowbits=min(16,max(0,pos));
        sticky=sticky | (mod(a,2.^lowbits)~=0);
    end
    H=H+double(guard & (sticky | mod(H,2)~=0));
    H=pow2(H,shift);
    H(neg)=-H(neg);
    detail=struct('N',numel(moduli),'moduli',moduli,'base',base, ...
        'numDigits',ndigit,'negativeEntries',nnz(neg), ...
        'log2Capacity',sum(log2(moduli)));
end

function R=local_exact_rem(X,p)
% Integer remainder of any integer-valued FP64 number, even when |X|>2^53.
% Extract its exactly stored 53-bit significand and apply binary shifts
% modulo p. This avoids potentially unsafe direct mod(X,p) on huge doubles.
    a=abs(X); R=zeros(size(X));
    small=(a<=2^52);
    if any(small(:))
        R(small)=mod(a(small),p);
    end
    big=~small;
    if any(big(:))
        [f,e]=log2(a(big));
        mant=f*2^53;  % exactly stored integer significand
        shift=e-53;
        assert(all(shift>=0),'Unexpected exponent while computing remainder.');
        r=zeros(size(mant));
        power=1;
        for d=1:4
            digit=mod(mant,65536);
            mant=floor(mant/65536);
            r=mod(r+digit*power,p);
            power=mod(power*65536,p);
        end
        maxShift=max(shift);
        pow2=zeros(1,maxShift+1); pow2(1)=1;
        for d=1:maxShift
            pow2(d+1)=mod(2*pow2(d),p);
        end
        % Logical indexing is linear.  Force both operands to columns:
        % MATLAB may otherwise form an NxN implicit-expansion array when
        % r is a column and the indexed pow2 lookup is a row vector.
        factors=pow2(shift(:)+1);
        R(big)=mod(r(:).*factors(:),p);
    end
    R(X<0)=mod(-R(X<0),p);
end
