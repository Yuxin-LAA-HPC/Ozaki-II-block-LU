function [C,stat] = ozaki2_lu_gemm(X,Y,accuracy,crt,S,opt)
%OZAKI2_LU_GEMM  Ozaki-II GEMM for one block-LU trailing update.
%
% [C,stat]=ozaki2_lu_gemm(X,Y,accuracy,crt,S,opt)
%    accuracy : 'normwise' or 'componentwise'
%    crt      : 'norm', 'gemm' (nonnegative FP16 GEMM), or
%               'signed' (signed FP16 GEMM, rigorously padded).
%    S        : for componentwise, a nonnegative m-by-n reference;
%               for LU-aware normwise, a struct containing
%               S.rowNorms (m-by-1) and S.colNorms (1-by-n), with
%               accumulated L/U prefix 2-norms from completed panels.
%               Passing [] for normwise retains the local-GEMM reference
%               for standalone/backward-compatible calls.
%    opt      : epsilon, minBits, maxBits, moduli, low (optional cache),
%               simulateCRT (default true).
%
% Implements ONLY the scalar accuracy constraint, Eq. (general-scalar).
% For each M_A, the smallest admissible M_B is computed analytically.
% The CRT bound is one of norm/gemm/signed; gemm/signed use
% SIM_HALF_SINGLE_GEMM and reuse the normalized product across bit pairs.
% Actual integer products are performed by SIM_MODULAR_INTEGER_GEMM.
%
% If a bound is infeasible, falls back to double(X*Y), recording it.
% This is a research simulator, NOT a performance model for GPU INT8 GEMM.
    if nargin<6 || isempty(opt),opt=struct();end
    if nargin<5,S=[];end
    opt=local_default(opt,'epsilon',128*2^-53);
    opt=local_default(opt,'minBits',1);
    opt=local_default(opt,'maxBits',120);
    opt=local_default(opt,'simulateCRT',true);
    opt=local_default(opt,'low',[]);
    opt=local_default(opt,'moduli',local_moduli());
    X=double(X);Y=double(Y);
    [m,k]=size(X);[kb,n]=size(Y);
    assert(k==kb && m>0 && n>0);
    accuracy=lower(char(accuracy));crt=lower(char(crt));
    assert(any(strcmp(accuracy,{'normwise','componentwise'})));
    assert(any(strcmp(crt,{'norm','gemm','signed'})));
    assert(opt.minBits>=1 && opt.maxBits>=opt.minBits && ...
        opt.minBits==fix(opt.minBits) && opt.maxBits==fix(opt.maxBits));
    if isfield(opt,'epsilonQ') && ~isempty(opt.epsilonQ)
        epsq=opt.epsilonQ; % direct LU tolerance from the algorithms
    else
        assert(opt.epsilon>2^-53,'Epsilon must exceed FP64 unit roundoff.');
        epsq=(opt.epsilon-2^-53)/(1+2^-53); % legacy tolerance convention
    end
    assert(isscalar(epsq) && isfinite(epsq) && epsq>0,'Invalid epsilonQ.');
    stat=struct('accuracy',accuracy,'crt',crt,'MA',NaN,'MB',NaN, ...
        'N',0,'fallback',false,'reason','','log2T',NaN, ...
        'epsilonQ',epsq,'maxAccuracyRatio',NaN, ...
        'extraLowGEMMs',0,'SminPositive',NaN,'relativeModelOK',true);

    if ~any(X(:)) || ~any(Y(:))
        C=zeros(m,n);stat.reason='zero input';return;
    end
    [h,g,hx,gy]=ozaki2_row_col_scales(X,Y);
    x1=sum(abs(X),2);y1=sum(abs(Y),1);
    x2=sqrt(sum(X.^2,2));y2=sqrt(sum(Y.^2,1));
    x1h=x1./h; y1g=y1./g;

    low=[];
    if ~strcmp(crt,'norm')
        low=opt.low;
        if isempty(low) || ~isstruct(low) || ~isfield(low,'kind') || ...
                ~strcmp(low.kind,crt)
            [~,low]=ozaki2_auxiliary_bound(X,Y,h,g,crt);
            stat.extraLowGEMMs=1;
        end
        stat.relativeModelOK=low.relativeModelOK;
    end

    if strcmp(accuracy,'normwise')
        if isstruct(S)
            % LU-aware reference from TeX (oz2-lu-normwise-reference):
            % S_rt = ||L(r,1:current-panel-end)||_2
            %      * ||U(1:current-panel-end,t)||_2.
            assert(isfield(S,'rowNorms') && isfield(S,'colNorms'), ...
                'Normwise S struct needs rowNorms and colNorms.');
            rowRef=S.rowNorms(:);
            colRef=S.colNorms(:).';
            assert(numel(rowRef)==m && numel(colRef)==n, ...
                'Invalid LU prefix norm lengths.');
            assert(all(isfinite(rowRef)) && all(isfinite(colRef)) && ...
                all(rowRef>=0) && all(colRef>=0), ...
                'Invalid LU prefix norms.');
            % Each prefix contains the current block, and must dominate
            % its corresponding row/column 2-norm (up to FP64 rounding).
            assert(all(rowRef(hx)>=x2(hx)*(1-1e-12)) && ...
                all(colRef(gy)>=y2(gy)*(1-1e-12)), ...
                'LU prefix norms must include the current panels.');
        else
            % Standalone GEMM convention: use only the current factors.
            rowRef=x2;
            colRef=y2;
        end
        % Normwise LU coefficients, without forming a dense S matrix.
        a=max(h(hx)./rowRef(hx));
        b=max(g(gy)./colRef(gy));
        xx=max(x1(hx)./rowRef(hx));
        yy=max(y1(gy)./colRef(gy));
        alpha=a*yy;beta=xx*b;chi=k*a*b;
        stat.SminPositive=min(rowRef(rowRef>0))*min(colRef(colRef>0));
    else
        assert(isequal(size(S),[m,n]),'Componentwise S must be size(X,1)-by-size(Y,2).');
        assert(all(isfinite(S(:))) && all(S(:)>=0),'Invalid componentwise S.');
        % A positive S is required whenever both input row/column are nonzero.
        valid=bsxfun(@and,hx,gy);
        if any(S(valid)<=0)
            C=X*Y;stat.fallback=true;
            bad=valid & (S<=0);
            [r0,t0]=find(bad,1,'first');
            stat.reason=sprintf(['componentwise S has %d zero/nonpositive ', ...
                'entries on nonzero input row/column pairs ', ...
                '(first: local row=%d, col=%d, S=%.3e)'], ...
                nnz(bad),r0,t0,S(r0,t0));
            return;
        end
        alphaMat=h*y1; betaMat=x1*g; chiMat=k*(h*g);
        % Do not floor positive S: flooring can violate the requested bound.
        alpha=max(alphaMat(valid)./S(valid));
        beta=max(betaMat(valid)./S(valid));
        chi=max(chiMat(valid)./S(valid));
    end
    if strcmp(accuracy,'componentwise')
        nzS=S(S>0);
        if ~isempty(nzS),stat.SminPositive=min(nzS);end
    end
    if ~all(isfinite([alpha,beta,chi]))
        C=X*Y;stat.fallback=true;
        stat.reason=sprintf(['invalid scalar accuracy coefficients: ', ...
            'alpha=%.3e, beta=%.3e, chi=%.3e'],alpha,beta,chi);
        return;
    end

    moduli=double(opt.moduli(:).');
    if isfield(opt,'maxModuli') && ~isempty(opt.maxModuli)
        assert(opt.maxModuli>=1 && opt.maxModuli==fix(opt.maxModuli));
        moduli=moduli(1:min(numel(moduli),opt.maxModuli));
    end
    assert(~isempty(moduli),'At least one modulus is required.');
    logPN=cumsum(log2(moduli));
    bestN=Inf;bestT=Inf;bestMA=NaN;bestMB=NaN;
    sqrtk=sqrt(k);
    feasibleAccuracyPairs=0;
    minRequiredLog2PN=Inf;
    for MA=opt.minBits:opt.maxBits
        xa=2^(-MA);
        den=epsq-alpha*xa;
        if den<=0,continue;end
        numerator=beta+chi*xa;
        if numerator<=0
            MB=opt.minBits;
        else
            MB=max(opt.minBits,ceil(log2(numerator/den)));
        end
        if MB>opt.maxBits,continue;end
        % Protect against a boundary roundoff in the logarithm.
        while MB<=opt.maxBits && ...
                alpha*xa+beta*2^(-MB)+chi*xa*2^(-MB)>epsq
            MB=MB+1;
        end
        if MB>opt.maxBits,continue;end
        feasibleAccuracyPairs=feasibleAccuracyPairs+1;

        UA=max(min(sqrtk*2^MA,2^(MA-1)*(x2(hx)./h(hx))+sqrtk/2));
        VB=max(min(sqrtk*2^MB,2^(MB-1)*(y2(gy)./g(gy))+sqrtk/2));
        Tnorm=UA*VB;
        T=Tnorm;
        if ~strcmp(crt,'norm')
            c1=2^(MA+MB-2);
            c2=2^(MA-2);
            c3=2^(MB-2);
            % Precomputed nonnegative or signed auxiliary normalized product.
            % The row and column terms enter with their CORRECT operands.
            Tmat=c1*low.Zub + c2*x1h + c3*y1g + k/4;
            Taux=max(max(Tmat(hx,gy)));
            T=min(Tnorm,Taux);
        end
        if T==0
            N=1;
        else
            minRequiredLog2PN=min(minRequiredLog2PN,1+log2(T));
            N=find(logPN > 1+log2(T)+1e-12,1,'first');
            if isempty(N),continue;end
        end
        if N<bestN || (N==bestN && T<bestT)
            bestN=N;bestT=T;bestMA=MA;bestMB=MB;
        end
    end
    if ~isfinite(bestN)
        C=X*Y;stat.fallback=true;
        if feasibleAccuracyPairs==0
            stat.reason=sprintf(['accuracy condition infeasible for ', ...
                'M_A,M_B in [%d,%d], epsilon_q=%.3e'], ...
                opt.minBits,opt.maxBits,epsq);
        else
            stat.reason=sprintf(['CRT capacity insufficient: ', ...
                '%d accuracy-feasible bit pairs, ', ...
                'minimum required log2(P_N)>%.2f; ', ...
                'available log2(P_max)=%.2f (%d moduli)'], ...
                feasibleAccuracyPairs,minRequiredLog2PN,logPN(end),numel(moduli));
        end
        return;
    end
    stat.MA=bestMA;stat.MB=bestMB;stat.N=bestN;
    stat.log2T=log2(max(bestT,realmin));
    stat.maxAccuracyRatio= ...
        (alpha*2^(-bestMA)+beta*2^(-bestMB)+chi*2^(-bestMA-bestMB))/epsq;

    if isfield(opt,'checkUpdateBounds') && opt.checkUpdateBounds
        assert(stat.maxAccuracyRatio<=1+64*eps(1),'Scalar accuracy constraint failed.');
        assert(1+stat.log2T<logPN(bestN),'CRT bound failed.');
        if bestN>1
            assert(logPN(bestN-1)<=1+stat.log2T+1e-12,'Nonminimal CRT count.');
        end
    end
    if opt.simulateCRT
        mu=(2^(bestMA-1))./h;
        nu=(2^(bestMB-1))./g;
        Q=round(bsxfun(@times,X,mu));
        W=round(bsxfun(@times,Y,nu));
        [H,~]=sim_modular_integer_gemm(Q,W,moduli(1:bestN));
        % Return rounded, rescaled product. Power-of-two scalings are exact
        % individually; the FP64 result is a numerical CRT simulation.
        C=bsxfun(@times,H,h.*2.^(1-bestMA));
        C=bsxfun(@times,C,g.*2.^(1-bestMB));
    else
        % Fast surrogate: quantize, then directly evaluate in FP64.
        % This is NOT a CRT simulation; intended only to debug LU routing.
        Q=round(bsxfun(@times,X,(2^(bestMA-1))./h));
        W=round(bsxfun(@times,Y,(2^(bestMB-1))./g));
        C=bsxfun(@times,Q*W,h.*2.^(1-bestMA));
        C=bsxfun(@times,C,g.*2.^(1-bestMB));
    end
end

function opt=local_default(opt,key,value)
    if ~isfield(opt,key) || isempty(opt.(key)),opt.(key)=value;end
end

function p=local_moduli()
% First 16 Ozaki-II moduli, extended with pairwise-coprime primes <=255.
    p=[256,255,253,251,247,239,233,229,227,223,217,211,199,197,193,191];
    candidates=fliplr(primes(255));
    for z=candidates
        if all(arrayfun(@(v)gcd(v,z)==1,p))
            p(end+1)=z; %#ok<AGROW>
        end
    end
end
