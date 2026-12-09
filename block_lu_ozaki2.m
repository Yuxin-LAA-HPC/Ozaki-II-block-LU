function [L,U,p,info] = block_lu_ozaki2(A,nb,strategy,opt)
% BLOCK_LU_OZAKI2  Algorithms 2 and 3 with partial pivoting.
% A(p,:) approximately equals L*U (real m-by-n A, m >= n).
% Strategies: NW-norm, NW-sign, CW-norm, CW-sign, CW-gemm.
% Baselines: FP64 and NW-local-sign (no LU history).
% opt.epsilonQ: quantization tolerance (default: nb*u).
% info(i): selected MA, MB, N, auxiliary counts and fallback status.
% Requires ozaki2_lu_gemm and its simulation helpers on the MATLAB path.

    if nargin < 4 || isempty(opt), opt = struct(); end
    if (~isfield(opt,'epsilonQ') || isempty(opt.epsilonQ)) && ...
       (~isfield(opt,'epsilon') || isempty(opt.epsilon))
        opt.epsilonQ = nb*2^-53;
    end
    if ~isfield(opt,'maxModuli'), opt.maxModuli = 49; end
    if ~isfield(opt,'printFallback'), opt.printFallback = true; end

    strategy = lower(char(strategy));
    assert(any(strcmp(strategy,{'nw-norm','nw-sign','cw-norm', ...
                                'cw-sign','cw-gemm','fp64','nw-local-sign'})), 'Unknown strategy.');
    fp64 = strcmp(strategy,'fp64');
    local = strcmp(strategy,'nw-local-sign');
    nw = strcmp(strategy(1:2),'nw');
    tau = strategy(4:end);
    if local, tau = 'signed'; end
    if fp64, tau = 'fp64'; end
    if strcmp(tau,'sign'), tau = 'signed'; end
    if nw, accuracy = 'normwise'; else, accuracy = 'componentwise'; end

    [m,n] = size(A);
    assert(isreal(A) && m >= n && n > 0 && nb >= 1 && nb == fix(nb));
    L = eye(m,n); U = double(A); p = 1:m;
    if nw && ~local
        dL = zeros(m,1); dU = zeros(1,n); % Algorithm 2
    elseif ~nw && ~fp64
        G = zeros(m,n);                  % Algorithm 3
    end
    info = struct([]);

    for j = 1:nb:n
        J = j:min(j+nb-1,n);
        I = j:m;
        R = J(end)+1:m;
        K = J(end)+1:n;
        b = numel(J);
        i = (j-1)/nb+1;

        % Panel factorization and partial pivoting (GETRF, LASWP).
        [Lj,Uj,pj] = lu(U(I,J),'vector');
        U(I,:) = U(I(pj),:);
        L(I,1:j-1) = L(I(pj),1:j-1);
        p(I) = p(I(pj));
        if nw && ~local
            dL(I) = dL(I(pj));           % Permute L row-norm history.
        elseif ~nw && ~fp64
            G(I,:) = G(I(pj),:);         % Permute componentwise history.
        end
        L(I,J) = Lj;
        U(J,J) = Uj;
        U(R,J) = 0;
        if isempty(K), break; end

        % Triangular solve (TRSM).
        U(J,K) = Lj(1:b,:)\U(J,K);
        X = L(R,J); Y = U(J,K);
        opt.low = []; extraAbs = 0; modelOK = true;
        rowPrefix = NaN; colPrefix = NaN; historyFactor = 1;

        % Construct the LU-aware accuracy reference.
        if fp64 || local                 % Baselines: no LU history
            S = [];
        elseif nw                        % Algorithm 2, (54)-(55)
            dL(R) = dL(R) + sum(X.^2,2);
            dU(K) = dU(K) + sum(Y.^2,1);
            rowPrefix = sqrt(dL(R)); colPrefix = sqrt(dU(K));
            S = struct('rowNorms',rowPrefix,'colNorms',colPrefix);
            if isfield(opt,'checkNormwisePrefix') && opt.checkNormwisePrefix
                r = sqrt(sum(L(R,1:J(end)).^2,2));
                t = sqrt(sum(U(1:J(end),K).^2,1));
                assert(all(abs(rowPrefix-r)<=2e-12*max(r,realmin)));
                assert(all(abs(colPrefix-t)<=2e-12*max(t,realmin)));
            end
        else                             % Algorithm 3, (62)-(63)
            S = G(R,K);
            if i == 1 || strcmp(tau,'gemm')
                [h,g] = ozaki2_row_col_scales(X,Y);
                [H,aux] = ozaki2_auxiliary_bound(X,Y,h,g,'gemm');
                S = S + H;
                extraAbs = 1;
                modelOK = aux.relativeModelOK;
                historyFactor = aux.inputUpperFactor;
                if strcmp(tau,'gemm'), opt.low = aux; end
            end
        end

        % Parameter selection (41)-(42) and Ozaki-II trailing update.
        if fp64
            C = X*Y;
            st = struct('accuracy','fp64','crt','fp64','MA',NaN,'MB',NaN, ...
                'N',0,'fallback',false,'reason','','log2T',NaN, ...
                'epsilonQ',NaN,'maxAccuracyRatio',NaN,'extraLowGEMMs',0, ...
                'SminPositive',NaN,'relativeModelOK',true);
        else
            [C,st] = ozaki2_lu_gemm(X,Y,accuracy,tau,S,opt);
        end
        U(R,K) = U(R,K) - C;

        % Update the componentwise history, (64).
        if ~nw && ~fp64
            if i == 1 || strcmp(tau,'gemm')
                G(R,K) = S;
            else
                G(R,K) = G(R,K) + abs(C);
            end
        end

        % Count only GEMMs associated with trailing updates.
        st.iteration = i;
        st.m = size(X,1); st.n = size(Y,2); st.k = b;
        st.prefixRowMin = min_positive(rowPrefix);
        st.prefixColMin = min_positive(colPrefix);
        st.relativeModelOK = modelOK && st.relativeModelOK;
        st.historyInputUpperFactor = historyFactor;
        st.extraAbsGEMMs = extraAbs + strcmp(tau,'gemm')*st.extraLowGEMMs;
        st.extraSignedGEMMs = strcmp(tau,'signed')*st.extraLowGEMMs;
        st.extraLowGEMMs = st.extraAbsGEMMs + st.extraSignedGEMMs;
        st.totalGEMMs = st.N + st.extraLowGEMMs + double(st.fallback) + double(fp64);
        if st.fallback && opt.printFallback
            warning('block_lu_ozaki2:fallback','Update %d: %s',i,st.reason);
        end
        if isempty(info), info = st; else, info(i) = st; end
    end
    U = U(1:n,:);
end

function v = min_positive(x)
    x = x(x>0); v = NaN;
    if ~isempty(x), v = min(x); end
end
