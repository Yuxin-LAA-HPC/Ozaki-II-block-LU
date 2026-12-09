function [T, traces] = test_block_lu_ozaki2_pp(opt)
%TEST_BLOCK_LU_OZAKI2_PP  Compare 5 adaptive strategies + FP64 and local Ozaki-II baselines.
%
% Quick demo (n=256, one Carson--Ma-style test matrix):
%   [T,traces]=test_block_lu_ozaki2_pp();
%
% Full 30-matrix experiment (n=256, block size 32):
%   [T,traces]=test_block_lu_ozaki2_pp(struct('full',true));
%
% Fast structural debugging WITHOUT real CRT (do NOT use for accuracy claims):
%   [T,traces]=test_block_lu_ozaki2_pp( ...
%                struct('full',false,'simulateCRT',false));
%
% Strategies:
%   FP64    : ordinary block LU, reference.
%   NW-norm : normwise scalar, CRT norm.
%   NW-sign : normwise scalar, CRT auxiliary signed FP16/FP32.
%   NW-local-sign : current-panel norms only, same signed CRT strategy.
%   CW-norm : componentwise history S, CRT norm.
%   CW-gemm : componentwise history + current low |A||B|, CRT gemm.
%   CW-sign : componentwise cheap history (same rule as CW-norm), CRT signed.
%
% N=0 in a FALLBACK means double-precision GEMM, not a free update.
% 'totalModularWork' is sum N*m_i*n_i*k (a cost proxy, not timing).
% Results written to CSV only if opt.saveFiles=true.
% If opt.makePlots=true, make ONE figure with three stacked panels:
% normwise error / componentwise error / total matrix multiplication count.
% Plot the saved table without rerunning LU via plot_ozaki2_lu_30(T,opt).
    if nargin<1||isempty(opt),opt=struct();end
    if ~isfield(opt,'full'),opt.full=false;end
    if ~isfield(opt,'n'),opt.n=256;end
    if ~isfield(opt,'nb'),opt.nb=32;end
    % Default experiment: prescribe the quantization tolerance directly.
    % Explicit epsilonQ takes precedence; explicit epsilon retains the old rule.
    if ~isfield(opt,'epsilonQ') || isempty(opt.epsilonQ)
        if ~isfield(opt,'epsilon') || isempty(opt.epsilon)
            opt.epsilonQ=opt.nb*2^-53;
        else
            opt.epsilonQ=(opt.epsilon-2^-53)/(1+2^-53);
        end
    end
    assert(isscalar(opt.epsilonQ) && isfinite(opt.epsilonQ) && opt.epsilonQ>0, ...
        'epsilonQ must be a positive finite scalar.');
    if ~isfield(opt,'maxBits'),opt.maxBits=120;end
    if ~isfield(opt,'minBits'),opt.minBits=1;end
    if ~isfield(opt,'maxModuli'),opt.maxModuli=49;end
    if ~isfield(opt,'simulateCRT'),opt.simulateCRT=true;end
    if ~isfield(opt,'saveFiles'),opt.saveFiles=false;end
    if ~isfield(opt,'verbose'),opt.verbose=true;end
    if ~isfield(opt,'seed'),opt.seed=20261202;end
    if ~isfield(opt,'printFallback'),opt.printFallback=true;end
    if ~isfield(opt,'makePlots')
        opt.makePlots = opt.full;
    end
    if ~isfield(opt,'plotPrefix')
        opt.plotPrefix = 'ozaki2_lu_simple';
    end
    if ~isfield(opt,'checkNormwisePrefix')
        opt.checkNormwisePrefix = false;
    end
    if ~isfield(opt,'conditions')
        if opt.full,opt.conditions=10.^(2:2:12);
        else,opt.conditions=1e4;end
    end
    if ~isfield(opt,'modes')
        if opt.full,opt.modes=1:5;
        else,opt.modes=1;end
    end

    if opt.verbose
        fprintf('Quantization tolerance: epsilonQ = %.17g (%.6g u)\n', ...
            opt.epsilonQ,opt.epsilonQ/2^-53);
    end
    [As,meta]=make_ozaki2_lu_test_matrices(opt);
    names={'FP64','NW-norm','NW-sign','CW-norm','CW-sign','CW-gemm','NW-local-sign'};
    % Internal option for updating saved results without rerunning other methods.
    if isfield(opt,'onlyLocalBaseline') && opt.onlyLocalBaseline
        names=names(end);
        opt.makePlots=false; opt.saveFiles=false;
    end
    nc=numel(As);ns=numel(names);nr=nc*ns;
    TestID=zeros(nr,1);Kappa=zeros(nr,1);Mode=zeros(nr,1);
    Strategy=cell(nr,1);NormBE=zeros(nr,1);CompBE=zeros(nr,1);
    TotalN=zeros(nr,1);Fallbacks=zeros(nr,1);
    LowPrecisionGEMMs=zeros(nr,1);TotalModularWork=zeros(nr,1);
    AbsGEMMs=zeros(nr,1);SignedGEMMs=zeros(nr,1);RelativeModelFailures=zeros(nr,1);
    EpsilonQ=nan(nr,1);
    TotalGEMMs=zeros(nr,1);Ntrace=cell(nr,1);M_Atrace=cell(nr,1);M_Btrace=cell(nr,1);
    FallbackDetails=cell(nr,1);
    traces=cell(nc,ns);
    row=0;
    for it=1:nc
        A=As{it};
        if opt.verbose
            fprintf('\nTest %d/%d: n=%d, nb=%d, kappa=%.1e, mode=%d\n', ...
                it,nc,size(A,1),opt.nb,meta.Kappa(it),meta.Mode(it));
        end
        for is=1:ns
            [L,U,p,d]=block_lu_ozaki2(A,opt.nb,names{is},opt);
            traces{it,is}=d;
            if ~strcmp(names{is},'FP64')
                assert(all([d.epsilonQ]==opt.epsilonQ), ...
                    'Unexpected quantization tolerance in trailing updates.');
            end
            R=A(p,:)-L*U;
            % Row/column-normwise backward error, as stated in the paper:
            % max_{r,t} |(P*A-L*U)_{rt}| / (norm(L(r,:),2)*norm(U(:,t),2)).
            rowL2=sqrt(sum(abs(L).^2,2));
            colU2=sqrt(sum(abs(U).^2,1));
            denomNW=rowL2*colU2;
            scaledNW=local_error_ratio(R,denomNW);
            normBE=max(scaledNW(:));
            % Componentwise backward error relative to |L||U|.
            denom=abs(L)*abs(U);
            v=local_error_ratio(R,denom);
            compBE=max(v(:));
            row=row+1;
            TestID(row)=it;Kappa(row)=meta.Kappa(it);Mode(row)=meta.Mode(it);
            Strategy{row}=names{is};NormBE(row)=normBE;CompBE(row)=compBE;
            TotalN(row)=sum([d.N]);
            Fallbacks(row)=sum([d.fallback]);
            LowPrecisionGEMMs(row)=sum([d.extraLowGEMMs]);
            AbsGEMMs(row)=sum([d.extraAbsGEMMs]);
            SignedGEMMs(row)=sum([d.extraSignedGEMMs]);
            RelativeModelFailures(row)=sum(~[d.relativeModelOK]);
            if ~isempty(d),EpsilonQ(row)=d(1).epsilonQ;end
            TotalGEMMs(row)=sum([d.totalGEMMs]);
            TotalModularWork(row)=sum([d.N].*[d.m].*[d.n].*[d.k]);
            Ntrace{row}=[d.N];M_Atrace{row}=[d.MA];M_Btrace{row}=[d.MB];
            fallbackIdx=find([d.fallback]);
            if isempty(fallbackIdx)
                FallbackDetails{row}='';
            else
                detail=cell(1,numel(fallbackIdx));
                for jf=1:numel(fallbackIdx)
                    q=d(fallbackIdx(jf));
                    detail{jf}=sprintf('update %d: %s',q.iteration,q.reason);
                end
                FallbackDetails{row}=strjoin(detail,' | ');
            end
            if opt.verbose
                fprintf('  %-14s  N=%4d  extra-half=%2d  fallback=%d  ', ...
                    names{is},TotalN(row),LowPrecisionGEMMs(row),Fallbacks(row));
                fprintf('normBE=%9.2e  compBE=%9.2e\n',normBE,compBE);
            end
        end
    end
    T=table(TestID,Kappa,Mode,Strategy,NormBE,CompBE,TotalN, ...
        Fallbacks,LowPrecisionGEMMs,TotalGEMMs,TotalModularWork, ...
        Ntrace,M_Atrace,M_Btrace,FallbackDetails,AbsGEMMs,SignedGEMMs,RelativeModelFailures,EpsilonQ);
    if opt.saveFiles
        writetable(T,[opt.plotPrefix '_results.csv']);
        save([opt.plotPrefix '_results.mat'],'T','traces','opt','-v7.3');
    end
    if opt.makePlots
        plot_ozaki2_lu_30(T,opt);
        if all(ismember([1e4 1e10],opt.conditions)) && all(ismember(1:5,opt.modes))
            plot_ozaki2_lu_iter_gemms(T,traces,opt);
        end
    end
end


function ratio=local_error_ratio(R,D)
    ratio=zeros(size(D)); nz=D>0;
    ratio(nz)=abs(R(nz))./D(nz);
    ratio(~nz & R~=0)=Inf;
end
