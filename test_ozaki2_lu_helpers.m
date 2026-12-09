function test_ozaki2_lu_helpers()
%TEST_OZAKI2_LU_HELPERS  Small sanity checks; run before 256x256 experiments.
    fprintf('Testing signed modular GEMM + CRT...\n');
    p=[256,255,253,251,247,239,233,229,227,223,217,211];
    Q=[10,-21,5; 7,9,-3];
    W=[-8,20;15,4;-9,2];
    [H,details]=sim_modular_integer_gemm(Q,W,p(1:4));
    assert(isequal(H,Q*W),'Small signed CRT reconstruction is wrong.');
    fprintf('  N=%d, signed CRT passed.\n',details.N);
    % Signed half-capacity boundary has representative -P/2, not +P/2.
    [H,~]=sim_modular_integer_gemm(-128,1,256);
    assert(H==-128,'Even-capacity signed CRT tie convention failed.');

    % A larger integer result, still a mathematically exact sum of powers
    % of two.  The 12 moduli together contain enough bits.
    Q=[2^56,-2^54,2^52];
    W=[2^44;2^48;-2^42];
    p=[p,199,197,193,191];
    [H,~]=sim_modular_integer_gemm(Q,W,p);
    expected=2^100-2^102-2^94;
    assert(abs(H-expected)<=eps(expected)*2, ...
        'Large signed CRT reconstruction failed.');

    % Regression: final conversion must round the full exact integer once.
    % The sticky bit after an exact midpoint must round UP, not to the tie.
    [H,~]=sim_modular_integer_gemm([2^50,2^47,1],[2^50;1;1],p);
    assert(H==2^100+2^48,'CRT final conversion lost the sticky bit.');
    [H,~]=sim_modular_integer_gemm(-[2^50,2^47,1],[2^50;1;1],p);
    assert(H==-(2^100+2^48),'Negative CRT final conversion failed.');
    [H,~]=sim_modular_integer_gemm([2^50,2^47],[2^50;1],p);
    assert(H==2^100,'CRT midpoint must round ties to even.');

    % Regression: mixed large/small positive and negative integer inputs.
    % Logical indexing of the large entries previously caused an implicit
    % expansion at R(big)=r.*pow2(shift+1) for nontrivial matrix shapes.
    Qwide=[ 2^83,-2^66,0,7; ...
           -2^91, 2^104,2^55,-9; ...
            13, -2^99,2^72,0];
    [H,~]=sim_modular_integer_gemm(Qwide,eye(4),p);
    assert(isequal(H,Qwide), ...
        'Mixed-size/mixed-sign exact remainder or signed CRT failed.');
    fprintf('  Mixed 3-by-4 large-integer CRT passed.\n');

    fprintf('Testing FP16/FP32 GEMM and its error bound...\n');
    A=[1, 2^-17, -1; 0.1, 2^-26, 4];
    B=[3,-2;2^-13,5;0.4,-1];
    [Z,err]=sim_half_single_gemm(A,B);
    exact=A*B;
    assert(all(abs(Z(:)-exact(:))<=err(:)), ...
        'Low-precision GEMM error bound failed.');

    fprintf('Testing multiplicative nonnegative FP16 GEMM bounds...\n');
    % FP16-subnormal round-UP: a naive 1+k*uHalf divisor is NOT safe.
    An=[1,0.6*2^-24,zeros(1,30)];
    Bn=[0;1;zeros(30,1)];
    [Zlo,Zhi,Z,E,H]=sim_nonnegative_half_gemm_bounds(An,Bn);
    trueS=An*Bn;
    assert(Zlo<=trueS && trueS<=Zhi, ...
        'Nonnegative FP16/FP32 upper/lower bounds failed with subnormals.');
    assert(Z/(1+32*H.uHalf)>trueS, ...
        'Regression case no longer demonstrates unsafe plain factor.');
    assert(Zlo>0,'Positive nonnegative FP16 product lost its lower bound.');
    % FP16 underflow may round a positive factor to zero: upper bound
    % must still cover the true product even though Z=0.
    [aLo,aHi,zSmall]=sim_nonnegative_half_gemm_bounds( ...
        [1,2^-30],[0;1]);
    assert(zSmall==0 && aLo==0 && aHi>=2^-30, ...
        'Input underflow was not covered by the upper certificate.');
    fprintf('  Multiplicative lower bound passed normal/subnormal tests.\n');

    fprintf('Testing blocked GEPP + different CRT methods...\n');
    rng(27);
    A=randn(12);A=A+3*eye(12);
    opt=struct('nb',3,'epsilon',64*2^-53, ...
               'maxBits',90,'simulateCRT',true, ...
               'checkNormwisePrefix',true, ...
               'checkUpdateBounds',true);
    cases={'NW-norm','NW-sign','CW-norm','CW-sign','CW-gemm'};
    expectedAbs=[0,0,1,1,3];expectedSigned=[0,3,0,3,0];
    for i=1:numel(cases)
        [L,U,perm,d]=block_lu_ozaki2(A,opt.nb,cases{i},opt);
        assert(~any([d.fallback]),'Unexpected fallback on dense sanity test.');
        assert(sum([d.extraAbsGEMMs])==expectedAbs(i),'Unexpected nonnegative GEMM count.');
        assert(sum([d.extraSignedGEMMs])==expectedSigned(i),'Unexpected signed GEMM count.');
        assert(sum([d.extraLowGEMMs])==expectedAbs(i)+expectedSigned(i),'Auxiliary counting mismatch.');
        r=norm(A(perm,:)-L*U,'fro')/norm(A,'fro');
        assert(r<1e-8,'GEPP/Ozaki update gave unexpectedly large error.');
        fprintf('  %-13s: residual %.3e, total N %d\n', ...
            cases{i},r,sum([d.N]));
    end
    fprintf('Checking signed cancellation and reuse of the raw nonnegative product...\n');
    X=[1,1];Y=[1;-1];[h,g]=ozaki2_row_col_scales(X,Y);
    [Hraw,aux]=ozaki2_auxiliary_bound(X,Y,h,g,'gemm');
    assert(Hraw==2 && aux.Zub>=2,'The reference must be the raw computed nonnegative product.');
    opt2=struct('epsilonQ',2^-20,'minBits',1,'maxBits',60,'simulateCRT',true);
    [C1,s1]=ozaki2_lu_gemm(X,Y,'normwise','norm',[],opt2);
    [C2,s2]=ozaki2_lu_gemm(X,Y,'normwise','signed',[],opt2);
    assert(C1==0 && C2==0 && ~s1.fallback && ~s2.fallback);
    assert(s2.N<s1.N,'Signed bound did not exploit exact cancellation.');
    opt2.low=aux;
    [~,s3]=ozaki2_lu_gemm(X,Y,'componentwise','gemm',Hraw,opt2);
    assert(s3.extraLowGEMMs==0 && ~s3.fallback,'Cached GEMM not reused.');
    % Check the underflow-safe CRT bound and the reported model failure.
    X=[1,2^-30];Y=[0;1];[h,g]=ozaki2_row_col_scales(X,Y);
    [Hraw,aux]=ozaki2_auxiliary_bound(X,Y,h,g,'gemm');
    assert(Hraw==0 && aux.Zub>=2^-30 && ~aux.relativeModelOK);

    fprintf('Checking standalone GEMM local vs. LU prefix normwise reference...\n');
    X=[0.6,0.2;0.3,-0.5];
    Y=[1,0.1;0.5,-1];
    gopt=struct('epsilon',64*2^-53, 'maxBits',110, ...
                'simulateCRT',false);
    [~,local]=ozaki2_lu_gemm(X,Y,'normwise','norm',[],gopt);
    rowL=sqrt(sum(X.^2,2)); colU=sqrt(sum(Y.^2,1));
    Sprefix=struct('rowNorms',4*rowL, 'colNorms',4*colU);
    [~,prefix]=ozaki2_lu_gemm(X,Y,'normwise','norm',Sprefix,gopt);
    assert(~local.fallback && ~prefix.fallback, ...
        'Unexpected fallback in normwise prefix test.');
    assert(prefix.N<=local.N, ...
        'A larger valid LU prefix reference must not increase N.');
    fprintf('  Local N=%d, prefix N=%d.\n',local.N,prefix.N);

    fprintf('Testing reported fallback reasons...\n');
    fp=struct('epsilon',64*2^-53,'simulateCRT',false);
    [~,fbS]=ozaki2_lu_gemm([1,1],[1;1], ...
        'componentwise','norm',0,fp);
    assert(fbS.fallback && ~isempty(strfind(fbS.reason,'componentwise S')), ...
        'Zero-S fallback reason not reported.'); %#ok<STREMP>
    fp.maxBits=1;
    [~,fbBits]=ozaki2_lu_gemm(1,1,'normwise','norm',[],fp);
    assert(fbBits.fallback && ~isempty(strfind(fbBits.reason,'accuracy condition')), ...
        'Infeasible-bit-count fallback reason not reported.'); %#ok<STREMP>
    fp=struct('epsilon',2^-10,'minBits',20,'maxBits',20, ...
              'moduli',2,'simulateCRT',false);
    [~,fbCRT]=ozaki2_lu_gemm(1,1,'normwise','norm',[],fp);
    assert(fbCRT.fallback && ~isempty(strfind(fbCRT.reason,'CRT capacity')), ...
        'Insufficient-CRT fallback reason not reported.'); %#ok<STREMP>
    fprintf('  Zero S, accuracy infeasibility, and CRT capacity diagnostics passed.\n');

    fprintf('All sanity checks passed.\n');
end
