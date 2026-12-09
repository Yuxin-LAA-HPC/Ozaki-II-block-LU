function test_ozaki2_baselines()
% Small end-to-end regression, using the original CRT simulator.
    opt=struct('full',false,'n',16,'nb',4,'conditions',1e4,'modes',1, ...
        'simulateCRT',true,'makePlots',false,'saveFiles',false,'verbose',false, ...
        'checkNormwisePrefix',true,'checkUpdateBounds',true);
    [T,traces]=test_block_lu_ozaki2_pp(opt);
    names=T.Strategy;
    expected={'FP64';'NW-norm';'NW-sign';'CW-norm';'CW-sign';'CW-gemm';'NW-local-sign'};
    assert(isequal(names,expected),'Unexpected strategy names: %s',strjoin(names,', '));
    assert(isequal(size(traces),[1,7]));
    fp=find(strcmp(names,'FP64')); local=find(strcmp(names,'NW-local-sign'));
    adapt=find(strcmp(names,'NW-sign'));
    a=traces{1,adapt}; b=traces{1,local};
    assert(numel(a)==3 && numel(b)==3);
    assert(all(isnan([b.prefixRowMin])) && all(isnan([b.prefixColMin])), ...
        'Local baseline must not accumulate prefix norms.');
    assert(isequaln([a(1).MA,a(1).MB,a(1).N],[b(1).MA,b(1).MB,b(1).N]), ...
        'First update must use the same local/prefix norm reference.');
    assert(T.TotalN(fp)==0 && T.TotalGEMMs(fp)==3);
    assert(all(T.EpsilonQ(~strcmp(names,'FP64'))==opt.nb*2^-53), ...
        'Default epsilonQ must equal nb*u.');
    assert(isnan(T.EpsilonQ(fp))); 
    assert(all([b.extraAbsGEMMs]==0) && all([b.extraSignedGEMMs]==1));
    assert(T.TotalGEMMs(local)==sum([b.N])+sum([b.extraLowGEMMs])+sum([b.fallback]));
    assert(all(isfinite(T.NormBE)) && all(isfinite(T.CompBE)));
    fprintf('Baseline routing and GEMM counting checks passed.\n');
end
