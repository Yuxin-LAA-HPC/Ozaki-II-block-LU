function [As,meta] = make_ozaki2_lu_test_matrices(opt)
%MAKE_OZAKI2_LU_TEST_MATRICES  Carson--Ma Section 5.2 style test matrices.
% [As,meta]=make_ozaki2_lu_test_matrices(opt)
%   n=256; kappa=10^2,10^4,...,10^12; mode=1,...,5.
% Uses MATLAB gallery('randsvd',n,kappa,mode), with a fixed RNG seed.
% For a quick run use opt.conditions=1e4; opt.modes=1.
    if nargin<1||isempty(opt),opt=struct();end
    if ~isfield(opt,'n'),opt.n=256;end
    if ~isfield(opt,'conditions'),opt.conditions=10.^(2:2:12);end
    if ~isfield(opt,'modes'),opt.modes=1:5;end
    if ~isfield(opt,'seed'),opt.seed=20261202;end
    rng(opt.seed,'twister');
    ncases=numel(opt.conditions)*numel(opt.modes);
    As=cell(ncases,1);
    Kappa=zeros(ncases,1);Mode=zeros(ncases,1);
    t=0;
    for ic=1:numel(opt.conditions)
        for im=1:numel(opt.modes)
            t=t+1;
            Kappa(t)=opt.conditions(ic);
            Mode(t)=opt.modes(im);
            As{t}=gallery('randsvd',opt.n,Kappa(t),Mode(t));
        end
    end
    meta=table((1:ncases).',Kappa,Mode, ...
        'VariableNames',{'TestID','Kappa','Mode'});
end
