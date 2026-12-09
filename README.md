# Adaptive Ozaki-II block LU factorization

This MATLAB package implements Algorithms 2 and 3 of the following paper, with partial pivoting:

**Erin Carson and Yuxin Ma (2026).** *Adaptive accuracy-driven parameter selection for the Ozaki-II scheme and its application to block LU factorization.* [arXiv:2612.11504v1](https://arxiv.org/html/2612.11504v1).

Algorithm 2 targets normwise backward stability, while Algorithm 3 targets componentwise backward stability. Both adapt the accuracy of the Ozaki-II matrix products in the trailing updates using previously computed LU factors. The parameter-selection procedure follows Section 3 of the paper. Panel factorizations, triangular solves, and trailing subtractions are performed in FP64. The auxiliary GEMMs use simulated FP16 inputs and FP32 accumulation, and the modular integer GEMMs are simulated in FP64. No GPU or Tensor Core hardware is required; the code is intended for numerical experiments, not performance benchmarking.

## 1. Code structure

| File | Description |
| --- | --- |
| `block_lu_ozaki2.m` | Main block LU factorization routine with partial pivoting. Implements Algorithms 2 and 3, maintains the accuracy references, and records the parameters and GEMM counts for each trailing update. |
| `ozaki2_lu_gemm.m` | Adaptive Ozaki-II matrix multiplication. Computes the scalar accuracy constraint, evaluates the selected CRT bound, solves the one-dimensional parameter-selection problem for `MA`, `MB`, and `N`, and computes the quantized matrix product. |
| `ozaki2_row_col_scales.m` | Computes the power-of-two row and column scaling factors and identifies zero rows and columns. |
| `ozaki2_auxiliary_bound.m` | Evaluates a signed or nonnegative auxiliary low-precision GEMM and constructs its CRT upper bound. The nonnegative product can also be reused in the componentwise LU reference. |
| `sim_half_single_gemm.m` | Simulates matrix multiplication with FP16 input conversion, exact products in FP32, and FP32 accumulation. Returns the product and an error estimate. |
| `sim_modular_integer_gemm.m` | Simulates the modular integer GEMMs, reconstructs the signed integer product using the Chinese remainder theorem (CRT) with multiword integer arithmetic, and converts the result to FP64. |
| `sim_nonnegative_half_gemm_bounds.m` | Computes lower and upper bounds for nonnegative low-precision matrix products. Used in the helper tests, rather than in the main LU history update. |
| `make_ozaki2_lu_test_matrices.m` | Generates the test matrices using MATLAB's `gallery('randsvd',n,kappa,mode)` with a fixed random seed. |
| `test_block_lu_ozaki2_pp.m` | Main experimental driver. Runs the five adaptive strategies and the two baselines, computes backward errors and GEMM counts, and optionally saves the results and generates the figures. |
| `plot_ozaki2_lu_30.m` | Generates the three-panel figure of normwise and componentwise backward errors and total GEMM counts for the test matrices (Figure 1). |
| `plot_ozaki2_lu_iter_gemms.m` | Generates the ten-panel figure of GEMM counts per trailing update for two condition numbers and five modes (Figure 2). |
| `test_ozaki2_lu_helpers.m` | Runs small sanity checks of the low-precision GEMM, CRT reconstruction, parameter selection, and LU updates. |
| `test_ozaki2_baselines.m` | Runs a small end-to-end regression test of the seven strategies, their auxiliary GEMM counts, and the local versus LU-aware accuracy references. |

The `previous_results/` directory contains archived MAT/CSV data and PDF figures from the earlier scalar-panel implementation. These files are retained for comparison only and are not used in the new experiments.

### Available strategies

The main function accepts the following strategy names, corresponding to the five methods in Table 2 of the paper and two additional baselines.

| Strategy | Accuracy reference | CRT strategy |
| --- | --- | --- |
| `NW-norm` | Normwise LU history (Algorithm 2) | `norm` |
| `NW-sign` | Normwise LU history (Algorithm 2) | `signed` |
| `CW-norm` | Componentwise history, inexpensive update (Algorithm 3) | `norm` |
| `CW-sign` | Componentwise history, inexpensive update (Algorithm 3) | `signed` |
| `CW-gemm` | Componentwise history with nonnegative GEMM (Algorithm 3) | `gemm` |
| `FP64` | Conventional FP64 block LU | Not applicable |
| `NW-local-sign` | Normwise reference from the current product only, without LU history | `signed` |

## 2. Run the full experiments and generate the figures

Open MATLAB and change to the directory containing the `.m` files. Use a MATLAB version supporting `exportgraphics` (R2020a or later) to save the figures.

To run the current experimental configuration, execute:

```matlab
[T,traces] = test_block_lu_ozaki2_pp(struct( ...
    'full',true, ...
    'saveFiles',true, ...
    'makePlots',true));
```

The default configuration for the full experiment is:

| Parameter | Value |
| --- | --- |
| Matrix size `n` | 256 |
| Block size `nb` | 32 |
| Condition numbers | `10.^(2:2:12)` |
| Singular value distributions | `1:5` |
| Random seed | `20261202` |
| Quantization tolerance `epsilonQ` | `nb*2^-53` |
| Minimum and maximum bit counts | 1 and 120 |
| Maximum number of moduli | 49 |
| `simulateCRT` | `true` |

This produces 30 test matrices and seven trailing updates per factorization. `T` contains the backward errors, total counts, selected parameters, and diagnostic information; `traces` contains the detailed results of each trailing update for every matrix and strategy.

The following files are saved in the current directory:

- `ozaki2_lu_simple_three_panels.pdf`: Figure 1-style plot of the normwise and componentwise backward errors and the total GEMM counts for all 30 matrices.
- `ozaki2_lu_simple_iter_gemm_counts.pdf`: Figure 2-style plot of GEMM counts versus block iteration for condition numbers `1e4` and `1e10`, with modes 1–5.
- PNG and editable MATLAB FIG versions of both figures.
- `ozaki2_lu_simple_results.mat` and `ozaki2_lu_simple_results.csv`: numerical results.

The FP64 baseline appears only in the backward-error panels, and NW-local-sign appears only in the GEMM count panels. A reused auxiliary GEMM is counted once. Panel factorizations and triangular solves are excluded from the counts. Any FP64 fallback is counted separately and included in the plotted total. Inspect the `Fallbacks` and `RelativeModelFailures` columns before interpreting the results.

### Settings in arXiv v1

Section 5 of arXiv v1 uses the prescribed accuracy `epsilon = n*u`, with `u = 2^-53` and `epsilonQ = (epsilon-u)/(1+u)`, whereas the current package defaults to the tighter quantization tolerance `epsilonQ = nb*u`. To use the tolerance and matrix parameters of arXiv v1, run:

```matlab
u = 2^-53;
[T,traces] = test_block_lu_ozaki2_pp(struct( ...
    'full',true,'n',256,'nb',32, ...
    'epsilon',256*u, ...
    'saveFiles',true,'makePlots',true, ...
    'plotPrefix','ozaki2_lu_v1_settings'));
```

An explicitly supplied `epsilonQ` takes precedence over `epsilon`. For the alternative convention `epsilon = nb*u`, pass `'epsilon',32*u` instead. The current implementation also adds the two baseline curves and uses MATLAB's `lu` for the panel factorizations. Consequently, the generated figures follow the experiments in the paper but are not necessarily identical to the originally published figures or data.

### Regenerate the figures without rerunning LU

Once the full experiment has been run, the saved results can be plotted again:

```matlab
load('ozaki2_lu_simple_results.mat','T','traces','opt');
opt.saveFiles = true;
plot_ozaki2_lu_30(T,opt);
plot_ozaki2_lu_iter_gemms(T,traces,opt);
```

## 3. Individual tests

### Test a single matrix and a single strategy

The main routine can be called independently of the experimental driver:

```matlab
rng(20261202,'twister');
n = 256;
nb = 32;
A = gallery('randsvd',n,1e10,3);
strategy = 'CW-norm';

opt = struct('epsilonQ',nb*2^-53, ...
             'minBits',1,'maxBits',120, ...
             'maxModuli',49,'simulateCRT',true);
[L,U,p,info] = block_lu_ozaki2(A,nb,strategy,opt);

% Backward errors (A(p,:) approximates L*U).
R = abs(A(p,:)-L*U);
Dnw = vecnorm(L,2,2)*vecnorm(U,2,1);
Dcw = abs(L)*abs(U);
Enw = R./Dnw;
Ecw = R./Dcw;
Enw(R==0 & Dnw==0) = 0;
Ecw(R==0 & Dcw==0) = 0;
normBE = max(Enw(:));
compBE = max(Ecw(:));

% Parameters and GEMM counts for each trailing update.
MA = [info.MA];
MB = [info.MB];
N = [info.N];
auxGEMMs = [info.extraLowGEMMs];
totalGEMMs = [info.totalGEMMs];

fprintf('Normwise backward error: %.3e\n',normBE);
fprintf('Componentwise backward error: %.3e\n',compBE);
fprintf('Total GEMMs: %d\n',sum(totalGEMMs));
```

Change `strategy` to any of the names listed in Section 1. The input may be a real `m`-by-`n` matrix with `m >= n`; `p` is the row permutation vector, so `A(p,:)` is approximately `L*U`. The struct array `info` records selected bit counts, modulus counts, auxiliary GEMMs, and fallback diagnostics.

### Compare all strategies on one test matrix

```matlab
[T,traces] = test_block_lu_ozaki2_pp(struct( ...
    'full',false,'n',256,'nb',32, ...
    'conditions',1e10,'modes',3, ...
    'makePlots',false,'saveFiles',false));
disp(T(:,{'Strategy','NormBE','CompBE','TotalN', ...
    'LowPrecisionGEMMs','TotalGEMMs','Fallbacks'}));
```

### Test the implementation

Before running the full experiment, the following small regression tests can be used:

```matlab
test_ozaki2_lu_helpers
test_ozaki2_baselines
```

Keep `simulateCRT=true` for numerical experiments. Setting it to `false` bypasses CRT reconstruction and is intended only for structural debugging. The bounds in the simulator are evaluated in FP64, rather than with formally directed rounding. If no admissible parameters are found, the implementation reports the reason and uses an FP64 GEMM as a fallback.
