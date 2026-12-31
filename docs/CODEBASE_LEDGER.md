# Codebase ledger

## 2026-12-31 · v2

Baseline `c5c6ec8` implemented Gaussian augmentation, conditional models, reference switching, scalar and joint pooling. The old performance comparison used deterministic arithmetic inputs, serial Clang, NumPy and a different host. It could not assess a real missing-data workflow.

| Area | Finding and current contract |
|---|---|
| `crates/multimp-core/src/input.rs` | Manual comma splitting excluded quoted names and headers. CSV now reuses a record buffer. Both readers project named numeric columns, validate tokens and use NaN for missing cells. JSON materializes the record array. |
| `regression.rs` | Scaled thin SVD exposes effective rank, leverage and residual df. Classical, HC0–HC3, CRV1–CRV3, Bartlett HAC and seeded pairs bootstrap return full covariance matrices. Cluster adjustment diagonalizes a rank-sized matrix. Singular leverage and bootstrap rank loss are errors. |
| `chained.rs` | The nonpivoted QR rejected aliased predictors. Regression and type-1 PMM now draw in the SVD subspace. Static predictors reuse fitted scores and recipient projections. Random nearest ranks include all tied donors at the selected distance. Changing predictors still require refits. Logistic uses a regularized Laplace fit. LDA draws class weights, means and a common covariance. |
| `normal.rs`, `lib.rs` | Grouped conditional Gaussian draws and Bartlett inverse-Wishart updates. Screening catches constant columns and pairs with fewer than two joint observations. One hybrid Gaussian is cached per switch time per model pair. Classical scalar split R-hat supports multi-chain diagnostics. |
| `pool.rs` | Scalar pooling re-centers estimates around the first draw to avoid false between variance for repeated decimals. Batched pooling uses four reduction lanes. Rolling analysis re-centers every 256 windows, partitions whole series across scoped workers and uses stack arrays per window. `pool_ols` checks for a common width and full rank. Joint Wald uses arbitrary linear contrasts. |
| `crates/multimp-cli/src/` | CSV stdin, named CSV/JSON files, pooling, joint tests, OLS and chained or Gaussian imputations. `sensitivity.rs` fits two arms and reports a final-visit contrast for every control/active delta pair under J2R, CR or CIR. |
| `data/`, `benchmarks/`, `src/bin/kernel.rs` | The [manifest](../data/MANIFEST.md) pins four public extracts. The [snapshot](../benchmarks/results.json) stores hashes, versions, raw samples, medians, numerical errors and empirical results. Python also checks that held-out PMM values are donors and observed outcomes remain intact. |
| `scripts/verify.sh` | Local only. Rejects hosted workflows and tracked runner files. Checks formatting, Clippy, locked release tests and builds, hashes and dimensions, references, and README tables. Normal runs write under target. The explicit `--record` mode updates the snapshot and tables. |

### Evidence and limits

- The eight baseline integration tests cover posterior moments, support, intermittent missingness and switching boundaries, pooled tails, invalid inputs and noncumulative shifts. Six additional core tests cover input projections, aliases, tied donor frequencies, robust covariance failures, bootstrap determinism, split R-hat, direct versus parallel windows and Fed imputation followed by HAC pooling. A CLI test checks that all three switching methods shift the contrast by exactly the missing fraction times delta within numerical tolerance.
- The independent CMS fit compares estimates and covariance diagonals to statsmodels and observation-space CRV2/3 calculations. NumPy and SciPy check scalar pooling, small-sample df, FMI, tails and correlated joint tests. The absolute tolerance is 1e−10. Bootstrap resamples are tested within Rust.
- The panel comparison times completed-data estimation and pooling. All engines share one set of PMM draws. Validation covers every cell and compensated column sums. Repeated measurements can change the order of native timings. No stochastic parity with SAS or other imputation engines has been established.
- The algorithm checks cannot establish posterior propriety, ignorability of missingness, validity of extrapolating earlier Fed quarters, trial estimand choice or survey design validity. See the [README](../README.md) for analysis assumptions.
