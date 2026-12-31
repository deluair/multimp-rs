# Codebase ledger

## 2026-12-30, initial verification (America/New_York)

| Module | Contract |
|---|---|
| `multimp-core/src/normal.rs` | Bartlett inverse-Wishart draws, normal data augmentation, missing-pattern factorization and arm-specific reference switching. Columns are chronological visits for sensitivity analysis. |
| `multimp-core/src/chained.rs` | Fixed original missing masks, column-order updates, QR regression, donor matching, logistic and discriminant draws. |
| `multimp-core/src/pool.rs` | Contiguous blocks per estimand, scalar df and FMI, pooled covariance contrasts and arm-specific endpoint shifts. Inputs are variances or covariances. |
| `multimp-cli/src/main.rs` | Headerless numeric CSV. The first output column of completed data identifies the draw. |
| `multimp-cli/src/bin/kernel.rs`, `benchmarks/` | Independent clocks for Rust, Clang and NumPy. SciPy verifies inferential quantities. |

## VERIFIED locally

`scripts/verify.sh` exited 0 with formatting, Clippy, release build, eight release integration tests, parity checks and the workflow prohibition. [Measured results](../benchmarks/results.json) record UTC, toolchain, samples and checksums.

- Fixed seeds reproduce FCS output. Observed cells survive imputation. PMM and categorical draws remain on observed support.
- Tests check univariate predictive moments, the inverse-Wishart mean, conditional means and variances for J2R, CR and CIR, intermittent gaps, controls and boundary switches.
- Grid shifts respect arm and mask and cannot accumulate across grid cells. Invalid variance inputs and singular contrasts are rejected.
- The four batched sums match exactly. SciPy agrees on adjusted df, FMI, scalar p-value, joint statistic and joint p-value at relative tolerance 1e−12.
- Resolved a loss of precision in the t tail when between-imputation variance approaches zero. Separate CLI comparisons cover zero and near-zero variance at relative tolerance 1e−10.

## Boundaries

The reference model is a dense arm-level Gaussian. Pre-event gaps use pre-event data. The analyst owns model identification, convergence assessment, intercurrent-event definitions and any regulatory validation. The benchmark covers pooling only.
