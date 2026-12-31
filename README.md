# multimp-rs

Multiple imputation, reference-based sensitivity analysis and Rubin pooling in Rust. The core library takes dense numeric matrices with one subject per row and `f64::NAN` for missing cells. The CLI reads headerless numeric CSV from standard input.

## Run

Build with stable Rust and Cargo. Run the local verification suite with Clang, rustfmt, Clippy and uv available.

```sh
cargo build --release --locked
scripts/verify.sh
```

The following examples assume two columns for pooling and three for chained imputation. Replace the example seeds, iteration counts and residual degrees of freedom with analysis-specific values.

```sh
target/release/multimp-cli pool 37 < estimates.csv
target/release/multimp-cli mcmc 50 42 100 10 < visits.csv
target/release/multimp-cli fcs 50 42 20 5 reg,pmm:5,logit < outcomes.csv
target/release/multimp-cli monotone 50 42 reg,lda,reg < ordered.csv
```

For pooling, each row contains an estimate and its **variance**. Omit the residual df argument for large-sample complete-data inference. For imputation, arguments are the number of draws, seed, then burn-in and thinning where applicable. Supply one method per column for FCS and monotone runs. Empty fields and `NA` denote missing cells. Output prepends a one-based imputation index and preserves input row order.

## Library

Add `multimp-core` as a path or Git dependency. This example fits separate arm models and uses fresh random streams for each chain and the subsequent conditional draws.

```rust
use multimp_core::{Matrix, Result, Strategy, posterior, reference_based};

fn jump_to_reference(
    active: &Matrix,
    control: &Matrix,
    cohort: &Matrix,
    switches: &[Option<usize>],
) -> Result<Vec<Matrix>> {
    let a = posterior(active, 50, 100, 10, 41)?;
    let b = posterior(control, 50, 100, 10, 42)?;
    let models: Vec<_> = a.into_iter().zip(b).collect();
    reference_based(cohort, switches, &models, Strategy::JumpToReference, 43)
}
```

Use the same visit order in all three matrices. A control row takes `None`. For active rows, `Some(k)` counts pre-event visits, including any missing ones. Use the column count for an active participant who never switches.

## Methods

- **Joint normal MCMC.** With centered cross-product S and n rows, draw Σ from IW(S, n−1), then μ from N(x̄, Σ/n). This uses the prior proportional to |Σ|^−((p+1)/2). Reorder observed coordinates first and reuse a Cholesky factor across rows sharing a mask. `mcmc` retains completed matrices and `posterior` retains parameter draws.
- **Chained equations.** FCS cycles through all columns using the other columns as predictors. Monotone mode checks for a missing suffix in every row and uses preceding columns only. Gaussian regression uses QR and a scaled inverse-χ² variance draw. [Type-1 PMM](https://amices.org/mice/reference/mice.impute.pmm.html) matches observed fitted scores to drawn recipient scores and samples uniformly among k nearest donors. Binary logistic regression uses a Laplace approximation with independent N(0, 100) coefficient priors, including the intercept. Discriminant imputation draws a common covariance, class means and Dirichlet class weights with unit prior concentrations.
- **Reference-based MNAR.** For history h, the post-event conditional mean is μpost + Bᵣ(h − μpre), with the reference regression Bᵣ and reference residual covariance. CR uses reference means throughout. J2R uses the active history mean and reference post-event mean. CIR adds the active minus reference mean difference at the last pre-event visit to every reference post-event mean. With no history all three use the reference model. Intermittent pre-event gaps are drawn first under active MAR using pre-event information. Observed post-event values are retained. See [Wolbers et al.](https://doi.org/10.1002/pst.2234) for the reference-based assumptions.
- **Tipping points.** Pass a sequence of `[control_delta, active_delta]` pairs to `tipping_grid`. Each cell starts from the same imputations, shifts only originally missing values in the selected endpoint, calls the supplied analysis for an estimate and variance, and returns a pooled result in input order. The analyst specifies the decision threshold.
- **Pooling.** For m imputations, U is the mean within-imputation variance, B the sample variance of estimates and T = U + (1 + 1/m)B. Write λ = (T − U)/T. With complete-data df d, [Barnard–Rubin](https://doi.org/10.1093/biomet/86.4.948) gives 1/ν = λ²/(m−1) + (d+3)/[d(d+1)(1−λ)]. Omit the second term when d is unavailable. FMI = λ + 2(1−λ)/(ν+3). `pool` tests a zero null with a two-sided t tail. `wald` uses the matrix analogue of T and compares (Hq̄−c)ᵀ(HTHᵀ)⁻¹(Hq̄−c) to χ² with one degree of freedom per independent contrast.

## Measured pooling throughput

[Same-host results and raw samples](benchmarks/results.json) on Apple M5 Max. Each in-process call pools 32,768 estimands with 64 imputations each. Three warmups precede nine timed calls per implementation. The benchmark uses deterministic arithmetic inputs, excludes startup and input generation, and checks exact sums of all four moment outputs.

| Implementation | Median ms | Time / Rust |
|---|---:|---:|
| Rust release | 0.763 | 1.00× |
| Clang -O3 | 1.390 | 1.82× |
| Python / NumPy | 2.917 | 3.82× |

Only the batched moment calculation is timed. SciPy independently checks inference outside the timer. These measurements do not establish imputation speed or clinical equivalence.

## Scope

The library exposes reference-based draws, tipping grids and joint tests directly. The CSV interface covers scalar pooling and imputation. The allocation-free batch kernel writes into caller storage. Model fits allocate work matrices and completed datasets reside in memory. Categorical predictors need explicit encoding. Use full-rank designs and identifiable covariance models, check convergence and assess sensitivity to priors, scaling and chain length. The software does not diagnose posterior propriety or chain mixing.

The joint Wald test is asymptotic. Scalar inference uses a second-order normal approximation for t tails at ν ≥ 10⁶. For survey implicates, supply design-based within-imputation variances. The library does not fit survey designs or select an estimand. No SAS equivalence or regulatory qualification has been established.

MIT licensed.
