# multimp-rs

Multiple imputation and pooled inference for dense numeric data in Rust. The library and CLI cover joint normal data augmentation, chained equations (FCS/MICE), monotone imputation, reference-based sensitivity analysis and Rubin pooling.

## Run on the included data

```sh
cargo build --release --locked --bins
mi=target/release/multimp-cli
fed=data/fed_chgdel_quarterly.csv
$mi fcs 20 42 10 2 reg,reg,pmm:5 --csv "$fed" chg_total,del_total,del_cre > target/draws.csv
$mi mcmc 20 42 100 5 --csv "$fed" chg_total,del_total,del_cre > target/normal.csv
$mi monotone 20 42 reg,reg,reg --csv "$fed" chg_total,del_total,del_cre > target/ordered.csv
$mi ols crv2 --csv data/cms_hcris_fy2024_sth.csv alos,rural,teaching,cluster_id
printf '[{"q":1.2,"u":0.1},{"q":1.4,"u":0.12}]' > target/estimates.json
$mi pool 37 --json target/estimates.json q,u
```

Select numeric columns in analysis order. CSV files have a header and support quoted fields. JSON files contain an array of objects. Omitting the file option reads headerless CSV on stdin. Empty fields, NA, N/A, #N/A, NaN, null and SAS missing codes (`.`, `._`, `.A` through `.Z`) are missing. An absent JSON field is missing if the key appears elsewhere. Unknown columns, ragged CSV, infinities and unrecognized numeric tokens fail. Imputation output has no header and prepends the one-based draw to each row.

For FCS and MCMC supply draw count, seed, burn-in and thinning. Monotone takes draw count and seed. FCS and monotone require one method per column (`reg`, `pmm:k`, `logit`, `lda`). Fully observed columns remain fixed. For `pool [df]`, each input row is an estimate and its **variance**. For `wald K`, supply K estimates followed by the covariance lower triangle in row order per draw. The CLI jointly tests all K coefficients against zero.

## Findings from the public extracts

[Data provenance and hashes](data/MANIFEST.md) · [Raw measurements](benchmarks/results.json) · [Reproduction code](benchmarks/check.py)

<!-- empirical -->
| Outcome and method | Rows | Missing | Full mean | Observed mean | Imputed subset mean | Pooled mean | SE | FMI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FDIC NIMY PMM | 4,267 | 879 | 3.9808 | 3.9649 | 3.6145 | 3.8927 | 0.0704 | 0.9148 |
| CMS ALOS PMM | 2,977 | 611 | 4.5877 | 4.5072 | 4.5580 | 4.5177 | 0.0345 | 0.2708 |
| Fed del_cre PMM | 167 | 24 | — | 3.0590 | 7.3419 | 3.6745 | 0.2662 | 0.1091 |
| Fed del_cre MCMC | 167 | 24 | — | 3.0590 | 7.1078 | 3.6409 | 0.2450 | 0.0444 |
<!-- /empirical -->

Each row pools 20 unweighted means with sample variance divided by n and complete-data df n−1. PMM uses five donors, ten burn-in sweeps and thinning by two. MCMC uses 100 burn-in iterations and thinning by five. The imputation seed is 42.

- **FDIC, 2026Q3.** The extract is complete. A seeded 20% Bernoulli mask hides net interest margin (NIMY) for 879 banks. With log assets and equity/assets as predictors, PMM moves the mean farther from the full-data value. The high FMI and wide range of NIMY (−0.6512 to 88.5588) warrant checking donor matches and the model before drawing conclusions.
- **CMS, FY2024.** The same masking procedure hides 611 average lengths of stay. With beds, rural status and teaching status as predictors, PMM reduces the absolute gap from about 0.0804 to 0.0700 days in this split. A single mask gives no repeated-sampling guarantee.
- **Federal Reserve.** Commercial real estate delinquency (`del_cre`) is absent throughout 1985Q1–1990Q4. Using total charge-offs and total delinquency, both methods extrapolate higher rates into that period. There is no observed benchmark for those quarters. These are sensitivity calculations under a stable cross-period relationship. The illustrative IID standard errors ignore serial dependence.

## Same-host rolling analysis

The 49 industry series cover 6,748 sessions from January 2000 through October 2026. Across 330,652 industry-days, a NumPy seed of 42 hides 32,859 returns. Each row's predictor is the mean observed return of the other industries that day. Rust generates 16 monotone PMM completions using five donors and seed 314159. All engines consume these same completed returns.

Each timed call computes 329,672 trailing 21-session windows. Each window estimates the mean daily return and its IID variance in each completion and pools the four Rubin moments. The comparison checks every output and the four column sums against Rust at absolute tolerance 1e−10. The timers exclude startup, I/O, masking, PMM, layout conversion and checksumming. They include native thread creation and joins. These results measure **rolling estimation and pooling only**.

<!-- timing -->
| Engine | Workers | Median ms | Time / Rust (4) | Max cell diff | Max checksum diff |
|---|---:|---:|---:|---:|---:|
| Rust | 4 | 1.150792 | 1.000× | 0 | 0 |
| Clang C | 4 | 1.251000 | 1.087× | 0 | 0 |
| Rust | 1 | 4.128958 | 3.588× | 0 | 0 |
| Clang C | 1 | 4.108000 | 3.570× | 0 | 0 |
| Python / NumPy | 1 | 36.584459 | 31.791× | 2.12e-16 | 5.684e-14 |
| Base R | 1 | 156.136990 | 135.678× | 2.12e-16 | 5.684e-14 |
<!-- /timing -->

Apple M4, macOS arm64. Each median uses nine in-process calls after three warmups. Rust uses native CPU tuning, opt-level 3, fat LTO and one codegen unit. Clang uses `-O3 -mcpu=native -ffp-contract=off -pthread`. Both use blocked rolling sums, separate arrays for means and variances, and the same reduction order. NumPy and base R use vectorized prefix differences on one worker. The ratio column uses four-worker Rust throughout. Single-worker Clang was about 0.5% faster than single-worker Rust in this run. Small native differences vary with scheduling and load.

## Regression and sensitivity analysis

`ols` takes the outcome first, then predictors. The CLI adds an intercept. For clustered fits append the numeric cluster ID last. Output terms start at zero for the intercept. The library takes an explicit design matrix and returns the full covariance. Column scaling precedes SVD truncation at ε × max(n,p) × largest singular value. With aliased columns, `ols` reports the minimum-norm solution in scaled coordinates. Interpret estimable combinations only. `pool_ols` rejects aliased designs so that coefficients retain common meaning across draws.

| Option | Covariance convention |
|---|---|
| `classical`, `hc0`–`hc3` | Homoskedastic residual variance, raw sandwich, residual df scaling, or leverage corrections |
| `crv1` | Cluster sandwich scaled by G/(G−1) × (n−1)/(n−rank) |
| `crv2`, `crv3` | Identity working covariance with (I−Hgg) raised to −½ or −1 on group residuals. CRV3 uses (G−1)/G and centers on the full fit |
| `hac:L` | Bartlett weights through lag L in input order, without df rescaling |
| `boot:B:seed` | Sample covariance over B IID pairs resamples. Rank loss fails the fit |

For a two-arm sensitivity grid, provide an arm indicator, a switch count and chronological continuous visits. Use 0 and a missing count for controls. Use 1 and the number of pre-event visits for active participants. The command below fits separate Gaussian models using available visits in each arm. It reports the unadjusted final-visit difference (active minus control), assuming equal variances within each completed analysis and n−2 residual df.

```sh
target/release/multimp-cli mnar 50 42 100 5 j2r 0:0,0:-1,0:-2,1:-2 \
  --csv trial.csv arm,k,baseline,week4,week8
```

Choose `j2r`, `cr` or `cir`. Each delta pair is control then active. The same draws feed every grid cell. Observed post-event visits enter the arm fits and remain observed. For alternative fitting subsets, contrasts or analysis models, use the library.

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
- **Chained equations.** FCS cycles through all columns using the other columns as predictors. Monotone mode checks for a missing suffix in every row and uses preceding columns only. Gaussian regression uses a scaled thin SVD, residual df equal to the observed count minus numerical rank, and a scaled inverse-χ² variance draw. [Type-1 PMM](https://amices.org/mice/reference/mice.impute.pmm.html) matches observed fitted scores to drawn recipient scores and samples a rank uniformly among the k nearest donors. Equal-distance ties include donors beyond the cutoff. Fixed predictor designs reuse the fitted subspace and sorted scores across draws. Binary logistic regression uses a Laplace approximation with independent N(0, 100) coefficient priors, including the intercept. Discriminant imputation draws a common covariance, class means and Dirichlet class weights with unit prior concentrations.
- **Reference-based MNAR.** For history h, the post-event conditional mean is μpost + Bᵣ(h − μpre), with the reference regression Bᵣ and reference residual covariance. CR uses reference means throughout. J2R uses the active history mean and reference post-event mean. CIR adds the active minus reference mean difference at the last pre-event visit to every reference post-event mean. With no history all three use the reference model. Intermittent pre-event gaps are drawn first under active MAR using pre-event information. Observed post-event values are retained. See [Wolbers et al.](https://doi.org/10.1002/pst.2234) for the reference-based assumptions.
- **Tipping points.** Pass a sequence of `[control_delta, active_delta]` pairs to `tipping_grid`. Each cell starts from the same imputations, shifts only originally missing values in the selected endpoint, calls the supplied analysis for an estimate and variance, and returns a pooled result in input order. The analyst specifies the decision threshold.
- **Pooling.** For m imputations, U is the mean within-imputation variance, B the sample variance of estimates and T = U + (1 + 1/m)B. Write λ = (T − U)/T. With complete-data df d, [Barnard–Rubin](https://doi.org/10.1093/biomet/86.4.948) gives 1/ν = λ²/(m−1) + (d+3)/[d(d+1)(1−λ)]. Omit the second term when d is unavailable. FMI = λ + 2(1−λ)/(ν+3). `pool` tests a zero null with a two-sided t tail. `wald` uses the matrix analogue of T and compares (Hq̄−c)ᵀ(HTHᵀ)⁻¹(Hq̄−c) to χ² with one degree of freedom per independent contrast.

## Local verification

Run `./scripts/verify.sh` with stable Rust, rustfmt, Clippy, Clang, Python with NumPy, pandas, SciPy and statsmodels, and optionally Rscript. The script prefers `/tmp/sota-venv/bin/python` and falls back to `python3`. It validates the manifest, runs the test suite and independent references, checks the committed README tables and writes a fresh `target/results.json`. Pass `--record` to replace the benchmark snapshot and render both tables. See the [codebase ledger](docs/CODEBASE_LEDGER.md).

## Limits

- Model fits and retained draws reside in memory. Encode categorical predictors explicitly. Discriminant and Gaussian covariance models require positive-definite scatter. The SVD handling applies to linear regression and PMM.
- Assess chain mixing across seeds. `split_rhat` computes classical split R-hat on scalar traces, with one chain per column. It does not prove convergence or posterior propriety. The Gaussian sampler uses an improper prior and may produce impossible values for bounded outcomes.
- Joint Wald inference is asymptotic. Scalar inference uses a second-order normal approximation for t tails at df ≥ 10⁶. Choose complete-data df appropriate to the analysis. Survey designs require externally computed design-based variances. Rolling calculations require positive average within variance and can lose precision on nearly constant windows.
- These checks establish numerical agreement on the reported calculations. The project has no SAS equivalence certification or regulatory qualification. Defining the estimand, intercurrent events, decision rule and sensitivity assumptions remains the analyst’s responsibility.

MIT licensed.
