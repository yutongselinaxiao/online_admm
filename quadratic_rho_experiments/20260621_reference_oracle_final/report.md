# Oracle Scalar vs. Grouped Vector Rho for Quadratic ADMM

## Executive Summary

This experiment compares the best fixed scalar ADMM penalty against the best fixed three-group penalty on ball-constrained quadratic least-squares problems. Candidate methods are evaluated using a rho-independent stopping rule: relative objective gap to an independently computed trust-region solution, measured at ADMM's feasible `y` iterate.

The main result is a clear interaction between problem structure and the value of grouped rho:

- **Homogeneous control:** scalar and grouped rho tie on all 10 trials.
- **Moderate heterogeneity:** grouped rho is faster on 4 trials and ties on 6, reducing mean iterations from 37.2 to 33.1.
- **Extreme heterogeneity:** scalar reaches the 150-iteration cap on all 10 trials; grouped converges on 9 and reduces mean iterations from 150 to 60.

The appropriate conclusion is that a well-selected grouped penalty has substantial oracle value on severely block-heterogeneous quadratic problems, while its additional flexibility provides no artificial benefit on homogeneous controls.

## Optimization Problem

Each trial solves

```text
minimize    0.5 ||A x - b||_2^2
subject to  ||x||_2 <= 1.
```

ADMM introduces a feasible copy `y` and the constraint `x = y`:

```text
minimize    0.5 ||A x - b||_2^2 + I_{||y|| <= 1}(y)
subject to  x = y.
```

For a diagonal penalty matrix `R = diag(rho)`, one iteration is

```text
x^{k+1} = (A^T A + R)^{-1}(A^T b - lambda^k + R y^k)
y^{k+1} = argmin_{||y|| <= 1} 0.5 ||y - (x^{k+1} + R^{-1}lambda^k)||_R^2
lambda^{k+1} = lambda^k + R(x^{k+1} - y^{k+1}).
```

Scalar rho uses `R = rho I`. Grouped rho assigns one value to each of three known coordinate groups.

## Corrected Data Generation

Every problem has `m = 80` observations, `n = 30` variables, and three coordinate groups. The group fractions determine group sizes, and the columns are permuted after generation while retaining their group labels.

Within group `g`, the design block begins with Gaussian entries scaled by `1/sqrt(m)`. A correlation matrix

```text
C_g = (1 - c_g) I + c_g 11^T
```

is applied through its Cholesky factor, after which the block is multiplied by its group scale.

The ground truth contains exactly six nonzero coefficients: three in group 0 and three in group 2. The support-generation padding bug in the preliminary experiment was corrected. The recorded `support_counts` field is `[3, 0, 3]` on all 30 trials.

Observations are generated as

```text
b = A x_true + epsilon,
epsilon ~ N(0, noise^2 I).
```

### Cases

| Case | Group sizes | Matrix scales | Correlations | Noise | Median SNR | Median effective cond(`A^T A`) |
|---|---:|---|---|---:|---:|---:|
| Homogeneous | 6 / 12 / 12 | `[1, 1, 1]` | `[0.2, 0.2, 0.2]` | 0.10 | 1.21 | 27.2 |
| Moderate | 9 / 12 / 9 | `[0.05, 1, 20]` | `[0.9, 0.2, 0.9]` | 0.05 | 55.9 | `3.86e7` |
| Extreme | 6 / 12 / 12 | `[1e-4, 1, 1e4]` | `[0.2, 0.2, 0.2]` | 0.10 | 12165 | `1.21e9` |

Because curvature in `A^T A` changes approximately with the square of column scale, the extreme case creates directions with radically different preferred regularization. This is precisely where a single scalar rho must make a difficult compromise.

The cases also differ in correlation, noise, and SNR. Consequently, they are useful benchmark regimes but not a perfectly controlled one-variable sweep of heterogeneity.

## Reference Solution and Stopping Rule

An independent reference solution is computed through an SVD trust-region solve. For multiplier `lambda >= 0`, the solution has the form

```text
x(lambda) = (A^T A + lambda I)^{-1} A^T b.
```

If the unconstrained least-squares solution lies outside the unit ball, bisection finds the multiplier satisfying `||x(lambda)|| = 1`.

ADMM convergence is evaluated at the feasible `y` iterate using

```text
relative gap = |f(y^k) - f(x*)| / max(1, |f(x*)|).
```

A candidate converges when the relative gap is at most `1e-6`. This certificate contains no rho and is applied identically to scalar and grouped methods. A normalized KKT error is also recorded as a diagnostic, but ADMM's rho-dependent dual residual is not used for cross-method stopping.

## Oracle Benchmark

The scalar oracle evaluates 17 fixed penalties:

```text
1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1,
1, 3, 10, 30, 100, 300, 1e3, 3e3, 1e4.
```

The grouped oracle evaluates all `5^3 = 125` tuples from

```text
[1e-4, 1e-2, 1, 1e2, 1e4]
```

plus every scalar diagonal tuple from the 17-value scalar grid, for 137 unique candidates. Therefore, the grouped search contains every scalar candidate and can fall back exactly to scalar rho.

Candidates are ranked by convergence, iteration count, final objective gap, and normalized KKT error. The maximum iteration count is 150. These are oracle searches over fixed penalties; candidate-search cost is not included in the iteration comparison.

## Aggregate Results

| Case | Grouped faster | Exact iteration ties | Scalar faster | Converged scalar | Converged grouped | Mean iterations S / G | Median iterations S / G |
|---|---:|---:|---:|---:|---:|---:|---:|
| Homogeneous | 0 | 10 | 0 | 10/10 | 10/10 | 12.2 / 12.2 | 12.5 / 12.5 |
| Moderate | 4 | 6 | 0 | 10/10 | 10/10 | 37.2 / 33.1 | 35 / 33 |
| Extreme | 9 | 1 | 0 | 0/10 | 9/10 | 150 / 60 | 150 / 49.5 |

The grouped oracle never takes more iterations because its search space contains the scalar oracle. The important evidence is where it selects a genuinely nonuniform tuple and obtains a strict improvement.

![Iterations by trial](report_iterations_by_trial.png)

The homogeneous result is a useful negative control: grouped rho always selects the same value for all three groups and exactly reproduces scalar behavior. In the moderate case, four trials benefit from `[0.01, 1, 100]`, while six use a scalar diagonal tuple. In the extreme case, nonuniform penalties produce large improvements in nine trials.

## Convergence and Accuracy

![Convergence by case](report_convergence_by_case.png)

Both methods converge on every homogeneous and moderate trial. In the extreme case, scalar rho fails to reach the reference tolerance in every trial, while grouped rho succeeds in nine.

![Final relative objective gaps](report_final_objective_gap.png)

For the extreme case:

- Median scalar relative objective gap: `2.30e-3`.
- Median grouped relative objective gap: `6.78e-7`.
- The median grouped gap is roughly 3400 times smaller.
- Trial 9 is the only extreme trial where neither method reaches `1e-6`; grouped still finishes with a smaller gap, `2.62e-4` versus `9.38e-4`.

## Extreme-Case Trial Details

| Trial | Scalar iters | Grouped iters | Scalar converged | Grouped converged | Best scalar rho | Best grouped rhos |
|---:|---:|---:|---|---|---:|---|
| 0 | 150 | 50 | No | Yes | 3000 | `[1e-4, 100, 1e4]` |
| 1 | 150 | 131 | No | Yes | 10000 | `[100, 100, 1e4]` |
| 2 | 150 | 20 | No | Yes | 3000 | `[0.01, 1, 1e4]` |
| 3 | 150 | 11 | No | Yes | 30 | `[1e-4, 1, 1e4]` |
| 4 | 150 | 52 | No | Yes | 10000 | `[100, 100, 1e4]` |
| 5 | 150 | 49 | No | Yes | 10000 | `[0.01, 100, 1e4]` |
| 6 | 150 | 19 | No | Yes | 3000 | `[1, 1, 1e4]` |
| 7 | 150 | 86 | No | Yes | 10000 | `[100, 100, 1e4]` |
| 8 | 150 | 32 | No | Yes | 3000 | `[1e-4, 1, 1e4]` |
| 9 | 150 | 150 | No | No | 10000 | `[1e4, 100, 1e4]` |

The fastest extreme trials are 3, 6, and 2, where grouped rho converges in 11, 19, and 20 iterations respectively.

## Selected Penalties

![Selected penalties in the extreme case](report_extreme_selected_rhos.png)

Group 2, whose design columns have scale `1e4`, receives rho `1e4` in every extreme trial. Groups 0 and 1 receive much smaller values on most trials. This is the mechanism unavailable to scalar rho: it can apply strong consensus pressure to the high-curvature group without imposing that same penalty on every coordinate.

Representative residual trajectories are available in the same folder. Trial 3 is the clearest iteration-count separation:

![Extreme trial 3 residuals](extreme_uneven_groups_trial003_group_residuals.png)

Residuals are shown for diagnosis only; they are not used as the cross-method convergence criterion.

## Interpretation

The experiment supports the following claim:

> On ball-constrained quadratic problems with known blockwise curvature heterogeneity, the best fixed grouped ADMM penalty can require substantially fewer iterations and attain substantially better finite-budget objective accuracy than the best fixed scalar penalty. When the design is homogeneous, the grouped oracle falls back to a scalar tuple and matches scalar performance.

The evidence is strongest in the extreme case: grouped rho reduces mean iterations by 90, reaches the target in 9/10 trials instead of 0/10, and improves median final objective accuracy by roughly three orders of magnitude.

The moderate result is positive but smaller. The 4.1-iteration mean reduction is driven largely by trial 3, where grouped uses 35 iterations instead of 64. The other three strict wins save 2 to 5 iterations. It should be described as a selective advantage, not a universal large gain.

## Limitations

1. **Oracle rather than adaptive:** this experiment establishes the representational potential of grouped rho. It does not show that an online update rule can identify the best tuple efficiently.
2. **Known groups:** the correct group assignments are supplied to the grouped method.
3. **Iteration count rather than wall time:** grouped weighted projection and candidate search can cost more than scalar updates. Runtime is not evaluated here.
4. **Extreme synthetic regime:** scales `[1e-4, 1, 1e4]` are intentionally severe. Claims should be restricted to strongly heterogeneous problems unless broader datasets reproduce the effect.
5. **Confounded case sweep:** correlation, noise, and SNR differ across cases. A controlled scale-only sweep with matched signal norm is needed to attribute the full trend specifically to scale heterogeneity.
6. **Thirty trials:** the pattern is clear, but confidence intervals from more seeds would strengthen quantitative claims.

## Recommended Follow-Up Experiments

1. Hold correlation, noise, support, and signal norm fixed while sweeping only the scale ratio.
2. Compare online scalar and online grouped adaptation from multiple initial rho values.
3. Report wall-clock time and factorization cost in addition to ADMM iterations.
4. Perturb or randomize group labels to measure sensitivity to group misspecification.
5. Increase to at least 30 seeds per case and report bootstrap confidence intervals.

## Files

- `config.json`: complete run configuration.
- `trial_results.csv`: all per-trial metrics and diagnostics.
- `case_summary.csv`: aggregate metrics by case.
- `run.log`: execution history.
- `report_*.png`: aggregate figures generated from `trial_results.csv`.
- `*_group_residuals.png`: per-trial diagnostic residual trajectories.

