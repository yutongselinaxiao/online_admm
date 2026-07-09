# Oracle Scalar vs. Grouped Rho: 300-Iteration Experiment

## Summary

This report repeats the corrected scalar-versus-grouped fixed-rho experiment with the iteration cap increased from 150 to 300. All other data, seeds, candidate grids, and the rho-independent stopping tolerance remain unchanged.

The first 10 trials are the homogeneous controls. Both methods **do converge** on all of them, in 10–14 iterations. The convergence difficulty occurs in the final 10 rows, corresponding to the extreme-heterogeneity case.

At a 300-iteration cap:

- Homogeneous: both methods converge on 10/10 trials and tie exactly.
- Moderate: both converge on 10/10; grouped is faster on 4 and ties on 6.
- Extreme: scalar converges on 3/10, while grouped converges on 9/10.
- Extreme mean iterations are 275.9 for scalar and 75.0 for grouped.

## Setup

Each trial solves

```text
minimize    0.5 ||A x - b||_2^2
subject to  ||x||_2 <= 1
```

with ADMM and the split `x = y`. Scalar rho uses one penalty for every coordinate. Grouped rho uses one penalty for each of three known coordinate groups.

| Parameter | Value |
|---|---:|
| Observations `m` | 80 |
| Variables `n` | 30 |
| Trials per case | 10 |
| Iteration cap | 300 |
| Relative objective-gap tolerance | `1e-6` |
| Scalar candidates | 17 |
| Grouped candidates | 137 |

The grouped search includes all 125 tuples from `[1e-4, 1e-2, 1, 1e2, 1e4]^3` plus every scalar diagonal tuple. It therefore contains every scalar candidate.

Convergence is measured at the feasible ADMM `y` iterate against an independent SVD trust-region solution:

```text
relative gap = |f(y^k) - f(x*)| / max(1, |f(x*)|).
```

This stopping rule does not contain rho.

## Data Cases

| Case | Matrix scales | Correlations | Noise | Support |
|---|---|---|---:|---|
| Homogeneous | `[1, 1, 1]` | `[0.2, 0.2, 0.2]` | 0.10 | `[3, 0, 3]` |
| Moderate | `[0.05, 1, 20]` | `[0.9, 0.2, 0.9]` | 0.05 | `[3, 0, 3]` |
| Extreme | `[1e-4, 1, 1e4]` | `[0.2, 0.2, 0.2]` | 0.10 | `[3, 0, 3]` |

The corrected support distribution `[3, 0, 3]` is verified in every one of the 30 generated datasets.

## Aggregate Results

| Case | Grouped faster | Iteration ties | Scalar faster | Scalar converged | Grouped converged | Mean iters S / G | Median iters S / G |
|---|---:|---:|---:|---:|---:|---:|---:|
| Homogeneous | 0 | 10 | 0 | 10/10 | 10/10 | 12.2 / 12.2 | 12.5 / 12.5 |
| Moderate | 4 | 6 | 0 | 10/10 | 10/10 | 37.2 / 33.1 | 35 / 33 |
| Extreme | 9 | 1 | 0 | 3/10 | 9/10 | 275.9 / 75.0 | 300 / 49.5 |

![Iterations by trial](report_iterations_by_trial.png)

The homogeneous and moderate results are identical to the 150-iteration run because all selected candidates had already converged. The additional budget only changes the extreme scalar results and the capped extreme trial 9.

## Convergence

![Convergence by case](report_convergence_by_case.png)

Increasing the cap allows scalar rho to converge on extreme trials 2, 3, and 4. It does not converge by 300 on trials 0, 1, 5, 6, 7, 8, or 9. Grouped rho converges on all extreme trials except trial 9.

## Extreme-Case Details

| Trial | Scalar iters | Grouped iters | Scalar conv. | Grouped conv. | Best scalar rho | Best grouped rhos | Iterations saved |
|---:|---:|---:|---|---|---:|---|---:|
| 0 | 300 | 50 | No | Yes | 10000 | `[1e-4, 100, 1e4]` | 250 |
| 1 | 300 | 131 | No | Yes | 3000 | `[100, 100, 1e4]` | 169 |
| 2 | 286 | 20 | Yes | Yes | 300 | `[0.01, 1, 1e4]` | 266 |
| 3 | 176 | 11 | Yes | Yes | 30 | `[1e-4, 1, 1e4]` | 165 |
| 4 | 197 | 52 | Yes | Yes | 1000 | `[100, 100, 1e4]` | 145 |
| 5 | 300 | 49 | No | Yes | 3000 | `[0.01, 100, 1e4]` | 251 |
| 6 | 300 | 19 | No | Yes | 100 | `[1, 1, 1e4]` | 281 |
| 7 | 300 | 86 | No | Yes | 10000 | `[100, 100, 1e4]` | 214 |
| 8 | 300 | 32 | No | Yes | 300 | `[1e-4, 1, 1e4]` | 268 |
| 9 | 300 | 300 | No | No | 3000 | `[1, 100, 1e4]` | 0 |

Grouped rho saves 200.9 iterations on average in the extreme case. Even when scalar eventually converges, the separation remains substantial:

- Trial 2: 286 versus 20 iterations.
- Trial 3: 176 versus 11 iterations.
- Trial 4: 197 versus 52 iterations.

## Final Objective Accuracy

![Final objective gap](report_final_objective_gap.png)

For the extreme case:

| Metric | Scalar | Grouped |
|---|---:|---:|
| Median final relative gap | `3.00e-4` | `6.78e-7` |
| Converged trials | 3/10 | 9/10 |
| Mean iterations | 275.9 | 75.0 |

The median grouped objective gap is approximately 443 times smaller. On trial 9, grouped reaches `2.38e-6`, narrowly missing the `1e-6` tolerance, while scalar ends at `2.48e-2`.

## Selected Penalties

![Selected extreme penalties](report_extreme_selected_rhos.png)

The extreme grouped oracle assigns rho `1e4` to the high-scale group in every trial, while choosing much smaller penalties for the other groups. A scalar rho cannot express this separation.

## Interpretation

The 300-iteration run supports a stronger and more careful conclusion than simply saying scalar fails:

> Scalar rho can solve some extreme heterogeneous trials when given substantially more iterations, but grouped rho reaches the same rho-independent objective tolerance much earlier and succeeds on a much larger fraction of trials within a 300-iteration budget.

The evidence is not caused by the grouped oracle being forced to use nonuniform penalties. On homogeneous data it selects scalar diagonal tuples and ties scalar rho exactly. Under moderate heterogeneity it uses nonuniform tuples only on the four trials where they reduce iteration count.

## 500-Iteration Sensitivity Check

The extreme case was subsequently rerun with a 500-iteration cap. Grouped rho converged on all 10 trials, including trial 9 at iteration 329. Scalar rho converged on 9/10; trial 1 still missed the target at 500.

| Extreme case, cap 500 | Scalar | Grouped |
|---|---:|---:|
| Converged trials | 9/10 | 10/10 |
| Mean iterations | 350.8 | 77.9 |
| Median iterations | 354 | 49.5 |
| Mean iterations saved by grouped |  | 272.9 |

The longer run shows that most scalar cases are slow rather than permanently divergent. It also preserves the grouped advantage: grouped is faster on all 10 trials, with a mean iteration ratio of 9.11. Complete sensitivity results are in `../20260621_extreme_oracle_500/`.

## Limitations

1. This is an oracle comparison of fixed penalties, not an online adaptation experiment.
2. Group assignments are known and supplied to the grouped method.
3. Iteration count does not include oracle search cost or compare wall-clock solver time.
4. The extreme scale ratio is intentionally severe.
5. Correlation, noise, and SNR are not matched across all three cases, so this is not a pure scale-only causal sweep.
6. The grouped search contains scalar rho by construction, so grouped cannot have a worse oracle iteration count. The meaningful outcomes are strict nonuniform grouped improvements and convergence-rate differences.

## Files

- `trial_results.csv`: complete per-trial results.
- `case_summary.csv`: aggregate results.
- `config.json`: exact experiment configuration.
- `run.log`: full execution log.
- `report_*.png`: aggregate figures.
- `*_group_residuals.png`: per-trial diagnostic trajectories.
