# Online Adaptive Scalar vs. Grouped Rho

## Concise Takeaway

1. **Online grouped rho improves dramatically with iteration budget.** Extreme-case convergence rises from 0/20 at 300 iterations to 10/20 at 2,000 iterations.
2. **Online scalar adaptation remains ineffective.** It converges on only 1/20 seeds at 2,000 iterations, while its median objective gap remains five orders of magnitude larger than the grouped median.
3. **The grouped method is progressing, but slowly and unevenly.** At 2,000 iterations its median gap is `1.49e-6`, nearly at the `1e-6` tolerance, yet half the seeds still fail.

## Experiment

The methods solve

```text
minimize    0.5 ||A x - b||_2^2
subject to  ||x||_2 <= 1
```

on 20 unseen extreme-heterogeneity problems, seeds 100-119. The design has three known groups with column scales `[1e-4, 1, 1e4]`.

This report contains only online adaptive results. There is no rho grid search and no fixed-rho calibration.

### Shared Settings

| Setting | Scalar | Grouped |
|---|---:|---|
| Initial rho | `1` | `[1, 1, 1]` |
| Learning rate | `0.05` | `0.05` per group |
| Rho bounds | `[1e-4, 1e4]` | `[1e-4, 1e4]` per group |
| Test seeds | 100-119 | 100-119 |
| Objective tolerance | `1e-6` | `1e-6` |

The online update is applied globally for scalar rho and independently within each group for grouped rho:

```text
u <- clip(u - eta * 2(log ||s|| - log ||r||))
rho <- exp(u)
```

Convergence is evaluated with a rho-independent certificate at the feasible ADMM `y` iterate:

```text
|f(y^k) - f(x*)| / max(1, |f(x*)|) <= 1e-6.
```

The reference `x*` is obtained independently by an SVD trust-region solve.

## Iteration Sweep

| Cap | Scalar converged | Grouped converged | Median gap scalar | Median gap grouped |
|---:|---:|---:|---:|---:|
| 300 | 0/20 | 0/20 | `28.56` | `0.737` |
| 500 | 0/20 | 1/20 | `9.54` | `0.0941` |
| 1,000 | 0/20 | 5/20 | `1.98` | `1.74e-3` |
| 2,000 | 1/20 | 10/20 | `0.287` | `1.49e-6` |

![Online cap sweep](assets/online_cap_sweep.png)

From 300 to 2,000 iterations, the grouped median objective gap improves by approximately 495,000 times. Scalar also improves, but remains far from the target on nearly every seed.

At 2,000 iterations:

- Scalar convergence rate: 5%.
- Grouped convergence rate: 50%.
- Scalar mean iterations: 1,987.5.
- Grouped mean iterations: 1,530.35.
- Median runtime is approximately 1.80 seconds for both methods.

## Per-Seed Results at 2,000 Iterations

![Per-seed online outcomes](assets/online_2000_per_seed.png)

Grouped rho converges on seeds:

```text
102, 103, 104, 106, 107, 108, 110, 111, 118, 119
```

Their convergence iterations are:

| Seed | Grouped iterations |
|---:|---:|
| 102 | 456 |
| 103 | 1,183 |
| 104 | 1,132 |
| 106 | 1,191 |
| 107 | 800 |
| 108 | 793 |
| 110 | 1,960 |
| 111 | 1,361 |
| 118 | 787 |
| 119 | 944 |

Scalar rho converges only on seed 102, at iteration 1,750.

Several grouped failures are close to convergence. Seeds 112 and 116 finish at gaps `1.98e-6` and `3.30e-6`; seeds 114, 109, and 113 finish between `2.25e-5` and `1.30e-4`. The hardest grouped seeds remain around `2e-3` to `3e-3`.

## Adapted Penalties

![Final adapted penalties](assets/online_2000_final_rhos.png)

At cap 2,000, median final penalties are approximately:

```text
Online scalar: 25.83
Online grouped: [0.60, 1.07, 278.64]
```

The grouped method consistently learns the correct ordering: a sub-unit penalty for the low-scale group, a penalty near one for the middle group, and a much larger penalty for the high-scale group. However, adaptation of the high-scale penalty varies substantially across seeds, from about 45 to 1,023.

This variability explains much of the uneven convergence. The grouped representation is useful, but the residual-balancing dynamics discover the necessary separation at very different rates.

## Interpretation

The online experiment supports:

> Under extreme blockwise heterogeneity, online grouped rho adapts substantially more effectively than online scalar rho and approaches the target accuracy as the iteration budget increases.

It does not yet support:

> Online grouped rho reliably converges within a practical iteration budget.

Half of the grouped runs still fail by 2,000 iterations, and the median successful behavior is slow. The current result is evidence of directional advantage, not a finished adaptive algorithm.

## Source Results

- `quadratic_rho_heldout/20260621_equal_budget_final/` for cap 300.
- `quadratic_rho_online/20260621_extreme_online_500/`.
- `quadratic_rho_online/20260621_extreme_online_1000/`.
- `quadratic_rho_online/20260621_extreme_online_2000/`.
