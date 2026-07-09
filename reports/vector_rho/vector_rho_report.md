# Scalar vs. Grouped Vector Rho in Quadratic ADMM

## Concise Takeaway

1. **Grouped rho has a real structural advantage when curvature differs strongly by known feature group.** In the held-out extreme case, one frozen grouped tuple converged on 17/20 unseen seeds; the frozen scalar rho converged on 0/20.
2. **The advantage is conditional, not universal.** Scalar and grouped rho tie on homogeneous data. On moderate data, grouped uses fewer iterations but is slower in wall time with the current weighted-projection implementation.
3. **Expressivity is not the same as adaptation.** A simple online grouped residual-balancing rule works well on moderate data but fails on the extreme case. The next algorithmic challenge is learning the useful grouped tuple reliably.

## Problem and Evaluation

Each experiment solves

```text
minimize    0.5 ||A x - b||_2^2
subject to  ||x||_2 <= 1
```

with ADMM and the split `x = y`. Scalar rho uses `R = rho I`; grouped rho uses one diagonal penalty per known coordinate group.

The corrected experiments use a rho-independent convergence certificate evaluated at the feasible `y` iterate:

```text
relative objective gap = |f(y^k) - f(x*)| / max(1, |f(x*)|) <= 1e-6.
```

The reference `x*` is computed independently with an SVD trust-region solve. The data generator was repaired so every trial has exactly three active coefficients in group 0 and three in group 2; all recorded supports are `[3, 0, 3]`.

## Primary Evidence: Held-Out Equal-Budget Study

This is the most practically meaningful comparison.

- Tune on seeds 0-9 and test on disjoint seeds 100-119.
- Give scalar and grouped methods 17 fixed candidate configurations each.
- Select one reusable configuration per data regime using training data only.
- Freeze the configurations before evaluating 20 unseen seeds per regime.
- Report convergence, iterations, and wall-clock time at a 300-iteration cap.

### Selected Configurations

| Case | Scalar rho | Grouped rhos |
|---|---:|---|
| Homogeneous | `1` | `[1, 1, 1]` |
| Moderate | `3` | `[0.01, 1, 100]` |
| Extreme | `30` | `[0.01, 1, 10000]` |

### Held-Out Fixed-Rho Results

| Case | Method | Converged | Mean iters | Median wall time |
|---|---|---:|---:|---:|
| Homogeneous | Scalar | 20/20 | 15.35 | 7.37 ms |
| Homogeneous | Grouped | 20/20 | 15.35 | 7.61 ms |
| Moderate | Scalar | 20/20 | 43.75 | 16.79 ms |
| Moderate | Grouped | 20/20 | 36.30 | 27.84 ms |
| Extreme | Scalar | 0/20 | 300.00 | 116.44 ms |
| Extreme | Grouped | 17/20 | 107.25 | 25.18 ms |

![Held-out fixed-rho summary](assets/heldout_fixed_summary.png)

The homogeneous tie is an important negative control. Under moderate heterogeneity, grouped rho saves 17% of iterations but is slower because weighted projection overhead dominates. Under extreme heterogeneity, the iteration reduction is large enough to produce a 4.6x wall-clock improvement.

![Extreme held-out seeds](assets/extreme_heldout_iterations.png)

## Supporting Evidence: Per-Instance Oracle

The oracle experiment asks a narrower question: does the larger grouped penalty class contain configurations that outperform every scalar penalty on the same instance?

The grouped search explicitly includes scalar diagonal tuples `(rho, rho, rho)`, so it can reproduce scalar ADMM exactly. Strict grouped improvements therefore demonstrate added expressivity; the fact that grouped cannot lose is not itself evidence.

### Extreme-Case Cap Sensitivity

| Iteration cap | Scalar converged | Grouped converged | Mean iters scalar | Mean iters grouped |
|---:|---:|---:|---:|---:|
| 150 | 0/10 | 9/10 | 150.0 | 60.0 |
| 300 | 3/10 | 9/10 | 275.9 | 75.0 |
| 500 | 9/10 | 10/10 | 350.8 | 77.9 |

![Oracle cap sensitivity](assets/oracle_cap_sensitivity.png)

At 500 iterations, grouped converges on all extreme seeds and is faster on every seed. Scalar eventually converges on most seeds, showing that the central benefit is time-to-accuracy rather than proof of permanent scalar divergence.

## Online Adaptation Baseline

Both online methods start from rho 1 and use the same analytic residual-balancing update globally or independently by group.

| Case | Online method | Converged | Mean iters | Median final gap |
|---|---|---:|---:|---:|
| Homogeneous | Scalar | 20/20 | 12.35 | `5.92e-7` |
| Homogeneous | Grouped | 20/20 | 12.30 | `5.14e-7` |
| Moderate | Scalar | 20/20 | 58.30 | `9.03e-7` |
| Moderate | Grouped | 20/20 | 33.75 | `6.85e-7` |
| Extreme | Scalar | 0/20 | 300.00 | `28.56` |
| Extreme | Grouped | 0/20 | 300.00 | `0.737` |

Grouped online adaptation improves moderate performance and substantially reduces the extreme objective gap, but neither online method converges on the extreme held-out problems. This is a useful negative result: the favorable grouped configuration exists and generalizes, but the current update rule does not discover it.

## Fairness and Scope

The held-out experiment improves fairness by using disjoint train/test seeds, equal candidate counts, frozen configurations, identical stopping criteria, and wall-clock reporting.

Remaining asymmetries must stay explicit:

- Grouped rho has three parameters rather than one.
- Correct and consistently ordered group labels are supplied.
- The grouped candidate set contains patterns aligned with the known low/medium/high ordering.
- Equal candidate count does not imply equal tuning time.
- The extreme synthetic regime was deliberately designed around blockwise scale separation.

## Defensible Claim

> With known and consistently ordered feature groups, a grouped ADMM penalty selected on training problems can generalize substantially better than a scalar penalty on unseen block-heterogeneous quadratic problems, while reducing to scalar behavior on homogeneous problems.

Do not claim that grouped rho is universally superior, always faster, works without group knowledge, or is already easy to learn online.

## Recommended Next Step

Develop and evaluate a stronger online grouped update that targets the rho-independent objective/KKT certificate, then tune its hyperparameters on training seeds and test it unchanged on unseen seeds. Keep the current held-out fixed tuple as the benchmark it must approach.

## Data Sources

- `quadratic_rho_heldout/20260621_equal_budget_final/`
- `quadratic_rho_experiments/20260621_reference_oracle_final/`
- `quadratic_rho_experiments/20260621_reference_oracle_300/`
- `quadratic_rho_experiments/20260621_extreme_oracle_500/`

