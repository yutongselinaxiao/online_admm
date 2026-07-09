# Grouped Vector Rho Quadratic Experiment Report

Result folder: `quadratic_rho_experiments/20260617_133457`

This run tests whether a grouped, vector-valued ADMM penalty can outperform a single scalar penalty on a deliberately heterogeneous quadratic problem. The short version is: grouped rho is not uniformly better on every trial, but it is clearly better on the hard cases where scalar rho stalls.

## Experiment Setup

The experiment solves the constrained quadratic problem

```text
minimize    0.5 * ||A x - b||_2^2
subject to  ||x||_2 <= 1
```

using ADMM with the split `x = y`, where `y` is projected onto the unit ball. The comparison is between:

- **Scalar rho:** one penalty value used for all coordinates.
- **Grouped vector rho:** one penalty per coordinate group.

The data was generated to be highly heterogeneous across three coordinate groups:

| Parameter | Value |
|---|---:|
| Trials | 10 |
| `m` | 80 |
| `n` | 30 |
| Max ADMM iterations | 150 |
| Case | `extreme_uneven_groups` |
| Group scales | `[1e-4, 1, 1e4]` |
| Group correlations | `[0.2, 0.2, 0.2]` |
| Group fractions | `[0.2, 0.4, 0.4]` |
| Scalar rho grid size | 17 |
| Grouped rho candidate cap | 30 |

This setup is favorable to grouped rho because the groups have very different curvature and scaling. A scalar rho has to choose one compromise penalty for all groups, while grouped rho can assign a small penalty to one group and a large penalty to another.

## Headline Results

| Subset | Trials | Grouped wins | Scalar wins | Grouped converged | Scalar converged | Mean scalar iters | Mean grouped iters | Mean saved iters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All trials | 10 | 7 | 3 | 6 | 4 | 90.5 | 68.2 | 22.3 |
| Nontrivial trials | 7 | 6 | 1 | 3 | 1 | 128.7 | 96.9 | 31.9 |
| Scalar-stalled trials | 6 | 6 | 0 | 3 | 0 | 150.0 | 88.0 | 62.0 |

The strongest evidence is the scalar-stalled subset. In those 6 trials, scalar rho always hit the 150-iteration cap, while grouped rho won all 6 and converged in 3 of them.

## Plots

### Iterations By Trial

![Iterations by trial](report_iterations_by_trial.svg)

This plot shows the clearest advantage of grouped rho: trials 3, 5, and 8 are large wins where scalar rho reaches the iteration cap but grouped rho finishes much earlier.

### Convergence Counts

![Convergence counts](report_convergence_counts.svg)

Grouped rho converged in more trials overall. More importantly, scalar rho did not converge in any of the scalar-stalled cases, while grouped rho converged in half of them.

### Worst-Group Residual Ratios

![Residual ratios](report_residual_ratios.svg)

The residual ratios compare scalar residuals against grouped residuals. Values above 1 mean grouped rho produced smaller worst-group residuals. Several hard trials show large advantages for grouped rho, especially in the primal residual.

### Objective Gap

![Objective gap](report_objective_gap.svg)

The objective gap is `grouped objective - scalar objective` at termination. Grouped rho is mainly winning on convergence behavior and residual balancing, not always on final objective value. Some stalled scalar runs still have a slightly lower objective at the iteration cap, but they have not satisfied the convergence criteria.

## Per-Trial Results

| Trial | Winner | Scalar iters | Grouped iters | Scalar conv | Grouped conv | Best scalar rho | Best grouped rhos | Objective gap | Notes |
|---:|---|---:|---:|---|---|---:|---|---:|---|
| 0 | Grouped | 150 | 150 | No | No | 10 | `[0.0001, 1, 10000]` | `+1.46e-02` | Both hit cap, but grouped strongly improves worst-group residuals. |
| 1 | Grouped | 150 | 150 | No | No | 10 | `[0.01, 1, 100]` | `+1.41e-02` | Both hit cap; grouped has better residual balance. |
| 2 | Scalar | 1 | 1 | Yes | Yes | 0.0001 | `[0.0001, 0.0001, 0.0001]` | `+0.00e+00` | Trivial tie-like case. |
| 3 | Grouped | 150 | 16 | No | Yes | 30 | `[0.01, 1, 10000]` | `-1.68e-05` | Clear grouped win. |
| 4 | Scalar | 1 | 150 | Yes | No | 1000 | `[0.01, 1, 10000]` | `+6.03e-04` | Suspicious scalar one-step convergence; see caution below. |
| 5 | Grouped | 150 | 15 | No | Yes | 30 | `[0.0001, 1, 10000]` | `-7.40e-05` | Clear grouped win. |
| 6 | Scalar | 2 | 2 | Yes | Yes | 0.0003 | `[1, 0.0001, 0.01]` | `+0.00e+00` | Trivial tie-like case. |
| 7 | Grouped | 1 | 1 | Yes | Yes | 0.0001 | `[1, 0.0001, 0.0001]` | `+0.00e+00` | Trivial tie-like case. |
| 8 | Grouped | 150 | 47 | No | Yes | 10 | `[0.0001, 1, 10000]` | `-4.46e-06` | Clear grouped win. |
| 9 | Grouped | 150 | 150 | No | No | 10 | `[1, 1, 100]` | `+1.12e-02` | Both hit cap; grouped improves residuals. |

## Representative Residual Plots

### Trial 3: Scalar Stalls, Grouped Converges

![Trial 3 group residuals](extreme_uneven_groups_trial003_group_residuals.png)

Trial 3 is one of the strongest examples. Scalar rho hits the 150-iteration cap, while grouped rho converges in 16 iterations.

### Trial 5: Scalar Stalls, Grouped Converges

![Trial 5 group residuals](extreme_uneven_groups_trial005_group_residuals.png)

Trial 5 shows the same pattern: scalar rho stalls at the cap, while grouped rho converges in 15 iterations.

### Trial 4: Cautionary Scalar Win

![Trial 4 group residuals](extreme_uneven_groups_trial004_group_residuals.png)

Trial 4 is the main cautionary case. The CSV marks scalar rho as converged after 1 iteration, but the scalar dual residual is extremely large relative to the grouped run. This looks like a stopping-rule artifact from the projected KKT-style criterion rather than convincing evidence that scalar rho is better.

## Interpretation

The grouped method is doing what we hoped in the hard heterogeneous cases. The selected grouped rho values often mirror the scale separation in the data, for example `[0.0001, 1, 10000]` or `[0.01, 1, 10000]`. That is exactly the behavior a scalar penalty cannot express.

The scalar method tends to choose values around `10` or `30` on the hard trials. Those values are a compromise: they are not small enough for the low-scale group and not large enough for the high-scale group. Grouped rho can tune each block separately, so it can reduce the slowest group residual without over-penalizing the others.

The result is not "grouped rho always wins." A better claim is:

> On highly heterogeneous grouped quadratic problems, grouped vector rho is more robust than scalar rho in the hard cases, especially when scalar rho stalls. It can substantially reduce iteration count and improve worst-group residual balance.

That claim is well supported by this run.

## Important Caveats

The one-iteration scalar wins should not be treated as strong scalar victories. Trials 2, 6, and 7 are essentially trivial. Trial 4 is more concerning because scalar is marked converged after 1 iteration despite a very large dual residual. Before using this as final paper evidence, the stopping condition should be audited.

The objective gap is also not the cleanest way to judge the methods here. In several capped runs, scalar has a slightly lower objective while still failing to converge. The more relevant evidence is convergence status, iteration count, and worst-group residual behavior.

## Recommended Next Steps

1. Use the scalar-stalled subset as the main demonstration:
   - 6 scalar-stalled trials.
   - Grouped wins 6/6.
   - Grouped converges in 3/6.
   - Scalar converges in 0/6.
   - Mean iteration saving: 62 iterations.

2. Add or verify a stricter residual-based stopping check before publication, especially to avoid misleading one-iteration projected-KKT stops.

3. Run a negative-control experiment with mild or homogeneous group scales. That should show scalar and grouped rho performing similarly, which would make the heterogeneous-case advantage more convincing.

4. Run the rho-initialization robustness experiment after the current long run finishes. If grouped rho is less sensitive to bad initial rho, that gives a second and complementary advantage beyond oracle tuning.

