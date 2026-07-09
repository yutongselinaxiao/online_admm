# Held-Out Scalar vs. Grouped Rho Benchmark

## Purpose

The earlier oracle experiment selected a separate best rho configuration for every test instance. That establishes expressivity, but it does not show that one reusable grouped penalty generalizes to unseen problems.

This experiment uses a strict train/test separation:

1. Tune scalar and grouped fixed penalties on seeds 0–9.
2. Give each method exactly 17 candidate configurations.
3. Select one scalar rho and one grouped tuple per data regime.
4. Freeze those configurations.
5. Evaluate them on unseen seeds 100–119.
6. Report convergence, iterations, objective accuracy, tuning time, and solve time.
7. Compare matched online scalar and grouped residual-balancing policies initialized from rho 1.

All methods use the same rho-independent stopping rule at the feasible ADMM `y` iterate:

```text
|f(y^k) - f(x*)| / max(1, |f(x*)|) <= 1e-6,
```

where `x*` is computed independently by an SVD trust-region solve.

## Experimental Setup

| Parameter | Value |
|---|---:|
| Observations `m` | 80 |
| Variables `n` | 30 |
| Training seeds | 0–9 |
| Held-out seeds | 100–119 |
| Test instances per case | 20 |
| Iteration cap | 300 |
| Scalar tuning candidates | 17 |
| Grouped tuning candidates | 17 |
| Online initial rho | 1 |
| Online log-rho learning rate | 0.05 |

Training and test seeds are disjoint. Candidate selection uses only training results.

## Equal Tuning Budget

The scalar candidates are 17 logarithmically spaced values from `1e-4` to `1e4`. The grouped candidates are fixed before generating train or test data: five diagonal fallbacks and twelve nonuniform tuples covering increasing, decreasing, and mixed group penalties.

Each candidate is evaluated on all 10 training seeds. Therefore, each method receives exactly

```text
17 candidates × 10 training instances = 170 solver evaluations per case.
```

Candidates are selected lexicographically by:

1. Fewest training failures.
2. Lowest mean capped iteration count.
3. Lowest mean final relative objective gap.

![Tuning time](report_tuning_time.png)

Equal evaluation count does not imply identical tuning time because grouped weighted projection is more expensive per iteration and candidates stop at different iterations.

| Case | Scalar tuning time | Grouped tuning time |
|---|---:|---:|
| Homogeneous | 17.16 s | 25.71 s |
| Moderate | 21.52 s | 26.98 s |
| Extreme | 26.93 s | 20.52 s |

## Selected Fixed Configurations

| Case | Selected scalar rho | Selected grouped rhos |
|---|---:|---|
| Homogeneous | `1` | `[1, 1, 1]` |
| Moderate | `3` | `[0.01, 1, 100]` |
| Extreme | `30` | `[0.01, 1, 10000]` |

Training performance of the selected configurations was:

| Case | Method | Training failures | Mean training iterations |
|---|---|---:|---:|
| Homogeneous | Scalar | 0/10 | 13.8 |
| Homogeneous | Grouped | 0/10 | 13.8 |
| Moderate | Scalar | 0/10 | 51.9 |
| Moderate | Grouped | 0/10 | 37.3 |
| Extreme | Scalar | 9/10 | 287.6 |
| Extreme | Grouped | 1/10 | 83.5 |

The selected grouped configuration is diagonal on homogeneous data and nonuniform when the groups have different scales. This behavior is learned from the training instances and then frozen.

## Held-Out Results

![Held-out summary](report_heldout_summary.png)

### Frozen Fixed Penalties

| Case | Method | Converged | Mean iters | Median iters | Median solve time | Median final gap |
|---|---|---:|---:|---:|---:|---:|
| Homogeneous | Scalar | 20/20 | 15.35 | 14 | 7.37 ms | `7.47e-7` |
| Homogeneous | Grouped | 20/20 | 15.35 | 14 | 7.61 ms | `7.47e-7` |
| Moderate | Scalar | 20/20 | 43.75 | 42 | 16.79 ms | `9.02e-7` |
| Moderate | Grouped | 20/20 | 36.30 | 35 | 27.84 ms | `8.07e-7` |
| Extreme | Scalar | 0/20 | 300.00 | 300 | 116.44 ms | `3.90` |
| Extreme | Grouped | 17/20 | 107.25 | 55.5 | 25.18 ms | `9.39e-7` |

The homogeneous control is an exact tie in iterations and objective accuracy. This is strong evidence that the evaluation framework itself does not manufacture a grouped advantage.

On moderate held-out data, grouped rho reduces mean iterations by 17%, from 43.75 to 36.30. It is nevertheless slower in wall time because the weighted projection overhead exceeds the modest iteration saving.

On extreme held-out data, the frozen scalar rho fails on all 20 seeds, while the frozen grouped tuple converges on 17. Here the iteration reduction is large enough that grouped rho is also substantially faster in wall time.

![Extreme held-out iterations](report_extreme_heldout_iterations.png)

The grouped failures occur on seeds 100, 101, and 105. The remaining 17 seeds converge in 16–284 iterations. Scalar rho reaches the 300-iteration cap on every unseen extreme seed.

## Online Comparison

The online baseline applies the same analytic residual-balancing update globally for scalar rho and independently per group for grouped rho:

```text
u <- clip(u - eta × 2(log ||s|| - log ||r||)),
rho = exp(u).
```

Both methods start from rho 1, use learning rate 0.05, share the same clipping range, and are stopped using the same reference-objective criterion as the fixed methods.

| Case | Method | Converged | Mean iters | Median solve time | Median final gap |
|---|---|---:|---:|---:|---:|
| Homogeneous | Online scalar | 20/20 | 12.35 | 12.56 ms | `5.92e-7` |
| Homogeneous | Online grouped | 20/20 | 12.30 | 11.36 ms | `5.14e-7` |
| Moderate | Online scalar | 20/20 | 58.30 | 59.74 ms | `9.03e-7` |
| Moderate | Online grouped | 20/20 | 33.75 | 46.04 ms | `6.85e-7` |
| Extreme | Online scalar | 0/20 | 300.00 | 235.21 ms | `28.56` |
| Extreme | Online grouped | 0/20 | 300.00 | 260.06 ms | `0.737` |

The online grouped update clearly improves moderate performance but does not discover a successful extreme penalty within 300 iterations. Its extreme final gap is much smaller than the online scalar gap, but neither method is close enough to count as converged.

This negative result matters: grouped penalties have useful representational capacity, but a simple per-group residual-balancing update does not reliably recover the strong fixed tuple in the most difficult regime.

## Fairness Assessment

This experiment addresses several weaknesses of the per-instance oracle comparison:

- Training and test instances are disjoint.
- Each method selects one reusable configuration per regime.
- Scalar and grouped methods receive the same number of candidate evaluations.
- Configurations are frozen before unseen-seed evaluation.
- Both iteration count and wall-clock time are reported.
- Online methods share initialization, update form, clipping, and stopping criteria.

The comparison still contains structural asymmetry:

- Grouped rho has three parameters instead of one.
- Correct group assignments and their consistent ordering are supplied.
- The fixed grouped candidate list contains monotone tuples aligned with the known low/medium/high group ordering.
- Equal evaluation count does not equalize tuning wall time.
- The synthetic extreme case was designed to have blockwise scale separation.

These are not hidden defects; they define the setting in which the grouped method is intended to operate. Claims should explicitly include known group structure.

## Defensible Claims

The held-out experiment supports:

> With known and consistently ordered feature groups, a grouped penalty selected on training problems can generalize to unseen block-heterogeneous quadratic problems substantially better than a scalar penalty selected under the same candidate-evaluation budget.

More specifically:

- Grouped and scalar penalties tie on homogeneous held-out data.
- Grouped rho provides a modest iteration benefit on moderate held-out data, but not a wall-clock benefit with the current implementation.
- On extreme held-out data, the frozen grouped tuple converges on 85% of seeds, uses 2.8 times fewer mean iterations, and has 4.6 times lower median solve time; the frozen scalar rho converges on none.
- Simple online grouped residual balancing is not sufficient for the extreme regime and needs further algorithmic work.

This experiment does not establish that grouped rho is universally superior, works without known groups, or is always faster in wall-clock time.

## Files

- `config.json`: splits, candidates, solver settings, and case definitions.
- `tuning_results.csv`: every training candidate and aggregate score.
- `selected_configurations.json`: frozen configurations selected from training.
- `test_results.csv`: all 240 held-out method-instance results.
- `test_summary.csv`: aggregate held-out metrics.
- `report_*.png`: report figures.
- `run.log`: execution history.
