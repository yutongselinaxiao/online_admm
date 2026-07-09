# Extreme-Heterogeneity Sensitivity Check: 500 Iterations

This follow-up increases only the iteration cap from 300 to 500 for the 10 extreme-heterogeneity trials. The data seeds, objective tolerance, scalar grid, and grouped oracle grid are unchanged.

## Results

| Metric | Scalar | Grouped |
|---|---:|---:|
| Converged trials | 9/10 | 10/10 |
| Mean iterations | 350.8 | 77.9 |
| Median iterations | 354 | 49.5 |
| Minimum iterations | 176 | 11 |
| Maximum iterations | 500 | 329 |

Grouped rho is faster on all 10 trials and saves 272.9 iterations on average. Trial 9, which had not converged by 300, reaches the `1e-6` objective-gap tolerance at grouped iteration 329. Scalar reaches it at iteration 384. Scalar trial 1 remains unconverged at 500, with relative objective gap `6.52e-4`.

![Iterations at cap 500](report_iterations_by_trial.png)

![Convergence at cap 500](report_convergence_by_case.png)

## Per-Trial Iterations

| Trial | Scalar | Grouped | Scalar converged | Grouped converged | Saved |
|---:|---:|---:|---|---|---:|
| 0 | 460 | 50 | Yes | Yes | 410 |
| 1 | 500 | 131 | No | Yes | 369 |
| 2 | 286 | 20 | Yes | Yes | 266 |
| 3 | 176 | 11 | Yes | Yes | 165 |
| 4 | 197 | 52 | Yes | Yes | 145 |
| 5 | 456 | 49 | Yes | Yes | 407 |
| 6 | 347 | 19 | Yes | Yes | 328 |
| 7 | 341 | 86 | Yes | Yes | 255 |
| 8 | 361 | 32 | Yes | Yes | 329 |
| 9 | 384 | 329 | Yes | Yes | 55 |

## Interpretation

This check shows that every grouped case can converge under the current oracle grid. It is not necessary to use 500 iterations as the primary experimental budget, however. The 300-iteration result is more informative about finite-budget robustness, while this run demonstrates eventual convergence and confirms that the grouped advantage remains substantial with a larger cap.

The defensible claim is:

> On the extreme heterogeneous problems, grouped rho converges on all tested seeds within 500 iterations and is faster than the best scalar rho on every seed. Scalar rho eventually converges on most seeds, but requires substantially more iterations.

