# Online ADMM — Modular Backends (L2-ball & SVM)

This repo contains a clean, pluggable implementation of **Online ADMM** with support for multiple problem backends. You can run the **L2-ball constrained least squares** problem (your original setup) or a **hinge-loss SVM** formulated for ADMM. The online controller adapts the penalty parameter ρ per-iteration using either **exact gradients (JAX autodiff)** or **finite differences**.

---

## Folder Structure

```
.
├─ backends/
│  ├─ base_backend.py        # Abstract (Protocol) interface for ADMM backends
│  ├─ l2_ball.py             # L2BallBackend: min 1/2||Ax-b||^2 s.t. ||y||≤1, x=y
│  └─ svm.py                 # SVMBackend: min 1/2||w||^2 + C∑max(0,z_i), D(Xw+be)+z=1
├─ online_driver.py          # Generic online ADMM driver (backend-agnostic)
├─ plot_helper_exact_grad.py # Plotting utilities (rho/constraint/objective/boxplots)
├─ simple_admm_exact_gradient.py
│                           # Example experiment runner (collects trials & plots)
├─ exact_gradient_results/   # Outputs: per-run and aggregate plots + summaries
└─ README.md                 # (this file)
```

---

## Problem Setups

### 1) L2-ball constrained least squares
\[
\min_{x,y}\ \frac12 \|Ax-b\|^2 + \mathbb{I}_{\|y\|\le 1}
\quad\text{s.t. } x=y .
\]
- Split variable: \(y\) (projected onto the unit ball each step).
- Objective reported as \(f(x)+g(y)=\tfrac12\|Ax-b\|^2\) (since \(g(y)=0\) after projection).

### 2) Linear SVM (hinge-loss, primal split)
\[
\min_{w,b,z}\ \frac12\|w\|^2 + C\sum_{i=1}^n \max(0,z_i)
\quad\text{s.t. } D(Xw+be)+z = \mathbf 1, \ \ y_i\in\{\pm1\},
\]
where \(D=\mathrm{diag}(y)\).
- Split variable: \(z\) (slacks via hinge prox).
- Objective reported as \(f(x)+g(z)=\tfrac12\|w\|^2 + C\sum_i \max(0,z_i)\).

---

## Abstract Backend Interface

All problem-specific logic is encapsulated behind a minimal interface (see `backends/base_backend.py`):

```python
class ADMMBackend(Protocol):
    def init_state(self) -> Any: ...
    def one_step(self, state: Any, rho: jnp.ndarray
                 ) -> Tuple[Any, Tuple[jnp.ndarray, jnp.ndarray]]: ...
    def step_loss(self, state: Any, rho: jnp.ndarray,
                  loss_type: str, w_s: float, w_r: float) -> jnp.ndarray: ...
    def epsilons(self, state: Any, eps_abs: float, eps_rel: float
                 ) -> Tuple[float, float]: ...
    def obj_fg(self, state: Any) -> float: ...
```

- **`init_state()`** — return the initial ADMM state (any JAX PyTree).
- **`one_step(state, rho)`** — run one ADMM iteration at fixed ρ, returning `(next_state, (r, s))` — primal residual `r` and dual residual `s` (vectors of any shapes).
- **`step_loss(state, rho, loss_type, w_s, w_r)`** — compute the *online* per-step loss after a one-step lookahead from a **frozen** state. Supports at least `"bal"` and `"sum"` (L2 backend also supports `"lyap"`).
- **`epsilons(state, eps_abs, eps_rel)`** — Boyd-style stopping thresholds `(ε_pri, ε_dua)`.
- **`obj_fg(state)`** — return the scalar objective \(f(x)+g(z)\) (or \(f(x)+g(y)\) for L2).

This design lets you **swap problems** without changing the driver or plotting code.

---

## Provided Backends

### `L2BallBackend` (`backends/l2_ball.py`)
- State: `L2State(x, y, lam, y_prev)`.
- `one_step`: solves \(x\)-update by linear solve, projects \(y\) onto the unit ball, updates \(\lambda\).
- `step_loss`: supports `"bal"`, `"sum"`, and `"lyap"` (Lyapunov needs `(rho, y, lam)`).
- `obj_fg`: returns \( \frac12\|Ax-b\|^2 \).

### `SVMBackend` (`backends/svm.py`)
- State: `SVMState(w, b, z, z_prev, u)`.
- `one_step`: solves the block system for `(w,b)`, applies the **hinge prox** to `z`, updates the scaled dual `u`; returns `(r, s)` where `s` is in \(\mathbb{R}^{d+1}\).
- `step_loss`: supports `"bal"` and `"sum"` (no `"lyap"` for this split).
- `obj_fg`: returns \( \frac12\|w\|^2 + C\sum\max(0,z_i) \).
- **JAX-native**: uses only `jax.numpy` & `jnp.linalg.solve`, so **`online_type="exact_grad"` is supported** (autodiff of the *one-step loss* works almost everywhere).

---

## The Generic Driver

`online_driver.py` contains a backend-agnostic driver:

```python
state, rho_final, logs = online_admm(
    backend: ADMMBackend,
    max_it=2000, rho0=1.0, eta=1e-2,
    online=True, online_type="exact_grad",   # or "finite_diff"
    loss_type="bal",                         # "bal", "sum", ("lyap" if backend supports)
    w_s=1.0, w_r=1.0,
    param="nu",                              # "nu" (log ρ) or "rho"
    rho_clip=(1e-6, 1e6), gclip=1e3, nu_clip=(-30., 30.),
    eps_abs=1e-4, eps_rel=1e-3,
)
```

### Logs (common across backends)
- `logs["rho_hist"]` — ρ per-iteration
- `logs["loss_hist"]` — per-step *online* loss (depends on `loss_type`)
- `logs["r_norm_hist"]`, `logs["s_norm_hist"]` — residual norms
- `logs["obj_fg"]` — true objective \(f(x)+g(z)\) (or \(f(x)+g(y)\) for L2)
- `logs["obj"]` — a convenience mirror (same as `obj_fg` in the driver)
- `logs["iters"]` — number of iterations run

---

## Plotting

Utilities in `plot_helper_exact_grad.py` include:
- **Twin-axis per-method plots**: constraint violation (left, log-scale) & objective (right) vs iteration, with **faded lines for individual trials** and **mean±std**.
- **ρ trajectories**: all methods overlay, and one-figure-per-method variants.
- **Boxplots**: iterations to finish across trials.

All paths are sanitized for Windows (no illegal filename chars).

---

## How to Use

### Requirements
- Python 3.9+
- `jax`, `jaxlib` (CPU or GPU build)
- `numpy`, `matplotlib`, `tqdm`

### 1) L2-ball example (single run)

```python
import jax
import jax.numpy as jnp
from backends.l2_ball import L2BallBackend
from online_driver import online_admm

key = jax.random.key(0)
m, n = 80, 50
A = jax.random.normal(key, (m, n)) / jnp.sqrt(m)
x_true = jax.random.normal(key, (n,))
x_true = x_true / jnp.linalg.norm(x_true)
b = A @ x_true + 0.05 * jax.random.normal(key, (m,))

backend = L2BallBackend(A, b)
state, rho_final, logs = online_admm(
    backend=backend,
    max_it=1000, rho0=1.0, eta=5e-2,
    online=True, online_type="exact_grad",
    loss_type="bal", param="nu",
)
# logs["obj_fg"], logs["r_norm_hist"], logs["rho_hist"] ready for plotting
```

### 2) SVM example (single run)

```python
import jax
import jax.numpy as jnp
from backends.svm import SVMBackend
from online_driver import online_admm

key = jax.random.key(0)
n, d = 200, 30
X = jax.random.normal(key, (n, d))
w0 = jax.random.normal(key, (d,))
b0 = 0.1
y = jnp.sign(X @ w0 + b0 + 0.1 * jax.random.normal(key, (n,)))

backend = SVMBackend(X, y, C=1.0)
state, rho_final, logs = online_admm(
    backend=backend,
    max_it=1000, rho0=1.0, eta=0.05,
    online=True, online_type="exact_grad",  # works; backend is JAX-native
    loss_type="bal", param="nu",
)
```

### 3) Running multiple trials / methods (benchmark harness)

Use `simple_admm_exact_gradient.py` as a template. It:
- defines a list of `(loss_type, online, online_type, param)` “methods,”
- loops over `num_trials`,
- collects `rho_hist`, `constraint_violation`, `objective_hist_fg`, `iters_taken`,
- generates:
  - twin-axis per-method plots (constraint vs objective),
  - ρ trajectories (overlay & per-method),
  - boxplot of iteration counts.

**Key parameters you can vary:**
- `online_type`: `"exact_grad"` (JAX autodiff) or `"finite_diff"` (robust; no autodiff needed).
- `loss_type`: `"bal"` (balance), `"sum"` (weighted sum of residuals); for L2 only, also `"lyap"`.
- `param`: `"nu"` (recommended, update in log-ρ space) or `"rho"` (additive; may be ill-scaled for `"bal"`).
- `eta`: learning rate for ρ updates.
- `rho_clip`, `nu_clip`: bounds on ρ and log-ρ.
- `gclip`: gradient clipping for stability.
- `eps_abs`, `eps_rel`: ADMM stopping tolerances.
- **Data**: change `m, n`, noise, datasets, labels, `C` (for SVM), etc.

---

## Notes & Best Practices

- **Why `param="nu"` is preferred for `"bal"`**  
  The balanced loss gradient scales like \(1/\rho\); updating in log-space (ν = log ρ) fixes poor scaling and yields stable adaptation.
- **Exact grads for SVM?**  
  Yes — the provided SVM backend uses only JAX ops (`jnp`, `jnp.linalg.solve`, piecewise via `jnp.where`), so `jax.grad` of the one-step loss works. If you reintroduce host-NumPy or Python control flow inside the step, switch to `online_type="finite_diff"`.
- **Residual shapes**  
  They can differ across problems (e.g., SVM `s ∈ R^{d+1}`); the driver logs only **norms**, so plotting stays unified.
- **Lyapunov loss**  
  Only meaningful for the L2 backend (depends on `(y, λ)`). It is **disallowed** in the SVM backend by design.

---

## Extending: Add Your Own Backend

1. Create `backends/my_problem.py`.
2. Implement a class `MyBackend(ADMMBackend)` that fills the five methods.
3. Make sure your backend uses JAX (`jnp`) if you want `online_type="exact_grad"`.
4. Plug it into the driver:
   ```python
   from backends.my_problem import MyBackend
   backend = MyBackend(...)
   state, rho_final, logs = online_admm(backend=backend, ...)
   ```

---

## Outputs

All experiment plots and summaries are written under:
```
exact_gradient_results/
├─ summary_*.txt
├─ aggregate_plots/
│  ├─ cv_obj_twin/                     # per-method twin-axis plots
│  ├─ rho_trajectories_by_method/      # per-method ρ plots
│  ├─ rho_trajectories_all.png         # overlay of all methods
│  └─ boxplot_iterations.png
└─ loss_*_.../                         # (if using per-run plotting)
```

---

## Dependencies

- `jax`, `jaxlib` (install CPU or GPU wheel appropriate for your environment)
- `numpy`
- `matplotlib`
- `tqdm`

Example install:
```bash
pip install "jax[cpu]" numpy matplotlib tqdm
```
*(For GPU, see JAX install docs for the correct CUDA/ROCm wheels.)*

---

If you want, you can also add a **CLI wrapper (argparse)** to run grid sweeps over datasets/methods from the command line.