from typing import NamedTuple, Tuple, Optional, Dict, List
import matplotlib.pyplot as plt
import os
import re
import numpy as np
from matplotlib.cm import get_cmap


def ensure_dir(path: str):
    if path:
        os.makedirs(path, exist_ok=True)


def method_label(k: Tuple[str, bool, str, str]) -> str:
    loss_type, online, online_type, param = k
    if online:
        return f"{loss_type} | {online_type} | {param}"
    else:
        return f"offline"


def align_to_min_length(arrs: List[np.ndarray]) -> np.ndarray:
    """Stack 1D arrays by truncating to the shortest length. Returns (runs, min_len)."""
    min_len = min(len(a) for a in arrs)
    return np.vstack([np.asarray(a[:min_len]) for a in arrs])


def sanitize(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name).strip("_")

# ---------- plotting: twin-axis per method ----------


def _safe_name(s: str) -> str:
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', s).strip('_')


def _method_label(k: Tuple[str, bool, str, str]) -> str:
    loss_type, online, online_type, param = k
    return f"{loss_type} | {online_type} | {param}" if online else f"offline"


def plot_cv_obj_twin_per_method(
    constraint_hist: Dict[Tuple[str, bool, str, str], List[np.ndarray]],
    # pass obj_fg here
    obj_hist: Dict[Tuple[str, bool, str, str], List[np.ndarray]],
    outdir: str,
    ylog_cv: bool = True,
    ylog_obj: bool = False,
    show_mean_band: bool = True,
    alpha_runs: float = 0.25,
):
    os.makedirs(outdir, exist_ok=True)

    # Hard-set contrasting colors (never rely on axis color cycles)
    color_cv = 'tab:blue'    # constraint ||x - y||
    color_ob = 'tab:orange'  # objective f(x) + g(z)

    for k in sorted(constraint_hist.keys()):
        cv_runs = constraint_hist.get(k, [])
        ob_runs = obj_hist.get(k, [])
        if not cv_runs or not ob_runs:
            continue

        min_len = min(min(len(a) for a in cv_runs), min(len(b)
                      for b in ob_runs))
        cv = np.vstack([np.asarray(a[:min_len]) for a in cv_runs])
        ob = np.vstack([np.asarray(b[:min_len]) for b in ob_runs])

        mean_cv, std_cv = cv.mean(0), cv.std(0)
        mean_ob, std_ob = ob.mean(0), ob.std(0)
        x = np.arange(min_len)

        fig, ax1 = plt.subplots(figsize=(10.5, 4.8))
        ax2 = ax1.twinx()

        # Individual runs (faint) — explicit colors
        for r in cv:
            ax1.plot(x, r, color=color_cv, alpha=alpha_runs,
                     linewidth=1.0, zorder=2)
        for r in ob:
            ax2.plot(x, r, color=color_ob, alpha=alpha_runs,
                     linewidth=1.0, zorder=2)

        # Mean lines — explicit colors, full opacity
        l1, = ax1.plot(x, mean_cv, color=color_cv, linewidth=2.6,
                       label=r"constraint $\|x-y\|$", zorder=4)
        l2, = ax2.plot(x, mean_ob, color=color_ob, linewidth=2.6,
                       label=r"objective $f(x)+g(z)$", zorder=4)

        # Shaded mean±std — explicit colors
        if show_mean_band:
            ax1.fill_between(x, mean_cv-std_cv, mean_cv+std_cv,
                             color=color_cv, alpha=0.18, zorder=1)
            ax2.fill_between(x, mean_ob-std_ob, mean_ob+std_ob,
                             color=color_ob, alpha=0.18, zorder=1)

        if ylog_cv:
            ax1.set_yscale("log")
        if ylog_obj:
            ax2.set_yscale("log")

        ax1.set_xlabel("Iteration")
        ax1.set_ylabel(r"Constraint violation $\|x-y\|$", color=color_cv)
        ax2.set_ylabel(r"Objective $f(x)+g(z)$", color=color_ob)
        ax1.tick_params(axis='y', colors=color_cv)
        ax2.tick_params(axis='y', colors=color_ob)

        ax1.set_title(
            f"{_method_label(k)} — constraint & objective vs iteration")
        ax1.grid(True, which='both', linestyle=':', alpha=0.6)

        # Legend outside
        ax1.legend([l1, l2], [l1.get_label(), l2.get_label()],
                   loc="center left", bbox_to_anchor=(1, 0.5))

        fig.tight_layout()
        outpath = os.path.join(
            outdir, f"{_safe_name(_method_label(k))}_cv_obj_twin.png")
        fig.savefig(outpath, dpi=160, bbox_inches='tight')
        plt.close(fig)

# ---------- boxplot: iterations to finish ----------


def plot_iters_boxplot(
    iters_dict: Dict[Tuple[str, bool, str, str], List[int]],
    outpath: str,
    order_keys: List[Tuple[str, bool, str, str]] = None
):
    ensure_dir(os.path.dirname(outpath) or ".")
    if order_keys is None:
        order_keys = sorted(iters_dict.keys())
    labels = [method_label(k) for k in order_keys]
    series = [iters_dict[k] for k in order_keys]
    plt.figure(figsize=(12, 5))
    plt.boxplot(series, tick_labels=labels, showfliers=False)
    plt.ylabel("Iterations to finish")
    plt.title("Iterations to convergence across trials")
    plt.xticks(rotation=25, ha='right')
    plt.tight_layout()
    plt.savefig(outpath, dpi=160, bbox_inches='tight')
    plt.close()


def method_key(loss_type: str, online: bool, online_type: str, param: str) -> Tuple[str, bool, str, str]:
    return (loss_type, online, online_type, param)


def aggregate_final_metrics(
    constraint_hist: Dict[Tuple[str, bool, str, str], List[np.ndarray]],
    obj_hist: Dict[Tuple[str, bool, str, str], List[np.ndarray]]
) -> Tuple[Dict[Tuple[str, bool, str, str], List[float]],
           Dict[Tuple[str, bool, str, str], List[float]]]:
    """
    Take final values per trial for each method.
    Returns (final_constraints, final_objectives) as dicts method->list[float].
    """
    finals_c = {}
    finals_o = {}
    for k, runs in constraint_hist.items():
        finals_c[k] = [float(np.asarray(run)[-1])
                       for run in runs if len(run) > 0]
    for k, runs in obj_hist.items():
        finals_o[k] = [float(np.asarray(run)[-1])
                       for run in runs if len(run) > 0]
    return finals_c, finals_o


def plot_boxplot_metric(
    data: Dict[Tuple[str, bool, str, str], List[float]],
    title: str,
    ylabel: str,
    outpath: str,
    order_keys: List[Tuple[str, bool, str, str]] = None
):
    """
    Boxplot of scalar-per-trial metric across methods.
    """
    ensure_dir(os.path.dirname(outpath) or ".")
    if order_keys is None:
        order_keys = sorted(data.keys())
    labels = [method_label(k) for k in order_keys]
    series = [data[k] for k in order_keys]

    plt.figure(figsize=(12, 5))
    plt.boxplot(series, labels=labels, showfliers=False)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(rotation=25, ha='right')
    plt.tight_layout()
    plt.savefig(outpath, dpi=160, bbox_inches='tight')
    plt.close()


def plot_rho_trajectories_all(
    rho_hist: Dict[Tuple[str, bool, str, str], List[np.ndarray]],
    title: str,
    outpath: str,
    y_log: bool = True,
    show_mean_band: bool = True,
    alpha_runs: float = 0.35
):
    """
    For each method: plot all runs (thin) and mean±std (thick band) on one figure,
    assigning a unique color per method.
    """
    ensure_dir(os.path.dirname(outpath) or ".")
    plt.figure(figsize=(12, 6))

    # Use a colormap to assign unique colors
    cmap = get_cmap("tab10")  # or "tab20", "viridis", etc.
    num_methods = len(rho_hist.keys())
    colors = [cmap(i % cmap.N) for i in range(num_methods)]

    linestyles = ['-', '--', '-.', ':']
    ls_idx = 0

    for i, k in enumerate(sorted(rho_hist.keys())):
        runs = rho_hist[k]
        if len(runs) == 0:
            continue
        stack = align_to_min_length([np.asarray(r) for r in runs])
        mean = stack.mean(axis=0)
        std = stack.std(axis=0)

        color = colors[i % len(colors)]
        linestyle = linestyles[ls_idx % len(linestyles)]

        # Plot individual runs (faint)
        for r in stack:
            plt.plot(r, linestyle=linestyle, color=color,
                     alpha=alpha_runs, linewidth=1.0)

        # Mean ± std
        x = np.arange(len(mean))
        plt.plot(mean, linewidth=2.5, color=color, label=method_label(k))
        if show_mean_band:
            plt.fill_between(x, mean - std, mean + std,
                             color=color, alpha=0.15)

        ls_idx += 1

    if y_log:
        plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel(r"$\rho$")
    plt.title(title)

    # Legend outside plot area
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.grid(True, which='both', linestyle=':')
    plt.tight_layout()
    plt.savefig(outpath, dpi=160, bbox_inches='tight')
    plt.close()


def plot_rho_trajectories_per_method(
    rho_hist: Dict[Tuple[str, bool, str, str], List[np.ndarray]],
    outdir: str,
    y_log: bool = True
) -> List[str]:
    """
    One figure per method: all runs + mean±std.
    Returns list of saved filepaths.
    """
    os.makedirs(outdir, exist_ok=True)
    saved = []

    for k in sorted(rho_hist.keys()):
        runs = rho_hist[k]
        if not runs:
            continue

        # stack to shortest length
        min_len = min(len(r) for r in runs)
        stack = np.vstack([np.asarray(r[:min_len]) for r in runs])
        mean = stack.mean(axis=0)
        std = stack.std(axis=0)
        x = np.arange(min_len)

        fig, ax = plt.subplots(figsize=(9, 4))
        for r in stack:
            ax.plot(x, r, alpha=0.35)

        ax.plot(x, mean, linewidth=2.5, label=f"mean: {method_label(k)}")
        ax.fill_between(x, mean-std, mean+std, alpha=0.2)

        if y_log:
            ax.set_yscale("log")
        ax.set_xlabel("Iteration")
        ax.set_ylabel(r"$\rho$")
        ax.set_title(f"ρ Trajectories — {method_label(k)}")
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
        ax.grid(True, which='both', linestyle=':')
        fig.tight_layout()

        # build a FILE path; don't overwrite 'outdir'
        fname = f"{_safe_name(method_label(k))}.png"
        fpath = os.path.join(outdir, fname)
        plt.savefig(fpath, dpi=160, bbox_inches='tight')
        plt.close(fig)

        saved.append(fpath)

    return saved


def plot_rho_vs_iter(log, title: str = "rho vs Iterations", outdir: Optional[str] = None, label: Optional[str] = None, y_log: bool = False):
    """
    Plot rho history over iterations.
    log: OnlineLog returned by online_admm
    """
    plt.figure(figsize=(8, 4))
    if label is None:
        plt.plot(log, label=r"$\rho$")
    else:
        plt.plot(log, label=label)
    plt.xlabel("Iteration")
    plt.ylabel(r"$\rho$")
    if y_log:
        plt.yscale("log")
    plt.title(title)
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{outdir}/{title.replace(' ', '_')}.png", bbox_inches='tight')


def plot_loss_or_obj_vs_iter(log, label, title: str = "Objective vs Iterations", outdir: Optional[str] = None):
    """
    Plot objective (loss) history over iterations.
    log: OnlineLog returned by online_admm
    """
    plt.figure(figsize=(8, 4))
    plt.plot(log, label=label)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{outdir}/{title.replace(' ', '_')}.png", bbox_inches='tight')
