from typing import NamedTuple, Tuple, Optional, Dict, List
import matplotlib.pyplot as plt
import os
import re
import numpy as np
from matplotlib.cm import get_cmap


def ensure_dir(path: str):
    if path:
        os.makedirs(path, exist_ok=True)


def method_label(k):
    print(k)
    # (loss_type, online, online_type, param), impl = k
    # return f"{loss_type} | {online_type} | {param} | {impl}" if online else f"offline | {impl}"
    if len(k[0]) == 2:
        (loss_type, online_type), impl = k
        if impl == "diagonal_scaling":
            return f"diagonal_scaling"
        elif impl == "offline":
            return f"offline"
        else:
            return f"{loss_type} | {online_type} | {impl}"
    else:
        # (loss_type, online, online_type, param), impl = k
        # return f"{loss_type} | {online_type} | {param} | {impl}" if online else f"offline | {impl}"
        (loss_type, online, online_type, param) = k
        if online_type == "heuristic":
            return f"{online_type}"
        elif not online:
            return f"offline"
        return f"{loss_type} | {online_type}"


def _key_sorter(k):
    """
    Produce a sortable string tuple consistent with method_label().
    Expected key shapes:
      ( (loss_type, online_type), impl )
      ( None, impl )
    """
    if not isinstance(k, tuple) or len(k) != 2:
        # fallback for unexpected formats
        return (str(k), "")
    meta, impl = k

    impl_str = str(impl) if impl is not None else ""
    if isinstance(meta, (tuple, list)) and len(meta) == 2:
        loss_type, online_type = meta
        loss_str = str(loss_type) if loss_type is not None else ""
        online_str = str(online_type) if online_type is not None else ""
        return (impl_str.lower(), loss_str.lower(), online_str.lower())
    else:
        return (impl_str.lower(), str(meta).lower())


def _key_to_label(k):
    """
    Match method_label() output style for legend labels.
    """
    meta, impl = k
    if impl == "diagonal_scaling":
        return "diagonal_scaling"
    elif impl == "offline":
        return "offline"
    elif isinstance(meta, (tuple, list)) and len(meta) == 2:
        loss_type, online_type = meta
        return f"{loss_type} | {online_type} | {impl}"
    else:
        return str(impl)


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
    # (loss_type, online, online_type, param), impl = k
    # return f"{loss_type} | {online_type} | {param} | {impl}" if online else f"offline | {impl}"
    (loss_type, online, online_type, param) = k
    if online_type == "heuristic":
        return f"{online_type}"
    elif not online:
        return f"offline"
    return f"{loss_type} | {online_type}"


def _method_sort_key(m):
    (loss_type, online, online_type, param) = m
    return (loss_type, online_type, param, online)


def _label_for_method(m):
    loss, online, online_type, param = m
    return f"{loss} | {'online' if online else 'offline'} | {online_type} | {param}"


def plot_cv_obj_twin_per_method(
    constraint_hist: Dict[Tuple[str, bool, str, str], List[np.ndarray]],
    # pass obj_fg here
    obj_hist: Dict[Tuple[str, bool, str, str], List[np.ndarray]],
    outdir: str,
    ylog_cv: bool = True,
    ylog_obj: bool = False,
    show_mean_band: bool = True,
    alpha_runs: float = 0.25,
    num_trials: int = 1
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
            outdir, f"{_safe_name(_method_label(k))}_cv_obj_twin_num_trials_{num_trials}.png")
        fig.savefig(outpath, dpi=160, bbox_inches='tight')
        plt.close(fig)


def plot_cv_obj_twin_per_method_versatile(
    constraint_hist: Dict[Tuple[any, any], List[np.ndarray]],
    obj_hist: Dict[Tuple[any, any], List[np.ndarray]],
    outdir: str,
    ylog_cv: bool = True,
    ylog_obj: bool = False,
    show_mean_band: bool = True,
    alpha_runs: float = 0.25,
    num_trials: int = 1
):
    os.makedirs(outdir, exist_ok=True)

    # Fixed colors
    color_cv = 'tab:blue'
    color_ob = 'tab:orange'

    def _safe_name_local(s: str) -> str:
        # Use your own _safe_name if you already have one; otherwise:
        import re
        s = s.lower().strip()
        s = re.sub(r"\s+", "_", s)
        s = re.sub(r"[^a-z0-9_\-]+", "", s)
        return s or "plot"

    keys = sorted(list(constraint_hist.keys()), key=_key_sorter)

    for k in keys:
        cv_runs = constraint_hist.get(k, [])
        ob_runs = obj_hist.get(k, [])
        if not cv_runs or not ob_runs:
            continue

        def _to_1d(arr_like):
            a = np.asarray(arr_like)
            if a.ndim == 0:            # scalar -> skip or make length-1
                return None
            a = np.ravel(a)             # squeeze to 1-D
            return a if a.size > 0 else None

        cv_arrs = [x for x in (_to_1d(r) for r in cv_runs) if x is not None]
        ob_arrs = [x for x in (_to_1d(r) for r in ob_runs) if x is not None]
        if not cv_arrs or not ob_arrs:
            continue

        # Truncate to the shortest available length
        min_len = min(min(a.shape[0] for a in cv_arrs),
                      min(b.shape[0] for b in ob_arrs))
        if min_len <= 0:
            continue

        cv = np.vstack([a[:min_len] for a in cv_arrs])
        ob = np.vstack([b[:min_len] for b in ob_arrs])

        mean_cv, std_cv = cv.mean(0), cv.std(0)
        mean_ob, std_ob = ob.mean(0), ob.std(0)
        x = np.arange(min_len)

        fig, ax1 = plt.subplots(figsize=(10.5, 4.8))
        ax2 = ax1.twinx()

        # Individual runs
        for r in cv:
            ax1.plot(x, r, color=color_cv, alpha=alpha_runs,
                     linewidth=1.0, zorder=2)
        for r in ob:
            ax2.plot(x, r, color=color_ob, alpha=alpha_runs,
                     linewidth=1.0, zorder=2)

        # Means
        l1, = ax1.plot(x, mean_cv, color=color_cv, linewidth=2.6,
                       label=r"constraint $\|x-y\|$", zorder=4)
        l2, = ax2.plot(x, mean_ob, color=color_ob, linewidth=2.6,
                       label=r"objective $f(x)+g(z)$", zorder=4)

        # Bands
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

        label = _key_to_label(k)
        ax1.set_title(f"{label} — constraint & objective vs iteration")
        ax1.grid(True, which='both', linestyle=':', alpha=0.6)

        ax1.legend([l1, l2], [l1.get_label(), l2.get_label()],
                   loc="center left", bbox_to_anchor=(1, 0.5))

        fig.tight_layout()
        fname = f"{_safe_name_local(label)}_cv_obj_twin_num_trials_{num_trials}.png"
        outpath = os.path.join(outdir, fname)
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
    bp = plt.boxplot(series, labels=labels, showfliers=False)

    # Annotate median values
    for i, s in enumerate(series, start=1):
        median_val = np.median(s)
        # get upper whisker y from boxplot artist (each box has 2 whiskers)
        upper_whisker = np.max(bp['whiskers'][2*(i-1)+1].get_ydata())
        y_min, y_max = plt.ylim()
        offset = 0.02 * (y_max - y_min)
        plt.text(
            i, upper_whisker + offset,
            f'{median_val:.3g}',
            ha='center', va='bottom',
            fontsize=9, fontweight='bold', color='black'
        )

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


def plot_rho_trajectories_all_versatille(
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

    keys = sorted(list(rho_hist.keys()), key=_key_sorter)

    for i, k in enumerate(keys):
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


def plot_rho_trajectories_per_method_versatille(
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

    keys = sorted(list(rho_hist.keys()), key=_key_sorter)

    for k in keys:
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


def plot_series_by_method(
    series,
    *,
    backends=("jax", "numpy"),
    outdir="plots",
    series_name="Series",          # e.g., "Objective" or "Loss"
    title_prefix=None,             # e.g., "Objective vs iteration" / "Loss vs iteration"
    y_label=None,                  # e.g., "Objective" / "Loss"
    require_all_backends=False,
    show_trials=True,
    show_mean=True,
    with_std=True,
    y_log=False,
    dpi=160,
):
    """
    Generic plotter for per-iteration series across methods and backends.

    Parameters
    ----------
    series : dict
        {(method_tuple, backend_str) -> list of trials},
        where each trial is a 1D list/array of values per iteration.

    Returns
    -------
    saved : list[str]
        Paths of saved figures (one per method).
    """
    os.makedirs(outdir, exist_ok=True)

    if title_prefix is None:
        title_prefix = f"{series_name} vs iteration"
    if y_label is None:
        y_label = series_name

    # Derive the set of "pure" methods (without backend)
    pure_methods = sorted({k[0] for k in series.keys()}, key=_method_sort_key)

    _linestyles = ["-", "--", "-.", ":"]
    _alpha_trials = 0.22
    _lw_mean = 2.2

    backend_style = {}
    for i, be in enumerate(backends):
        backend_style[be] = {
            "linestyle": _linestyles[i % len(_linestyles)],
            "alpha_trials": _alpha_trials,
            "lw_mean": _lw_mean,
            "label": be,
        }

    saved = []
    print("pure_methods:", pure_methods)
    print("backends:", backends)
    print("series keys:", series.keys())
    for m in pure_methods:
        # Which requested backends have non-empty data?
        avail = [b for b in backends if (
            m, b) in series and len(series[(m, b)]) > 0]
        if require_all_backends and len(avail) != len(backends):
            continue
        if not require_all_backends and not avail:
            continue

        print("avail:", avail)

        plt.figure(figsize=(9.5, 4.8))
        title = f"{title_prefix} — {_label_for_method(m)}"
        plt.title(title)
        plt.xlabel("Iteration")
        plt.ylabel(y_label)
        if y_log:
            plt.yscale("log")

        for be in avail:
            trials = series[(m, be)]
            # normalize each trial to a 1D float array
            trials = [np.asarray(t, dtype=float).ravel()
                      for t in trials if len(t) > 0]
            if not trials:
                continue

            max_len = max(len(t) for t in trials)
            T = len(trials)
            pad = np.full((T, max_len), np.nan, dtype=float)
            for i, t in enumerate(trials):
                pad[i, :len(t)] = t

            style = backend_style.get(be, {})

            # plot individual trials
            if show_trials:
                for i in range(T):
                    plt.plot(
                        pad[i, :],
                        linestyle=style.get("linestyle", "-"),
                        alpha=style.get("alpha_trials", 0.20),
                        label=None,
                    )

            # plot mean and std band
            if show_mean:
                mean = np.nanmean(pad, axis=0)
                (line,) = plt.plot(
                    mean,
                    linestyle=style.get("linestyle", "-"),
                    linewidth=style.get("lw_mean", 2.0),
                    label=style.get("label", be) + " (mean)",
                )
                if with_std and T >= 2:
                    std = np.nanstd(pad, axis=0)
                    x = np.arange(max_len)
                    color = line.get_color()
                    plt.fill_between(x, mean - std, mean + std,
                                     alpha=0.15, linewidth=0, color=color)

        # Put legend outside so it doesn't cover curves
        plt.legend(loc="upper left", bbox_to_anchor=(
            1.02, 1.0), borderaxespad=0.0)
        plt.tight_layout()

        fname = _safe_name(f"{series_name.lower()}_{_label_for_method(m)}.png")
        outpath = os.path.join(outdir, fname)
        plt.savefig(outpath, dpi=dpi)
        plt.close()
        saved.append(outpath)

    return saved

# --- Thin wrappers for convenience/back-compat ---


def plot_objective_by_method(
    obj,
    *,
    backends=("jax", "numpy"),
    outdir="plots_objective",
    require_all_backends=False,
    show_trials=True,
    show_mean=True,
    with_std=True,
    y_log=False,
    dpi=160,
):
    return plot_series_by_method(
        obj,
        backends=backends,
        outdir=outdir,
        series_name="Objective",
        title_prefix="Objective vs iteration",
        y_label="Objective",
        require_all_backends=require_all_backends,
        show_trials=show_trials,
        show_mean=show_mean,
        with_std=with_std,
        y_log=y_log,
        dpi=dpi,
    )


def plot_loss_by_method(
    loss,
    *,
    backends=("jax", "numpy"),
    outdir="plots_loss",
    require_all_backends=False,
    show_trials=True,
    show_mean=True,
    with_std=True,
    y_log=False,
    dpi=160,
):
    return plot_series_by_method(
        loss,
        backends=backends,
        outdir=outdir,
        series_name="Loss",
        title_prefix="Loss vs iteration",
        y_label="Loss",
        require_all_backends=require_all_backends,
        show_trials=show_trials,
        show_mean=show_mean,
        with_std=with_std,
        y_log=y_log,
        dpi=dpi,
    )


# def _safe_name(s: str) -> str:
#     return re.sub(r'[^A-Za-z0-9._-]+', '_', s).strip('_')


def plot_residuals_and_tolerances_by_method(
    r_dict,
    s_dict=None,
    eps_pri_dict=None,
    eps_dua_dict=None,
    backends=("jax", "numpy"),
    outdir="plots_residuals",
    require_all_backends=False,
    show_trials=True,
    show_mean=True,
    with_std=True,
    y_log=True,
    dpi=160,
):
    """
    Plot residual norms (||r|| and optionally ||s||) vs iteration, with optional
    tolerance overlays (eps_pri, eps_dua), for each *method*.

    Inputs follow the same keying as your obj dict:
      r_dict[(method, backend)] -> list of 1D arrays (||r|| history per trial)
      s_dict[(method, backend)] -> list of 1D arrays (||s|| history per trial) [optional]
      eps_pri_dict[(method, backend)] -> list of 1D arrays (eps_pri per trial) [optional]
      eps_dua_dict[(method, backend)] -> list of 1D arrays (eps_dua per trial) [optional]

    One PNG per method, with JAX/NumPy overlaid on same axes.
    """

    def _method_sort_key(m):
        # m = (loss_type, online, online_type, param)
        return (m[0], m[1], m[2], m[3])

    def _label_for_method(m):
        loss, online, online_type, param = m
        return f"{loss} | {'online' if online else 'offline'} | {online_type} | {param}"

    os.makedirs(outdir, exist_ok=True)

    # Collect unique methods from r_dict (primary driver)
    pure_methods = sorted({k[0] for k in r_dict.keys()}, key=_method_sort_key)

    # Styles: solid for r, dotted for s; tolerance as thin dashed
    curve_style = {
        "r":     {"linestyle": "-",  "alpha_trials": 0.22, "lw_mean": 2.2, "label": "‖r‖"},
        "s":     {"linestyle": ":",  "alpha_trials": 0.22, "lw_mean": 2.2, "label": "‖s‖"},
        "eps_p": {"linestyle": "--", "lw_mean": 1.4, "label": "ε_pri (mean)"},
        "eps_d": {"linestyle": "--", "lw_mean": 1.4, "label": "ε_dua (mean)"},
    }
    # color/linestyle separation by backend happens naturally via matplotlib color cycle

    saved = []
    for m in pure_methods:
        # Which backends are present for r?
        avail = [b for b in backends if (
            m, b) in r_dict and len(r_dict[(m, b)]) > 0]
        if require_all_backends and len(avail) != len(backends):
            continue
        if not require_all_backends and not avail:
            continue

        plt.figure(figsize=(10.5, 5.2))
        plt.title(f"Residuals vs iteration — {_label_for_method(m)}")
        plt.xlabel("Iteration")
        plt.ylabel("Norm")
        if y_log:
            plt.yscale("log")

        legend_handles = []

        for be in avail:
            # ----- helper to pad trials to same length -----
            def _pad(trials):
                if not trials:
                    return None
                arrs = [np.asarray(t, dtype=float).ravel()
                        for t in trials if len(t) > 0]
                if not arrs:
                    return None
                L = max(len(a) for a in arrs)
                pad = np.full((len(arrs), L), np.nan, dtype=float)
                for i, a in enumerate(arrs):
                    pad[i, :len(a)] = a
                return pad

            # r
            r_pad = _pad(r_dict.get((m, be), []))
            # s (optional)
            s_pad = _pad(s_dict.get((m, be), [])) if s_dict else None
            # tolerances (optional)
            ep_pad = _pad(eps_pri_dict.get((m, be), [])
                          ) if eps_pri_dict else None
            ed_pad = _pad(eps_dua_dict.get((m, be), [])
                          ) if eps_dua_dict else None

            # plot r
            if r_pad is not None:
                T, L = r_pad.shape
                if show_trials:
                    for i in range(T):
                        plt.plot(r_pad[i, :],
                                 linestyle=curve_style["r"]["linestyle"],
                                 alpha=curve_style["r"]["alpha_trials"],
                                 label=None)
                if show_mean:
                    r_mean = np.nanmean(r_pad, axis=0)
                    (line_r,) = plt.plot(r_mean,
                                         linestyle=curve_style["r"]["linestyle"],
                                         linewidth=curve_style["r"]["lw_mean"],
                                         label=f"{be} {curve_style['r']['label']} (mean)")
                    if with_std and T >= 2:
                        r_std = np.nanstd(r_pad, axis=0)
                        x = np.arange(L)
                        plt.fill_between(x, r_mean - r_std, r_mean + r_std,
                                         alpha=0.15, linewidth=0, color=line_r.get_color())

            # plot s (if provided)
            if s_pad is not None:
                T, L = s_pad.shape
                if show_trials:
                    for i in range(T):
                        plt.plot(s_pad[i, :],
                                 linestyle=curve_style["s"]["linestyle"],
                                 alpha=curve_style["s"]["alpha_trials"],
                                 label=None)
                if show_mean:
                    s_mean = np.nanmean(s_pad, axis=0)
                    (line_s,) = plt.plot(s_mean,
                                         linestyle=curve_style["s"]["linestyle"],
                                         linewidth=curve_style["s"]["lw_mean"],
                                         label=f"{be} {curve_style['s']['label']} (mean)")

            # plot tolerances (mean only; they are thresholds)
            if ep_pad is not None:
                ep_mean = np.nanmean(ep_pad, axis=0)
                plt.plot(ep_mean,
                         linestyle=curve_style["eps_p"]["linestyle"],
                         linewidth=curve_style["eps_p"]["lw_mean"],
                         label=f"{be} {curve_style['eps_p']['label']}")

            if ed_pad is not None:
                ed_mean = np.nanmean(ed_pad, axis=0)
                plt.plot(ed_mean,
                         linestyle=curve_style["eps_d"]["linestyle"],
                         linewidth=curve_style["eps_d"]["lw_mean"],
                         label=f"{be} {curve_style['eps_d']['label']}")

        plt.legend(loc="upper left", bbox_to_anchor=(
            1.02, 1.0), borderaxespad=0.0)
        plt.tight_layout()

        outpath = os.path.join(outdir, _safe_name(
            f"residuals_{_label_for_method(m)}.png"))
        plt.savefig(outpath, dpi=dpi)
        plt.close()
        saved.append(outpath)

    return saved
