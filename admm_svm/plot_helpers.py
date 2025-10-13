import matplotlib.pyplot as plt
import numpy as np
import os


def plot_admm_history(hist, tag, show_obj=True, show_acc=False, logy_res=True, logy_rho=True, base_dir="admm_svm_results"):
    """
    hist: the 'history' dict returned by admm_svm(..., return_history=True)
          keys: 'r', 's', 'rho', 'obj', 'acc' (lists of per-iteration values)
    """
    os.makedirs(base_dir, exist_ok=True)
    it = np.arange(1, len(hist["r"]) + 1)

    # primal residual ||r||
    plt.figure()
    plt.plot(it, hist["r"])
    plt.plot(it, hist["eps_pri"], linestyle="--",
             label=r"$\epsilon_{\mathrm{pri}}$")
    if logy_res:
        plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel(r"$\|r^{k}\|_2$")
    plt.title("ADMM: Primal Residual Norm")
    plt.grid(True)
    plt.savefig(os.path.join(base_dir, f"admm_primal_residual_{tag}.png"),
                dpi=150)

    # dual residual ||s||
    plt.figure()
    plt.plot(it, hist["s"])
    plt.plot(it, hist["eps_dua"], linestyle="--",
             label=r"$\epsilon_{\mathrm{dua}}$")
    if logy_res:
        plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel(r"$\|s^{k}\|_2$")
    plt.title("ADMM: Dual Residual Norm")
    plt.grid(True)
    plt.savefig(os.path.join(base_dir, f"admm_dual_residual_{tag}.png"),
                dpi=150)

    # rho trajectory
    plt.figure()
    plt.plot(it, hist["rho"])
    if logy_rho:
        plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel(r"$\rho_k$")
    plt.title("Penalty Parameter (rho) Over Iterations")
    plt.grid(True)
    plt.savefig(os.path.join(
        base_dir, f"admm_rho_{tag}.png"), dpi=150)

    # objective
    if show_obj and "obj" in hist and len(hist["obj"]) == len(it):
        plt.figure()
        plt.plot(it, hist["obj"])
        plt.xlabel("Iteration")
        plt.ylabel("Objective")
        plt.title("Objective Value")
        plt.grid(True)
        plt.savefig(os.path.join(base_dir, f"admm_objective_{tag}.png"),
                    dpi=150)

    # accuracy (optional, only if you trained/tested on same X,y)
    if show_acc and "acc" in hist and len(hist["acc"]) == len(it):
        plt.figure()
        plt.plot(it, hist["acc"])
        plt.xlabel("Iteration")
        plt.ylabel("Accuracy")
        plt.title("Training Accuracy")
        plt.grid(True)
        plt.savefig(os.path.join(base_dir, f"admm_accuracy_{tag}.png"),
                    dpi=150)

    # plt.show()


def plot_admm_sanity(history, base_dir="admm_svm_results", tag=""):
    """
    history: the 'history' dict returned by admm_svm(..., return_history=True)
             must contain keys: r, s, rho, obj, eps_pri, eps_dua, g
    tag    : filename suffix like '_online' or '_offline'
    """
    os.makedirs(base_dir, exist_ok=True)
    it = np.arange(1, len(history["r"]) + 1)

    # 1) Primal residual vs threshold
    plt.figure()
    plt.plot(it, history["r"], label=r"$\|r^k\|_2$")
    plt.plot(it, history["eps_pri"], linestyle="--",
             label=r"$\epsilon_{\mathrm{pri}}$")
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.title("Primal residual vs threshold")
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(
        base_dir, f"sanity_primal_vs_thresh{tag}.png"), dpi=150)

    # 2) Dual residual vs threshold
    plt.figure()
    plt.plot(it, history["s"], label=r"$\|s^k\|_2$")
    plt.plot(it, history["eps_dua"], linestyle="--",
             label=r"$\epsilon_{\mathrm{dua}}$")
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.title("Dual residual vs threshold")
    plt.grid(True)
    plt.legend()
    plt.savefig(os.path.join(
        base_dir, f"sanity_dual_vs_thresh{tag}.png"), dpi=150)

    # 3) ρ trajectory
    plt.figure()
    plt.plot(it, history["rho"])
    plt.yscale("log")
    plt.xlabel("Iteration")
    plt.ylabel(r"$\rho_k$")
    plt.title("Penalty parameter trajectory")
    plt.grid(True)
    plt.savefig(os.path.join(base_dir, f"sanity_rho{tag}.png"), dpi=150)

    # 4) Objective (if present)
    if "obj" in history and len(history["obj"]) == len(it):
        plt.figure()
        plt.plot(it, history["obj"])
        plt.xlabel("Iteration")
        plt.ylabel("Objective")
        plt.title("Objective value")
        plt.grid(True)
        plt.savefig(os.path.join(
            base_dir, f"sanity_objective{tag}.png"), dpi=150)

    # 5) Online gradient g (optional, expect NaNs if online=False)
    if "g" in history and np.isfinite(np.nanmean(history["g"])):
        plt.figure()
        plt.plot(
            np.arange(min(len(history["r"]), len(history["g"]))), history["g"])
        plt.xlabel("Iteration")
        plt.ylabel("g_t")
        plt.title("Online update gradient g_t")
        plt.grid(True)
        plt.savefig(os.path.join(base_dir, f"sanity_g{tag}.png"), dpi=150)
