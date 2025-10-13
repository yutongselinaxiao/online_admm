from sklearn.datasets import load_breast_cancer
import numpy as np
import logging
from admm_svm import admm_svm
from plot_helpers import plot_admm_sanity
from svm_eval_helpers import fit_and_evaluate_admm_svm, crossval_admm_svm
import os
from pathlib import Path

log_path = "admm_svm_odg_results_experiment.txt"
# log_path = "admm_simple_odg_results_experiment.txt"
with open(log_path, "w", encoding="utf-8") as f:
    f.write("Run started.\n")

logging.basicConfig(
    filename=log_path,
    filemode="w",                 # "a" to append
    level=logging.INFO,
    format="%(message)s"
)


def make_synth(seed=None, n=200, d=5, noise=0.2, b0=0.3):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    true_w = rng.normal(size=d)
    y = np.sign(X @ true_w + b0 + noise * rng.normal(size=n))
    y[y == 0] = 1
    return X, y


def run_synthetic_grid():
    logging.info("=== ADMM-SVM on synthetic data (grid) ===")
    results = []

    # ---- grids to explore ----
    seeds = [0, 1, 2]                  # repeatability
    loss_types = ["sum"]
    online_flags = [True, False]
    online_modes = ["analytic", "finite_diff"]  # used only when online=True
    rho0_list = [0.01, 0.1, 1.0]
    alpha_list = [0.10, 0.15]               # stepsize for log-rho
    C_list = [1.0]                      # keep simple here

    base_dir = "admm_svm_results_synth"
    # base_dir = "admm_simple_results_synth"
    os.makedirs(base_dir, exist_ok=True)

    for seed in seeds:
        X, y = make_synth(seed=seed)
        for C in C_list:
            for online in online_flags:
                modes = online_modes if online else [
                    "analytic"]  # placeholder when offline
                for mode in modes:
                    for loss in loss_types:
                        for rho0 in rho0_list:
                            for alpha in alpha_list:
                                tag = f"_syn_seed{seed}_on{int(online)}_{mode}_{loss}_rho{rho0}_a{alpha}_C{C}"
                                logging.info(f"\n--- {tag} ---")
                                res = admm_svm(
                                    X.copy(), y.copy(),
                                    C=C, rho0=rho0, max_iter=1000,
                                    online=online, online_mode=mode,
                                    loss_type=loss, alpha=alpha,
                                    return_history=True, verbose=False,
                                )
                                plot_admm_sanity(
                                    res["history"], base_dir=base_dir, tag=tag)
                                acc = float(
                                    np.mean(np.sign(X @ res["w"] + res["b"]) == y))
                                logging.info(f"Training accuracy: {acc:.4f}")
                                logging.info(f"Final rho: {res['rho']:.6g}")
                                logging.info(f"Iters: {res['iters']}")

                                results.append(dict(
                                    section="synthetic",
                                    seed=seed, C=C, online=online, mode=mode, loss=loss,
                                    rho0=rho0, alpha=alpha, acc=acc, rho_final=float(
                                        res["rho"]),
                                    iters=int(res["iters"])
                                ))

    # Optional: save summary CSV (requires pandas)
    import pandas as pd
    df = pd.DataFrame(results)
    (Path(base_dir) / "synthetic_summary.csv").parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(base_dir) / "synthetic_summary.csv", index=False)
    return results


def run_breast_cancer_grid():
    logging.info("\n\n=== ADMM-SVM on sklearn breast cancer (grid) ===")
    data = load_breast_cancer()
    X = data.data
    y_pm1 = np.where(data.target == 1, 1, -1)

    results = []
    base_dir = "admm_svm_results_bc_9_25"
    # base_dir = "admm_simple_results_bc"
    os.makedirs(base_dir, exist_ok=True)

    # ---- grids to explore ----
    C_grid = (0.1, 0.3, 1.0, 3.0, 10.0)
    loss_types = ["balance", "sum"]
    alpha_list = [0.10, 0.15]
    rho0_list = [0.01, 0.1, 1.0]

    # online variants (including offline as a case)
    online_cases = [
        dict(online=True,  online_mode="analytic"),
        dict(online=True,  online_mode="finite_diff")
    ]

    # 1) Single-fit + plots for a few combinations
    for oc in online_cases:
        for loss in loss_types:
            tag = f"_bc_fit_on{int(oc['online'])}_{oc['online_mode']}_loss{loss}"
            logging.info(f"\n--- Fit/plot {tag} ---")
            fit_and_evaluate_admm_svm(
                X.copy(), y_pm1.copy(),
                admm_svm=admm_svm,
                online=oc["online"],
                online_mode=oc["online_mode"],
                C=1.0, rho0=1.0, alpha=0.15, loss_type=loss,
                standardize=True, plot_curves=True, base_dir=base_dir, tag=tag, verbose=True)

    # 2) Cross-validate C across cases
    for oc in online_cases:
        for loss in loss_types:
            logging.info(
                f"\n--- CV for online={oc['online']} mode={oc['online_mode']} loss={loss} ---")
            cv = crossval_admm_svm(
                X, y_pm1,
                admm_svm=admm_svm,
                C_grid=C_grid, k=5, random_state=0,
                online=oc["online"], online_mode=oc["online_mode"],
                rho0=1.0, alpha=0.15, loss_type=loss, standardize=True,
            )
            logging.info("CV summary (rows as returned):")
            for row in cv:
                logging.info(row)
            results.append(dict(section="breast_cancer",
                           case=str(oc), loss=loss, cv_rows=len(cv)))

    # 3) Offline sensitivity to rho0 (like your manual trials)
    for rho0 in rho0_list:
        logging.info(f"\n--- Offline runs with rho0={rho0} ---")
        fit_and_evaluate_admm_svm(
            X.copy(), y_pm1.copy(),
            admm_svm=admm_svm,
            online=False, online_mode="analytic",
            C=1.0, rho0=rho0, alpha=0.15, loss_type="balance",
            standardize=True, plot_curves=True,
        )
        cv_off = crossval_admm_svm(
            X, y_pm1,
            admm_svm=admm_svm,
            C_grid=C_grid, k=5, random_state=0,
            online=False, online_mode="analytic",
            rho0=rho0, alpha=0.15, loss_type="balance", standardize=True,
        )
        logging.info(f"CV summary offline (rho0={rho0}):")
        for row in cv_off:
            logging.info(row)

    return results


if __name__ == "__main__":
    # _syn = run_synthetic_grid()
    _bc = run_breast_cancer_grid()
    logging.info("\nAll experiments completed.")
