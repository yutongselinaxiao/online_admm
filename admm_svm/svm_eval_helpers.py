import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report, RocCurveDisplay, PrecisionRecallDisplay
)
import matplotlib.pyplot as plt
import numpy as np
import os
import logging
from plot_helpers import plot_admm_history

# =============== core evaluation on arrays ===============


def fit_and_evaluate_admm_svm(
    X, y_pm1,
    admm_svm,
    online_mode,
    C=1.0,
    test_size=0.25,
    random_state=42,
    rho0=1.0,
    alpha=0.15,
    loss_type="balance",           # "balance" or "sum"
    online=True,
    standardize=True,
    plot_curves=True,
    return_model=False,
    base_dir="admm_svm_results",
    tag=None, verbose=False
):
    """
    X: (n,d) features
    y_pm1: labels in {-1,+1}
    """
    # split
    X_train, X_test, y_tr, y_te = train_test_split(
        X, y_pm1, test_size=test_size, stratify=y_pm1, random_state=random_state
    )

    # standardize (fit on train only)
    scaler = StandardScaler(
        with_mean=True, with_std=True) if standardize else None
    if scaler:
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    # fit ADMM–SVM
    res = admm_svm(
        X_train, y_tr, C=C,
        rho0=rho0, max_iter=3000,
        online=online, online_mode=online_mode, loss_type=loss_type, alpha=alpha,
        return_history=True, verbose=verbose
    )
    # print("\nTraining accuracy:", np.mean(
    #     np.sign(X_train @ res['w'] + res['b']) == y_tr))
    # print("Final rho:", res["rho"])
    # print("Iterations:", res["iters"])
    logging.info(
        f"\nTraining accuracy: {np.mean(np.sign(X_train @ res['w'] + res['b']) == y_tr)}")
    logging.info(f"Final rho: {res['rho']}")
    logging.info(f"Iterations: {res['iters']}")

    tag = f"{f'online_{loss_type}_{online_mode}' if online else 'offline' + str(rho0)}" if not tag else tag
    plot_admm_history(res["history"], tag=tag,
                      show_obj=True, show_acc=False, base_dir=base_dir)

    w, b = res["w"], res["b"]

    # scores & predictions (margin = w^T x + b)
    # scores and hard predictions
    score_tr = X_train @ w + b
    score_te = X_test  @ w + b
    yhat_tr = np.sign(score_tr)
    yhat_tr[yhat_tr == 0] = 1
    yhat_te = np.where(score_te >= 0.0, 1.0, -1.0)
    yhat_te[yhat_te == 0] = 1

    # metrics use {0,1} for positives
    # y_tr01 = (y_tr == 1).astype(int)
    y_te01 = (y_te == 1).astype(int)

    # compute metrics
    acc = accuracy_score(y_te, yhat_te)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_te, yhat_te, average="binary", pos_label=1, zero_division=0)
    roc = roc_auc_score(y_te01, score_te)
    ap = average_precision_score(y_te01, score_te)   # PR-AUC
    cm = confusion_matrix(y_te, yhat_te, labels=[1, -1])
    # print("y_test class counts:", np.unique(y_te, return_counts=True))
    # print("yhat_test class counts:", np.unique(yhat_te, return_counts=True))
    logging.info(f"y_test class counts: {np.unique(y_te, return_counts=True)}")
    logging.info(
        f"yhat_test class counts: {np.unique(yhat_te, return_counts=True)}")

    # margin (decision score) distribution
    # print("score_test min/max/median:", np.min(score_te),
    #       np.max(score_te), np.median(score_te))
    logging.info(
        f"score_test min/max/median: {np.min(score_te)}, {np.max(score_te)}, {np.median(score_te)}")

    # print("=== Test metrics ===")
    # print(f"Accuracy : {acc:.4f}")
    # print(f"Precision: {prec:.4f}   Recall: {rec:.4f}   F1: {f1:.4f}")
    # print(f"ROC-AUC  : {roc:.4f}   PR-AUC(AP): {ap:.4f}")
    # print(
    #     "\nConfusion matrix (rows=true [ +1, -1 ], cols=predicted [ +1, -1 ])")
    # print(cm)
    # print("\nClassification report:")
    # print(classification_report(
    #     y_te, yhat_te,
    #     labels=[-1, 1],
    #     digits=4, zero_division=0
    # ))
    logging.info("=== Test metrics ===")
    logging.info(f"Accuracy : {acc:.4f}")
    logging.info(f"Precision: {prec:.4f}   Recall: {rec:.4f}   F1: {f1:.4f}")
    logging.info(f"ROC-AUC  : {roc:.4f}   PR-AUC(AP): {ap:.4f}")
    logging.info(
        f"\nConfusion matrix (rows=true [ +1, -1 ], cols=predicted [ +1, -1 ])\n{cm}")
    logging.info(
        f"\nClassification report:\n{classification_report(y_te, yhat_te, labels=[-1, 1], digits=4, zero_division=0)}")

    # curves
    if plot_curves:
        plt.figure()
        RocCurveDisplay.from_predictions(y_te01, score_te)
        plt.title(
            f"ROC curve (ADMM-SVM)_{'online' if online else 'offline' + str(rho0)}")
        plt.grid(True)

        plt.figure()
        PrecisionRecallDisplay.from_predictions(y_te01, score_te)
        plt.title(
            f"Precision-Recall curve (ADMM-SVM)_{'online' if online else 'offline' + str(rho0)}")
        plt.grid(True)

        # residuals & rho
        hist = res.get("history", {})
        if hist:
            it = np.arange(1, len(hist["r"]) + 1)
            plt.figure()
            plt.plot(it, hist["r"])
            plt.yscale("log")
            plt.xlabel("Iteration")
            plt.ylabel(r"||r^k||")
            plt.title(
                f"Primal residual_{'online' if online else 'offline' + str(rho0)}")
            plt.grid(True)

            plt.figure()
            plt.plot(it, hist["s"])
            plt.yscale("log")
            plt.xlabel("Iteration")
            plt.ylabel(r"||s^k||")
            plt.title(
                f"Dual residual_{'online' if online else 'offline' + str(rho0)}")
            plt.grid(True)

            plt.figure()
            plt.plot(it, hist["rho"])
            plt.yscale("log")
            plt.xlabel("Iteration")
            plt.ylabel(r"\rho_k")
            plt.title(
                f"rho trajectory_{'online' if online else 'offline' + str(rho0)}")
            plt.grid(True)

        plt.savefig(os.path.join(base_dir, f"admm_svm_evaluation_{'online' if online else 'offline' + str(rho0)}.png"),
                    dpi=150)

    out = dict(w=w, b=b, history=res.get("history"), rho=res["rho"])
    if return_model:
        out["scaler"] = scaler
        out["C"] = C
    return out

# =============== CSV convenience loader ===============


def evaluate_from_csv(
    path, label_col="y", positive_label=1, drop_cols=None, **kwargs
):
    """
    path: CSV path. All columns except label_col and drop_cols are used as features.
    label_col must be ±1 or {0,1}. If {0,1}, set positive_label=1; if ±1, leave as is.
    """
    df = pd.read_csv(path)
    if drop_cols:
        df = df.drop(columns=list(drop_cols))
    y = df[label_col].to_numpy()
    X = df.drop(columns=[label_col]).to_numpy()

    # map {0,1} -> {-1,1} if needed
    uniq = np.unique(y)
    if set(uniq) == {0, 1}:
        y_pm1 = np.where(y == positive_label, 1, -1)
    elif set(uniq) == {-1, 1}:
        y_pm1 = y.astype(float)
    else:
        logging.error(f"Invalid labels in column {label_col}: {uniq}")
        raise ValueError(f"label_col must be ±1 or 0/1, got {uniq}")

    return fit_and_evaluate_admm_svm(X, y_pm1, **kwargs)

# =============== quick k-fold CV (stratified) ===============


def crossval_admm_svm(
    X, y_pm1, admm_svm, online_mode, C_grid=(0.1, 1.0, 10.0),
    k=5, random_state=0,
    standardize=True,
    rho0=1.0, alpha=0.15, loss_type="balance", online=True,
    tune_threshold=False  # can pick τ on val to maximize F1
):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=random_state)
    results = []

    for C in C_grid:
        accs, rocs, f1s = [], [], []
        for tr_idx, te_idx in skf.split(X, y_pm1):
            Xtr, Xte = X[tr_idx], X[te_idx]
            ytr, yte = y_pm1[tr_idx], y_pm1[te_idx]

            # standardize per fold
            if standardize:
                scaler = StandardScaler().fit(Xtr)
                Xtr_std = scaler.transform(Xtr)
                Xte_std = scaler.transform(Xte)
            else:
                Xtr_std, Xte_std = Xtr, Xte

            # fit ADMM–SVM directly on the fold’s train
            res = admm_svm(
                Xtr_std, ytr, C=C,
                rho0=rho0, max_iter=2000,
                online=online, online_mode=online_mode, loss_type=loss_type, alpha=alpha,
                return_history=False, verbose=False
            )
            w, b = res["w"], res["b"]

            # scores on standardized test
            score = Xte_std @ w + b

            # if needed can choose a threshold τ on the *training* scores for better F1
            if tune_threshold:
                tr_score = Xtr_std @ w + b
                taus = np.quantile(tr_score, np.linspace(0.02, 0.98, 97))
                best_f1, tau_star = -1.0, 0.0
                for tau in taus:
                    yhat_tr = np.where(tr_score >= tau, 1.0, -1.0)
                    f1_tr = precision_recall_fscore_support(
                        ytr, yhat_tr, average="binary", pos_label=1, zero_division=0
                    )[2]
                    if f1_tr > best_f1:
                        best_f1, tau_star = f1_tr, tau
                yhat = np.where(score >= tau_star, 1.0, -1.0)
            else:
                yhat = np.where(score >= 0.0, 1.0, -1.0)

            # metrics
            y01 = (yte == 1).astype(int)
            accs.append(accuracy_score(yte, yhat))
            rocs.append(roc_auc_score(y01, score))
            f1s.append(precision_recall_fscore_support(
                yte, yhat, average="binary", pos_label=1, zero_division=0
            )[2])

        results.append(dict(C=C, acc=float(np.mean(accs)),
                            roc=float(np.mean(rocs)), f1=float(np.mean(f1s))))
    return sorted(results, key=lambda d: d["roc"], reverse=True)
