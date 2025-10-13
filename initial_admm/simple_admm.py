import numpy as np
import matplotlib.pyplot as plt
import os


def x_update(A, b, y, rho, lam):
    return np.linalg.solve(A.T @ A + rho * np.eye(A.shape[1]), A.T @ b - lam + rho * y)


def y_update(x, rho, lam):
    z = x + lam / rho
    norm_z = np.linalg.norm(z)
    return z if norm_z <= 1 else z / norm_z


def lambda_update(x, y, rho, lam):
    return lam + rho * (x - y)


def run_admm_single(n, rho, max_iter=100, tol=1e-4):
    # Randomize problem and initialization per run
    A = np.random.rand(n, n)
    b = np.random.rand(n)
    x = np.random.rand(n)
    y = np.random.rand(n)
    lam = np.zeros_like(x)

    residuals = []
    objectives = []

    for i in range(max_iter):
        y_prev = y.copy()

        # ADMM updates
        x = x_update(A, b, y, rho, lam)
        y = y_update(x, rho, lam)
        lam = lambda_update(x, y, rho, lam)

        # residuals and objective
        r = np.linalg.norm(x - y)
        s = np.linalg.norm(rho * (y - y_prev))
        obj = 0.5 * np.linalg.norm(A @ x - b)**2

        residuals.append((r, s))
        objectives.append(obj)

        if r < tol and s < tol:
            break

    return x, y, lam, np.array(objectives), np.array(residuals)


def run_admm_multiple(n, l_rho, max_iter=100, tol=1e-4):
    # Randomize problem and initialization per run
    A = np.random.rand(n, n)
    b = np.random.rand(n)*10
    x_0 = np.random.rand(n)
    y_0 = np.random.rand(n)

    residuals = []
    objectives = []

    for rho in l_rho:
        residual = []
        objective = []
        x = x_0.copy()
        y = y_0.copy()
        lam = np.zeros_like(x)
        for i in range(max_iter):
            y_prev = y.copy()

            # ADMM updates
            x = x_update(A, b, y, rho, lam)
            y = y_update(x, rho, lam)
            lam = lambda_update(x, y, rho, lam)

            # residuals and objective
            r = np.linalg.norm(x - y)
            s = np.linalg.norm(rho * (y - y_prev))
            z = x - A.T @ (A @ x - b)
            norm_z = np.linalg.norm(z)
            z = z if norm_z <= 1 else z / norm_z
            stopping = np.linalg.norm(x - z)
            obj = 0.5 * np.linalg.norm(A @ x - b)**2

            residual.append((r, s))
            objective.append(obj)

            # if r < tol and s < tol:
            #     break
            if stopping < tol:
                break
        residuals.append(residual)
        objectives.append(objective)

    return x, y, lam, objectives, residuals


def run_admm_experiments(
    n_list, rho_list, num_runs=5, max_iter=100, tol=1e-4, base_dir="simple_admm_results_9_25"
):
    """Run ADMM for all combinations of n and rho."""
    os.makedirs(base_dir, exist_ok=True)

    for n in n_list:
        for rho in rho_list:
            print(f"\n=== Running ADMM: n={n}, rho={rho} ===")

            fig_obj, ax_obj = plt.subplots()
            ax_obj.set_title(f'Objective vs Iteration (n={n}, rho={rho})')
            ax_obj.set_xlabel('Iteration')
            ax_obj.set_ylabel('Objective Value')

            fig_res, ax_res = plt.subplots()
            ax_res.set_title(f'Residuals vs Iteration (n={n}, rho={rho})')
            ax_res.set_xlabel('Iteration')
            ax_res.set_ylabel('Residual (log scale)')

            for run_id in range(1, num_runs+1):
                x, y, lam, objectives, residuals = run_admm_single(
                    n, rho, max_iter, tol)

                ax_obj.plot(objectives, label=f'Run {run_id}')
                ax_res.semilogy(residuals[:, 0], label=f'Primal {run_id}')
                ax_res.semilogy(
                    residuals[:, 1], linestyle='--', label=f'Dual {run_id}')

                print(f"  Run {run_id}: Final objective = {objectives[-1]:.6f}, "
                      f"Primal={residuals[-1,0]:.2e}, Dual={residuals[-1,1]:.2e}")

            ax_obj.legend()
            ax_obj.grid(True)
            ax_res.legend()
            ax_res.grid(True)

            save_dir = os.path.join(base_dir, f"n_{n}_rho_{rho}")
            os.makedirs(save_dir, exist_ok=True)

            fig_obj.savefig(os.path.join(
                save_dir, "objective_vs_iteration.png"))
            plt.close(fig_obj)
            fig_res.savefig(os.path.join(
                save_dir, "residuals_vs_iteration.png"))
            plt.close(fig_res)


def run_admm_experiments_multiple(
    n_list, rho_list, max_iter=1000, tol=1e-3, base_dir="simple_admm_results_9_25"
):
    os.makedirs(base_dir, exist_ok=True)
    for n in n_list:
        print(f"\n=== Running ADMM with multiple rho: n={n} ===")
        x, y, lam, objectives, residuals = run_admm_multiple(
            n, rho_list, max_iter, tol)

        fig_obj, ax_obj = plt.subplots()
        ax_obj.set_title(f'Objective vs Iteration (n={n}, multiple rho)')
        ax_obj.set_xlabel('Iteration')
        ax_obj.set_ylabel('Objective Value')

        iter_counts = []  # to store iteration count per rho
        for i, rho in enumerate(rho_list):
            ax_obj.plot(objectives[i], label=f'rho={rho}')
            # how many iterations were actually run/recorded
            iters_i = len(objectives[i])
            iter_counts.append(iters_i)
            print(f"  For rho={rho}: {objectives[i]}")
            print(
                f"  rho={rho}: Final objective = {objectives[i][-1]:.6f}, iters = {iters_i}")

        ax_obj.legend()
        ax_obj.grid(True)
        fig_obj.savefig(os.path.join(
            base_dir, f"n_{n}_multiple_rho_objective_vs_iteration.png"))
        plt.close(fig_obj)

        fig_it, ax_it = plt.subplots()
        ax_it.set_title(f'Iterations to Converge vs Rho (n={n})')
        ax_it.set_xlabel('rho')
        ax_it.set_ylabel('iterations')

        ax_it.plot(rho_list, iter_counts, marker='o')
        for rho, itc in zip(rho_list, iter_counts):
            ax_it.annotate(str(itc), (rho, itc),
                           textcoords="offset points", xytext=(5, 5))

        ax_it.grid(True)
        fig_it.savefig(os.path.join(base_dir, f"n_{n}_iterations_vs_rho.png"))
        plt.close(fig_it)


if __name__ == "__main__":
    run_admm_experiments(n_list=[5, 10, 20, 100], rho_list=[
                         0.1, 1, 10, 100], num_runs=5)
    run_admm_experiments_multiple(n_list=[10], rho_list=[
                                  0.1, 1, 10, 100])
