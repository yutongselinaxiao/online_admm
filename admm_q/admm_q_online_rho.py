import os
import time
import argparse
import urllib.request
import numpy as np

import jax
import jax.numpy as jnp


# -----------------------------
# MNIST loader (no TF, no pandas)
# -----------------------------
MNIST_NPZ_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def load_mnist_npz(cache_dir="./data"):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, "mnist.npz")
    if not os.path.exists(path):
        print(f"Downloading MNIST to {path} ...")
        urllib.request.urlretrieve(MNIST_NPZ_URL, path)

    with np.load(path) as f:
        x_train, y_train = f["x_train"], f["y_train"]
        x_test, y_test = f["x_test"], f["y_test"]

    # Normalize and flatten: (N, 784)
    x_train = (x_train.astype(np.float32) / 255.0).reshape(-1, 784)
    x_test = (x_test.astype(np.float32) / 255.0).reshape(-1, 784)

    y_train = y_train.astype(np.int32)
    y_test = y_test.astype(np.int32)
    return x_train, y_train, x_test, y_test


def iterate_minibatches(X, y, batch_size, rng):
    n = X.shape[0]
    idx = rng.permutation(n)
    for i in range(0, n, batch_size):
        j = idx[i:i+batch_size]
        yield X[j], y[j]


# -----------------------------
# Model: 2-layer MLP
# -----------------------------
def init_params(key, hidden=256, scale=0.05):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    W1 = scale * jax.random.normal(k1, (784, hidden), dtype=jnp.float32)
    b1 = jnp.zeros((hidden,), dtype=jnp.float32)
    W2 = scale * jax.random.normal(k2, (hidden, 10), dtype=jnp.float32)
    b2 = jnp.zeros((10,), dtype=jnp.float32)
    return W1, b1, W2, b2


def forward(W1, b1, W2, b2, x):
    h = jnp.dot(x, W1) + b1
    h = jnp.maximum(h, 0.0)  # ReLU
    logits = jnp.dot(h, W2) + b2
    return logits


def ce_loss(W1, b1, W2, b2, x, y):
    logits = forward(W1, b1, W2, b2, x)
    y_onehot = jax.nn.one_hot(y, 10)
    log_probs = jax.nn.log_softmax(logits)
    return -jnp.mean(jnp.sum(y_onehot * log_probs, axis=1))


def accuracy(W1, b1, W2, b2, x, y):
    logits = forward(W1, b1, W2, b2, x)
    pred = jnp.argmax(logits, axis=1)
    return jnp.mean(pred == y)


# -----------------------------
# Quantization projection
# -----------------------------
def proj_quant(W, mode="ternary"):
    """
    Project each entry of W to nearest quantization level.

    mode="binary": levels {-1, +1} scaled by alpha
    mode="ternary": levels {-1, 0, +1} scaled by alpha

    alpha is chosen as mean(|W|) to give a reasonable dynamic range.
    """
    alpha = jnp.mean(jnp.abs(W)) + 1e-8
    if mode == "binary":
        levels = alpha * jnp.array([-1.0, 1.0], dtype=W.dtype)
    else:
        levels = alpha * jnp.array([-1.0, 0.0, 1.0], dtype=W.dtype)

    # nearest level
    diffs = jnp.abs(W[None, ...] - levels[:, None, None])
    idx = jnp.argmin(diffs, axis=0)
    return levels[idx]


# -----------------------------
# ADMM-Q step (weights only)
# W update: one gradient step on CE + rho/2||W-Z+U||^2
# Z update: quantization projection
# U update: scaled dual ascent
# residuals: r = W - Z, s = rho*(Z - Z_prev)
# -----------------------------
def admm_step(
    W1, b1, W2, b2,
    Z1, U1, Z2, U2,
    x, y,
    rho, lr_w, lr_b,
    qmode="ternary",
):
    # Gradients of CE wrt parameters
    (gW1, gb1, gW2, gb2) = jax.grad(
        ce_loss, argnums=(0, 1, 2, 3))(W1, b1, W2, b2, x, y)

    # ---- W updates (one step) ----
    # CE + rho/2||W - Z + U||^2 => grad adds rho*(W - Z + U)
    W1_new = W1 - lr_w * (gW1 + rho * (W1 - Z1 + U1))
    W2_new = W2 - lr_w * (gW2 + rho * (W2 - Z2 + U2))

    # Biases: plain SGD on CE
    b1_new = b1 - lr_b * gb1
    b2_new = b2 - lr_b * gb2

    # ---- Z updates (quantize) ----
    Z1_prev = Z1
    Z2_prev = Z2
    Z1_new = proj_quant(W1_new + U1, mode=qmode)
    Z2_new = proj_quant(W2_new + U2, mode=qmode)

    # ---- U updates ----
    U1_new = U1 + (W1_new - Z1_new)
    U2_new = U2 + (W2_new - Z2_new)

    # ---- residuals ----
    r1 = W1_new - Z1_new
    r2 = W2_new - Z2_new
    s1 = rho * (Z1_new - Z1_prev)
    s2 = rho * (Z2_new - Z2_prev)

    # Return + also CE for logging
    loss_val = ce_loss(W1_new, b1_new, W2_new, b2_new, x, y)
    return (W1_new, b1_new, W2_new, b2_new,
            Z1_new, U1_new, Z2_new, U2_new,
            r1, s1, r2, s2, loss_val)


def balance_loss(r1, s1, r2, s2, eps=1e-6):
    rnorm = jnp.sqrt(jnp.sum(r1*r1) + jnp.sum(r2*r2))
    snorm = jnp.sqrt(jnp.sum(s1*s1) + jnp.sum(s2*s2))
    return (jnp.log(snorm + eps) - jnp.log(rnorm + eps))**2


# -----------------------------
# TRUE online rho: FD gradient on nu=log(rho)
# using a "shadow ADMM step" so loss truly depends on rho
# -----------------------------
def online_rho_update_fd(
    nu,
    W1, b1, W2, b2,
    Z1, U1, Z2, U2,
    x, y,
    lr_w, lr_b,
    qmode="ternary",
    eps_bal=1e-6,
    eta_rho=3e-4,
    fd_h=1e-2,
    rho_min=1e-6,
    rho_max=1e-1,
):
    def loss_at_nu(nu_):
        rho_ = jnp.exp(nu_)
        # shadow step (do NOT commit)
        (_, _, _, _,
         _, _, _, _,
         r1, s1, r2, s2, _) = admm_step(
            W1, b1, W2, b2, Z1, U1, Z2, U2, x, y,
            rho_, lr_w, lr_b, qmode=qmode
        )
        return balance_loss(r1, s1, r2, s2, eps=eps_bal)

    Lp = loss_at_nu(nu + fd_h)
    Lm = loss_at_nu(nu - fd_h)
    g = (Lp - Lm) / (2.0 * fd_h)  # d/dnu

    nu_new = nu - eta_rho * g
    nu_new = jnp.clip(nu_new, jnp.log(rho_min), jnp.log(rho_max))
    rho_new = jnp.exp(nu_new)
    return nu_new, rho_new, g, Lp, Lm


# -----------------------------
# Main training loop
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--qmode", type=str, default="ternary",
                    choices=["binary", "ternary"])

    # ADMM hyperparams
    ap.add_argument("--rho0", type=float, default=1e-2)
    ap.add_argument("--rho_min", type=float, default=1e-6)
    ap.add_argument("--rho_max", type=float, default=1e-1)

    # Learning rates
    ap.add_argument("--lr_w", type=float, default=5e-3)
    ap.add_argument("--lr_b", type=float, default=5e-3)

    # TRUE online rho controls
    ap.add_argument("--online_rho", type=int, default=1, choices=[0, 1])
    ap.add_argument("--eta_rho", type=float, default=3e-4)
    ap.add_argument("--fd_h", type=float, default=1e-2)
    ap.add_argument("--eps_bal", type=float, default=1e-6)

    # quick eval subset size (for speed)
    ap.add_argument("--train_eval_subset", type=int, default=5000)

    args = ap.parse_args()

    # Data
    x_train, y_train, x_test, y_test = load_mnist_npz("./data")
    print(f"MNIST loaded: train={x_train.shape}, test={x_test.shape}")

    # JAX init
    key = jax.random.PRNGKey(args.seed)
    W1, b1, W2, b2 = init_params(key, hidden=args.hidden, scale=0.05)

    # ADMM state (weights only)
    Z1 = W1
    U1 = jnp.zeros_like(W1)
    Z2 = W2
    U2 = jnp.zeros_like(W2)

    # rho state (scalar)
    nu = jnp.array(np.log(args.rho0), dtype=jnp.float32)
    rho = jnp.exp(nu)

    # Eval subsets as JAX arrays
    rng_np = np.random.default_rng(args.seed)
    subset_idx = rng_np.choice(x_train.shape[0], size=min(
        args.train_eval_subset, x_train.shape[0]), replace=False)
    x_train_sub = jnp.array(x_train[subset_idx])
    y_train_sub = jnp.array(y_train[subset_idx])
    x_test_j = jnp.array(x_test)
    y_test_j = jnp.array(y_test)

    steps_per_epoch = int(np.ceil(x_train.shape[0] / args.batch_size))

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        t0 = time.time()

        # shuffle each epoch
        rng_np = np.random.default_rng(args.seed + epoch)
        for step, (xb_np, yb_np) in enumerate(iterate_minibatches(x_train, y_train, args.batch_size, rng_np), start=1):
            xb = jnp.array(xb_np)
            yb = jnp.array(yb_np)

            # TRUE online rho update (FD gradient on nu) before committing the real step
            if args.online_rho == 1:
                nu, rho, gnu, Lp, Lm = online_rho_update_fd(
                    nu,
                    W1, b1, W2, b2,
                    Z1, U1, Z2, U2,
                    xb, yb,
                    lr_w=args.lr_w, lr_b=args.lr_b,
                    qmode=args.qmode,
                    eps_bal=args.eps_bal,
                    eta_rho=args.eta_rho,
                    fd_h=args.fd_h,
                    rho_min=args.rho_min,
                    rho_max=args.rho_max,
                )

            # Commit actual ADMM-Q step with current rho
            (W1, b1, W2, b2,
             Z1, U1, Z2, U2,
             r1, s1, r2, s2, loss_val) = admm_step(
                W1, b1, W2, b2,
                Z1, U1, Z2, U2,
                xb, yb,
                rho, args.lr_w, args.lr_b,
                qmode=args.qmode
            )

            # Logging
            if step % 100 == 0 or step == steps_per_epoch:
                r2_val = float(jnp.sum(r1*r1) + jnp.sum(r2*r2))
                s2_val = float(jnp.sum(s1*s1) + jnp.sum(s2*s2))
                print(f"  step {step}/{steps_per_epoch} "
                      f"loss={float(loss_val):.4f} rho={float(rho):.3e} r2={r2_val:.3e} s2={s2_val:.3e}")

        # Epoch eval (subset train + full test)
        train_loss = float(ce_loss(W1, b1, W2, b2, x_train_sub, y_train_sub))
        train_acc = float(accuracy(W1, b1, W2, b2, x_train_sub, y_train_sub))
        test_loss = float(ce_loss(W1, b1, W2, b2, x_test_j, y_test_j))
        test_acc = float(accuracy(W1, b1, W2, b2, x_test_j, y_test_j))

        dt = time.time() - t0
        print(f"  Train(subset) loss={train_loss:.4f} acc={train_acc:.4f} | "
              f"Test loss={test_loss:.4f} acc={test_acc:.4f} | "
              f"rho={float(rho):.3e} | time={dt:.1f}s")

    print("\nDone.")
    print(f"Final rho: {float(rho):.6e} (nu={float(nu):.4f})")


if __name__ == "__main__":
    main()
