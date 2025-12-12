import numpy as np
from sklearn.datasets import fetch_openml

import jax
import jax.numpy as jnp
import optax

# =========================
# Config
# =========================
batch_size = 128
num_epochs = 10
lr_w = 1e-3

rho_init = 1e2
rho_min = 1e-5
rho_max = 1.0

eta_rho = 1e-4          # step size for log-rho update
eps_bal = 1e-8          # smoothing for logs

alpha = 0.05            # quantized magnitude for binary weights +/- alpha

key = jax.random.PRNGKey(0)

USE_ONLINE_RHO = True     # <-- set False for plain ADMM-Q baseline
USE_RHO_SCHEDULE = False  # optional: paper-ish manual schedule baseline

# =========================
# Data: MNIST via OpenML
# =========================


def load_mnist_openml():
    print("Downloading MNIST from OpenML (first time can take a while)...")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    X = mnist["data"].astype(np.float32) / 255.0
    y = mnist["target"].astype(np.int32)

    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]
    return (X_train, y_train), (X_test, y_test)


def make_train_batches(X, y, batch_size, seed=0):
    n = X.shape[0]
    rng = np.random.default_rng(seed)
    while True:
        idx = rng.permutation(n)
        for i in range(0, n, batch_size):
            b = idx[i:i+batch_size]
            if b.size == 0:
                continue
            yield X[b], y[b]


def make_test_batches(X, y, batch_size):
    n = X.shape[0]
    for i in range(0, n, batch_size):
        yield X[i:i+batch_size], y[i:i+batch_size]

# =========================
# Model: 2-layer MLP
# =========================


def init_params(key, in_dim=784, hidden=256, out_dim=10):
    k1, k2, k3, k4 = jax.random.split(key, 4)
    W1 = jax.random.normal(k1, (in_dim, hidden)) * jnp.sqrt(2.0 / in_dim)
    b1 = jnp.zeros((hidden,), dtype=jnp.float32)
    W2 = jax.random.normal(k2, (hidden, out_dim)) * jnp.sqrt(2.0 / hidden)
    b2 = jnp.zeros((out_dim,), dtype=jnp.float32)
    return {"W1": W1, "b1": b1, "W2": W2, "b2": b2}


def forward(params, x):
    # x: [B,784]
    h = jnp.dot(x, params["W1"]) + params["b1"]
    h = jax.nn.relu(h)
    logits = jnp.dot(h, params["W2"]) + params["b2"]
    return logits


def cross_entropy(params, x, y):
    logits = forward(params, x)
    logp = jax.nn.log_softmax(logits, axis=-1)
    y_onehot = jax.nn.one_hot(y, 10)
    return -jnp.mean(jnp.sum(y_onehot * logp, axis=-1))

# =========================
# ADMM-Q pieces
# =========================


def init_admm_vars(params):
    # quantize only weights, not biases
    Z = {"W1": params["W1"].copy(), "W2": params["W2"].copy()}
    U = {"W1": jnp.zeros_like(params["W1"]),
         "W2": jnp.zeros_like(params["W2"])}
    Z_prev = {"W1": Z["W1"].copy(), "W2": Z["W2"].copy()}
    return Z, U, Z_prev


def admm_penalty(params, Z, U, rho):
    t1 = 0.5 * rho * jnp.sum((params["W1"] - Z["W1"] + U["W1"]) ** 2)
    t2 = 0.5 * rho * jnp.sum((params["W2"] - Z["W2"] + U["W2"]) ** 2)
    return t1 + t2


def total_loss(params, Z, U, rho, x, y):
    return cross_entropy(params, x, y) + admm_penalty(params, Z, U, rho)


def quantize_binary(V, alpha):
    # project to {-alpha, +alpha}, keep exact zeros as 0
    Z = alpha * jnp.sign(V)
    Z = jnp.where(V == 0.0, 0.0, Z)
    return Z


def z_u_update(params, Z, U, Z_prev, rho, alpha):
    # save previous Z
    Z_prev_new = {"W1": Z["W1"], "W2": Z["W2"]}

    # Z-update: Z = proj_A(W + U)
    V1 = params["W1"] + U["W1"]
    V2 = params["W2"] + U["W2"]
    Z_new = {"W1": quantize_binary(
        V1, alpha), "W2": quantize_binary(V2, alpha)}

    # U-update: U += (W - Z)
    U_new = {"W1": U["W1"] + (params["W1"] - Z_new["W1"]),
             "W2": U["W2"] + (params["W2"] - Z_new["W2"])}

    # residuals (squared norms)
    r2 = jnp.sum((params["W1"] - Z_new["W1"]) ** 2) + \
        jnp.sum((params["W2"] - Z_new["W2"]) ** 2)
    s2 = jnp.sum((rho * (Z_new["W1"] - Z_prev_new["W1"])) ** 2) + \
        jnp.sum((rho * (Z_new["W2"] - Z_prev_new["W2"])) ** 2)

    return Z_new, U_new, Z_prev_new, r2, s2


def update_rho(u_logrho, rho, r2, s2):
    # residual balancing in log-space
    diff = jnp.log(jnp.sqrt(r2) + eps_bal) - jnp.log(jnp.sqrt(s2) + eps_bal)
    u_new = u_logrho - eta_rho * diff
    rho_new = jnp.clip(jnp.exp(u_new), rho_min, rho_max)
    return u_new, rho_new


def rho_schedule(step, steps_per_epoch):
    # Simple example schedule (optional baseline)
    # ramp up rho a bit over the first few epochs
    epoch = step // steps_per_epoch
    if epoch < 2:
        return 1e-3
    elif epoch < 5:
        return 3e-3
    else:
        return 1e-2


# =========================
# Optimizer + one step
# =========================
optimizer = optax.adam(lr_w)


@jax.jit
def train_step_fixedrho(state, x, y, rho):
    params, opt_state, Z, U, Z_prev, u_logrho, _ = state

    def loss_fn(p):
        return total_loss(p, Z, U, rho, x, y)

    loss_val, grads = jax.value_and_grad(loss_fn)(params)
    updates, opt_state2 = optimizer.update(grads, opt_state, params)
    params2 = optax.apply_updates(params, updates)

    Z2, U2, Zprev2, r2, s2 = z_u_update(params2, Z, U, Z_prev, rho, alpha)

    # keep rho fixed
    new_state = (params2, opt_state2, Z2, U2, Zprev2, u_logrho, rho)
    metrics = {"loss": loss_val, "r2": r2, "s2": s2, "rho": rho}
    return new_state, metrics


@jax.jit
def train_step_onlinerho(state, x, y):
    params, opt_state, Z, U, Z_prev, u_logrho, rho = state

    def loss_fn(p):
        return total_loss(p, Z, U, rho, x, y)

    loss_val, grads = jax.value_and_grad(loss_fn)(params)
    updates, opt_state2 = optimizer.update(grads, opt_state, params)
    params2 = optax.apply_updates(params, updates)

    Z2, U2, Zprev2, r2, s2 = z_u_update(params2, Z, U, Z_prev, rho, alpha)
    u2, rho2 = update_rho(u_logrho, rho, r2, s2)

    new_state = (params2, opt_state2, Z2, U2, Zprev2, u2, rho2)
    metrics = {"loss": loss_val, "r2": r2, "s2": s2, "rho": rho2}
    return new_state, metrics


@jax.jit
def eval_batch(params, x, y):
    logits = forward(params, x)
    pred = jnp.argmax(logits, axis=-1)
    acc = jnp.mean(pred == y)
    loss = cross_entropy(params, x, y)
    return loss, acc


def evaluate(params, X, y):
    total_loss = 0.0
    total_acc = 0.0
    total_n = 0
    for xb, yb in make_test_batches(X, y, batch_size=512):
        xb = jnp.array(xb)
        yb = jnp.array(yb)
        l, a = eval_batch(params, xb, yb)
        n = xb.shape[0]
        total_loss += float(l) * n
        total_acc += float(a) * n
        total_n += n
    return total_loss / total_n, total_acc / total_n

# =========================
# Main
# =========================


def main():
    global key
    (Xtr, ytr), (Xte, yte) = load_mnist_openml()

    key, k_model = jax.random.split(key)
    params = init_params(k_model)
    Z, U, Z_prev = init_admm_vars(params)
    opt_state = optimizer.init(params)

    u_logrho = jnp.log(jnp.array(rho_init, dtype=jnp.float32))
    rho = jnp.array(rho_init, dtype=jnp.float32)

    state = (params, opt_state, Z, U, Z_prev, u_logrho, rho)

    steps_per_epoch = Xtr.shape[0] // batch_size
    train_iter = make_train_batches(Xtr, ytr, batch_size=batch_size, seed=0)

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        for step in range(steps_per_epoch):
            xb, yb = next(train_iter)
            xb = jnp.array(xb)
            yb = jnp.array(yb)

            if USE_ONLINE_RHO:
                state, metrics = train_step_onlinerho(state, xb, yb)
            else:
                # plain ADMM-Q baseline: fixed rho_init (or schedule)
                if USE_RHO_SCHEDULE:
                    rho_now = jnp.array(rho_schedule(
                        step + epoch * steps_per_epoch, steps_per_epoch), dtype=jnp.float32)
                else:
                    rho_now = jnp.array(rho_init, dtype=jnp.float32)
                state, metrics = train_step_fixedrho(state, xb, yb, rho_now)

            if (step + 1) % 100 == 0:
                print(f"  step {step+1}/{steps_per_epoch} "
                      f"loss={metrics['loss']:.4f} "
                      f"rho={metrics['rho']:.3e} "
                      f"r2={metrics['r2']:.3e} "
                      f"s2={metrics['s2']:.3e}")

        params, _, _, _, _, _, rho = state
        tr_loss, tr_acc = evaluate(
            params, Xtr[:10000], ytr[:10000])  # quick eval subset
        te_loss, te_acc = evaluate(params, Xte, yte)
        print(f"  Train(subset) loss={tr_loss:.4f} acc={tr_acc:.4f} | "
              f"Test loss={te_loss:.4f} acc={te_acc:.4f} | rho={float(rho):.3e}")


if __name__ == "__main__":
    main()
