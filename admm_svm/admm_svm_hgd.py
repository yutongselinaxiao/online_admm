import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
import torch
from torch import nn

# ------- utilities -------


def hinge_loss_z(y, z):
    # hinge on z: max(0, 1 - y*z)
    return torch.clamp(1.0 - y * z, min=0.0)


@torch.no_grad()
def spectral_precond_hint(X):
    # optional: rough scale for initialization (not required)
    # helps pick initial rho ~ median singular value^2
    s = torch.linalg.svdvals(X)
    if s.numel() == 0:
        return 1.0
    return float(torch.median(s)**2 + 1e-6)


def prox_hinge_on_z(v, y, tau):
    """
    Elementwise prox of tau * max(0, 1 - y*z) at point v.
    Piecewise closed-form (differentiable a.e.; autograd handles subgrads).
    """
    s = y * v
    case1 = (s > 1.0)
    case2 = (s < 1.0 - tau)
    # middle band projects to the margin y*z = 1
    z_mid = v + (1.0 - s) * y
    z_c2 = v + tau * y
    return torch.where(case1, v, torch.where(case2, z_c2, z_mid))

# ------- ADMM unrolled solver -------


class UnrolledADMM_SVM(nn.Module):
    def __init__(self, X, y, C=1.0, K=10):
        super().__init__()
        self.register_buffer('X', X)            # [n,d]
        self.register_buffer('y', y)            # [n]
        self.n, self.d = X.shape
        self.C = C
        self.K = K
        # rho is positive via softplus
        rho0 = spectral_precond_hint(X)
        self.rho_raw = nn.Parameter(torch.tensor(
            [float(rho0)]).log().exp().log())  # any init is fine

    @property
    def rho(self):
        # strictly positive and smooth
        return torch.nn.functional.softplus(self.rho_raw) + 1e-6

    def _solve_theta(self, z_minus_u, rho):
        """
        Solve for theta = [w; b] from the linear system:
        [I + rho X^T X, rho X^T 1; rho 1^T X, rho n] [w; b] = rho [X^T(z-u); 1^T(z-u)]
        Uses torch.linalg.solve (differentiable).
        """
        X = self.X
        n, d = self.n, self.d
        one = torch.ones(n, device=X.device, dtype=X.dtype).unsqueeze(1)

        XtX = X.T @ X
        Xt1 = X.T @ one
        _1tX = Xt1.T
        H11 = torch.eye(d, device=X.device, dtype=X.dtype) + rho * XtX
        H12 = rho * Xt1
        H21 = rho * _1tX
        H22 = rho * torch.tensor([[float(n)]], device=X.device, dtype=X.dtype)

        Htop = torch.cat([H11, H12], dim=1)
        Hbot = torch.cat([H21, H22], dim=1)
        # [(d+1),(d+1)]
        H = torch.cat([Htop, Hbot], dim=0)

        # [d,1]
        rhs_top = rho * (X.T @ z_minus_u)
        # [1,1]
        rhs_bot = rho * (one.T @ z_minus_u)
        # [d+1,1]
        rhs = torch.cat([rhs_top, rhs_bot], dim=0)

        # [d+1,1]
        theta = torch.linalg.solve(H, rhs)
        # [d]
        w = theta[:-1, :].squeeze(1)
        # scalar
        b = theta[-1, :].squeeze()
        return w, b

    def forward(self, K_override=None):
        """
        Runs K (or K_override) ADMM iterations with current rho.
        Returns w, b, and (z,u) for inspection.
        """
        X, y = self.X, self.y
        n = self.n
        device, dtype = X.device, X.dtype
        K = self.K if K_override is None else K_override
        rho = self.rho

        # init (zeros are fine; can also warm start outside this call)
        z = torch.zeros(n, device=device, dtype=dtype)
        u = torch.zeros(n, device=device, dtype=dtype)

        for _ in range(K):
            # theta-step
            w, b = self._solve_theta(z_minus_u=(z - u).unsqueeze(1), rho=rho)
            # z-step
            v = (X @ w + b) + u
            tau = self.C / rho
            z = prox_hinge_on_z(v, y, tau)
            # u-step
            u = u + ((X @ w + b) - z)

        return w, b, z, u

    def outer_objective(self, w, b):
        # task loss (train or validation); here we use training objective
        margin = self.y * (self.X @ w + b)
        return 0.5 * (w @ w) + self.C * torch.sum(torch.clamp(1.0 - margin, min=0.0))


# ------- Example training loop for HGD on rho -------
def train_hgd_on_rho(X, y, C=1.0, K=10, meta_lr=1e-2, steps=200):
    """
    X: [n,d] tensor, y: [+1,-1] labels tensor
    Learns rho via hypergradient descent by backprop through K ADMM steps.
    """
    model = UnrolledADMM_SVM(X, y, C=C, K=K)
    opt_rho = torch.optim.Adam([model.rho_raw], lr=meta_lr)

    history = []
    for t in range(steps):
        opt_rho.zero_grad()
        w, b, _, _ = model()                         # unrolled ADMM with current rho
        outer = model.outer_objective(w, b)
        # d outer / d rho_raw (via rho and ADMM path)
        outer.backward()
        opt_rho.step()

        history.append((float(model.rho.detach()), float(outer.detach())))
        if (t+1) % 20 == 0:
            print(
                f"step {t+1:3d} | rho={history[-1][0]:.4g} | outer={history[-1][1]:.4g}")

    return model, history


data = load_breast_cancer()
X = data.data
y_pm1 = np.where(data.target == 1, 1, -1)

X_t = torch.tensor(X, dtype=torch.float32)
y_t = torch.tensor(y_pm1, dtype=torch.float32)
model, hist = train_hgd_on_rho(X_t, y_t, C=1.0, K=10, meta_lr=1e-2, steps=300)
print(f"Learned rho: {model.rho.item():.4g}")
# can now use model with learned rho, or continue training rho further
hist = np.array(hist)
plt.plot(hist[:, 0])
plt.xlabel("HGD step")
plt.ylabel("rho")
plt.title("Learned rho over HGD steps")
plt.grid(True)
plt.show()
plt.plot(hist[:, 1])
plt.xlabel("HGD step")
plt.ylabel("outer objective")
plt.title("Outer objective over HGD steps")
plt.grid(True)
plt.show()
plt.plot(hist[:, 0], hist[:, 1])
plt.xlabel("rho")
plt.ylabel("outer objective")
plt.title("Outer objective vs rho")
plt.grid(True)
plt.show()

# can also inspect training accuracy
with torch.no_grad():
    w, b, _, _ = model()
    y_pred = torch.sign(X_t @ w + b)
    acc = (y_pred == y_t).float().mean().item()
    print(f"Training accuracy with learned rho: {acc:.4f}")
