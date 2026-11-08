"""
See the MFvK loss.md file

The sign of the Theta term depends on which way W is measured: flip THETA_SIGN if needed.
"""
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)  # 4th-order autograd is much better behaved in double precision

THETA_SIGN = +1.0


# ----------------------------------------------------------------------------------------------
# Differential operators via autograd
# ----------------------------------------------------------------------------------------------
def d(f, x):
    """df/dx, keeping the graph so the result can be differentiated again.
    Returns zeros if f does not depend on x (e.g. the 2nd derivative of a quadratic W0)."""
    if not f.requires_grad:
        return torch.zeros_like(x)
    g = torch.autograd.grad(f, x, grad_outputs=torch.ones_like(f), create_graph=True, allow_unused=True)[0]
    return torch.zeros_like(x) if g is None else g


def lap(f, rho):
    f1 = d(f, rho)
    return d(f1, rho) + f1 / rho


def bilap(f, rho):
    return lap(lap(f, rho), rho)


def bracket(a, b, rho):
    a1, b1 = d(a, rho), d(b, rho)
    a2, b2 = d(a1, rho), d(b1, rho)
    return (a2 * b1 + a1 * b2) / rho


# ----------------------------------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------------------------------
class ShellPINN(nn.Module):
    """
    (rho) -> (W, Phi), with W = W0 + (network output).

    * The network sees rho**2, so W - W0 and Phi are even in rho and W'(0) = Phi'(0) = 0 hold exactly.
    * The last layer is zero-initialized, so the untrained model is exactly the stress-free state
      (W = W0, Phi = 0). That is the exact solution at Theta = 0, so no pretraining is needed and
      the 4th derivatives are not polluted by a fitting error in W0.
    * The edge value is pinned (W(1) = W0(1), Phi(1) = 0) to remove the rigid-translation null mode.
    * w_scale / phi_scale put the raw outputs at O(1); set them to roughly the expected size of
      W - W0 and Phi.
    * learn_theta=True makes Theta a trainable scalar (see displacement-controlled tracing in pinn_loss).
    """

    def __init__(self, W0_fn,
                 width=64, depth=4,
                 w_scale=1.0, phi_scale=1.0, learn_theta=False):
        super().__init__()
        layers, n_in = [], 1
        for _ in range(depth):
            layers += [nn.Linear(n_in, width), nn.Tanh()]  # smooth activation: we need 4th derivatives
            n_in = width
        last = nn.Linear(n_in, 2)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        layers.append(last)
        self.net = nn.Sequential(*layers)
        self.W0_fn = W0_fn
        self.w_scale, self.phi_scale = w_scale, phi_scale
        self.theta = nn.Parameter(torch.zeros(())) if learn_theta else None

    def forward(self, rho):
        # Gauge: the equations only involve derivatives, so W -> W + c and Phi -> Phi + c are null modes.
        # Subtracting the network's value at the edge pins W(1) = W0(1) and Phi(1) = 0, which defines
        # W(0) - W(1) (the dome rise). The offset is constant in rho, so derivatives are unchanged.
        out = self.net(rho ** 2) - self.net(rho.new_ones(1, 1))
        return self.W0_fn(rho) + self.w_scale * out[:, :1], self.phi_scale * out[:, 1:]


# ----------------------------------------------------------------------------------------------
# The loss
# ----------------------------------------------------------------------------------------------
def pinn_loss(model,
              rho_c,
              nu,
              theta=None,
              lam=None,
              w_center=None,
              W0_fn=None):
    """
    rho_c    : (N,1) collocation points in (0, 1]  (keep them away from exactly 0: the operators divide by rho)
    nu       : Poisson's ratio
    theta    : float / tensor. If None, uses model.theta (trainable).
    w_center : if given, adds a penalty (W(0) - w_center)^2. With learn_theta=True this prescribes the
               center deflection and solves for Theta, which lets you trace through the fold (snap point).
    W0_fn    : callable rho -> W0(rho) written with torch ops; defaults to model.W0_fn
    Returns (total_loss, dict_of_terms).
    """
    W0_fn = W0_fn or model.W0_fn
    lam = {"pde": 1.0, "edge": 100.0, "axis": 100.0, "center": 100.0, **(lam or {})}
    if theta is None:
        theta = model.theta
    theta = THETA_SIGN * theta

    # ---- interior PDE residuals -------------------------------------------------------------
    rho = rho_c.clone().requires_grad_(True)
    W, Phi = model(rho)
    W0 = W0_fn(rho)
    r1 = bilap(W - W0, rho) / (12.0 * (1.0 - nu ** 2)) - bracket(Phi, W, rho)
    r2 = bilap(Phi, rho) + 0.5 * (bracket(W, W, rho) - bracket(W0, W0, rho))

    # ---- free edge, rho = 1 -----------------------------------------------------------------
    rb = torch.ones(1, 1, requires_grad=True)
    Wb, Phib = model(rb)
    dW = Wb - W0_fn(rb)
    dW1 = d(dW, rb)
    dW2 = d(dW1, rb)
    radial = d(Phib, rb)                                   # Phi'(1) = 0
    moment = dW2 + nu * dW1 / rb - (1.0 + nu) * theta      # edge moment with thermal term
    shear = d(dW2 + dW1 / rb, rb)                          # d/drho of lap(W - W0) = 0

    # ---- axis, rho = 0 (first derivatives only, so no division by rho) ---------------------
    r0 = torch.zeros(1, 1, requires_grad=True)
    W_0, Phi_0 = model(r0)
    axis = torch.cat([d(W_0, r0), d(Phi_0, r0)])

    terms = {
        "pde1": r1.pow(2).mean(),
        "pde2": r2.pow(2).mean(),
        "edge": radial.pow(2).sum() + moment.pow(2).sum() + shear.pow(2).sum(),
        "axis": axis.pow(2).sum(),
    }
    total = lam["pde"] * (terms["pde1"] + terms["pde2"]) + lam["edge"] * terms["edge"] + lam["axis"] * terms["axis"]
    if w_center is not None:
        terms["center"] = (W_0 - w_center).pow(2).sum()
        total = total + lam["center"] * terms["center"]
    return total, terms


# ----------------------------------------------------------------------------------------------
# Training helpers
# ----------------------------------------------------------------------------------------------
def make_collocation(n=400, rho_min=1e-3):
    return torch.linspace(rho_min, 1.0, n).reshape(-1, 1)


def train(model, nu, rho_c, theta=None, w_center=None, adam_steps=3000, lbfgs_steps=200,
          lr=1e-3, lam=None, verbose=True):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for it in range(adam_steps):
        opt.zero_grad()
        loss, terms = pinn_loss(model, rho_c, nu, theta, lam, w_center)
        loss.backward()
        opt.step()
        if verbose and it % 500 == 0:
            print(f"adam {it:5d}  loss {loss.item():.3e}  " + "  ".join(f"{k} {v.item():.1e}" for k, v in terms.items()))

    lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=lbfgs_steps,
                              tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe")

    def closure():
        lbfgs.zero_grad()
        loss, _ = pinn_loss(model, rho_c, nu, theta, lam, w_center)
        loss.backward()
        return loss

    lbfgs.step(closure)
    loss, terms = pinn_loss(model, rho_c, nu, theta, lam, w_center)
    if verbose:
        print(f"final        loss {loss.item():.3e}  " + "  ".join(f"{k} {v.item():.1e}" for k, v in terms.items()))
    return loss.item()


# ----------------------------------------------------------------------------------------------
# Sanity check: flat disk (W0 = 0), small Theta.
# W = Theta*rho^2/2 and Phi = Theta^2*(rho^2/32 - rho^4/64) satisfy eq. (2) and all BCs exactly,
# and eq. (1) up to O(Theta^3).
# ----------------------------------------------------------------------------------------------
def selftest(theta=0.1, nu=0.3):
    class Known(nn.Module):
        def forward(self, rho):
            return theta * rho ** 2 / 2, theta ** 2 * (rho ** 2 / 32 - rho ** 4 / 64)

    rho_c = make_collocation(50)
    loss, terms = pinn_loss(Known(), rho_c, nu, theta, W0_fn=lambda r: 0.0 * r)
    print({k: f"{v.item():.2e}" for k, v in terms.items()}, f"(Theta^3/8 = {theta**3/8:.1e})")


if __name__ == "__main__":
    import sys

    if "--selftest" in sys.argv:
        selftest()
        sys.exit()

    nu, H0 = 0.3, 3.0                       # H0 = dome rise in the same units as W
    W0_fn = lambda r: H0 * (1.0 - r ** 2)   # shallow spherical cap
    rho_c = make_collocation(400)

    model = ShellPINN(W0_fn, w_scale=H0, phi_scale=H0 ** 2)

    # Continuation in Theta: warm-start each solve from the previous one.
    for theta in [0.0, 0.5, 1.0, 1.5, 2.0]:
        print(f"\n--- Theta = {theta} ---")
        train(model, nu, rho_c, theta=theta)
        with torch.no_grad():
            print("W(0) =", model(torch.zeros(1, 1))[0].item())

    # Tracing through the fold: prescribe the center deflection, solve for Theta.
    # model = ShellPINN(W0_fn, w_scale=H0, phi_scale=H0**2, learn_theta=True)
    # for wc in torch.linspace(H0, -H0, 25):
    #     train(model, nu, rho_c, w_center=wc.item())
    #     print(wc.item(), model.theta.item())
