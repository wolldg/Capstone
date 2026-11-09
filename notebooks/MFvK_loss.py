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


def MFvK_loss(model,
              rho_c,
              nu,
              theta=None,
              lam=None,
              w_center=None,
              W0_fn=None,
              theta_res=0.0):
    """
    rho_c    : (N,1) collocation points in (0, 1]  (keep them away from exactly 0: the operators divide by rho)
    nu       : Poisson's ratio
    theta    : float / tensor. If None, uses model.theta (trainable).
    w_center : if given, adds a penalty (W(0) - w_center)^2. With learn_theta=True this prescribes the
               center deflection and solves for Theta, which lets you trace through the fold (snap point).
    W0_fn    : callable rho -> W0(rho) written with torch ops; defaults to model.W0_fn
    theta_res : fixed residual-curvature offset (a calibration constant, NOT trained). The edge moment sees
                Theta_total = theta + theta_res. It stands in for the part of the forming residual stress that
                acts like a uniform built-in curvature, i.e. a shift in the temperature at which W0 is stress-free.
                Fit it against measured snap temperatures with the helpers below, not by gradient descent: the
                PDE loss alone carries no information about its value.
    Returns (total_loss, dict_of_terms).
    """
    W0_fn = W0_fn or model.W0_fn
    lam = {"pde": 1.0, "edge": 100.0, "axis": 100.0, "center": 100.0, **(lam or {})}
    if theta is None:
        theta = model.theta
    theta = THETA_SIGN * (theta + theta_res) # optional to offset curve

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
