"""
Fast version of MFvK_loss for ShellPINN: same loss, same arguments, same returned terms.

In a previous version MFvK_loss got the 4th derivatives by calling autograd repeatedly (and recomputes W', W'', Phi', Phi'' for every
bracket), which builds a very deep graph.  Here the value and the first four rho-derivatives of the network output are
carried forward through the layers together (chain rule written out for Linear and Tanh layers), so one forward pass
gives everything the residuals need and backward() only goes through that single pass.

Requires model.net to be an nn.Sequential of nn.Linear and nn.Tanh fed with rho**2, and W = W0 + w_scale * out[:, 0],
Phi = phi_scale * out[:, 1] (i.e. ShellPINN in networks.py).  model.W0_fn may be any torch expression of rho.
"""
import torch
import torch.nn as nn

torch.set_default_dtype(torch.float64)
# The sign of the Theta term depends on which way W is measured: flip THETA_SIGN if needed.
THETA_SIGN = +1.0


def d(f, x):
    """df/dx, keeping the graph so the result can be differentiated again.
    Returns zeros if f does not depend on x (e.g. the 2nd derivative of a quadratic W0)."""
    if not f.requires_grad:
        return torch.zeros_like(x)
    g = torch.autograd.grad(f, x, grad_outputs=torch.ones_like(f), create_graph=True, allow_unused=True)[0]
    return torch.zeros_like(x) if g is None else g


def net_derivatives(net, rho):
    """Network output and its first four derivatives with respect to rho, for a network fed with s = rho**2.

    Returns:
        [y, y1, y2, y3, y4], each of shape (N, n_outputs).
    """
    z = [rho ** 2, 2.0 * rho, 2.0 * torch.ones_like(rho), torch.zeros_like(rho), torch.zeros_like(rho)]
    for layer in net:
        if isinstance(layer, nn.Linear):
            z = [layer(z[0])] + [zi @ layer.weight.T for zi in z[1:]]
        elif isinstance(layer, nn.Tanh):
            z0, z1, z2, z3, z4 = z
            f = torch.tanh(z0)
            f1 = 1.0 - f * f                              # derivatives of tanh with respect to its argument
            f2 = -2.0 * f * f1
            f3 = -2.0 * (f1 * f1 + f * f2)
            f4 = -2.0 * (3.0 * f1 * f2 + f * f3)
            z = [f,                                       # chain rule (Faa di Bruno) up to order 4
                 f1 * z1,
                 f2 * z1 ** 2 + f1 * z2,
                 f3 * z1 ** 3 + 3.0 * f2 * z1 * z2 + f1 * z3,
                 f4 * z1 ** 4 + 6.0 * f3 * z1 ** 2 * z2 + f2 * (3.0 * z2 ** 2 + 4.0 * z1 * z3) + f1 * z4]
        else:
            raise TypeError("net_derivatives supports nn.Linear and nn.Tanh layers only, got %s" % type(layer).__name__)
    return z


def W0_derivatives(W0_fn, rho, order):
    """W0 and its rho-derivatives up to `order` by autograd (W0 has no trainable parameters, so this is cheap).
    The result is detached: it is a constant of the loss."""
    r = rho.detach().clone().requires_grad_(True)
    out = [W0_fn(r) + 0.0 * r]
    for _ in range(order):
        out.append(d(out[-1], r))
    return [o.detach() for o in out]


def MFvK_loss_fast(model, rho_c, nu, theta=None, lam=None, w_center=None, W0_fn=None, theta_res=0.0):
    """Drop-in replacement of MFvK_loss.MFvK_loss (see there for the arguments).  Returns (total_loss, dict_of_terms).

    The stress-free shape is always model.W0_fn (the model adds it to its output); passing a different W0_fn is refused.
    """
    if W0_fn is not None and W0_fn is not model.W0_fn:
        raise ValueError("MFvK_loss_fast uses model.W0_fn; build the model with the W0 you want")
    W0_fn = model.W0_fn
    lam = {"pde": 1.0, "edge": 100.0, "axis": 100.0, "center": 100.0, **(lam or {})}
    if theta is None:
        theta = model.theta
    theta = THETA_SIGN * (theta + theta_res)
    ws, ps = model.w_scale, model.phi_scale
    bilap = lambda f, r: f[4] + 2.0 * f[3] / r - f[2] / r ** 2 + f[1] / r ** 3

    # ---- interior PDE residuals -------------------------------------------------------------
    rho = rho_c
    y = net_derivatives(model.net, rho)
    dW = [None] + [ws * yi[:, :1] for yi in y[1:]]         # derivatives of W - W0
    Phi = [None] + [ps * yi[:, 1:] for yi in y[1:]]        # derivatives of Phi
    W0 = W0_derivatives(W0_fn, rho, 2)
    W1, W2 = W0[1] + dW[1], W0[2] + dW[2]
    r1 = bilap(dW, rho) / (12.0 * (1.0 - nu ** 2)) - (Phi[2] * W1 + Phi[1] * W2) / rho
    r2 = bilap(Phi, rho) + (W1 * W2 - W0[1] * W0[2]) / rho

    # ---- free edge, rho = 1 -----------------------------------------------------------------
    yb = net_derivatives(model.net, torch.ones(1, 1))
    b1, b2, b3 = (ws * yb[k][:, :1] for k in (1, 2, 3))
    radial = ps * yb[1][:, 1:]
    moment = b2 + nu * b1 - (1.0 + nu) * theta
    shear = b3 + b2 - b1                                   # d/drho of (f'' + f'/rho) at rho = 1

    # ---- axis, rho = 0 ----------------------------------------------------------------------
    r0 = torch.zeros(1, 1)
    y0 = net_derivatives(model.net, r0)
    axis = torch.cat([W0_derivatives(W0_fn, r0, 1)[1] + ws * y0[1][:, :1], ps * y0[1][:, 1:]])

    terms = {"pde1": r1.pow(2).mean(), "pde2": r2.pow(2).mean(),
             "edge": radial.pow(2).sum() + moment.pow(2).sum() + shear.pow(2).sum(),
             "axis": axis.pow(2).sum()}
    total = lam["pde"] * (terms["pde1"] + terms["pde2"]) + lam["edge"] * terms["edge"] + lam["axis"] * terms["axis"]
    if w_center is not None:
        terms["center"] = (model(r0)[0] - w_center).pow(2).sum()
        total = total + lam["center"] * terms["center"]
    return total, terms
