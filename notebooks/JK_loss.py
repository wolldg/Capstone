"""
PINN loss for the bimetallic shallow shell of Jakomin & Kosel (2011),
"Stability of the Shallow Axisymmetric Parabolic-Conic Bimetallic Shell by Nonlinear Theory".

Same physics as MvK_loss (Marguerre / von Karman, uniform temperature through the thermal edge moment),
plus what Jakomin & Kosel add:
  * a parabolic-conic stress-free shape, with a kink in the meridian at rho = beta = b/a  (their Eq. 7.1)
  * a uniform pressure P and an apex force F, both pushing the dome toward inversion
  * a simply supported edge: held vertically, free radially, zero meridional force and moment (Eq. 6.15)
  * the apex force enters as the integration constant c = -F/(2 pi) of the once-integrated
    equilibrium equation (Eq. 6.14)

To follow the paper, both field equations are used in once-integrated (third-order) form:
    (1)  (1/k) (lap u)'  = Phi' W' / rho - P rho / 2 - F / (2 pi rho),   k = 12 (1 - nu^2),  u = W - W0
    (2)  (lap Phi)'      = -(W'^2 - W0'^2) / (2 rho)
Differentiating rho*(1) and rho*(2) gives back the fourth-order equations of MvK_loss when P = F = 0.
The integrated form only needs W0' (not W0''), so the kink of a parabolic-conic shell, where W0'' has a delta,
is handled correctly. It also needs only 3rd derivatives of the network.

The apex force makes the deflection singular (u ~ rho^2 ln rho). That part is added analytically,
u = u_net + c_F rho^2 ln rho with c_F = -k F / (8 pi), so the network only learns the smooth remainder.
Use W_total() instead of model() to get the full deflection when F != 0.

Nondimensional loads (h = total thickness, a = radius, E = modulus):
    P = p a^4 / (E h^4)        F = F_dim a^2 / (E h^4)
Jakomin & Kosel's dimensionless temperature: tau = T / T_m, with T_m the temperature that flattens the
parabolic part of the shell; in these units tau = Theta / (2 H0).

Needs net_derivatives and W0_derivatives from LossFunction.py.
"""
import math
import torch
from LossFunction import net_derivatives, W0_derivatives, THETA_SIGN


def W0_parabolic_conic(H0, beta=1.0):
    """Stress-free shape of Jakomin & Kosel's Eq. 7.1, as height above the edge in units of thickness:
    parabola for rho <= beta, cone for rho > beta, same total rise H0 for every beta.
    beta = 1 is the paraboloid H0 (1 - rho^2); beta = 0 is the cone H0 (1 - rho)."""
    def W0(rho):
        y = torch.where(rho <= beta, rho ** 2, (1.0 + beta) * rho - beta)
        return H0 * (1.0 - y)
    return W0


def tau(theta, H0):
    """Jakomin & Kosel's dimensionless temperature T / T_m."""
    return theta / (2.0 * H0)


def _c_force(F, nu):
    return -12.0 * (1.0 - nu ** 2) * F / (8.0 * math.pi)


def W_total(model, rho, F=0.0, nu=0.3):
    """W including the analytic apex-force part c_F rho^2 ln rho (zero at rho = 0 and rho = 1)."""
    W = model(rho)[0]
    if F:
        r = rho.clamp_min(1e-300)
        W = W + _c_force(F, nu) * r ** 2 * torch.log(r)
    return W


def JK_residuals(u, Phi, W0d, rho, nu, P=0.0, F=0.0):
    """Interior residuals of the integrated equations (1) and (2).
    u, Phi: [value, 1st, 2nd, 3rd derivative] of the smooth part of W - W0 and of Phi.
    W0d: [W0, W0'] at rho. Returns (r1, r2)."""
    k = 12.0 * (1.0 - nu ** 2)
    lap_prime = lambda f: f[3] + f[2] / rho - f[1] / rho ** 2        # d/drho (f'' + f'/rho)
    c = _c_force(F, nu)
    W1 = W0d[1] + u[1] + c * (2.0 * rho * torch.log(rho) + rho)     # W' with the apex-force part
    # the apex-force part contributes 4c/(k rho) to the first term, which cancels -F/(2 pi rho) exactly
    r1 = lap_prime(u) / k - Phi[1] * W1 / rho + P * rho / 2.0
    r2 = lap_prime(Phi) + (W1 ** 2 - W0d[1] ** 2) / (2.0 * rho)
    return r1, r2


def JK_loss(model, rho_c, nu, theta=None, lam=None, w_center=None, W0_fn=None, theta_res=0.0, P=0.0, F=0.0):
    """Same arguments and return value as MvK_loss, plus P (pressure) and F (apex force), both nondimensional
    and positive toward inversion. rho_c must not contain rho = 0. Returns (total_loss, dict_of_terms)."""
    if W0_fn is not None and W0_fn is not model.W0_fn:
        raise ValueError("JK_loss uses model.W0_fn; build the model with the W0 you want")
    lam = {"pde": 1.0, "edge": 100.0, "axis": 100.0, "center": 100.0, **(lam or {})}
    if theta is None:
        theta = model.theta
    theta = THETA_SIGN * (theta + theta_res)
    ws, ps = model.w_scale, model.phi_scale
    c = _c_force(F, nu)

    # ---- interior: integrated equilibrium and compatibility ----------------------------------
    rho = rho_c
    y = net_derivatives(model.net, rho)
    u = [ws * yi[:, :1] for yi in y[:4]]
    Phi = [ps * yi[:, 1:] for yi in y[:4]]
    r1, r2 = JK_residuals(u, Phi, W0_derivatives(model.W0_fn, rho, 1), rho, nu, P, F)

    # ---- simply supported edge, rho = 1 (W(1) = W0(1) is built into the model) ----------------
    yb = net_derivatives(model.net, torch.ones(1, 1))
    b1, b2 = ws * yb[1][:, :1], ws * yb[2][:, :1]
    radial = ps * yb[1][:, 1:]                                         # Phi'(1) = 0: no radial force
    moment = b2 + nu * b1 + c * (3.0 + nu) - (1.0 + nu) * theta       # rho^2 ln rho has g'(1) = 1, g''(1) = 3
    # no shear condition: the vertical support carries the reaction F + pi P

    # ---- apex, rho = 0: no change of slope, no radial stress gradient ------------------------
    y0 = net_derivatives(model.net, torch.zeros(1, 1))
    axis = torch.cat([ws * y0[1][:, :1], ps * y0[1][:, 1:]])          # u'(0) = 0 also holds for the cone (beta = 0)

    terms = {"pde1": r1.pow(2).mean(), "pde2": r2.pow(2).mean(),
             "edge": radial.pow(2).sum() + moment.pow(2).sum(),
             "axis": axis.pow(2).sum()}
    total = lam["pde"] * (terms["pde1"] + terms["pde2"]) + lam["edge"] * terms["edge"] + lam["axis"] * terms["axis"]
    if w_center is not None:
        terms["center"] = (model(torch.zeros(1, 1))[0] - w_center).pow(2).sum()
        total = total + lam["center"] * terms["center"]
    return total, terms


'''
Retune lam. These residuals are integrals of your old ones, so their sizes differ and your current weights won’t carry over.
Use W_total(model, rho, F, nu) when F ≠ 0. Calling model(rho) leaves out the force part, so update dome_height to use W_total.
For beta < 1, add collocation points near ρ = beta. The exact third derivative jumps at the kink, so the residual will level off there.
To compare with their results, use tau(theta, H0) = Θ/(2·H0), their dimensionless temperature T/T_m.
'''