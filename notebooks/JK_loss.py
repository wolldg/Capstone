'''
Same physics as MvK_loss (Marguerre / von Karman, uniform temperature through the thermal edge moment),
plus what Jakomin & Kosel add:
  * a parabolic-conic stress-free shape, with a kink in the meridian at rho = beta = b/a  (their Eq. 7.1)
  * a uniform pressure P and an apex force F, both pushing the dome toward inversion
  * a simply supported edge: held vertically, free radially, zero meridional force and moment (Eq. 6.15)
  * the apex force enters as the integration constant c = -F/(2 pi) of the once-integrated
    equilibrium equation (Eq. 6.14)
'''
import math
import torch
from LossFunction import net_derivatives, W0_derivatives, THETA_SIGN


def W0_parabolic_conic(H0, beta=1.0):
    '''
    Jakomin and Kosel's equation 7.1, height in units of thickness
    :param H0: Same total rise for every beta
    :param beta: parabola = rho <= beta
                 cone = rho > beta
                 beta = 1 -> H0 (1-rho^2)
                 beta = 0 -> H0 (1-rho)
    :return: W0
    '''
    def W0(rho):
        y = torch.where(rho <= beta, rho ** 2, (1.0 + beta) * rho - beta)
        return H0 * (1-y)
    return W0


def W0_parabolic_plate(H0, beta=0.5):
    '''
    Jakomin & Kosel Eq. 7.12: flat plate for rho <= beta, parabola out to the edge.
    Total rise H0 (in thicknesses); beta = b/a (their example: 7.5/15 = 0.5).
    :param H0: Same total rise for every beta
    :param beta: parabola = rho > beta
                 plate = rho <= beta
                 beta = 1 undefined (beta = 1 divides by zero)
                 beta = 0 -> H0 (1-rho^2)
    :return: W0
    '''
    def W0(rho):
        y = torch.where(rho <= beta, torch.zeros_like(rho), (rho ** 2 - beta ** 2) / (1.0 - beta ** 2))
        return H0 * (1.0 - y)
    return W0


def tau(theta, H0):
    '''
    Dimensionless temperature T/T_m
    :param theta: dimensionless thermal load
    :param H0: starting dome height, measured in thicknesses
    :return: tau
    '''
    return theta/(2.0*H0)


def _c_force(F, nu):
    '''
    Point force added because rho ** 2 cannot represent it
    :param F: nondimensional apex force
    :param nu: poisson's ratio
    :return: negative downward force
    '''
    return -12.0 * (1.0 - nu ** 2) * F / (8.0 * math.pi)


def W_total(model, rho, F=0.0, nu=0.3):
    '''
    W including with the helper function _c_force
    '''
    W = model(rho)[0]
    if F:
        r = rho.clamp_min(1e-300)
        W = W + _c_force(F, nu) * r ** 2 * torch.log(r)
    return W


def JK_residuals(u, Phi, W0d, rho, nu,
                 P=0.0, F=0.0,
                 chi1=0.0, eps1=0.0):
    '''
    Interior residuals of integrated equations 1 and 2
    1.  (1/k) (lap u)'  = Phi' W' / rho - P rho / 2 - F / (2 pi rho),   k = 12 (1 - nu^2),  u = W - W0
    2.  (lap Phi)'      = -(W'^2 - W0'^2) / (2 rho)
    :param u, Phi: [value, 1st, 2nd, 3rd derivative] of the smooth part of W - W0 and of Phi
    :param W0d: [W0, W0'] at rho
    :return: residual equation 1 and 2
    '''
    k = 12.0 * (1.0 - nu ** 2)
    lap_prime = lambda f: f[3] + f[2] / rho - f[1] / rho ** 2
    c = _c_force(F, nu)
    W1 = W0d[1] + u[1] + c * (2.0 * rho * torch.log(rho) + rho)
    #r1 = lap_prime(u) / k - Phi[1] * W1 / rho + P * rho / 2.0
    #r2 = lap_prime(Phi) + (W1 ** 2 - W0d[1] ** 2) / (2.0 * rho)
    r1 = (lap_prime(u) - (1.0 + nu) * chi1) / k - Phi[1] * W1 / rho + P * rho / 2.0
    r2 = lap_prime(Phi) + (W1 ** 2 - W0d[1] ** 2) / (2.0 * rho) + eps1
    return r1, r2

def JK_loss(model, rho_c, nu,
            theta=None, lam=None, w_center=None, W0_fn=None,
            theta_res=0.0, P=0.0, F=0.0,
            chi_fn=None, eps_fn=None):
    '''
    Built off of MvK_loss, this function takes additional arguments
    :param lam: loss weights
    :param w_center:
    :param W0_fn:
    :param theta_res: calibration coefficient
    :param P: uniform pressure
    :param F: apex force
    :return:
    '''

    lam = {"pde": 1.0, "edge": 100.0, "axis": 100.0, "center": 100.0, **(lam or {})}
    if theta is None:
        theta = model.theta
    theta = THETA_SIGN * (theta + theta_res)
    ws, ps = model.w_scale, model.phi_scale
    c = _c_force(F, nu)

    # interior
    rho = rho_c
    y = net_derivatives(model.net, rho)
    u = [ws * yi[:, :1] for yi in y[:4]]
    Phi = [ps * yi[:, 1:] for yi in y[:4]]
    #r1, r2 = JK_residuals(u, Phi, W0_derivatives(model.W0_fn, rho, 1), rho, nu, P, F)
    # chi' and eps' from the residual fields (W0_derivatives works for any function of rho)
    chi1 = W0_derivatives(chi_fn, rho, 1)[1] if chi_fn is not None else 0.0
    eps1 = W0_derivatives(eps_fn, rho, 1)[1] if eps_fn is not None else 0.0
    r1, r2 = JK_residuals(u, Phi, W0_derivatives(model.W0_fn, rho, 1), rho, nu, P, F, chi1, eps1)

    # simply supported edge: rho = 1 (W(1) = W0(1) is built into the model)
    # the built-in curvature at the rim adds to the thermal edge moment
    yb = net_derivatives(model.net, torch.ones(1, 1))
    b1, b2 = ws * yb[1][:, :1], ws * yb[2][:, :1]
    radial = ps * yb[1][:, 1:]                                         # Phi'(1) = 0: no radial force
    moment = b2 + nu * b1 + c * (3.0 + nu) - (1.0 + nu) * theta
    chi_edge = chi_fn(torch.ones(1, 1)).detach() if chi_fn is not None else 0.0
    moment = b2 + nu * b1 + c * (3.0 + nu) - (1.0 + nu) * (theta + chi_edge)

    # apex, rho = 0: no change of slope, no radial stress gradient

    y0 = net_derivatives(model.net, torch.zeros(1, 1))
    axis = torch.cat([ws * y0[1][:, :1], ps * y0[1][:, 1:]])

    terms = {"pde1": r1.pow(2).mean(), "pde2": r2.pow(2).mean(),
             "edge": radial.pow(2).sum() + moment.pow(2).sum(),
             "axis": axis.pow(2).sum()}
    total = lam["pde"] * (terms["pde1"] + terms["pde2"]) + lam["edge"] * terms["edge"] + lam["axis"] * terms["axis"]
    if w_center is not None:
        terms["center"] = (model(torch.zeros(1, 1))[0] - w_center).pow(2).sum()
        total = total + lam["center"] * terms["center"]
    return total, terms

