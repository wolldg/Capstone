import torch
import numpy as np

def make_collocation(n=400, rho_min=1e-3):
    '''
    One of the most important parameters to a PINN, these collocation points are guesses where data should be.
    '''
    return torch.linspace(rho_min, 1.0, n).reshape(-1, 1)

def thermal_gain(F=27e-6, a=6.35e-3, h=0.2286e-3):
    '''
    c = F (a/h)^2, in Theta per degC. Defaults: B1 specific curvature 27e-6 /degC, 12.7 mm dia, 0.2286 mm thick.
    '''
    return F * (a / h) ** 2


def theta_from_T(T, T_ref, c):
    return c * (T - T_ref)


def find_folds(theta_curve, w_curve):
    '''
    theta_curve, w_curve : Theta and W(0) from a w_center sweep, in sweep order (W(0) decreasing from the dome).
    Returns (theta_upper, theta_lower): the first interior local maximum and the first local minimum after it
    (heating and cooling snap values), each refined by a parabola through 3 points. Either is None if the
    sweep did not pass it, which means the sweep is too short or the disk is not bistable.
    '''
    th, w = np.asarray(theta_curve, float), np.asarray(w_curve, float)

    def vertex(i):
        c2, c1, c0 = np.polyfit(w[i - 1:i + 2], th[i - 1:i + 2], 2)
        wv = -c1 / (2 * c2)
        return float(np.polyval([c2, c1, c0], wv)) if w[i - 1:i + 2].min() <= wv <= w[i - 1:i + 2].max() else float(th[i])

    upper = lower = None
    for i in range(1, len(th) - 1):
        if upper is None and th[i] > th[i - 1] and th[i] >= th[i + 1]:
            upper = vertex(i)
        elif upper is not None and th[i] < th[i - 1] and th[i] <= th[i + 1]:
            lower = vertex(i)
            break
    return upper, lower


def snap_temperatures(theta_upper, theta_lower, T_ref, c, theta_res=0.0):
    '''
    (T_heating_snap, T_cooling_snap) for a given theta_res. Folds must come from a sweep run with theta_res=0.
    '''
    f = lambda th: None if th is None else T_ref + (th - theta_res) / c
    return f(theta_upper), f(theta_lower)


def fit_theta_res(theta_fold, T_measured, T_ref, c):
    '''
    theta_res that makes the model's snap match a measured snap temperature, from Theta_fold of the matching
    fold (upper for a heating snap, lower for a cooling snap). Pass lists for several disks: returns the
    per-disk values and the mean. The spread across disks tells you whether a single constant is enough.
    '''

    vals = np.asarray(theta_fold, float) - c * (np.asarray(T_measured, float) - T_ref)
    return vals, float(vals.mean())