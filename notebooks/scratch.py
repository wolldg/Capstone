# old trace snap


def trace_snap(h_mm, t_mm=t_mm, nu=nu,
               n_points=41, n_colloc=400,
               iters=300, verbose=True, record=False,
               beta=beta, W0 = True, P=0.0, F=0.0):
    """
    Sweep the apex height from the dome to the inverted shape and return the snap temperatures.

    Returns (T_heating, T_cooling, W(0) list, Theta list); a temperature is None if that fold was not found.

    beta = b/a of the parabolic-conic shape (1 = paraboloid, 0 = cone); P, F = nondimensional loads.
    """
    H0 = h_mm / t_mm

    if W0:
        # W0_parabolic_conic, or plate
        W0_fn = W0_parabolic_conic(H0, beta)

    model = ShellPINN(W0_fn=W0_fn, w_scale=H0, phi_scale=H0 ** 2, learn_theta=True)
    rho_c = make_collocation(n_colloc)
    w_center_vals, thetas, losses, C_at_theta, apex_height = [], [], [], [], []
    for wcenter in torch.linspace(H0, -H0, n_points)[1:]:
        loss = solve_point(model, nu, rho_c, wcenter.item(), iters, P=P, F=F)
        with torch.no_grad():
            w_center_vals.append(model(torch.zeros(1, 1))[0].item())  # the apex height actually reached
        thetas.append(model.theta.item())
        losses.append(loss)
        C_at_theta.append(theta_to_celsius(model.theta.item()))
        apex_height.append(dome_height(model, t_mm=t_mm))
        if verbose:
            print(f"W(0) {w_center_vals[-1]:+.3f} Height {dome_height(model, t_mm):.3f}  Theta {thetas[-1]:.4f}  loss {loss:.1e}")

    high_temp, low_temp = find_folds(thetas, w_center_vals)
    to_C = lambda th: None if th is None else theta_to_celsius(th)
    if record:
        results = pd.DataFrame()
        results['W(0)'] = w_center_vals
        results['Theta'] = thetas
        results['loss'] = losses
        results['temp_C'] = C_at_theta
        results['temp_F'] = results['temp_C'].apply(lambda x: x * 1.8 + 32)
        results['snap'] = (close_enough(results['temp_F'], to_C(high_temp)) |
                           close_enough(results['temp_F'], to_C(low_temp)))
        results['h_mm'] = apex_height
        results['tau'] = [tau(th, H0) for th in thetas]      # Jakomin & Kosel's T / T_m
        results.to_csv('../data/' + str(h_mm) + '.csv', index = False)

    return to_C(high_temp), to_C(low_temp), w_center_vals, thetas