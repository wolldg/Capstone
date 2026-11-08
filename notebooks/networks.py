import torch
import torch.nn as nn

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
                 width=64,
                 w_scale=1.0, phi_scale=1.0, learn_theta=False):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, width),
            nn.Tanh(), # smooth activation: we need 4th derivatives to train on. (ReLU will not work)
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 2)
        )
        # random initial W - W0 gives large fourth derivative residuals
        # Θ is the dimensionless thermal load, it should start at 0, and
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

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