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
        self.w_scale = w_scale
        self.phi_scale = phi_scale
        self.theta = nn.Parameter(torch.zeros(())) if learn_theta else None

    def forward(self, rho):
        # Gauge: the equations only involve derivatives, so W -> W + c and Phi -> Phi + c are null modes.
        # Subtracting the network's value at the edge pins W(1) = W0(1) and Phi(1) = 0, which defines
        # W(0) - W(1) (the dome rise). The offset is constant in rho, so derivatives are unchanged.
        out = self.net(rho ** 2) - self.net(rho.new_ones(1, 1))
        return self.W0_fn(rho) + self.w_scale * out[:, :1], self.phi_scale * out[:, 1:]

