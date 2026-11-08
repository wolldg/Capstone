def __init__(self, W0_fn,
             width=64, depth=4,
             w_scale=1.0, phi_scale=1.0, learn_theta=False):
    super().__init__()
    layers, n_in = [], 1
    for _ in range(depth):
        layers += [nn.Linear(n_in, width), nn.Tanh()]
        n_in = width
    last = nn.Linear(n_in, 2)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    layers.append(last)
    self.net = nn.Sequential(*layers)
    self.W0_fn = W0_fn
    self.w_scale, self.phi_scale = w_scale, phi_scale
    self.theta = nn.Parameter(torch.zeros(())) if learn_theta else None
