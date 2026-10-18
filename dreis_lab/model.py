import torch
from torch import nn


class MLP(nn.Module):
    """tanh MLP on (x, t); inputs are mapped to [-1, 1] using the domain bounds."""

    def __init__(self, lo, hi, out_dim=1, depth=4, width=128):
        super().__init__()
        self.register_buffer("lo", torch.tensor(lo, dtype=torch.float32))
        self.register_buffer("hi", torch.tensor(hi, dtype=torch.float32))
        layers, d = [], 2
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.Tanh()]
            d = width
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, t):
        z = torch.stack([x, t], dim=-1)
        z = 2.0 * (z - self.lo) / (self.hi - self.lo) - 1.0
        return self.net(z)
