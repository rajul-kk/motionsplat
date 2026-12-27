"""The published method to beat (arXiv 2406.01299): one network for the image, one for its motion, trained together."""
import numpy as np
import torch

from .geometry import N, X, Y, projector

HALF = N / 2  # the paper's picture spans -1 to 1


class Field(torch.nn.Module):
    """Network from points (x, y, time) to values, through fixed random waves in space and in time."""

    def __init__(self, outputs, width=128, spread=.1):
        super().__init__()
        waves = 2 * np.pi * spread * torch.randn(3, width // 2)
        waves[2, :width // 4] = waves[:2, width // 4:] = 0
        self.register_buffer("waves", waves)
        sizes = [width] * 4 + [outputs]
        layers = [torch.nn.Linear(a, b) for a, b in zip(sizes, sizes[1:])]
        for layer in layers:
            torch.nn.init.xavier_uniform_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
        self.net = torch.nn.Sequential(*[m for layer in layers for m in (layer, torch.nn.Tanh())][:-1])

    def forward(self, points):
        angle = points @ self.waves
        return self.net(torch.cat([angle.sin(), angle.cos()], 1))


def flow_error(image, motion, points):
    """Mean brightness change that the motion does not explain."""
    points = points.requires_grad_()
    slope, = torch.autograd.grad(image(points).sum(), points, create_graph=True)
    return (slope[:, 2] + (motion(points) * slope[:, :2]).sum(1)).abs().mean()


def fit(rays, angles, check, epochs=10000, points=44100, gamma=.01, every=100, seed=0):
    """Train on one exposure per step; returns the final frames and check(frames) after every few epochs.

    Losses are averages, as in the authors' code; the paper writes sums. Lengths and brightness are in the paper's units
    inside, because gamma depends on them.
    """
    torch.manual_seed(seed)
    device, n = "cuda" if torch.cuda.is_available() else "cpu", len(angles)
    a = torch.tensor(projector(angles).toarray().reshape(n, N, N * N) / HALF, dtype=torch.float32, device=device)
    y = torch.tensor(rays, device=device)
    place = torch.tensor(np.c_[X.ravel(), Y.ravel()] / HALF, dtype=torch.float32, device=device)
    grid = lambda i: torch.cat([place, torch.full((N * N, 1), i / (n - 1), device=device)], 1)
    image, motion = Field(1).to(device), Field(2).to(device)
    opt = torch.optim.Adam([*image.parameters(), *motion.parameters()], lr=1e-3)
    low, size = (torch.tensor(v, device=device) for v in ([-1., -1., 0.], [2., 2., 1.]))

    @torch.no_grad()
    def frames():
        return torch.stack([image(grid(i)).view(N, N) for i in range(n)]).cpu().numpy() / HALF

    checks = []
    for epoch in range(1, epochs + 1):
        for i in torch.randperm(n).tolist():
            spread = (torch.rand(points, 3, device=device).argsort(0) + torch.rand(points, 3, device=device)) / points
            loss = ((a[i] @ image(grid(i))[:, 0] - y[i]) ** 2).mean() / 2
            loss = loss + gamma * flow_error(image, motion, low + size * spread)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if epoch % every == 0 or epoch == epochs:
            checks.append(check(frames()))
    return frames(), checks
