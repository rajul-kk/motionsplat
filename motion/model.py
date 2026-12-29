"""Still and moving Gaussians with a free path, fitted to the rays."""
import numpy as np
import torch
from torch.nn.functional import softplus

from .geometry import CENTRE, N, detector

KNOTS = 6


def along(points, time):
    """Position at times in [0, 1] on the line through evenly spaced points."""
    s = time * (len(points) - 1)
    i = s.floor().long().clamp(0, len(points) - 2)
    w = (s - i)[:, None]
    return points[i] * (1 - w) + points[i + 1] * w


class Scene(torch.nn.Module):
    """Gaussians drawn from the still and moving start images; the moving ones share one path."""

    def __init__(self, still, moving, start_path, k, seed):
        super().__init__()
        rng = np.random.default_rng(seed)
        mass = np.r_[still.ravel(), moving.ravel()].clip(0)
        i = rng.choice(len(mass), k, p=mass / mass.sum())
        p = lambda a: torch.nn.Parameter(torch.tensor(np.asarray(a), dtype=torch.float32))
        self.moves = torch.tensor(i >= N * N, dtype=torch.float32)
        i = i % (N * N)
        self.xy = p(np.c_[i % N, i // N] - CENTRE + rng.uniform(-.5, .5, (k, 2)))
        self.raw_amp = p(np.full(k, np.log(np.expm1(mass.sum() / k / (2 * np.pi * .8)))))
        self.log_width = p(np.full(k, -.1))
        self.start_path = torch.tensor(start_path, dtype=torch.float32)
        self.knots = p(np.zeros((KNOTS, 2)))  # correction to the start path

    def path(self, time):
        """Offset of the moving part at times in [0, 1]."""
        return along(self.start_path, time) + along(self.knots, time)

    def at(self, time):
        return self.xy + self.moves[None, :, None] * self.path(time)[:, None]

    def image(self, time):
        """Image at one time, a tensor of shape (1,)."""
        xy, s, grid = self.at(time)[0], self.log_width.exp(), torch.arange(N) - CENTRE
        g = lambda c: torch.exp(-(grid[:, None] - c) ** 2 / (2 * s * s))
        return (g(xy[:, 1]) * softplus(self.raw_amp)) @ g(xy[:, 0]).T

    def rays(self, time, cos, sin):
        """Detector readings, one row per exposure."""
        xy, s = self.at(time), self.log_width.exp()
        u, stretch = detector(xy[..., 0], xy[..., 1], cos[:, None], sin[:, None])
        cell = u.detach().round().long()[..., None] + torch.arange(-4, 5)
        column = (softplus(self.raw_amp) * s * (2 * np.pi) ** .5)[None, :, None]
        falloff = torch.exp(-((cell - u[..., None]) / (s * stretch)[..., None]) ** 2 / 2)
        w = column * falloff * ((cell >= 0) & (cell < N))
        index = cell.clamp(0, N - 1) + N * torch.arange(len(time))[:, None, None]
        return torch.zeros(len(time) * N).index_add(0, index.ravel(), w.ravel()).view(-1, N)


def fit(rays, angles, train, test, still, moving, start_path, k=1600, steps=800, batch=30, smooth=.004, seed=0):
    """Fit the scene; returns it with its error on the test exposures."""
    torch.manual_seed(seed)
    rng, n = np.random.default_rng(seed + 1), len(angles)
    y, t = torch.tensor(rays), torch.linspace(0, 1, n)
    cos, sin = (torch.tensor(f(angles), dtype=torch.float32) for f in (np.cos, np.sin))
    m = Scene(still, moving, start_path, k, seed)
    rates = {.02: [m.xy, m.raw_amp], .008: [m.log_width], .05: [m.knots]}
    opt = torch.optim.Adam([{"params": p, "lr": lr} for lr, p in rates.items()])
    slow = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: .525 + .475 * np.cos(np.pi * i / steps))  # 1 down to .05
    for _ in range(steps):
        j = torch.tensor(rng.choice(train, batch, replace=False))
        x = m.image(t[rng.integers(n)][None])
        rough = ((x[1:] - x[:-1]).abs().mean() + (x[:, 1:] - x[:, :-1]).abs().mean()) / x.detach().mean()
        loss = ((m.rays(t[j], cos[j], sin[j]) - y[j]) ** 2).mean() / y[train].var() + smooth * rough
        opt.zero_grad()
        loss.backward()
        opt.step()
        slow.step()
    with torch.no_grad():
        err = (m.rays(t[test], cos[test], sin[test]) - y[test]).norm() / y[test].norm()
    return m, float(err)


@torch.no_grad()
def frames(m, n):
    return np.stack([m.image(t[None]).numpy() for t in torch.linspace(0, 1, n)])
