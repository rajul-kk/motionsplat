"""3D Gaussians under a cone beam: many detector rows at once instead of one, and a path in space."""
import numpy as np
import torch
from torch.nn.functional import softplus

from .geometry import CENTRE, N, SOURCE
from .model import KNOTS, along

FIRST = 27                                 # in the detector rows before this one the object is wider than the detector
ROWS = 74 - FIRST                          # rows used, and volume height in pixels
MIDDLE = 73 / 2 - FIRST                    # where the beam's level plane crosses them
SHAPE, MIDDLES = (ROWS, N, N), (MIDDLE, CENTRE, CENTRE)


class Scene(torch.nn.Module):
    """Gaussians drawn from start volumes (still, moving), each indexed z, y, x; the moving ones share one path."""

    def __init__(self, start, start_path, k, seed):
        super().__init__()
        rng = np.random.default_rng(seed)
        mass = np.asarray(start, "f8").clip(0).ravel()
        moves, z, y, x = np.unravel_index(rng.choice(mass.size, k, p=mass / mass.sum()), (2, *SHAPE))
        p = lambda a: torch.nn.Parameter(torch.tensor(np.asarray(a), dtype=torch.float32))
        self.moves = torch.tensor(moves, dtype=torch.float32)
        self.xyz = p(np.c_[x - CENTRE, y - CENTRE, z - MIDDLE] + rng.uniform(-.5, .5, (k, 3)))
        self.raw_amp = p(np.full(k, np.log(np.expm1(mass.sum() / k / ((2 * np.pi) ** 1.5 * np.exp(-.3))))))
        self.log_width = p(np.full(k, -.1))
        self.start_path = torch.tensor(start_path, dtype=torch.float32)
        self.knots = p(np.zeros((KNOTS, 3)))  # correction to the start path

    def path(self, time):
        """Offset (x, y, z) of the moving part at times in [0, 1]."""
        return along(self.start_path, time) + along(self.knots, time)

    def at(self, time):
        return self.xyz + self.moves[None, :, None] * self.path(time)[:, None]

    def slice(self, time, axis, i):
        """Plane i of the volume across axis 0 (z), 1 (y) or 2 (x), at one time, a tensor of shape (1,)."""
        s, places = self.log_width.exp(), self.at(time)[0].flip(1)  # to z, y, x
        # the floor keeps products of three out of the tiny numbers a processor handles slowly
        g = lambda a, cells: torch.exp((-(cells[:, None] - MIDDLES[a] - places[:, a]) ** 2 / (2 * s * s)).clamp(min=-25))
        a, b = (d for d in range(3) if d != axis)
        weight = softplus(self.raw_amp) * g(axis, torch.tensor([i]))[0]
        return (g(a, torch.arange(SHAPE[a])) * weight) @ g(b, torch.arange(SHAPE[b])).T

    def pictures(self, time, cos, sin):
        """Detector readings (exposure, row from FIRST, column)."""
        (x, y, z), s = self.at(time).unbind(-1), self.log_width.exp()
        cos, sin = cos[:, None], sin[:, None]
        scale = SOURCE / (SOURCE - x * sin + y * cos)
        u, v = (x * cos + y * sin) * scale, z * scale  # where the shadow's centre lands, from the detector's middle
        near = torch.arange(-4, 5)
        column = (u + CENTRE).detach().round().long()[..., None, None] + near
        row = (v + MIDDLE).detach().round().long()[..., None, None] + near[:, None]
        u, v = u[..., None, None], v[..., None, None]
        du, dv = column - CENTRE - u, row - MIDDLE - v
        # squared distance from the Gaussian's centre to the cell's ray: slanted rays stretch the shadow outwards
        off = du ** 2 + dv ** 2 - (du * u + dv * v) ** 2 / (SOURCE ** 2 + u ** 2 + v ** 2)
        depth = (softplus(self.raw_amp) * s * (2 * np.pi) ** .5)[:, None, None]
        inside = (column >= 0) & (column < N) & (row >= 0) & (row < ROWS)
        w = depth * torch.exp(-off / (2 * (s * scale) ** 2)[..., None, None]) * inside
        cell = torch.arange(len(time))[:, None, None, None] * ROWS + row.clamp(0, ROWS - 1)
        cell = cell * N + column.clamp(0, N - 1)
        return torch.zeros(len(time) * ROWS * N).index_add(0, cell.ravel(), w.ravel()).view(-1, ROWS, N)
