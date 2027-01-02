"""EM-style fit of the 3D Gaussians, in closed-form steps: every ray pulls each Gaussian it crosses towards itself."""
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import softplus

from . import cone
from .geometry import CENTRE, N, SOURCE
from .model import KNOTS, along

NEAR = torch.arange(-3, 4)                 # cells of a shadow that count, from its middle


def pulls(m, time, cos, sin, y):
    """Sums over each shadow (exposure, Gaussian): its weight, the misfit it covers, the pull towards the rays (x, y, z)
    and the change in squared width the misfit asks for."""
    (x, y_, z), s = m.at(time).unbind(-1), m.log_width.exp()
    cos, sin = cos[:, None], sin[:, None]
    scale = SOURCE / (SOURCE - x * sin + y_ * cos)
    u, v = (x * cos + y_ * sin) * scale, z * scale
    column, row = ((p + mid).round().long()[..., None] + NEAR for p, mid in ((u, CENTRE), (v, cone.MIDDLE)))
    du, dv = (column - CENTRE - u[..., None])[..., None, :], (row - cone.MIDDLE - v[..., None])[..., None]
    slant = (du * u[..., None, None] + dv * v[..., None, None]) / (SOURCE ** 2 + u ** 2 + v ** 2)[..., None, None]
    off = du ** 2 + dv ** 2 - slant ** 2 * (SOURCE ** 2 + u ** 2 + v ** 2)[..., None, None]
    inside = ((column >= 0) & (column < N))[..., None, :] & ((row >= 0) & (row < cone.ROWS))[..., None]
    w = torch.exp(-off / (2 * (s * scale) ** 2)[..., None, None]) * inside
    w *= (softplus(m.raw_amp) * s * (2 * np.pi) ** .5)[:, None, None]
    cell = torch.arange(len(time))[:, None, None, None] * cone.ROWS + row.clamp(0, cone.ROWS - 1)[..., None]
    cell = cell * N + column.clamp(0, N - 1)[..., None, :]
    got = torch.zeros(y.numel()).index_add_(0, cell.ravel(), w.ravel())
    add = lambda a: a.sum((2, 3))
    weight = add(w * got[cell])
    w *= (y.ravel() - got)[cell]
    misfit, lean = add(w), add(w * slant)
    # from the Gaussian's centre to the nearest point of each ray: along the detector, towards it, and up
    a, b, d = (add(w * du) - lean * u) / scale, (add(w * dv) - lean * v) / scale, -lean * SOURCE / scale
    pull = torch.stack([a * cos - d * sin, a * sin + d * cos, b], -1)
    return weight, misfit, pull, add(w * off) / scale ** 2 - 2 * s * s * misfit


def slopes(m, time, axis, planes):
    """Mean roughness of planes across one axis, as slopes: over places, log density and log width."""
    with torch.enable_grad():
        places, s = m.at(time)[0], m.log_width.exp()
        depth, rough = places[:, 2 - axis].detach() + cone.MIDDLES[axis], 0
        for i in planes:
            near = (depth - i).abs() < 4 * s.detach()  # a plane crosses few Gaussians, and summing them all is slow
            part = SimpleNamespace(log_width=m.log_width[near], raw_amp=m.raw_amp[near], at=lambda _: places[near][None])
            x = cone.Scene.slice(part, time, axis, i)
            rough = rough + ((x[1:] - x[:-1]).abs().mean() + (x[:, 1:] - x[:, :-1]).abs().mean()) / len(planes)
        place, amp, width = torch.autograd.grad(rough, (m.xyz, m.raw_amp, m.log_width))
    density = softplus(m.raw_amp)
    return place, amp * density / -torch.expm1(-density), width


@torch.no_grad()
def fit(rays, angles, train, test, start, start_path, k=40000, passes=12, groups=16, keep=.9, smooth=.004, seed=0):
    """Fit the scene to rays (exposure, row from FIRST, column); returns it with its error on the test exposures."""
    rng, n = np.random.default_rng(seed + 1), len(angles)
    y, t = torch.tensor(rays), torch.linspace(0, 1, n)
    cos, sin = (torch.tensor(f(angles), dtype=torch.float32) for f in (np.cos, np.sin))
    m, train = cone.Scene(start, start_path, k, seed), np.sort(train)
    s, mass = m.log_width.exp(), softplus(m.raw_amp) * m.log_width.exp() ** 3
    bend = along(torch.eye(KNOTS), t)      # how far each knot moves the path at each exposure
    curve = bend[train].T @ bend[train] / len(train)
    price = smooth * float(y[train].var()) * y[0].numel() / 2 / (float(np.clip(start, 0, None).sum()) / np.prod(cone.SHAPE))
    speed = [torch.zeros_like(p) for p in (m.xyz, s, mass, m.knots)]
    for i in range(passes * groups):
        if i % groups == 0:
            order = rng.permutation(groups)
        j = torch.tensor(train[order[i % groups]::groups])
        weight, misfit, pull, widen = pulls(m, t[j], cos[j], sin[j], y[j])
        axis = int(rng.integers(3))
        place, amp, width = (price * len(j) * g for g in slopes(
            m, t[rng.integers(n)][None], axis, range(rng.integers(8), cone.SHAPE[axis], 8)))
        seen = weight.sum(0).clamp(min=1e-6)
        total = (seen + misfit.sum(0) - amp).clamp(min=.2 * seen)
        step = (pull.sum(0) - (s * s)[:, None] * place) / total[:, None]
        step *= (.5 / step.norm(dim=1).clamp(min=.5))[:, None]
        wide = (s * s + ((widen.sum(0) - s * s * (width - 3 * amp)) / total - (step ** 2).sum(1)) / 3).clamp(min=.16)
        turn = bend[j].T @ (pull * m.moves[:, None]).sum(1)
        hold = (weight.sum(0) * m.moves).sum().clamp(min=1e-6)
        steps = step, (wide.sqrt() / s).clamp(.8, 1.25).log(), (total / seen).clamp(max=5).log(), torch.linalg.solve(curve, turn) / hold
        speed = [keep * old + new for old, new in zip(speed, steps)]
        rate = .525 + .475 * np.cos(np.pi * i / (passes * groups))  # 1 down to .05
        m.xyz += rate * speed[0]
        m.knots += rate * speed[3]
        s = (s * (rate * speed[1]).clamp(-.3, .3).exp()).clamp(.4, 4)
        mass = mass * (rate * speed[2]).clamp(-1, 1).exp()
        m.log_width[:], m.raw_amp[:] = s.log(), torch.log(torch.expm1((mass / s ** 3).clamp(min=1e-9)))
    got = torch.cat([m.pictures(t[j], cos[j], sin[j]) for j in torch.tensor(test).split(6)])
    return m, float((got - y[test]).norm() / y[test].norm())
