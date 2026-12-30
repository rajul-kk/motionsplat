"""Checks on the 3D Gaussians, on made-up data: python -m pytest tests"""
import numpy as np
import torch

from motion import cone, data, search
from motion.geometry import CENTRE, N, SOURCE

torch.set_num_threads(4)


def scene(places, moves, widths, path):
    """Scene with one Gaussian per place, each holding the same amount per unit of volume at its centre."""
    m = cone.Scene(np.full((2, cone.ROWS, N, N), 1e-4), path, len(places), 0)
    m.moves[:] = torch.tensor(moves)
    with torch.no_grad():
        m.xyz[:], m.log_width[:] = torch.tensor(places), torch.tensor(widths).log()
        m.raw_amp[:] = np.log(np.e - 1)
    return m


def turn(angles):
    return [torch.tensor(f(angles), dtype=torch.float32) for f in (np.cos, np.sin)]


def test_shadows_match_sums_along_each_ray_of_the_cone():
    """Blobs near the corners, where rays are steepest, against small steps from the source through each cell."""
    places, widths = np.array([[24., 3., 30.], [-5., -22., -5.]]), np.array([1.1, 1.4])
    angles, step = np.radians([0., 50., 130., 260.]), np.arange(-60, 60, .25)
    v, u = np.mgrid[:cone.ROWS, :N] - np.array([cone.MIDDLE, CENTRE])[:, None, None]
    want = []
    for t in angles:
        source = SOURCE * np.array([np.sin(t), -np.cos(t), 0])
        ray = u[..., None] * [np.cos(t), np.sin(t), 0] + v[..., None] * [0, 0, 1] - source
        ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        total = 0
        for place, width in zip(places, widths):
            nearest = ((place - source) * ray).sum(-1)
            off = ((place - source) ** 2).sum() - nearest ** 2
            along = np.exp(-(SOURCE + step - nearest[..., None]) ** 2 / (2 * width ** 2)).sum(-1) * .25
            total = total + np.exp(-off / (2 * width ** 2)) * along
        want.append(total)
    want = np.stack(want)
    with torch.no_grad():
        got = scene(places, [0., 0.], widths, np.zeros((4, 3))).pictures(torch.zeros(4), *turn(angles)).numpy()
    assert np.linalg.norm(got - want) < .01 * np.linalg.norm(want)
    assert np.allclose(got.sum((1, 2)), want.sum((1, 2)), rtol=.005)


def test_slices_cut_the_moved_gaussians():
    m = scene([[4., 0., 7.], [-9., 5., -3.]], [1., 0.], [1.2, 1.2], np.linspace([-6, 0, 0], [6, 0, 2], 90))
    z, y, x = np.mgrid[:cone.ROWS, :N, :N] - np.array([cone.MIDDLE, CENTRE, CENTRE])[:, None, None, None]
    blob = lambda a, b, c: np.exp(-((x - a) ** 2 + (y - b) ** 2 + (z - c) ** 2) / (2 * 1.2 ** 2))
    want = blob(10, 0, 9) + blob(-9, 5, -3)
    for axis, i in (0, 18), (1, 34), (2, 44):
        got = m.slice(torch.ones(1), axis, i).detach().numpy()
        assert np.allclose(got, want.take(i, axis), atol=1e-4) and got.max() > .1


def test_fit_corrects_the_path_without_seeing_the_scoring_exposures():
    angles, (train, choose, final) = np.radians(np.arange(0, 360, 4)), data.split(90)
    train, time = np.r_[train, choose], torch.linspace(0, 1, 90)
    path = np.c_[search.path(90, 4, 18, 0, .9), np.zeros(90)]
    rng = np.random.default_rng(0)
    ball = lambda n, r, centre: rng.normal(0, r, (n, 3)) + centre
    places, moves = np.r_[ball(60, 4, (-12, 0, 0)), ball(40, 3, (12, 0, 4))], np.r_[np.zeros(60), np.ones(40)]
    truth = scene(places, moves, np.full(100, 1.5), path)
    with torch.no_grad():
        rays = truth.pictures(time, *turn(angles)).numpy()
        parts = [scene(places[moves == k], 0., np.full((moves == k).sum(), 1.5), path) for k in (0, 1)]
        start = np.stack([[m.slice(time[:1], 0, i).numpy() for i in range(cone.ROWS)] for m in parts])
    spoilt = rays.copy()
    spoilt[final] += 5
    short = np.c_[search.path(90, 2, 12), np.zeros(90)]
    runs = [cone.fit(r, angles, train, final, start, short, k=400, steps=150) for r in (rays, spoilt)]
    (m, err), (other, _) = runs
    assert all(torch.equal(p, q) for p, q in zip(m.parameters(), other.parameters()))
    off = lambda p: np.linalg.norm((p - p.mean(0)) - (path - path.mean(0)))
    assert off(m.path(time).detach().numpy()) < .6 * off(short) and err < .1
