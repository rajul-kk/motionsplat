"""Checks on the rays, search and Gaussians, on made-up data: python -m pytest tests"""
import numpy as np
import torch

from motion import geometry, model, search


def phantom():
    disc = lambda x, y, r: (((geometry.X - x) ** 2 + (geometry.Y - y) ** 2) < r * r).astype("f4")
    return disc(-14, 0, 8), disc(12, 0, 5)


def scan(shift, n=90):
    angles, t = np.radians(np.arange(0, 360, 360 / n)), np.linspace(-.5, .5, n)
    still, part = phantom()
    y = geometry.projector(angles) @ still.ravel() + geometry.projector(angles, shift[0] * t, shift[1] * t) @ part.ravel()
    return (y + np.random.default_rng(0).normal(0, .1, len(y))).astype("f4").reshape(n, -1), angles


def test_gaussian_rays_match_the_pixel_projector():
    still, part = phantom()
    m = model.Scene(still, part, (0, 24), 60, 0)
    with torch.no_grad():
        m.log_width[:] = .6
    angles, t = np.radians([0., 50., 130., 260.]), torch.tensor([0., .3, .6, 1.])
    got = m.rays(t, *(torch.tensor(f(angles), dtype=torch.float32) for f in (np.cos, np.sin))).detach().numpy()
    want = np.stack([geometry.projector(angles[i:i + 1]) @ m.image(t[i:i + 1]).detach().numpy().ravel() for i in range(4)])
    assert np.linalg.norm(got - want) < .06 * np.linalg.norm(want)


def test_true_motion_beats_wrong_and_no_motion():
    rays, angles = scan((8, 24))
    err = {s: search.error(s, rays, angles) for s in [(8, 24), (-8, -24), (0, 0), (8, 0), (0, 24)]}
    assert min(err, key=err.get) == (8, 24) and err[8, 24] < .5 * err[0, 0]


def test_still_object_gains_nothing_from_motion():
    rays, angles = scan((0, 0))
    assert min(search.error(s, rays, angles) for s in [(16, 0), (0, 24), (-24, 8)]) > .5 * search.error((0, 0), rays, angles)
