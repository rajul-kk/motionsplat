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


def test_both_projectors_match_sums_along_each_ray():
    """Blobs near the edge, where shadows differ most in size, against small steps from the source through each cell."""
    x, y, width, angles = np.array([24., -5.]), np.array([3., -22.]), 1.3, np.radians([0., 50., 130., 260.])
    blobs = lambda px, py: np.exp(-((px[..., None] - x) ** 2 + (py[..., None] - y) ** 2) / (2 * width ** 2)).sum(-1)
    cell, step = np.arange(geometry.N) - geometry.CENTRE, np.arange(-60, 60, .25)
    want = []
    for t in angles:
        source = geometry.SOURCE * np.array([np.sin(t), -np.cos(t)])
        ray = cell[:, None] * np.array([np.cos(t), np.sin(t)]) - source
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        along = source + (geometry.SOURCE + step)[:, None, None] * ray
        want.append(blobs(along[..., 0], along[..., 1]).sum(0) * .25)
    want = np.stack(want)

    pixels = geometry.projector(angles) @ blobs(geometry.X, geometry.Y).ravel()
    m = model.Scene(np.ones((geometry.N,) * 2), np.zeros((geometry.N,) * 2), (0, 0), 2, 0)
    with torch.no_grad():
        m.xy[:], m.log_width[:] = torch.tensor(np.c_[x, y]), np.log(width)
        m.raw_amp[:] = np.log(np.e - 1)
    gaussians = m.rays(torch.zeros(4), *(torch.tensor(f(angles), dtype=torch.float32) for f in (np.cos, np.sin)))
    for got, blur in (pixels.reshape(4, -1), .06), (gaussians.detach().numpy(), .005):
        assert np.linalg.norm(got - want) < blur * np.linalg.norm(want)
        assert np.allclose(got.sum(1), want.sum(1), rtol=.005)


def test_true_motion_beats_wrong_and_no_motion():
    rays, angles = scan((8, 24))
    err = {s: search.error(s, rays, angles) for s in [(8, 24), (-8, -24), (0, 0), (8, 0), (0, 24)]}
    assert min(err, key=err.get) == (8, 24) and err[8, 24] < .5 * err[0, 0]


def test_still_object_gains_nothing_from_motion():
    rays, angles = scan((0, 0))
    assert min(search.error(s, rays, angles) for s in [(16, 0), (0, 24), (-24, 8)]) > .5 * search.error((0, 0), rays, angles)
