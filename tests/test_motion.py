"""Checks on loading, rays, search, Gaussians and scores, on made-up data: python -m pytest tests"""
import h5py
import numpy as np
import pytest
import scipy.io
import torch

from motion import data, geometry, model, rival, score, search

torch.set_num_threads(4)  # more is slower for arrays this small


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
    m = model.Scene(np.ones((geometry.N,) * 2), np.zeros((geometry.N,) * 2), np.zeros((4, 2)), 2, 0)
    with torch.no_grad():
        m.xy[:], m.log_width[:] = torch.tensor(np.c_[x, y]), np.log(width)
        m.raw_amp[:] = np.log(np.e - 1)
    gaussians = m.rays(torch.zeros(4), *(torch.tensor(f(angles), dtype=torch.float32) for f in (np.cos, np.sin)))
    for got, blur in (pixels.reshape(4, -1), .06), (gaussians.detach().numpy(), .005):
        assert np.linalg.norm(got - want) < blur * np.linalg.norm(want)
        assert np.allclose(got.sum(1), want.sum(1), rtol=.005)


def test_gaussians_start_on_the_path_the_search_found():
    want = search.path(90, 6, 30, .1, .84)
    got = model.Scene(*phantom(), want, 50, 0).path(torch.linspace(0, 1, 90)).detach().numpy()
    assert np.allclose(got, want, atol=1e-3)


def test_true_motion_beats_wrong_and_no_motion():
    rays, angles = scan((8, 24))
    err = {s: search.error(s, rays, angles, *data.split(90)[:2]) for s in [(8, 24), (-8, -24), (0, 0), (8, 0), (0, 24)]}
    assert min(err, key=err.get) == (8, 24) and err[8, 24] < .5 * err[0, 0]


def test_search_finds_when_the_part_starts_and_stops():
    truth, (still, part), angles = (6, 30, .1, .9), phantom(), np.radians(np.arange(0, 360, 4))
    path = search.path(90, *truth)
    best = lambda moves: min((np.linalg.norm(search.path(90, *m) - path), m) for m in moves)
    assert np.allclose(search.start_and_stop(best, 8, 40)[1], truth, atol=(1, 1, .012, .012))
    rays = geometry.projector(angles) @ still.ravel() + geometry.projector(angles, *path.T) @ part.ravel()
    err = [search.error(m, rays.astype("f4").reshape(90, -1), angles, *data.split(90)[:2]) for m in (truth, (6, 30))]
    assert err[0] < .5 * err[1]


def test_pixel_frames_cast_the_shadows_the_search_fitted():
    angles, (still, part) = np.radians(np.arange(0, 360, 20)), phantom()
    t = np.linspace(-.5, .5, len(angles))
    want = geometry.projector(angles) @ still.ravel() + geometry.projector(angles, 9 * t, 21 * t) @ part.ravel()
    images = search.frames((9, 21), still, part, len(angles))
    got = np.concatenate([geometry.projector(angles[i:i + 1]) @ x.ravel() for i, x in enumerate(images)])
    assert np.linalg.norm(got - want) < .03 * np.linalg.norm(want)


def test_still_object_gains_nothing_from_motion():
    rays, angles = scan((0, 0))
    still = search.error((0, 0), rays, angles, *data.split(90)[:2])
    assert min(search.error(s, rays, angles, *data.split(90)[:2]) for s in [(16, 0), (0, 24), (-24, 8)]) > .5 * still


def test_loading_undoes_the_scanner_orientation_and_brightness(tmp_path, monkeypatch):
    """A lopsided object scanned backwards, turned, mirrored and three times brighter, as one row of a 3D file."""
    monkeypatch.setattr(data, "DIR", tmp_path)
    still, part = phantom()
    image, degrees = still + 2 * np.roll(part, 9, 0), np.arange(360.)
    rays = 3 * (geometry.projector(np.pi / 2 - np.radians(degrees)) @ image[:, ::-1].ravel()).reshape(360, -1)
    scipy.io.savemat(tmp_path / "gt.mat", {"objStatic": np.kron(image, np.ones((8, 8))),
                                           "rowShiftInterp": 8 * degrees[None]})
    volume = np.zeros((74, *rays.shape))
    volume[30] = rays
    scipy.io.savemat(tmp_path / "stempo_static_3d_b32.mat",
                     {"CtData": {"sinogram": volume.T, "parameters": {"angles": degrees}}})
    with h5py.File(tmp_path / "stempo_cont360_3d_b32.mat", "w") as f:
        f["CtData/sinogram"], f["CtData/parameters/angles"] = volume, degrees[:, None]

    got, angles, frames = data.load("static", 30)
    assert got.shape == (90, geometry.N) and frames.shape == (90, geometry.N, geometry.N)
    assert np.allclose(got, rays[::4]) and np.allclose(frames.max(), 3 * image.max())
    assert np.allclose(geometry.projector(angles) @ frames[0].ravel(), got.ravel(), atol=1e-3 * got.max())
    for a, b in zip(data.moving_scan("cont360", 30), data.still_scan(30)):
        assert np.allclose(a, b)
    assert np.allclose(data.motor_path(), -degrees[::4])


def test_scores_match_known_errors():
    ref = np.stack([phantom()[0]] * 3)
    assert score.score(ref + .1, ref)["psnr"] == pytest.approx(20, abs=1e-3)
    assert score.score(ref + 1e-4, ref)["ssim"] == pytest.approx(1, abs=1e-3) and score.score(1 - ref, ref)["ssim"] < .5

    motor = np.linspace(0, 50, 90)
    path = np.c_[np.full(90, 7.), motor - 3]
    assert score.path_error(path, motor) == pytest.approx(dict(middle=0, whole=0), abs=1e-9)
    path[-1, 1] += 9
    assert score.path_error(path, motor) == pytest.approx(dict(middle=0, whole=9 * (89 / 90 ** 2) ** .5), abs=1e-9)


def test_scoring_exposures_reach_neither_the_fit_nor_the_choice():
    groups = data.split(90)
    assert sorted(np.concatenate(groups)) == list(range(90)) and [len(g) for g in groups] == [70, 10, 10]

    rays, angles = scan((8, 24))
    spoilt = rays.copy()
    spoilt[groups[2]] = 1e3
    train = np.r_[groups[0], groups[1]]
    clean, dirty = ([search.error((8, 24), r, angles, *groups[:2]),
                     *search.fit_motion((8, 24), r, angles, train, groups[2], 5)[1:],
                     model.frames(model.fit(r, angles, train, groups[2], *phantom(), search.path(90, 8, 24), k=50,
                                            steps=3)[0], 2)]
                    for r in (rays, spoilt))
    assert all(np.array_equal(a, b) for a, b in zip(clean, dirty))


def test_rival_penalties_are_zero_only_for_the_true_motion_and_flat_fields():
    points = torch.rand(500, 3)
    image = lambda p: torch.sin(3 * (p[:, 0] - .5 * p[:, 2])) + torch.cos(2 * (p[:, 1] + .8 * p[:, 2]))
    moving = lambda x, y: lambda p: torch.tensor([[x, y]]).expand(len(p), 2)
    flow = lambda y: rival.penalties(image, moving(.5, y), points, smooth=False)[0]
    assert flow(-.8) < 1e-5 < .1 < flow(.8)
    ramp = lambda p: p @ torch.tensor([[3., 0.], [4., 2.], [9., 9.]])
    assert [float(x) for x in rival.penalties(lambda p: ramp(p)[:, :1], ramp, points)[1:]] == pytest.approx([5, 7])


def test_flow_weight_is_raised_only_by_a_lasting_rise():
    settled = [*np.linspace(0, 2, 100), *np.linspace(2, 1, 200)]
    noisy = settled + [1.05, .95] * 100
    assert not any(rival.rising(noisy[:k]) for k in range(1, len(noisy)))
    assert rival.rising(noisy + [1.3] * 50)


def test_rival_learns_shape_and_brightness_from_rays():
    rays, angles = scan((0, 0), 15)
    truth = sum(phantom())
    frames, checks, *_ = rival.fit(rays, angles, lambda x: ((x - truth) ** 2).mean(), epochs=16, points=300, every=8)
    assert len(checks) == 2 and checks[1] < checks[0] < .8 * (truth ** 2).mean()
    assert frames.sum((1, 2)) == pytest.approx(truth.sum(), rel=.3)
