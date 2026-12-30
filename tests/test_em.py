"""Checks on the closed-form 3D fit, on made-up data: python -m pytest tests"""
import numpy as np
import torch

from motion import cone, data, em, search
from motion.geometry import CENTRE, SOURCE
from test_cone import scene, turn


def made_up(path, n=100):
    """A still and a moving cloud, their readings and start volumes."""
    rng = np.random.default_rng(0)
    places = np.r_[rng.normal(0, 4, (n * 3 // 5, 3)) - [12, 0, 0], rng.normal(0, 3, (n * 2 // 5, 3)) + [12, 0, 4]]
    moves, angles, time = np.repeat([0., 1.], [n * 3 // 5, n * 2 // 5]), np.radians(np.arange(0, 360, 4)), torch.linspace(0, 1, 90)
    truth = scene(places, moves, np.full(n, 1.5), path)
    with torch.no_grad():
        rays = truth.pictures(time, *turn(angles))
        parts = [scene(places[moves == k], 0., np.full((moves == k).sum(), 1.5), path) for k in (0, 1)]
        start = np.stack([[m.slice(time[:1], 0, i).numpy() for i in range(cone.ROWS)] for m in parts])
    return truth, rays, angles, start


def test_pulls_follow_the_slope_of_the_squared_error_and_stop_at_a_perfect_fit():
    path = np.c_[search.path(90, 4, 18, 0, .9), np.zeros(90)]
    m, rays, angles, _ = made_up(path)
    j = torch.arange(0, 90, 6)
    view = torch.linspace(0, 1, 90)[j], *(a[j] for a in turn(angles))
    with torch.no_grad():
        m.log_width[:] = np.log(1.)        # narrow enough for the cells that count
        rays = m.pictures(*view)
        still = em.pulls(m, *view, rays)
        assert max(float(a.abs().max()) for a in still[1:]) < .01 * float(still[0].max())
        rng = torch.Generator().manual_seed(0)
        m.xyz += .4 * torch.randn(m.xyz.shape, generator=rng)
        m.log_width += .1 * torch.randn(len(m.xyz), generator=rng)
        weight, misfit, pull, widen = em.pulls(m, *view, rays)
    (-((m.pictures(*view) - rays) ** 2).sum() / 2).backward()
    same = lambda a, b: float(torch.nn.functional.cosine_similarity(a.ravel(), b.ravel(), 0))
    area = m.log_width.detach().exp() ** 2
    assert same(pull.sum(0), m.xyz.grad * area[:, None]) > .99
    assert same((widen + 3 * misfit * area).sum(0), m.log_width.grad * area) > .99


def test_one_bright_cell_pulls_a_gaussian_to_the_nearest_point_of_its_ray():
    place, angle = np.array([24., 3., 15.]), 2.2
    m = scene([place], [0.], [1.2], np.zeros((2, 3)))
    view = torch.zeros(1), *turn(np.array([angle]))
    with torch.no_grad():
        rays = m.pictures(*view)
        row, column = np.unravel_index(int(rays[0].argmax()), rays[0].shape) + np.array([1, -1])  # outwards, where rays slant most
        rays = torch.zeros_like(rays)
        rays[0, row, column] = 1e7         # so bright that the other cells do not matter
        _, misfit, pull, _ = em.pulls(m, *view, rays)
    across, source = np.array([np.cos(angle), np.sin(angle), 0]), SOURCE * np.array([np.sin(angle), -np.cos(angle), 0])
    ray = (column - CENTRE) * across + np.array([0, 0, row - cone.MIDDLE]) - source
    ray /= np.linalg.norm(ray)
    nearest = source + (place - source) @ ray * ray
    assert np.allclose(place + (pull / misfit[..., None]).numpy()[0, 0], nearest, atol=.01)


def test_roughness_slopes_match_whole_slices():
    m, *_ = made_up(np.c_[search.path(90, 4, 18), np.zeros(90)])
    time, planes = torch.tensor([.3]), range(2, 40, 8)
    for axis in range(3):
        cuts = [m.slice(time, axis, i) for i in planes]
        rough = sum(((x[1:] - x[:-1]).abs().mean() + (x[:, 1:] - x[:, :-1]).abs().mean()) / len(planes) for x in cuts)
        place, _, width = torch.autograd.grad(rough, (m.xyz, m.raw_amp, m.log_width))
        got = em.slopes(m, time, axis, planes)
        assert (got[0] - place).norm() < .02 * place.norm() and (got[2] - width).norm() < .02 * width.norm()
        density = m.raw_amp.detach().clone()
        with torch.no_grad():              # raising every log density by .01
            m.raw_amp[:] = torch.log(torch.expm1(torch.nn.functional.softplus(density) * np.exp(.01)))
            more = sum(((x[1:] - x[:-1]).abs().mean() + (x[:, 1:] - x[:, :-1]).abs().mean()) / len(planes)
                       for x in (m.slice(time, axis, i) for i in planes))
            m.raw_amp[:] = density
        assert np.isclose(float(more - rough) / .01, float(got[1].sum()), rtol=.03)


def test_penalty_smooths_the_volume_at_little_cost_in_error():
    path, (train, _, final) = np.zeros((90, 3)), data.split(90)
    _, rays, angles, start = made_up(path)
    rays = (rays + .05 * rays.std() * torch.randn(rays.shape, generator=torch.Generator().manual_seed(0))).numpy()
    runs = [em.fit(rays, angles, train, final, start, path, k=400, passes=5, smooth=p) for p in (0, .02)]
    rough = []
    for m, _ in runs:
        cuts = [m.slice(torch.zeros(1), 0, i).detach() for i in range(4, 20, 3)]
        rough.append(sum((x[1:] - x[:-1]).abs().mean() + (x[:, 1:] - x[:, :-1]).abs().mean() for x in cuts) / sum(x.mean() for x in cuts))
    assert rough[1] < .96 * rough[0] and runs[1][1] < 1.2 * runs[0][1]


def test_fit_corrects_the_path_without_seeing_the_scoring_exposures():
    path = np.c_[search.path(90, 4, 18, 0, .9), np.linspace(1, -1, 90)]
    _, rays, angles, start = made_up(path)
    rays, (train, choose, final) = rays.numpy(), data.split(90)
    spoilt = rays.copy()
    spoilt[final] += 5
    short = np.c_[search.path(90, 2, 12), np.zeros(90)]
    runs = [em.fit(r, angles, np.r_[train, choose], final, start, short, k=400) for r in (rays, spoilt)]
    (m, err), (other, _) = runs
    assert all(torch.equal(p, q) for p, q in zip(m.parameters(), other.parameters()))
    off = lambda p, axes: np.linalg.norm(((p - p.mean(0)) - (path - path.mean(0)))[:, axes])
    found = m.path(torch.linspace(0, 1, 90)).detach().numpy()
    assert err < .1 and off(found, [0, 1]) < .5 * off(short, [0, 1]) and off(found, [2]) < .4 * off(short, [2])
