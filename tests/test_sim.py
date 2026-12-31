"""Checks on the simulated scans: ray lengths, conventions, flaws, and scenes that could really happen."""
import numpy as np
import pytest

from motion import data, search, sim
from motion.geometry import CENTRE, N, SOURCE, projector

ANGLES = np.radians(np.arange(0, 360, 4))


def test_readings_match_small_steps_along_each_ray():
    """A turned box with a hole and an ellipse, on parts that shift and turn, against sums from the source outwards."""
    shapes = [sim.Shape(1, True, 2, -1, 6, 3, .4, .03), sim.Shape(1, False, 3, -1, 1.5, 1, .9, -.03),
              sim.Shape(2, False, -4, 2, 7, 4, 1., .02)]
    angles = np.radians([0, 50, 130, 260])
    poses = np.array([[[0, 0, 0]] * 4, [[9, 4, 0], [10, 5, .5], [11, 6, 1], [12, 7, 1.5]],
                      [[-9, 3, 0], [-8, 1, -.3], [-7, -1, -.6], [-6, -3, -.9]]], float)
    step, cell = np.arange(-40, 40, .02), np.arange(N) - CENTRE
    want = np.zeros((4, N))
    for i, t in enumerate(angles):
        source = SOURCE * np.array([np.sin(t), -np.cos(t)])
        ray = cell[:, None] * [np.cos(t), np.sin(t)] - source
        points = source + (SOURCE + step)[:, None, None] * ray / np.linalg.norm(ray, axis=1, keepdims=True)
        for part, box, x, y, a, b, turn, density in shapes:
            px, py, pose_turn = poses[part, i]
            z = (points[..., 0] - px + 1j * (points[..., 1] - py)) * np.exp(-1j * pose_turn)
            z = (z - x - 1j * y) * np.exp(-1j * turn)
            inside = (abs(z.real) < a) & (abs(z.imag) < b) if box else (z.real / a) ** 2 + (z.imag / b) ** 2 < 1
            want[i] += density * .02 * inside.sum(0)
    assert np.allclose(sim.readings(shapes, poses, angles, sub=1, bend=0), want, atol=.0025)
    bent = sim.readings(shapes, poses, angles, sub=1)
    assert np.allclose(bent, want - sim.BEND * want ** 2, atol=.0025) and (want - bent).max() > .005


def test_cells_average_light_not_readings():
    """A wall edge that covers half of a cell lets through half the light."""
    wall = [sim.Shape(0, True, 20, 0, 20, 20, 0, .1)]
    y = sim.readings(wall, np.zeros((1, 1, 3)), np.zeros(1), sub=200, bend=0)[0]
    light = np.exp(-y[N // 2:N // 2 + 2])
    assert np.allclose(sim.readings(wall, np.zeros((1, 1, 3)), np.zeros(1), sub=1, bend=0)[0, 40], 4, atol=.01)
    half = sim.readings([wall[0]._replace(x=20.5)], np.zeros((1, 1, 3)), np.zeros(1), sub=200, bend=0)[0, N // 2]
    assert light[0] < .05 and half == pytest.approx(-np.log(.5), abs=.05)


def test_picture_casts_the_readings():
    """The picture, through the fits' own projector, gives the readings up to pixel blur."""
    rng = np.random.default_rng(3)
    shapes, poses = sim.scene(rng)
    for i in (0, 50, 89):
        got = projector(ANGLES[i:i + 1]) @ sim.image(shapes, poses, i).ravel()
        want = sim.readings(shapes, poses, ANGLES, bend=0)[i]
        assert np.linalg.norm(got - want) < .06 * np.linalg.norm(want)
        assert got.sum() == pytest.approx(want.sum(), rel=.01)


def test_the_search_agrees_on_which_way_parts_move():
    x, y, rest, end = truth = (10, 26, .1, .9)
    body = [sim.Shape(0, False, -14, 0, 8, 8, 0, .036), sim.Shape(1, True, 0, 0, 5, 4, .3, .036)]
    poses = np.zeros((2, 90, 3))
    poses[1, :, :2] = search.path(90, *truth) + [10, 0]
    rays = sim.noisy(sim.readings(body, poses, ANGLES), np.random.default_rng(0))
    err = {m: search.error((*m, rest, end), rays, ANGLES, *data.split(90)[:2])
           for m in [(x, y), (-x, -y), (-x, y), (x, -y), (y, x), (0, 0)]}
    assert min(err, key=err.get) == (x, y) and err[x, y] < .5 * sorted(err.values())[1]


def test_noise_has_the_measured_size_and_kinds():
    y = np.tile(np.linspace(0, 1.2, N), (4000, 1))
    e = sim.noisy(y, np.random.default_rng(0)) - y
    cell, flicker = e.mean(0), e.mean(1)
    own = e - cell - flicker[:, None] + e.mean()
    assert np.allclose(own.std(0), sim.PHOTONS * np.exp(sim.GROWTH * y[0]), rtol=.06)
    assert cell.std() == pytest.approx(sim.CELL, rel=.3)
    assert flicker.std() == pytest.approx((sim.FLICKER ** 2 + (own ** 2).mean() / N) ** .5, rel=.1)


@pytest.mark.parametrize("kind", [{}, dict(parts=1, turning=False, uneven=False), dict(parts=3), dict(bent=True)])
def test_scenes_never_touch_and_move_as_asked(kind):
    parts, turning, uneven = kind.get("parts", 2), kind.get("turning", True), kind.get("uneven", True)
    for seed in range(5):
        shapes, poses = sim.scene(np.random.default_rng(seed), **kind)
        assert poses.shape == (parts + 1, 90, 3) and not poses[0].any()
        assert {s.part for s in shapes} == set(range(parts + 1))
        # anything overlapping would be denser than the densest material, any stray hole less than nothing
        for i in range(0, 90, 8):
            x = sim.image(shapes, poses, i)
            assert x.min() > -1e-9 and x.max() <= max(s.density for s in shapes) + 1e-9
            masses = [s.density * s.a * s.b * (4 if s.box else np.pi) for s in shapes]
            assert x.sum() == pytest.approx(sum(masses), rel=.02)
        move, turn = np.diff(poses[1:, :, :2], axis=1), np.ptp(poses[1:, :, 2], axis=1)
        speed = np.linalg.norm(move, axis=2)
        assert (np.linalg.norm(move.sum(1), axis=1) > 12).all() and (turn > .3).all() == turning
        steady = [np.ptp(v[15:-15]) < 1e-9 for v in speed]
        assert not any(steady) if uneven else all(steady)
        middle = poses[1:, :, :2] - poses[1:, :1, :2]
        x, y = (move.sum(1) / np.linalg.norm(move.sum(1), axis=1)[:, None]).T[:, :, None]
        bow = abs(middle[..., 1] * x - middle[..., 0] * y).max(1) / np.linalg.norm(move.sum(1), axis=1)
        assert (bow > .09).all() if kind.get("bent") else (bow < 1e-9).all()


def test_a_seed_always_gives_the_same_scan():
    a, b, c = sim.scan(5), sim.scan(5), sim.scan(6)
    assert a[0].shape == (90, N) and a[0].dtype == np.float32
    assert np.array_equal(a[0], b[0]) and not np.array_equal(a[0], c[0])
