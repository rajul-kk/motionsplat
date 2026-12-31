"""Checks on the search for several parts, on simulated scans: python -m pytest tests"""
import numpy as np

from motion import data, geometry, parts, sim

ANGLES = np.radians(np.arange(0, 360, 4))
FIT, CHOOSE, _ = data.split(90)


def scan(*tracks):
    """A wall, and a box with a hole on each track (x, y, turn) of 90 exposures."""
    shapes = [sim.Shape(0, False, 0, 0, 30, 30, 0, .036), sim.Shape(0, False, 0, 0, 28, 28, 0, -.036)]
    for i, _ in enumerate(tracks, 1):
        shapes += [sim.Shape(i, True, 0, 0, 5, 4, 0, .036), sim.Shape(i, False, 2, 0, 1.5, 1.5, 0, -.036)]
    poses = np.stack([np.zeros((90, 3)), *tracks])
    return sim.noisy(sim.readings(shapes, poses, ANGLES), np.random.default_rng(0)), shapes, poses


def track(x, y, dx, dy, turn=0, unevenness=0):
    done = sim.progress(np.linspace(0, 1, 90), .08, .92, unevenness)
    return np.c_[x + done * dx, y + done * dy, turn * done]


def misses(part, truth):
    """Worst distance and turn (radians) from the truth over the middle 80%, for the point it follows best."""
    pose, truth = part.poses(90)[9:-9], truth[9:-9]
    c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    carry = np.stack([np.stack([c, -s], 1), np.stack([s, c], 1)], 1).reshape(-1, 2)
    gap = (truth - pose)[:, :2].ravel()
    point = np.linalg.lstsq(carry, gap, rcond=None)[0]
    turn = truth[:, 2] - pose[:, 2]
    return np.linalg.norm((carry @ point - gap).reshape(-1, 2), axis=1).max(), abs(turn - turn.mean()).max()


def test_projector_carries_and_turns_a_part_like_the_simulator():
    rays, shapes, poses = scan(track(-9, 4, 14, -6, 1.2))
    for size, blur in (1, .06), (2, .12):
        n = geometry.N // size
        picture = sim.image([s for s in shapes if s.part], 0 * poses, 0).reshape(n, size, n, size).mean((1, 3))
        got = (parts.projector(ANGLES, poses[1], size=size) @ picture.ravel()).reshape(90, n)
        want = sim.readings([s for s in shapes if s.part], poses, ANGLES, bend=0).reshape(90, n, size).mean(2)
        assert np.linalg.norm(got - want) < blur * np.linalg.norm(want)
    about = np.array([3., -2.])
    moved = np.c_[poses[1][:, :2] + about, 0 * ANGLES]
    a, b = parts.projector(ANGLES, moved, about), geometry.projector(ANGLES, *poses[1][:, :2].T)
    assert abs(a - b).max() < 1e-5


def test_numbers_give_the_path_they_say():
    line = np.r_[np.linspace(-10, 10, parts.KNOTS), 20 * np.pi / 2, np.linspace(0, 4, parts.KNOTS)]
    got = parts.line(90, line, (1, 2), 4)
    assert np.allclose(got, np.c_[np.full(90, 1), np.linspace(-8, 12, 90), np.linspace(0, 1, 90)])


def test_hidden_directions_do_not_reach_the_images():
    rng = np.random.default_rng(0)
    a, x = parts.csr_matrix(rng.uniform(0, 1, (60, 5))), rng.uniform(1, 2, 5)
    hidden = np.linalg.qr(rng.normal(size=(60, 3)))[0]
    y = a @ x + hidden @ [5, -9, 7]
    assert np.allclose(parts.solve(a, y, 3000, 0, hidden=hidden), x, atol=1e-3)
    assert not np.allclose(parts.solve(a, y, 3000, 0), x, atol=.1)


def test_rough_search_finds_both_moves_of_a_scene():
    rays, angles, _, poses = sim.scan(32, parts=2)
    found = parts.rough(rays, angles, FIT, CHOOSE, most=2)
    want = sorted((q[-1] - q[0])[:2].tolist() for q in poses[1:])
    assert np.linalg.norm(np.subtract(found, want), axis=1).max() < 6


def test_refining_settles_speed_direction_and_turn():
    truth = track(-6, 8, 12, -16, 1., .5)
    rays, *_ = scan(truth)
    begin = parts.pieces(rays, ANGLES, FIT, [], [(8, -18)])
    found, images, err = parts.refine(rays, ANGLES, FIT, CHOOSE, begin)
    miss, turn = misses(found[0], truth)
    assert len(found) == 1 and miss < .8 < misses(begin[0], truth)[0] and turn < .04 and err < .04
    assert images.shape == (2, geometry.N, geometry.N) and images[0].sum() > 0 < images[1].sum()


def test_turn_restarts_free_a_turn_that_got_stuck():
    truth = track(-6, 8, 12, -16, 1.5)
    rays, *_ = scan(truth)
    begin = parts.pieces(rays, ANGLES, FIT, [], [(12, -16)])
    found, _, err = parts.try_turns(rays, ANGLES, FIT, CHOOSE, begin)
    miss, turn = misses(found[0], truth)
    assert miss < .5 and turn < .2 and err < .035


def test_search_tells_apart_parts_that_move_alike_and_never_sees_the_scoring_exposures():
    truth = [track(-14, -8, 2, 14, .5), track(12, -9, 0, 12, -.5)]
    fit, choose, final = data.split(45)
    rays = scan(*truth)[0][::2]            # every other exposure, to be quicker
    rays[final] = 1e3
    found = parts.search(rays, ANGLES[::2], fit, choose, reach=16)
    assert len(found) == 2
    for part, want in zip(sorted(found, key=lambda p: p.about[0]), truth):
        assert misses(part, want)[0] < 1


def test_still_object_has_no_moving_parts():
    assert parts.search(scan(track(5, 3, 0, 0))[0], ANGLES, FIT, CHOOSE, reach=16) == []


def test_specks_of_noise_do_not_become_dozens_of_parts():
    rng = np.random.default_rng(21)
    rays = sim.noisy(sim.readings(*sim.scene(rng, parts=0), ANGLES), rng)
    assert 0 < len(parts.pieces(rays, ANGLES, FIT, [], [(30, 2)])) <= 6


def test_a_part_that_adds_nothing_is_dropped():
    truth = track(-6, 8, 12, -16)
    rays, *_ = scan(truth)
    real, = parts.pieces(rays, ANGLES, FIT, [], [(12, -16)])
    idle = real._replace(pixels=real.pixels - 20, about=real.about - [20, 0])
    both, _, err = parts.refine(rays, ANGLES, FIT, CHOOSE, [real, idle])
    kept, _ = parts.prune(rays, ANGLES, FIT, CHOOSE, both, err, .9)
    assert len(kept) == 1 and misses(kept[0], truth)[0] < .8


def test_search_stops_when_a_new_part_does_not_help(monkeypatch):
    rays, *_ = scan(track(5, 3, 0, 0))
    idle = parts.Part(np.arange(2000, 2030), np.array([-6., -5.]), np.zeros(2 * parts.KNOTS + 1))
    found = iter([[idle]])                 # asking for a second round fails
    monkeypatch.setattr(parts, "rough", lambda *_, **__: [])
    monkeypatch.setattr(parts, "pieces", lambda *_: next(found))
    assert parts.search(rays, ANGLES, FIT, CHOOSE) == []


def test_near_ties_are_kept_once_and_at_most_three():
    assert parts.near_best([(1.2, "d"), (1.05, "b"), (1, "a"), (1.05, "b")]) == [(1, "a"), (1.05, "b")]
    assert len(parts.near_best([(1, i) for i in range(5)])) == 3
