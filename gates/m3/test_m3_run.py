"""Checks on the measure of gate M3: python -m pytest gates/m3"""
import numpy as np
from run import match

T = np.linspace(0, 1, 90)


def path(x, y, dx, dy, turn):
    return np.c_[x + dx * T, y + dy * T, turn * T]


def carried(pose, x, y):
    """The same motion, given for another point of the part."""
    c, s = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    return pose + np.c_[c * x - s * y, s * x + c * y, 0 * T]


def test_right_motions_score_zero_in_any_order_for_any_point_of_the_part():
    truth = [path(-9, 0, 5, 14, 1), path(9, 0, 4, 13, -.5)]
    errors = match([carried(truth[1], 2, 1), carried(truth[0], -1, 2)], truth, [5, 5])
    assert max(max(e["rms"], e["worst"], e["turn_at_rim"]) for e in errors) < 1e-9
    assert np.allclose([e["offset"] for e in errors], 5 ** .5)


def test_errors_are_in_pixels_and_missed_parts_have_none():
    truth = [path(-9, 0, 5, 14, 0), path(9, 0, 4, 13, 0)]
    bump = np.c_[2 * (-1.) ** np.arange(90), 0 * T, 0 * T]
    turned = truth[1] + np.c_[0 * T, 0 * T, .1 * (-1.) ** np.arange(90)]
    first, second = match([truth[0] + bump], truth, [5, 5])
    assert second is None and np.allclose([first["rms"], first["worst"]], 2) and first["turn_at_rim"] < 1e-9
    assert np.isclose(match([turned], truth[1:], [5])[0]["turn_at_rim"], .5, rtol=.01)
    assert match([], truth, [5, 5]) == [None, None] and match([truth[0]], [], []) == []
