"""The lurch added to a path, and how much of it a found path is said to follow."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("m3a_run", Path(__file__).parent / "run.py")
m3a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m3a)

ANGLES = np.arange(90) * 2 * np.pi / 90
PATH = np.c_[np.linspace(-10, 10, 90), np.zeros(90), np.linspace(0, 1, 90)]


@pytest.mark.parametrize("beam", [False, True])
@pytest.mark.parametrize("half", [2, 12])
def test_lurch_stays_on_the_line_and_comes_back(half, beam):
    new, at, bump, across = m3a.lurch(PATH, ANGLES, 5, half, beam)
    moved = new - PATH
    assert abs(moved[at, 0]) == pytest.approx(5) and not moved[:, 1:].any()
    assert (moved != 0).any(1).sum() == 2 * half - 1
    assert abs(new[:, 0]).max() <= 10 + 1e-9
    assert across < .05 if beam else across > .95
    assert np.allclose(moved[:, :2], 5 * bump)


def test_followed_counts_the_lurch_and_ignores_a_fixed_offset():
    new, _, bump, _ = m3a.lurch(PATH, ANGLES, 5, 5, False)
    assert m3a.followed(new + 2, new, bump, 5) == pytest.approx(1)
    assert m3a.followed(PATH, new, bump, 5) == pytest.approx(0)
    assert m3a.followed((PATH + new) / 2, new, bump, 5) == pytest.approx(.5)


def test_a_path_too_short_for_the_lurch_is_refused():
    with pytest.raises(SystemExit, match="too short"):
        m3a.lurch(PATH * .1, ANGLES, 5, 2, False)
