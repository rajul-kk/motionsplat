"""One simulated scan through the search for several parts: python gates/m3/run.py SEED [--parts 2] [--noise 0]

Every part moves in a straight line, at a changing speed, while it turns. '--noise 1' and up keep the scene and redraw
its noise.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).parents[2]))
from motion import data, parts, sim  # noqa: E402

MIDDLE = slice(9, -9)                      # the middle 80% of 90 exposures


def path_error(found, truth, radius):
    """Distances in pixels, from the true path to the point of the found part that follows it best.

    That point may lie anywhere, since the found motion does not say which point of the part is its middle.
    """
    found, truth = found[MIDDLE], truth[MIDDLE]
    c, s = np.cos(found[:, 2]), np.sin(found[:, 2])
    carry = np.stack([c, -s, s, c], 1).reshape(-1, 2)
    gap = (truth - found)[:, :2].ravel()
    point = np.linalg.lstsq(carry, gap, rcond=None)[0]
    off = np.linalg.norm((carry @ point - gap).reshape(-1, 2), axis=1)
    turn = truth[:, 2] - found[:, 2]
    turn = turn - turn.mean()
    return dict(rms=float((off ** 2).mean() ** .5), worst=float(off.max()), offset=float(np.hypot(*point)),
                turn_at_rim=float(radius * (2 - 2 * np.cos(turn)).mean() ** .5))


def match(found, truth, radii):
    """The errors of every true part against its own found part; None for a part that was missed."""
    table = [[path_error(f, t, r) for f in found] for t, r in zip(truth, radii)]
    result = [None] * len(truth)
    if found and len(truth):
        for i, j in zip(*linear_sum_assignment([[e["rms"] + e["offset"] for e in row] for row in table])):
            result[i] = table[i][j]
    return result


def run(seed, count, noise=0):
    rng, start = np.random.default_rng(seed), time.time()
    shapes, poses = sim.scene(rng, parts=count)
    angles = np.arange(90) * 2 * np.pi / 90
    rays = sim.noisy(sim.readings(shapes, poses, angles), np.random.default_rng([seed, noise]) if noise else rng)
    fit, choose, final = data.split(90)
    found = parts.search(rays, angles, fit, choose)
    found, _, unseen = parts.refine(rays, angles, np.r_[fit, choose], final, found)
    radii = [max(np.hypot(s.a, s.b) if s.box else max(s.a, s.b) for s in shapes if s.part == i and s.density > 0)
             for i in range(1, count + 1)]
    return dict(seed=seed, parts=count, noise=noise, found=len(found), unseen_error=unseen,
                errors=match([p.poses(90) for p in found], list(poses[1:]), radii),
                numbers=[[*p.about, *p.numbers, p.radius()] for p in found], seconds=round(time.time() - start))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int)
    p.add_argument("--parts", type=int, default=2)
    p.add_argument("--noise", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/m3"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    result = run(a.seed, a.parts, a.noise)
    (a.out / f"p{a.parts}_s{a.seed}_n{a.noise}.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "numbers"}), flush=True)
