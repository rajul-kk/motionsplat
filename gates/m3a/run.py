"""A two-part scene whose first part lurches ahead and back: python gates/m3a/run.py SEED [--jerk 8 --half 2]"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("m3_run", Path(__file__).parents[1] / "m3" / "run.py")
m3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m3)
data, parts, sim = m3.data, m3.parts, m3.sim


def lurch(path, angles, jerk, half, beam):
    """The path with a lurch of `jerk` pixels along its own line, its middle exposure, and its shape over time.

    It lasts 2 * half - 1 exposures, at the moment the line points most nearly across the rays, or along them if `beam`.
    """
    move = path[-1, :2] - path[0, :2]
    length, ahead = np.hypot(*move), move / np.hypot(*move)
    done = (path[:, :2] - path[0, :2]) @ ahead
    across = abs(np.c_[np.cos(angles), np.sin(angles)] @ ahead)
    k = np.arange(len(path))
    bumps = np.where(abs(k - k[:, None]) < half, np.cos(np.pi * (k - k[:, None]) / (2 * half)) ** 2, 0)
    fits = {(i, sign) for i in range(9 + half, 81 - half) for sign in (1, -1)
            if (done + sign * jerk * bumps[i]).min() >= 0 and (done + sign * jerk * bumps[i]).max() <= length}
    if not fits:
        raise SystemExit(f"the path is too short for a lurch of {jerk} pixels")
    i, sign = min(fits, key=lambda f: (across[f[0]] * (1 if beam else -1), -f[1]))
    new = path.copy()
    new[:, :2] += sign * jerk * bumps[i][:, None] * ahead
    return new, i, sign * bumps[i][:, None] * ahead, float(across[i])


def followed(found, truth, bump, jerk):
    """Share of the lurch that the found path makes: 1 is all of it, 0 none."""
    gap, still = (found - truth)[:, :2], ~bump.any(1)
    gap = gap - gap[still & (abs(np.arange(len(gap)) - 44.5) < 36)].mean(0)
    return float(1 + (gap * bump).sum() / (jerk * (bump ** 2).sum()))


def run(seed, jerk, half, beam):
    """Scene, noise and search as in gate M3; only the first part's timing differs."""
    rng, start = np.random.default_rng(seed), time.time()
    shapes, poses = sim.scene(rng, parts=2)
    angles = np.arange(90) * 2 * np.pi / 90
    poses[1], at, bump, across = lurch(poses[1], angles, jerk, half, beam)
    rays = sim.noisy(sim.readings(shapes, poses, angles), rng)
    fit, choose, final = data.split(90)
    found = parts.search(rays, angles, fit, choose)
    found, _, unseen = parts.refine(rays, angles, np.r_[fit, choose], final, found)
    paths = [p.poses(90) for p in found]
    errors = m3.match(paths, list(poses[1:]), [1, 1])
    for e in filter(None, errors):
        del e["turn_at_rim"]               # it needs the true radii, and turning is not the question here
    mine = min(paths, key=lambda p: m3.path_error(p, poses[1], 1)["rms"], default=None)
    share = followed(mine, poses[1], bump, jerk) if jerk and found else None
    return dict(seed=seed, jerk=jerk, half=half, beam=beam, at=int(at), across=across, found=len(found),
                unseen_error=unseen, followed=share, errors=errors, seconds=round(time.time() - start))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int)
    p.add_argument("--jerk", type=float, default=0)
    p.add_argument("--half", type=int, default=2)
    p.add_argument("--beam", action="store_true")
    p.add_argument("--out", type=Path, default=Path("runs/m3a"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    result = run(a.seed, a.jerk, a.half, a.beam)
    name = f"s{a.seed}_j{a.jerk:g}_h{a.half}_{'beam' if a.beam else 'side'}.json"
    (a.out / name).write_text(json.dumps(result, indent=1))
    print(json.dumps(result), flush=True)
