"""3D run on detector rows 27 to 73: python -m motion.volume [cont360|seq8x45|static] [--seed 0] [--out FILE]

The motion comes from the 2D search on row 36, then every row is solved along it to give the 3D fit its start.
"""
import argparse
import time
from pathlib import Path

import numpy as np
from scipy.sparse import hstack

from . import data, score, search
from .__main__ import MIN_GAIN, save
from .geometry import N, SOURCE, X, Y, projector

BELOW, EDGE = slice(34, 38), range(38, 44)  # rows the moving part fills, and rows its top edge moves through


def load(name, first):
    """Rays (exposure, row from first, column) and angles."""
    row = data.still_scan if name == "static" else lambda r: data.moving_scan(name, r)
    return np.stack([row(r)[0][data.FRAMES] for r in range(first, 74)], 1), data.load(name)[1]


def start(rays, angles, train, move):
    """Still and moving volumes that fit each row on its own, and the rays they give."""
    a = hstack([projector(angles), projector(angles, *search.path(len(angles), *move).T)]).tocsr()
    a_fit = a[(train[:, None] * N + np.arange(N)).ravel()]
    x = np.stack([search.solve(a_fit, y.ravel(), 60, .02 * y.max()) for y in rays[train].swapaxes(0, 1)])
    return x.reshape(-1, 2, N, N).swapaxes(0, 1), (a @ x.T).reshape(len(angles), N, -1).swapaxes(1, 2)


def edge_height(rays, angles, part, path, first):
    """Height of the moving part's top edge at each exposure, from what its shadow loses row by row."""
    x, y = ((part * grid).sum() / part.sum() + p for grid, p in zip((X, Y), path.T))
    shadow = (projector(angles, *path.T) @ part.ravel()).reshape(len(angles), N)
    full = rays[:, BELOW.start - first:BELOW.stop - first].mean(1)
    lost = [((full - rays[:, r - first]) * shadow).sum(1) / (shadow ** 2).sum(1) for r in EDGE]
    height = EDGE[0] - .5 + len(EDGE) - np.sum(lost, 0) - 73 / 2
    return height * (SOURCE - x * np.sin(angles) + y * np.cos(angles)) / SOURCE


def axis_error(height, edge):
    """RMS distance between two heights over the scan, in means of ten exposures, after removing the offset."""
    d = (height - edge).reshape(-1, 10).mean(1)
    return float(d.std())


def main():
    import torch  # here, because every search worker reloads this file

    from . import cone, em

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan", nargs="?", default="cont360", choices=["cont360", "seq8x45", "static"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/volume.json"))
    a = p.parse_args()
    torch.set_num_threads(6)
    began, first = time.time(), cone.FIRST
    rays, angles = load(a.scan, first)
    train, choose, final = data.split(len(rays))
    move, err, err_still = search.search(rays[:, data.ROW - first], angles, train, choose)
    moving = err < MIN_GAIN * err_still
    if not moving:
        move = (0, 0, 0, 1)
    train, path = np.r_[train, choose], search.path(len(rays), *move)
    volumes, alone = start(rays, angles, train, move)
    if not moving:
        volumes = np.stack([volumes.sum(0), 0 * volumes[1]])
    m, ray_err = em.fit(rays, angles, train, final, volumes, np.c_[path, np.zeros(len(path))], seed=a.seed)
    fitted = m.path(torch.linspace(0, 1, len(rays))).detach().numpy()
    result = dict(scan=a.scan, seed=a.seed, motion_found=bool(moving), move=[round(float(v), 2) for v in move],
                  held_out_error=ray_err,
                  held_out_error_row_by_row=float(np.linalg.norm((alone - rays)[final]) / np.linalg.norm(rays[final])),
                  seconds=round(time.time() - began))
    arrays = dict(path=fitted, **{k: v.detach().numpy() for k, v in m.named_parameters()}, moves=m.moves.numpy())
    if moving:
        part = volumes[1, BELOW.start - 2 - first:BELOW.stop + 1 - first].mean(0)
        arrays["edge"] = edge_height(rays, angles, part, path, first)
        result["path_error_px"] = score.path_error(fitted[:, :2], data.motor_path())
        result["axis_error_px"] = axis_error(fitted[:, 2], arrays["edge"])
    save(a.out, result, **arrays)


if __name__ == "__main__":
    main()
