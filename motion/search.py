"""Find how a rigid part moves without matching one turn to the next.

For a candidate motion the still and moving images are a linear least-squares problem. The motion that best
predicts exposures left out of the fit wins, so no reference image is needed.
"""
import os
from functools import partial
from multiprocessing import Pool

import numpy as np
from scipy.sparse import hstack

from .data import held_out
from .geometry import N, projector


def solve(a, y, steps, sparsity):
    """Non-negative least squares by accelerated gradient descent."""
    v = np.ones(a.shape[1], "f4")
    for _ in range(8):
        v = a.T @ (a @ v)
        norm = np.linalg.norm(v)
        v /= norm
    x = z = np.zeros(a.shape[1], "f4")
    t, b = 1., a.T @ y
    for _ in range(steps):
        new = np.maximum(z - (a.T @ (a @ z) - b + sparsity) / (1.05 * norm), 0)
        t_new = (1 + (1 + 4 * t * t) ** .5) / 2
        z, x, t = new + (t - 1) / t_new * (new - x), new, t_new
    return x


def fit_motion(shift, rays, angles, steps=60):
    """Held-out ray error, still image and moving image if the part moves by shift (x, y) pixels over the scan."""
    n = len(angles)
    time = np.linspace(-.5, .5, n)
    a = hstack([projector(angles), projector(angles, shift[0] * time, shift[1] * time)]).tocsr()
    test = np.isin(np.repeat(np.arange(n), N), held_out(n))
    y = rays.ravel()
    x = solve(a[~test], y[~test], steps, .02 * y.max())
    return float(np.linalg.norm(a[test] @ x - y[test]) / np.linalg.norm(y[test])), *x.reshape(2, N, N)


def error(shift, rays, angles):
    return fit_motion(shift, rays, angles)[0]


def search(rays, angles, reach=64, workers=3):
    """Coarse-to-fine search over straight motions; returns the shift, its error and the no-motion error."""
    f = partial(error, rays=rays, angles=angles)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # else each worker reserves about 700 MB of buffers
    with Pool(workers) as pool:
        best = lambda c: min(zip(pool.map(f, c), c))
        grid = range(-reach, reach + 1, 8)
        err, shift = best([(x, y) for x in grid for y in grid])
        for step in (4, 2, 1):
            err, shift = best([(shift[0] + i * step, shift[1] + j * step) for i in (-1, 0, 1) for j in (-1, 0, 1)])
        return shift, err, f((0, 0))
