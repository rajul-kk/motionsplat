"""Find how a rigid part moves without matching one turn to the next.

For a candidate motion the still and moving images are a linear least-squares problem. The motion that best
predicts exposures left out of the fit wins, so no reference image is needed.
"""
import os
from functools import partial
from multiprocessing import Pool

import numpy as np
from scipy.sparse import hstack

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


def fit_motion(shift, rays, angles, train, test, steps=60):
    """Ray error on the test exposures, still and moving image if the part moves by shift (x, y) pixels in all."""
    n = len(angles)
    time = np.linspace(-.5, .5, n)
    a = hstack([projector(angles), projector(angles, shift[0] * time, shift[1] * time)]).tocsr()
    pick = lambda exposures: (a[(exposures[:, None] * N + np.arange(N)).ravel()], rays[exposures].ravel())
    (a_fit, y_fit), (a_test, y_test) = pick(train), pick(test)
    x = solve(a_fit, y_fit, steps, .02 * y_fit.max())
    return float(np.linalg.norm(a_test @ x - y_test) / np.linalg.norm(y_test)), *x.reshape(2, N, N)


def error(shift, rays, angles, train, test):
    return fit_motion(shift, rays, angles, train, test)[0]


def search(rays, angles, train, test, reach=64, workers=3):
    """Coarse-to-fine search over straight motions; returns the shift, its error and the no-motion error."""
    f = partial(error, rays=rays, angles=angles, train=train, test=test)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # else each worker reserves about 700 MB of buffers
    with Pool(workers) as pool:
        best = lambda c: min(zip(pool.map(f, c), c))
        grid = range(-reach, reach + 1, 8)
        err, shift = best([(x, y) for x in grid for y in grid])
        for step in (4, 2, 1):
            err, shift = best([(shift[0] + i * step, shift[1] + j * step) for i in (-1, 0, 1) for j in (-1, 0, 1)])
        return shift, err, f((0, 0))
