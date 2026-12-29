"""Find how a rigid part moves without matching one turn to the next.

For a candidate motion the still and moving images are a linear least-squares problem. The motion that best
predicts exposures left out of the fit wins, so no reference image is needed.
"""
import os
from functools import partial
from multiprocessing import Pool

import numpy as np
from scipy.ndimage import shift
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


def path(n, x, y, start=0, stop=1):
    """Offsets at n times of a part that moves by (x, y) pixels in all, steadily from start to stop (0 to 1)."""
    return np.outer(np.clip((np.linspace(0, 1, n) - start) / (stop - start), 0, 1) - .5, (x, y))


def fit_motion(move, rays, angles, train, test, steps=60):
    """Ray error on the test exposures, still and moving image if the part follows path(*move)."""
    a = hstack([projector(angles), projector(angles, *path(len(angles), *move).T)]).tocsr()
    pick = lambda exposures: (a[(exposures[:, None] * N + np.arange(N)).ravel()], rays[exposures].ravel())
    (a_fit, y_fit), (a_test, y_test) = pick(train), pick(test)
    x = solve(a_fit, y_fit, steps, .02 * y_fit.max())
    return float(np.linalg.norm(a_test @ x - y_test) / np.linalg.norm(y_test)), *x.reshape(2, N, N)


def frames(move, still, part, n):
    """The still image plus the part at each of n times along path(*move)."""
    return np.stack([still + shift(part, (y, x), order=1) for x, y in path(n, *move)])


def error(move, rays, angles, train, test):
    return fit_motion(move, rays, angles, train, test)[0]


def start_and_stop(best, x, y):
    """Let the part rest at either end of a straight motion; best(moves) gives the lowest error and its move."""
    rests = (0, .04, .08, .12, .16)
    err, move = best([(x * (1 - a - b), y * (1 - a - b), a, 1 - b) for a in rests for b in rests])
    for pixels, time in ((2, .02), (1, .01)):
        x, y, start, stop = move
        err, move = best([(x + i * pixels, y + j * pixels, start, stop) for i in (-1, 0, 1) for j in (-1, 0, 1)])
        x, y, start, stop = move
        err, move = best([(x, y, max(start + i * time, 0), min(stop + j * time, 1)) for i in (-1, 0, 1)
                          for j in (-1, 0, 1)])
    return err, move


def search(rays, angles, train, test, reach=64, workers=3):
    """Coarse-to-fine search over straight motions, then when they start and stop; returns the move (x, y, start, stop),
    its error and the no-motion error."""
    f = partial(error, rays=rays, angles=angles, train=train, test=test)
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # else each worker reserves about 700 MB of buffers
    with Pool(workers) as pool:
        best = lambda c: min(zip(pool.map(f, c), c))
        grid = range(-reach, reach + 1, 8)
        err, shift = best([(x, y) for x in grid for y in grid])
        for step in (4, 2, 1):
            err, shift = best([(shift[0] + i * step, shift[1] + j * step) for i in (-1, 0, 1) for j in (-1, 0, 1)])
        err, move = start_and_stop(best, *shift)
        return move, err, f((0, 0))
