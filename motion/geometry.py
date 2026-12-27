"""Fan-beam geometry: where the shadow of a point lands on the detector. Lengths are in image pixels."""
import numpy as np
from scipy.sparse import csr_matrix

N = 70                                     # detector cells, and image width in pixels
CENTRE = (N - 1) / 2
SOURCE = 410.66 / (32 * .05 / 1.34841475)  # source to rotation axis, in pixels
Y, X = np.mgrid[:N, :N] - CENTRE


def detector(x, y, cos, sin):
    """Detector cell hit by the ray through (x, y), and how much wider the shadow there is than the object."""
    across, depth = x * cos + y * sin, SOURCE - x * sin + y * cos
    return across * SOURCE / depth + CENTRE, SOURCE * (1 + (across / depth) ** 2) ** .5 / depth


def projector(angles, dx=0, dy=0):
    """Sparse matrix from image to rays, with the image shifted by (dx, dy) pixels at each angle."""
    n = len(angles)
    rows, cols, vals = [], [], []
    for i, (t, a, b) in enumerate(zip(angles, np.broadcast_to(dx, n), np.broadcast_to(dy, n))):
        u, stretch = (v.ravel() for v in detector(X + a, Y + b, np.cos(t), np.sin(t)))
        low = np.floor(u).astype(int)
        for cell, weight in ((low, (1 - (u - low)) * stretch), (low + 1, (u - low) * stretch)):
            ok = (cell >= 0) & (cell < N)
            rows.append(i * N + cell[ok])
            cols.append(np.nonzero(ok)[0])
            vals.append(weight[ok])
    return csr_matrix((np.concatenate(vals).astype("f4"), (np.concatenate(rows), np.concatenate(cols))), (n * N, N * N))
