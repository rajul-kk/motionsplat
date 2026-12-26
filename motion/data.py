"""STEMPO phantom (Zenodo 8239013, CC-BY 4.0) at binning 32: fetch, geometry, published reference frames."""
from pathlib import Path

import h5py
import numpy as np
import requests
import scipy.io
from scipy.sparse import csr_matrix

URL = "https://zenodo.org/api/records/8239013/files/{}/content"
DIR = Path(__file__).parents[1] / "data/stempo"
N = 70                                     # detector cells, and image width in pixels
CENTRE = (N - 1) / 2
SOURCE = 410.66 / (32 * .05 / 1.34841475)  # source to rotation axis, in pixels
FRAMES = np.arange(0, 360, 4)              # every fourth exposure, as in arXiv 2406.01299
Y, X = np.mgrid[:N, :N] - CENTRE


def fetch(name, remote=None):
    path = DIR / name
    if not path.exists():
        r = requests.get(URL.format(remote or name), timeout=300)
        r.raise_for_status()
        DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
    return path


def detector(x, y, cos, sin):
    """Detector cell hit by the ray through (x, y)."""
    return (x * cos + y * sin) * SOURCE / (SOURCE - x * sin + y * cos) + CENTRE


def projector(angles, dx=0, dy=0):
    """Sparse matrix from image to rays, with the image shifted by (dx, dy) pixels at each angle."""
    n = len(angles)
    rows, cols, vals = [], [], []
    for i, (t, a, b) in enumerate(zip(angles, np.broadcast_to(dx, n), np.broadcast_to(dy, n))):
        u = detector(X + a, Y + b, np.cos(t), np.sin(t)).ravel()
        low = np.floor(u).astype(int)
        for cell, weight in ((low, 1 - (u - low)), (low + 1, u - low)):
            ok = (cell >= 0) & (cell < N)
            rows.append(i * N + cell[ok])
            cols.append(np.nonzero(ok)[0])
            vals.append(weight[ok])
    return csr_matrix((np.concatenate(vals).astype("f4"), (np.concatenate(rows), np.concatenate(cols))), (n * N, N * N))


def still_scan():
    m = scipy.io.loadmat(fetch("stempo_static_2d_b32.mat"), simplify_cells=True)["CtData"]
    return m["sinogram"].astype("f4"), np.radians(m["parameters"]["angles"].astype(float))


def moving_scan(name):
    with h5py.File(fetch(f"stempo_{name}_2d_b32.mat")) as f:
        return np.array(f["CtData/sinogram"]).T.astype("f4"), np.radians(np.array(f["CtData/parameters/angles"]).ravel())


def motor_path():
    """Recorded vertical position of the moving part, in image pixels; rows count downwards as the part moves up."""
    rows = scipy.io.loadmat(fetch("gt.mat", "stempo_ground_truth_2d_b4.mat"), variable_names=["rowShiftInterp"])
    return -rows["rowShiftInterp"][0].astype(float)[FRAMES] / 8


def load(name):
    """Rays (90, N), angles and reference frames for 'cont360', 'seq8x45' or the control 'static'.

    Orientation and intensity scale come from the still scan only, never from the moving one.
    """
    small = lambda a: a.astype("f4").reshape(N, 8, N, 8).mean((1, 3))
    gt = scipy.io.loadmat(fetch("gt.mat", "stempo_ground_truth_2d_b4.mat"), variable_names=["objStatic", "obj"])
    still, (rays, angles) = small(gt["objStatic"]), still_scan()
    options = [(sign, turn, flip) for sign in (1, -1) for turn in range(4) for flip in (1, -1)]
    project = lambda sign, turn, flip, s=1: projector(sign * angles[::s] + np.pi / 2 * turn) @ still[:, ::flip].ravel()
    sign, turn, flip = max(options, key=lambda o: np.corrcoef(project(*o, 12), rays[::12].ravel())[0, 1])
    p = project(sign, turn, flip)
    scale = float(p @ rays.ravel() / (p @ p))
    if name == "static":
        frames = np.repeat(still[None], len(FRAMES), 0)
    else:
        rays, angles = moving_scan(name)
        frames = np.stack([small(gt["obj"][..., i]) for i in FRAMES])
    return rays[FRAMES], (sign * angles + np.pi / 2 * turn)[FRAMES], frames[:, :, ::flip] * scale
