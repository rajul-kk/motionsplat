"""STEMPO phantom (Zenodo 8239013, CC-BY 4.0) at binning 32: fetch, geometry, published reference frames."""
from pathlib import Path

import h5py
import numpy as np
import requests
import scipy.io

from .geometry import N, projector

URL = "https://zenodo.org/api/records/8239013/files/{}/content"
DIR = Path(__file__).parents[1] / "data/stempo"
FRAMES = np.arange(0, 360, 4)              # every fourth exposure, as in arXiv 2406.01299
ROW = 36                                   # the detector row STEMPO publishes as its 2D scans


def fetch(name, remote=None):
    path = DIR / name
    if not path.exists():
        r = requests.get(URL.format(remote or name), timeout=300)
        r.raise_for_status()
        DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(r.content)
    return path


def still_scan(row=ROW):
    m = scipy.io.loadmat(fetch("stempo_static_3d_b32.mat"), simplify_cells=True)["CtData"]
    return m["sinogram"][:, :, row].T.astype("f4"), np.radians(m["parameters"]["angles"].astype(float))


def moving_scan(name, row=ROW):
    with h5py.File(fetch(f"stempo_{name}_3d_b32.mat")) as f:
        return f["CtData/sinogram"][row].astype("f4"), np.radians(np.array(f["CtData/parameters/angles"]).ravel())


def motor_path():
    """Recorded vertical position of the moving part, in image pixels; rows count downwards as the part moves up."""
    rows = scipy.io.loadmat(fetch("gt.mat", "stempo_ground_truth_2d_b4.mat"), variable_names=["rowShiftInterp"])
    return -rows["rowShiftInterp"][0].astype(float)[FRAMES] / 8


def split(n):
    """Exposures that fit the images, choose the motion and score the result; no exposure is in two groups."""
    choose, final = np.arange(4, n, 9), np.arange(7, n, 9)
    return np.setdiff1d(np.arange(n), np.r_[choose, final]), choose, final


def load(name, row=ROW):
    """Rays (90, N), angles and reference frames for 'cont360', 'seq8x45' or the control 'static'.

    The published frames show row 36 but fit rows 28 to 40, where the object has the same cross-section.
    Orientation and intensity scale come from the still scan only, never from the moving one.
    """
    small = lambda a: a.astype("f4").reshape(N, 8, N, 8).mean((1, 3))
    gt = scipy.io.loadmat(fetch("gt.mat", "stempo_ground_truth_2d_b4.mat"), variable_names=["objStatic", "obj"])
    still, (rays, angles) = small(gt["objStatic"]), still_scan(row)
    options = [(sign, turn, flip) for sign in (1, -1) for turn in range(4) for flip in (1, -1)]
    project = lambda sign, turn, flip, s=1: projector(sign * angles[::s] + np.pi / 2 * turn) @ still[:, ::flip].ravel()
    sign, turn, flip = max(options, key=lambda o: np.corrcoef(project(*o, 12), rays[::12].ravel())[0, 1])
    p = project(sign, turn, flip)
    scale = float(p @ rays.ravel() / (p @ p))
    if name == "static":
        frames = np.repeat(still[None], len(FRAMES), 0)
    else:
        rays, angles = moving_scan(name, row)
        frames = np.stack([small(gt["obj"][..., i]) for i in FRAMES])
    return rays[FRAMES], (sign * angles + np.pi / 2 * turn)[FRAMES], frames[:, :, ::flip] * scale
