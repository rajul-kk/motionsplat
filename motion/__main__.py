"""Dry run: python -m motion [cont360|seq8x45|static] [--seed 0] [--out runs/motion.json]

'static' is the control: an object that never moves, on which no motion should be reported.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from skimage.metrics import structural_similarity

from . import data, model, search

MIN_GAIN = .5  # report motion only if it at least halves the held-out ray error


def score(x, ref):
    """PSNR over all frames against the reference's own range (no brightness refit), and mean SSIM."""
    span = float(ref.max() - ref.min())
    ssim = np.mean([structural_similarity(a, b, data_range=span) for a, b in zip(x, ref)])
    return dict(psnr=float(10 * np.log10(span ** 2 / ((x - ref) ** 2).mean())), ssim=float(ssim))


def path_error(path, motor):
    """RMS distance to the motor's record over the middle 80% of the scan and over all of it, after removing the offset."""
    d = path - np.c_[np.zeros(len(motor)), motor]
    rms = lambda e: float(np.sqrt(((e - e.mean(0)) ** 2).sum(1).mean()))
    n = len(d) // 10
    return dict(middle=rms(d[n:-n]), whole=rms(d))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan", nargs="?", default="cont360", choices=["cont360", "seq8x45", "static"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/motion.json"))
    a = p.parse_args()
    torch.set_num_threads(3)
    start = time.time()
    rays, angles, ref = data.load(a.scan)
    shift, err, err_still = search.search(rays, angles)
    moving = err < MIN_GAIN * err_still
    if not moving:
        shift = (0, 0)
    _, s, part = search.fit_motion(shift, rays, angles, steps=200)
    if not moving:
        s, part = s + part, 0 * part
    m, ray_err = model.fit(rays, angles, s, part, shift, seed=a.seed)
    images = model.frames(m, len(ref))
    path = m.path(torch.linspace(0, 1, len(ref))).detach().numpy()
    result = dict(scan=a.scan, seed=a.seed, motion_found=bool(moving), shift_px=[int(v) for v in shift],
                  held_out_error=dict(no_motion=err_still, search=err, gaussians=ray_err),
                  ours=score(images, ref),
                  path_error_px=path_error(path, data.motor_path()) if moving else None, path_px=(path - path[0])[[0, 22, 45, 67, 89]].round(1).tolist(),
                  seconds=round(time.time() - start))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    np.savez_compressed(a.out.with_suffix(".npz"), frames=images, reference=ref, path=path)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
