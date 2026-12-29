"""Dry run: python -m motion [cont360|seq8x45|static] [--row 36] [--seed 0] [--rival] [--epochs 10000] [--out FILE]

'static' is the control: an object that never moves, on which no motion should be reported.
'--rival' runs the published method instead, on every exposure; it needs a GPU. '--weights .001 .0001 .001 .01' is its
one-turn version: image slope, motion slope, flow error, and what the last is raised to once the flow error rises.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import data, score, search

MIN_GAIN = .5  # report motion only if it at least halves the error on the choosing exposures


def save(out, result, **arrays):
    """Write the scores as JSON and the pictures beside them."""
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    print(json.dumps(result, indent=1))


def main():
    import torch  # here, because every search worker reloads this file

    from . import model, rival

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scan", nargs="?", default="cont360", choices=["cont360", "seq8x45", "static"])
    p.add_argument("--row", type=int, default=data.ROW, choices=range(28, 41))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("runs/motion.json"))
    p.add_argument("--rival", action="store_true")
    p.add_argument("--epochs", type=int, default=10000)
    p.add_argument("--weights", type=float, nargs="+", default=[0, 0, .01])
    a = p.parse_args()
    if len(a.weights) not in (3, 4):
        p.error("--weights takes three or four numbers")
    torch.set_num_threads(3)
    start = time.time()
    rays, angles, ref = data.load(a.scan, a.row)
    if a.rival:
        images, psnr, flow, switch = rival.fit(rays, angles, lambda x: score.score(x, ref)["psnr"], a.epochs,
                                               weights=a.weights[:3], raised=(a.weights[3:] or [None])[0], seed=a.seed)
        return save(a.out, dict(scan=a.scan, row=a.row, seed=a.seed, epochs=a.epochs, weights=a.weights,
                                raised_after_epoch=switch, rival=score.score(images, ref),
                                best_psnr=max(psnr), psnr_every_100_epochs=psnr, seconds=round(time.time() - start)),
                    frames=images, reference=ref, flow_error=flow)
    train, choose, final = data.split(len(rays))
    move, err, err_still = search.search(rays, angles, train, choose)
    moving = err < MIN_GAIN * err_still
    if not moving:
        move = (0, 0, 0, 1)
    train = np.r_[train, choose]  # the motion is settled, so its exposures can help the final fit
    pixel_err, s, part = search.fit_motion(move, rays, angles, train, final, steps=200)
    no_motion_err, *no_motion = search.fit_motion((0, 0), rays, angles, train, final, steps=200)
    simpler = dict(no_motion=sum(no_motion)[None], search=search.frames(move, s, part, len(ref)))
    if not moving:
        s, part = s + part, 0 * part
    m, ray_err = model.fit(rays, angles, train, final, s, part, search.path(len(rays), *move), seed=a.seed)
    images = model.frames(m, len(ref))
    path = m.path(torch.linspace(0, 1, len(ref))).detach().numpy()
    save(a.out, dict(scan=a.scan, row=a.row, seed=a.seed, motion_found=bool(moving),
                     shift_px=[round(float(v), 1) for v in move[:2]],
                     starts_and_stops_at=[round(float(v), 2) for v in move[2:]],
                     choosing_error=dict(no_motion=err_still, search=err),
                     held_out_error=dict(no_motion=no_motion_err, search=pixel_err, gaussians=ray_err),
                     ours=score.score(images, ref),
                     simpler={k: score.score(np.broadcast_to(v, ref.shape), ref) for k, v in simpler.items()},
                     path_error_px=score.path_error(path, data.motor_path()) if moving else None,
                     path_px=(path - path[0])[[0, 22, 45, 67, 89]].round(1).tolist(),
                     seconds=round(time.time() - start)),
         frames=images, reference=ref, path=path)


if __name__ == "__main__":
    main()
