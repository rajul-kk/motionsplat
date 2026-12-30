"""Checks on the 3D run's own steps, on made-up data: python -m pytest tests"""
import numpy as np
import torch

from motion import cone, data, search, volume
from motion.geometry import N

torch.set_num_threads(4)
ANGLES, TIME = np.radians(np.arange(0, 360, 4)), np.linspace(0, 1, 90)
MOVE = (3, 20)


def exposures(drop):
    """A post that ends near row 41 slides along MOVE and sinks by drop pixels, beside a still post through every row."""
    ring = np.array([[0, 0], [2, 0], [-2, 0], [0, 2], [0, -2]])
    column = lambda x, y, rows: [(x + a, y + b, r - 73 / 2) for a, b in ring for r in rows]
    part, still = column(8, 0, range(20, 42)), column(-14, 3, range(20, 82))
    path = np.c_[search.path(90, *MOVE), -drop * TIME]
    m = cone.Scene(np.full((2, cone.ROWS, N, N), 1e-4), path, len(part) + len(still), 0)
    m.moves[:] = torch.tensor([1.] * len(part) + [0.] * len(still))
    with torch.no_grad():
        m.xyz[:], m.log_width[:], m.raw_amp[:] = torch.tensor(part + still), 0., 0.
        turn = [torch.tensor(f(ANGLES), dtype=torch.float32) for f in (np.cos, np.sin)]
        return m.pictures(torch.tensor(TIME, dtype=torch.float32), *turn).numpy()


def test_edge_height_follows_a_part_that_sinks():
    train, path = np.setdiff1d(np.arange(90), data.split(90)[2]), search.path(90, *MOVE)
    for drop in (0, 2):
        rays = exposures(drop)
        volumes, _ = volume.start(rays[:, 32 - cone.FIRST:39 - cone.FIRST], ANGLES, train, MOVE)
        height = volume.edge_height(rays, ANGLES, volumes[1].mean(0), path, cone.FIRST)
        assert np.abs(height - (41.5 - 73 / 2 - drop * TIME)).max() < .25
        assert volume.axis_error(-drop * TIME, height) < .05
    assert volume.axis_error(0 * TIME, height) > .5


def test_start_volumes_split_the_part_from_the_rest_and_predict_new_exposures():
    rays, (train, choose, final) = exposures(0)[:, 5:8], data.split(90)
    (still, part), alone = volume.start(rays, ANGLES, np.r_[train, choose], MOVE)
    error = lambda got: np.linalg.norm((got - rays)[final]) / np.linalg.norm(rays[final])
    assert part.shape == (3, N, N) and part[:, :, N // 2:].sum() > .9 * part.sum() > 5 * part[:, :, :N // 2].sum()
    assert still[:, :, :N // 2].sum() > .9 * still.sum()
    assert error(alone) < .1 < error(volume.start(rays, ANGLES, train, (0, 0))[1])
