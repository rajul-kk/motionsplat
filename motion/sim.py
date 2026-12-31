"""Made-up 2D scans with known motion: sharp-edged shapes, exact ray lengths, and the real scanner's flaws.

Nothing here uses the pixels or Gaussians of the fits, so a fit cannot do well just by sharing its model with the scan.
"""
from typing import NamedTuple

import numpy as np

from .geometry import CENTRE, N, SOURCE

BEND = .1                                  # readings fall short by this times their square, as on the real still scan
PHOTONS, GROWTH = .00104, .59              # noise of an empty reading, and how fast it grows with the reading
CELL, FLICKER = .0006, .0002               # error that stays with a detector cell, and one shared by an exposure


class Shape(NamedTuple):
    """An ellipse or box with half sizes a and b, placed in its part's own frame; negative density cuts a hole."""
    part: int
    box: bool
    x: float
    y: float
    a: float
    b: float
    turn: float
    density: float


def inside_frame(s, poses, x, y, dx=0, dy=0):
    """Points and directions (exposure, ...) as seen from the shape, scaled so that it reaches from -1 to 1."""
    px, py, turn = poses[s.part].T[:, :, None]
    c, k = np.cos(turn), np.sin(turn)
    x, y = x - px - s.x * c + s.y * k, y - py - s.x * k - s.y * c
    c, k = np.cos(turn + s.turn), np.sin(turn + s.turn)
    return (x * c + y * k) / s.a, (y * c - x * k) / s.b, (dx * c + dy * k) / s.a, (dy * c - dx * k) / s.b


def readings(shapes, poses, angles, sub=8, bend=BEND):
    """Noiseless detector readings (exposure, cell); each cell averages the light of sub rays."""
    cos, sin = np.cos(angles)[:, None], np.sin(angles)[:, None]
    cell = (np.arange(N * sub) + .5) / sub - .5 - CENTRE
    x, y = SOURCE * sin, -SOURCE * cos
    dx, dy = cell * cos - x, cell * sin - y
    length, total = np.hypot(dx, dy), 0
    for s in shapes:
        u, v, p, q = inside_frame(s, poses, x, y, dx / length, dy / length)
        if s.box:
            p, q = (np.where(abs(d) < 1e-12, 1e-12, d) for d in (p, q))
            enter = np.maximum(-u / p - abs(1 / p), -v / q - abs(1 / q))
            leave = np.minimum(-u / p + abs(1 / p), -v / q + abs(1 / q))
            chord = np.maximum(leave - enter, 0)
        else:
            a, b = p * p + q * q, u * p + v * q
            chord = 2 * np.sqrt(np.maximum(b * b - a * (u * u + v * v - 1), 0)) / a
        total = total + s.density * chord
    return -np.log(np.exp(bend * total ** 2 - total).reshape(len(angles), N, sub).mean(2))


def noisy(y, rng):
    """Readings with the real scans' kinds and amounts of noise."""
    return (y + rng.normal(0, PHOTONS, y.shape) * np.exp(GROWTH * y) + rng.normal(0, CELL, N)
            + rng.normal(0, FLICKER, (len(y), 1))).astype("f4")


def image(shapes, poses, i, sub=4):
    """The object's density at exposure i, averaged over each pixel."""
    y, x = ((np.mgrid[:N * sub, :N * sub] + .5) / sub - .5 - CENTRE).reshape(2, 1, -1)
    total = 0
    for s in shapes:
        u, v, *_ = inside_frame(s, poses[:, i:i + 1], x, y)
        total = total + s.density * (np.maximum(abs(u), abs(v)) < 1 if s.box else u * u + v * v < 1)
    return total.reshape(N, sub, N, sub).mean((1, 3))


def progress(t, start, stop, unevenness):
    """Share of a movement done at times t: rest, move at a speed that varies by the unevenness (0 to 1), rest."""
    s = np.clip((t - start) / (stop - start), 0, 1)
    return s + unevenness * np.sin(2 * np.pi * s) / (2 * np.pi)


def block(rng, part, x=0., y=0.):
    """A box or ellipse with a hole off its middle, so that turning shows; returns it with its outer radius."""
    box, (a, b), density = bool(rng.integers(2)), rng.uniform(3, 6.5, 2), rng.uniform(.025, .045)
    turn, side, hole = rng.uniform(0, np.pi), rng.choice([-1, 1]) * .45, rng.uniform(.25, .4) * min(a, b)
    body = Shape(part, box, x, y, a, b, turn, density)
    cut = Shape(part, False, x + side * a * np.cos(turn), y + side * a * np.sin(turn), hole, hole, 0, -density)
    return [body, cut], np.hypot(a, b) if box else max(a, b)


def scene(rng, n=90, parts=2, turning=True, uneven=True, bent=False):
    """Shapes, and the pose (x, y, turn) of every part at n exposures; part 0 is still, and nothing ever touches."""
    t, wall = np.linspace(0, 1, n), rng.uniform(29, 32)
    inner = wall - rng.uniform(1, 2.5)
    walls = [Shape(0, False, 0, 0, r, r, 0, d) for r, d in ((wall, .036), (inner, -.036))]
    shapes, poses, tracks, tries = [], [], [], 0
    while len(poses) <= parts:
        tries += 1
        if tries % 500 == 0:               # no room left for the next part
            shapes, poses, tracks = [], [], []
        part, (here, there) = len(poses), rng.uniform(-24, 24, (2, 2))
        done = progress(t, rng.uniform(0, .16), rng.uniform(.84, 1), rng.uniform(-.7, .7) if uneven else 0)[:, None]
        turn = rng.choice([-1, 1]) * rng.uniform(np.pi / 9, np.pi / 2) if turning else 0
        bow = rng.choice([-1, 1]) * rng.uniform(.1, .25) if bent else 0  # height of the arc, as a share of its length
        arc = here + done * (there - here) + 4 * bow * done * (1 - done) * (there - here)[::-1] * [-1, 1]
        pose = np.c_[arc, turn * done] if part else np.zeros((n, 3))
        new, radius = block(rng, part, *(() if part else here))
        track = pose[:, :2] if part else here[None]
        apart = all(np.linalg.norm(track - other, axis=1).min() > radius + r + 1 for other, r in tracks)
        contained = np.linalg.norm(track, axis=1).max() + radius < inner - 1
        if apart and contained and (not part or np.linalg.norm(there - here) > 12):
            shapes, poses, tracks = shapes + new, [*poses, pose], [*tracks, (track, radius)]
    return walls + shapes, np.stack(poses)


def scan(seed, n=90, **kind):
    """Rays and angles of one turn round a random scene, with the scene's shapes and true poses."""
    rng = np.random.default_rng(seed)
    shapes, poses = scene(rng, n, **kind)
    angles = np.arange(n) * 2 * np.pi / n
    return noisy(readings(shapes, poses, angles), rng), angles, shapes, poses
