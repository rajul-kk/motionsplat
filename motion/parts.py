"""Find several rigid parts at once, each moving in its own direction, at its own changing speed, and turning.

A rough search adds one straight path at a time on half-size images. Each separate piece seen moving becomes a part, and
all paths, turns and images are then refined together. Every path is a straight line: from one turn, a drift along the
rays is nearly invisible, so a path free to bend would wander, and a gentle bend cannot be told from a change of speed.
"""
from typing import NamedTuple

import numpy as np
from scipy.ndimage import binary_dilation, gaussian_filter, label
from scipy.sparse import csr_matrix, hstack, vstack

from .geometry import CENTRE, N, detector

KNOTS = 11                                 # times at which a part's progress and turn are free
REST = .08                                 # share of the scan a part rests at either end, in the rough search


class Part(NamedTuple):
    """A moving part: the pixels it may fill, the point its pose is given for, and the numbers `line` makes poses of."""
    pixels: np.ndarray
    about: np.ndarray
    numbers: np.ndarray

    def radius(self):
        return max(2., (len(self.pixels) / np.pi) ** .5)

    def poses(self, n):
        return line(n, self.numbers, self.about, self.radius())


def line(n, numbers, about, radius):
    """Poses (x, y, turn) at n exposures from progress at the knots, direction, and turn at the knots.

    All are in pixels moved, turns at the part's rim, so that one step size suits them all.
    """
    along, direction, turn = numbers[:KNOTS], numbers[KNOTS] / 20, numbers[-KNOTS:] / radius
    s, turn = (np.interp(np.linspace(0, 1, n), np.linspace(0, 1, KNOTS), v) for v in (along, turn))
    return np.c_[about[0] + s * np.cos(direction), about[1] + s * np.sin(direction), turn]


def grid(size=1):
    """Pixel centres of an image whose pixels are `size` wide."""
    c = (np.arange(N // size) + .5) * size - .5 - CENTRE
    y, x = np.meshgrid(c, c, indexing="ij")
    return x.ravel(), y.ravel()


def projector(angles, poses=(0, 0, 0), about=(0, 0), size=1, only=slice(None)):
    """Sparse matrix from chosen pixels of a part's image to rays, with the point `about` carried along the poses."""
    x, y = (g[only] - a for g, a in zip(grid(size), about))
    n, cells = len(angles), N // size
    px, py, turn = np.broadcast_to(poses, (n, 3)).T[:, :, None]
    c, s = np.cos(turn), np.sin(turn)
    u, stretch = detector(px + x * c - y * s, py + x * s + y * c, np.cos(angles)[:, None], np.sin(angles)[:, None])
    u = (u + .5) / size - .5
    low = np.floor(u).astype(int)
    cell, pixel = np.stack([low, low + 1]), np.broadcast_to(np.arange(x.size), (2, *u.shape))
    weight = np.stack([1 - (u - low), u - low]) * stretch * size
    ok, row = (cell >= 0) & (cell < cells), cell + np.arange(n)[:, None] * cells
    return csr_matrix((weight[ok].astype("f4"), (row[ok], pixel[ok])), (n * cells, x.size))


def solve(a, y, steps, sparsity, x=None, hidden=None):
    """Non-negative least squares by accelerated gradient descent, ignoring misfit in the hidden directions."""
    y = y.astype("f4")  # everything stays in single precision, which is three times faster
    keep = (lambda r: r) if hidden is None else (lambda r: r - hidden @ (hidden.T @ r))
    back, v = a.T.tocsr(), np.ones(a.shape[1], "f4")
    for _ in range(8):
        v = back @ (a @ v)
        norm = np.linalg.norm(v)
        v /= norm
    x = z = np.zeros(a.shape[1], "f4") if x is None else x
    t, b = 1., back @ keep(y)
    for _ in range(steps):
        new = np.maximum(z - (back @ keep(a @ z) - b + sparsity) / (1.05 * norm), 0)
        t_new = (1 + (1 + 4 * t * t) ** .5) / 2
        z, x, t = new + (t - 1) / t_new * (new - x), new, t_new
    return x


def exposures(chosen, cells=N):
    """Rows of the projector that belong to the chosen exposures."""
    return (chosen[:, None] * cells + np.arange(cells)).ravel()


def straight(n, x, y):
    """Poses of a part that moves by (x, y) pixels in all, resting at either end, and does not turn."""
    return np.outer(np.clip((np.linspace(0, 1, n) - REST) / (1 - 2 * REST), 0, 1) - .5, (x, y, 0))


def rough(rays, angles, train, test, parts=(), most=4, reach=48, size=2):
    """Straight moves (x, y) of further layers, beside the parts already known; a layer is added while it moves.

    Near-ties are carried along, since the best first layer alone is not always part of the best set.
    """
    n, cells, known = len(angles), N // size, {}
    y = rays.reshape(n, cells, size).mean(2)
    y_fit, y_test = y[train].ravel(), y[test].ravel()
    split = lambda a: (a[exposures(train, cells)], a[exposures(test, cells)])
    fixed = [split(projector(angles, p.poses(n), p.about, size)) for p in parts]

    def layer(move):
        if move not in known:
            known[move] = split(projector(angles, straight(n, *move), size=size))
        return known[move]

    def solved(moves):
        a_fit, a_test = (hstack(a).tocsr() for a in zip(*fixed, *map(layer, [(0, 0), *moves])))
        x = solve(a_fit, y_fit, 40, .02 * size * y_fit.max())
        return a_fit @ x, a_test @ x

    def error(moves):
        return float(np.linalg.norm(solved(moves)[1] - y_test) / np.linalg.norm(y_test))

    def gains(moves, candidates):
        """How much of the misfit left by some moves each candidate's own back-projection could explain."""
        shadow = solved(moves)[0]
        left, shadow, gain = y_fit - shadow, shadow / np.linalg.norm(shadow), {}
        for move in candidates:
            a = layer(move)[0]
            own = a @ np.maximum(a.T @ left, 0)
            own -= (own @ shadow) * shadow
            gain[move] = max(own @ left, 0) / (np.linalg.norm(own) + 1e-9)
        return gain

    def descend(err, moves):
        for step, sweeps in (8, 6), (4, 6), (2, 3):
            for _ in range(sweeps):
                before = err
                for i, (x, y) in enumerate(moves):
                    near = [(x + a * step, y + b * step) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
                    gain = gains([*moves[:i], *moves[i + 1:]], near)
                    tried = [(error([*moves[:i], m, *moves[i + 1:]]), m) for m in sorted(near, key=gain.get)[-2:]]
                    err, best = min([(err, (x, y)), *tried])
                    moves = [*moves[:i], best, *moves[i + 1:]]
                if err == before:
                    break
        return err, sorted(moves)

    ticks, chains = range(-reach, reach + 1, 8), [[]]
    on_grid = [(x, y) for x in ticks for y in ticks if x * x + y * y <= reach ** 2]
    while len(chains[0]) < most:
        grown = []
        for moves in chains:
            gain = gains(moves, on_grid)
            peaks = [(x, y) for x, y in on_grid
                     if all(gain[x, y] >= gain.get((x + a, y + b), 0) for a in (-8, 0, 8) for b in (-8, 0, 8))]
            scored = [(error([*moves, m]), m) for m in sorted(peaks, key=gain.get)[-6:]]
            grown += [descend(e, [*moves, m]) for e, m in near_best(scored)]
        grown = near_best(grown)
        if (0, 0) in grown[0][1]:
            break
        chains = [moves for _, moves in grown if (0, 0) not in moves]
    return chains[0]


def near_best(scored, most=3):
    """The lowest few (error, choice) pairs within a tenth of the lowest, each choice once."""
    scored = [s for i, s in enumerate(sorted(scored)) if s not in sorted(scored)[:i]]
    return [s for s in scored[:most] if s[0] <= 1.1 * scored[0][0]]


def pieces(rays, angles, train, parts, moves, least=.2, most=6):
    """The heaviest separate pieces of the new moving layers as parts, leaving out those far lighter than the heaviest.

    A layer of nothing but noise falls into dozens of specks, too many to refine together.
    """
    n, found, middle = len(angles), [], np.linspace(-.5, .5, KNOTS)
    a = hstack([projector(angles, p.poses(n), p.about) for p in parts]
               + [projector(angles, straight(n, *m)) for m in [(0, 0), *moves]]).tocsr()[exposures(train)]
    images = solve(a, rays[train].ravel(), 80, .02 * rays[train].max()).reshape(-1, N, N)
    for image, (x, y) in zip(images[len(parts) + 1:], moves):
        soft = gaussian_filter(image, .7)
        names, count = label(soft > .3 * np.percentile(soft, 99.5))
        for i in range(1, count + 1):
            weight = np.where(names == i, image, 0).ravel()
            about = np.array([weight @ g for g in grid()]) / weight.sum()
            pixels = np.nonzero(binary_dilation(names == i, iterations=2).ravel())[0]
            numbers = np.r_[middle * np.hypot(x, y), 20 * np.arctan2(y, x), np.zeros(KNOTS)]
            found.append((weight.sum(), Part(pixels, about, numbers)))
    heaviest = max([w for w, _ in found] + [i.sum() for i in images[:len(parts)]], default=0)
    found = sorted(found, key=lambda f: -f[0])[:most]
    return [part for weight, part in found if weight > least * heaviest]


def refine(rays, angles, train, test, parts, steps=16):
    """Settle all images, paths and turns together; returns the parts, their images (still first) and the test error.

    Each step treats a small change of the numbers as extra columns beside the pixels. The images are solved with those
    directions hidden, so an image never blurs to make up for a path that is off.
    """
    n, m, y, sparsity = len(angles), 2 * KNOTS + 1, rays.ravel().astype(float), .02 * rays[train].max()
    fit, check = exposures(train), exposures(test)
    cuts, x, best, falls = np.cumsum([N * N] + [len(p.pixels) for p in parts]), None, (np.inf,), []
    bends = np.zeros((2 * (KNOTS - 2), m))  # keeps speed and turning smooth
    bends[:KNOTS - 2, :KNOTS] = bends[KNOTS - 2:, -KNOTS:] = np.diff(np.eye(KNOTS), 2, axis=0)
    steady = np.vstack([np.kron(np.eye(len(parts)), bends), .3 * np.eye(m * len(parts))])
    for step in range(steps + 1):
        a = hstack([projector(angles)] + [projector(angles, p.poses(n), p.about, only=p.pixels) for p in parts]).tocsr()
        if x is None:
            x = solve(a[fit], y[fit], 60, sparsity)
        off = a @ x - y
        err, unseen = (float(np.linalg.norm(off[k]) / np.linalg.norm(y[k])) for k in (fit, check))
        if err < best[0]:
            best = err, unseen, parts, x
        falls.append(best[0])
        if step == steps or not parts or falls[-1] > .99 * falls[max(step - 3, 0)] and step > 2:
            break
        slopes = []
        for p, image in zip(parts, np.split(x, cuts)[1:]):
            lit = image > 0
            shadow = lambda pose: (projector(angles, pose, p.about, only=p.pixels[lit]) @ image[lit]).reshape(n, N)
            by_pose = np.stack([(shadow(p.poses(n) + d) - shadow(p.poses(n) - d)) / (2 * d.max())
                                for d in np.diag([.5, .5, .5 / p.radius()])], 2)
            poses = lambda d: line(n, p.numbers + d, p.about, p.radius())
            by_number = np.stack([(poses(d) - poses(-d)) / .02 for d in .01 * np.eye(m)], 2)
            slopes.append((by_pose @ by_number).reshape(n * N, m))
        slopes = np.concatenate(slopes, 1)[fit]
        hold = steady * .02 * ((slopes ** 2).sum() / slopes.shape[1]) ** .5
        wide, target = vstack([a[fit], csr_matrix((len(hold), a.shape[1]))]).tocsr(), np.r_[y[fit], np.zeros(len(hold))]
        q, r = np.linalg.qr(np.vstack([slopes, hold]))
        x = solve(wide, target, 40, sparsity, x, q.astype("f4"))
        change = np.linalg.solve(r, q.T @ (target - wide @ x))
        change *= min(1, 2 / abs(change).max())
        parts = [p._replace(numbers=p.numbers + d) for p, d in zip(parts, change.reshape(-1, m))]
    _, unseen, parts, x = best
    images = np.zeros((len(parts) + 1, N * N))
    for image, pixels, values in zip(images, [slice(None)] + [p.pixels for p in parts], np.split(x, cuts)):
        image[pixels] = values
    return parts, images.reshape(-1, N, N), unseen


def try_turns(rays, angles, train, test, parts):
    """Refine, then again with each part first turned further either way, since a wrong turn can get stuck."""
    best = refine(rays, angles, train, test, parts)
    for i in range(len(parts)):
        for turn in (-1, 1):
            tried, part = list(best[0]), best[0][i]
            numbers = part.numbers.copy()
            numbers[-KNOTS:] += np.linspace(-.5, .5, KNOTS) * turn * part.radius()
            tried[i] = part._replace(numbers=numbers)
            best = min(best, refine(rays, angles, train, test, tried), key=lambda result: result[2])
    return best


def prune(rays, angles, train, test, parts, err, gain):
    """Drop parts, least useful first, that the test exposures hardly miss."""
    while parts:
        rest = min((refine(rays, angles, train, test, parts[:i] + parts[i + 1:]) for i in range(len(parts))),
                   key=lambda result: result[2])
        if rest[2] * gain > err:
            break
        parts, _, err = rest
    return parts, err


def search(rays, angles, train, test, gain=.9, reach=48):
    """All moving parts, found until a further one no longer cuts the error on the test exposures by a tenth."""
    parts, _, err = refine(rays, angles, train, test, [])
    while True:
        new = pieces(rays, angles, train, parts, rough(rays, angles, train, test, parts, reach=reach))
        if not new:
            return parts
        more, _, new_err = try_turns(rays, angles, train, test, parts + new)
        more, new_err = prune(rays, angles, train, test, more, new_err, gain)
        if new_err > gain * err:
            return parts
        parts, err = more, new_err
