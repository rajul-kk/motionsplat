"""Verdict of gate M3, as registered here: python gates/m3/verdict.py [folder of the runs, default runs/m3]"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from m1.verdict import changed  # noqa: E402

PATH_PX, OFFSET_PX, RIGHT = 1, 3, 18
PLAN = {f"p{parts}_s{seed}_n0": dict(seed=seed, parts=parts, noise=0)
        for parts, seeds in ((2, range(1000, 1020)), (0, range(1020, 1025))) for seed in seeds}


def problems(runs):
    """Why the runs cannot be judged."""
    bad = [f"{name}: no complete run" for name in PLAN if name not in runs]
    for name, r in runs.items():
        bad += [f"{name}: {k} is {r.get(k)}, planned {v}" for k, v in PLAN[name].items() if r.get(k) != v]
        if not np.isfinite(r["unseen_error"]):
            bad.append(f"{name}: the fit diverged")
    return bad


def right(r):
    """Whether a scene has exactly its true parts, each on its own true path."""
    return r["found"] == r["parts"] and all(e["rms"] <= PATH_PX and e["offset"] <= OFFSET_PX for e in r["errors"])


def judge(runs):
    """PASS or FAIL with the scenes behind it."""
    wrong = [name for name, r in runs.items() if not right(r)]
    moving = sum(right(r) for r in runs.values() if r["parts"])
    checks = dict(moving_scenes=moving >= RIGHT, still_scenes=all(right(r) for r in runs.values() if not r["parts"]))
    return dict(verdict="PASS" if all(checks.values()) else "FAIL", checks=checks, moving_scenes_right=moving,
                wrong_scenes=wrong, runs=runs,
                limits=dict(path_px=PATH_PX, offset_px=OFFSET_PX, moving_scenes_right=RIGHT))


def load(folder):
    """The finished, readable runs."""
    runs = {}
    for name in PLAN:
        try:
            runs[name] = json.loads((folder / f"{name}.json").read_text())
        except (OSError, ValueError):  # missing or cut off
            continue
    return runs


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs/m3"
    runs = load(folder)
    bad = changed(json.loads((HERE / "pins.json").read_text())) or problems(runs)
    result = dict(verdict="INVALID", problems=bad) if bad else judge(runs)
    (HERE / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
