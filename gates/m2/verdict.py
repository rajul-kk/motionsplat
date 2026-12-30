"""Verdict of gate M2, as registered here: python gates/m2/verdict.py [folder of the runs, default runs/m2]"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
from m1.verdict import changed  # noqa: E402

RAY_RATIO, SLICE_PX, AXIS_PX = 1.25, 1, .15
PLAN = {"one_turn": dict(scan="cont360", seed=3), "still": dict(scan="static", seed=3)}


def problems(runs):
    """Why the runs cannot be judged."""
    bad = [f"{name}: no complete run" for name in PLAN if name not in runs]
    for name, r in runs.items():
        bad += [f"{name}: {k} is {r.get(k)}, planned {v}" for k, v in PLAN[name].items() if r.get(k) != v]
        if not np.isfinite(r["held_out_error"]):
            bad.append(f"{name}: the fit diverged")
    return bad


def judge(runs):
    """PASS or FAIL with the numbers behind it; a missed motion has no path, so it fails."""
    one, still = runs["one_turn"], runs["still"]
    ratio = one["held_out_error"] / still["held_out_error"]
    found = one["motion_found"]
    in_slice, axis = (one["path_error_px"]["middle"], one["axis_error_px"]) if found else (None, None)
    checks = dict(ray_error=ratio <= RAY_RATIO, path_in_slice=found and in_slice <= SLICE_PX,
                  path_along_axis=found and axis <= AXIS_PX, still_object_stays_still=not still["motion_found"])
    return dict(verdict="PASS" if all(checks.values()) else "FAIL", checks=checks, ray_error_ratio=ratio,
                path_in_slice_px=in_slice, path_along_axis_px=axis,
                limits=dict(ray_error_ratio=RAY_RATIO, path_in_slice_px=SLICE_PX, path_along_axis_px=AXIS_PX), runs=runs)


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
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs/m2"
    runs = load(folder)
    bad = changed(json.loads((HERE / "pins.json").read_text())) or problems(runs)
    result = dict(verdict="INVALID", problems=bad) if bad else judge(runs)
    (HERE / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
