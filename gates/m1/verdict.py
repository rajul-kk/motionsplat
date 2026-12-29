"""Verdict of gate M1, as registered here: python gates/m1/verdict.py [folder of the runs, default runs/m1]"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
BAR = 3  # dB
SEEDS = {30: 3, 33: 4, 39: 5}
PLAIN, RAISED = dict(epochs=10000, weights=[0, 0, .01]), dict(epochs=8000, weights=[.001, .0001, .001, .01])
PLAN = {f"{kind}_r{row}": dict(scan=scan, row=row, seed=seed, **more) for row, seed in SEEDS.items()
        for kind, scan, more in [("ours", "cont360", {}), ("still", "static", {}), ("plain", "cont360", PLAIN)]}
PLAN["raised_r30"] = dict(scan="cont360", row=30, seed=SEEDS[30], **RAISED)


def changed(pins):
    """Pinned files that are missing or differ; line endings in code do not count."""
    def sha(p):
        raw = p.read_bytes() if p.exists() else b""
        return hashlib.sha256(raw.replace(b"\r\n", b"\n") if p.suffix == ".py" else raw).hexdigest()
    return [f"{name} is missing or changed" for name, want in pins.items() if sha(ROOT / name) != want]


def problems(runs, plan=PLAN):
    """Why the runs cannot be judged; each run is its JSON plus 'rescored', the PSNR of its saved frames here."""
    bad = [f"{name}: no complete run" for name in plan if name not in runs]
    for name, r in runs.items():
        bad += [f"{name}: {k} is {r.get(k)}, planned {v}" for k, v in plan[name].items() if r.get(k) != v]
        saved = r["rival" if "epochs" in plan[name] else "ours"]["psnr"]
        if not abs(saved - r["rescored"]) <= .01:  # also catches NaN
            bad.append(f"{name}: saved frames score {r['rescored']:.3f} dB here, {saved:.3f} dB in the run")
        if "epochs" in plan[name] and not (len(r["psnr_every_100_epochs"]) == r["epochs"] // 100
                                           and np.isfinite(r["psnr_every_100_epochs"]).all()):
            bad.append(f"{name}: training scores are missing or not finite")
    return bad


def judge(runs):
    """PASS or FAIL with the numbers behind it."""
    rows = {}
    for row in SEEDS:
        ours, theirs = runs[f"ours_r{row}"], [runs[n] for n in (f"plain_r{row}", f"raised_r{row}") if n in runs]
        best = max(max(r["psnr_every_100_epochs"]) for r in theirs)
        rows[row] = dict(ours=ours["ours"]["psnr"], theirs=best, lead=ours["ours"]["psnr"] - best,
                         theirs_at_end=max(r["rival"]["psnr"] for r in theirs),
                         **{f"ours_{k}": v["psnr"] for k, v in ours["simpler"].items()},
                         path_error_px=ours["path_error_px"], motion_on_still=runs[f"still_r{row}"]["motion_found"])
    lead = float(np.mean([r["lead"] for r in rows.values()]))
    passed = lead >= BAR and not any(r["motion_on_still"] for r in rows.values())
    return dict(verdict="PASS" if passed else "FAIL", mean_lead_db=lead, bar_db=BAR,
                mean_lead_over_published_17_39_db=float(np.mean([r["ours"] for r in rows.values()])) - 17.39, rows=rows)


def load(folder, plan=PLAN):
    """The finished, readable runs, their saved frames scored again on this computer."""
    sys.path.insert(0, str(ROOT))
    from motion import data, score
    runs = {}
    for name, want in plan.items():
        file = folder / f"{name}.json"
        try:
            run = json.loads(file.read_text())
            with np.load(file.with_suffix(".npz")) as saved:
                frames = saved["frames"]
        except (OSError, ValueError, EOFError, zipfile.BadZipFile):  # missing or cut off
            continue
        runs[name] = dict(run, rescored=score.score(frames, data.load(want["scan"], want["row"])[2])["psnr"])
    return runs


def main():
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs/m1"
    bad = changed(json.loads((HERE / "pins.json").read_text()))
    runs = {} if bad else load(folder)
    bad = bad or problems(runs)
    result = dict(verdict="INVALID", problems=bad) if bad else judge(runs)
    (HERE / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
