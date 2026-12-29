"""Checks on the verdict with made-up runs: python -m pytest gates"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("m1_verdict", Path(__file__).with_name("verdict.py"))
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def runs(ours=19., theirs=16.):
    made = {}
    for name, plan in v.PLAN.items():
        if "epochs" in plan:
            r = dict(rival=dict(psnr=theirs - 1), psnr_every_100_epochs=[theirs - 1] * (plan["epochs"] // 100))
            r["psnr_every_100_epochs"][5] = theirs
        else:
            r = dict(ours=dict(psnr=ours), motion_found=plan["scan"] != "static", path_error_px=None,
                     simpler=dict(no_motion=dict(psnr=14.), search=dict(psnr=18.)))
        made[name] = dict(plan, rescored=r.get("rival", r.get("ours"))["psnr"], **r)
    return made


def test_bar_uses_the_mean_lead_over_their_best_during_training():
    assert v.judge(runs())["verdict"] == "PASS" and v.judge(runs(18.99))["verdict"] == "FAIL"
    one_low = runs(19.5)
    one_low["ours_r39"]["ours"]["psnr"] = 18.
    assert v.judge(one_low)["mean_lead_db"] == pytest.approx(3) and v.judge(one_low)["verdict"] == "PASS"


def test_the_better_of_their_two_versions_counts():
    made = runs()
    made["raised_r30"]["psnr_every_100_epochs"][7] = 16.3
    result = v.judge(made)
    assert result["verdict"] == "FAIL" and result["rows"][30]["theirs"] == 16.3


def test_motion_on_a_still_object_fails():
    made = runs(25.)
    made["still_r33"]["motion_found"] = True
    assert v.judge(made)["verdict"] == "FAIL"


@pytest.mark.parametrize("name, change", [
    ("plain_r33", dict(epochs=2000)), ("ours_r30", dict(row=36)), ("still_r39", dict(rescored=18.9)),
    ("raised_r30", dict(rescored=float("nan"))), ("plain_r30", dict(psnr_every_100_epochs=[16.] * 99)),
    ("plain_r39", dict(psnr_every_100_epochs=[float("nan")] * 100)), ("ours_r39", None)])
def test_a_run_that_broke_the_plan_cannot_be_judged(name, change):
    made = runs()
    assert not v.problems(made)
    if change is None:
        del made[name]
    else:
        made[name].update(change)
    assert v.problems(made) and all(p.startswith(name) for p in v.problems(made))


def test_cut_off_files_count_as_no_run(tmp_path):
    np.savez_compressed(tmp_path / "whole.npz", frames=np.random.default_rng(0).random((9, 9, 9)))
    whole = (tmp_path / "whole.npz").read_bytes()
    for name, text, saved in [("ours_r30", '{"scan": "cont', whole), ("ours_r33", "{}", whole[:1000]),
                              ("ours_r39", "{}", b"")]:
        (tmp_path / f"{name}.json").write_text(text)
        (tmp_path / f"{name}.npz").write_bytes(saved)
    assert v.load(tmp_path) == {}


def test_changed_or_missing_files_are_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(v, "ROOT", tmp_path)
    (tmp_path / "a.py").write_bytes(b"x\r\n")
    same = "73cb3858a687a8494ca3323053016282f3dad39d42cf62ca4e79dda2aac7d9ac"  # of "x\n"
    assert not v.changed({"a.py": same}) and len(v.changed({"a.py": "0", "b.mat": same})) == 2
