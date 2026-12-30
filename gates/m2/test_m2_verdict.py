"""Checks on the M2 verdict with made-up runs: python -m pytest gates"""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("m2_verdict", Path(__file__).with_name("verdict.py"))
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def runs(ray=.025, in_slice=1., axis=.15):
    return dict(one_turn=dict(scan="cont360", seed=3, motion_found=True, held_out_error=ray, axis_error_px=axis,
                              path_error_px=dict(middle=in_slice, whole=9.)),
                still=dict(scan="static", seed=3, motion_found=False, held_out_error=.02))


def test_each_limit_fails_on_its_own():
    assert v.judge(runs())["verdict"] == "PASS"
    for miss, check in (dict(ray=.0251), "ray_error"), (dict(in_slice=1.01), "path_in_slice"), (dict(axis=.151), "path_along_axis"):
        got = v.judge(runs(**miss))
        assert got["verdict"] == "FAIL" and [k for k, ok in got["checks"].items() if not ok] == [check]


def test_missed_motion_and_motion_on_a_still_object_fail():
    missed, false_alarm = runs(), runs()
    missed["one_turn"] = dict(scan="cont360", seed=3, motion_found=False, held_out_error=.02)
    false_alarm["still"]["motion_found"] = True
    assert v.judge(missed)["verdict"] == v.judge(false_alarm)["verdict"] == "FAIL"


@pytest.mark.parametrize("change", [dict(seed=0), dict(scan="seq8x45"), dict(held_out_error=float("nan"))])
def test_a_run_that_broke_the_plan_cannot_be_judged(change):
    good = runs()
    assert not v.problems(good)
    good["one_turn"].update(change)
    assert len(v.problems(good)) == 1


def test_missing_and_cut_off_runs_do_not_count(tmp_path):
    (tmp_path / "still.json").write_text('{"scan": "sta')
    assert v.load(tmp_path) == {} and len(v.problems({})) == 2
