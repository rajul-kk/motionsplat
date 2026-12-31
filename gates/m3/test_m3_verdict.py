"""Checks on the M3 verdict with made-up runs: python -m pytest gates"""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("m3_verdict", Path(__file__).with_name("verdict.py"))
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def runs(wrong=0, **error):
    """All planned runs at the very edge of the limits, with an error in the first few moving ones."""
    made = {name: dict(plan, found=plan["parts"], unseen_error=.03,
                       errors=[dict(rms=1., offset=3., turn_at_rim=9.) for _ in range(plan["parts"])])
            for name, plan in v.PLAN.items()}
    for r in list(made.values())[:wrong]:
        r["errors"][1].update(error)
    return made


def test_plan_is_twenty_moving_and_five_still_scenes():
    assert [sum(p["parts"] == k for p in v.PLAN.values()) for k in (2, 0)] == [20, 5]


@pytest.mark.parametrize("error", [dict(rms=1.01), dict(offset=3.01)])
def test_two_wrong_scenes_pass_and_three_fail(error):
    assert v.judge(runs())["moving_scenes_right"] == 20
    assert v.judge(runs(2, **error))["verdict"] == "PASS" and v.judge(runs(3, **error))["verdict"] == "FAIL"


@pytest.mark.parametrize("found, errors", [(3, [dict(rms=0, offset=0)] * 2), (1, [dict(rms=0, offset=0), None])])
def test_extra_and_missed_parts_make_a_scene_wrong(found, errors):
    assert not v.right(dict(parts=2, found=found, errors=errors))


def test_one_false_alarm_on_a_still_scene_fails():
    made = runs()
    made["p0_s1024_n0"]["found"] = 1
    assert v.judge(made)["verdict"] == "FAIL"


@pytest.mark.parametrize("change", [dict(seed=7), dict(noise=1), dict(unseen_error=float("nan"))])
def test_a_run_that_broke_the_plan_cannot_be_judged(change):
    made = runs()
    assert not v.problems(made)
    made["p2_s1000_n0"].update(change)
    assert len(v.problems(made)) == 1


def test_missing_and_cut_off_runs_do_not_count(tmp_path):
    for name, r in runs().items():
        (tmp_path / f"{name}.json").write_text(json.dumps(r))
    (tmp_path / "p2_s1000_n0.json").write_text('{"seed": 10')
    (tmp_path / "p2_s1001_n0.json").unlink()
    assert len(v.problems(v.load(tmp_path))) == 2
