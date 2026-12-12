"""Optional score rules: off by default, each moves the score the intended way."""

import importlib.util
import os
import pickle
import sys

import numpy as np
import pytest

from darwinbot import controller as co
from darwinbot import evolve, fitness, rules
from darwinbot import morphology as mo
from darwinbot import terrain as te
from darwinbot.sim import Episode, Metrics


@pytest.fixture(autouse=True)
def reset():
    rules.set_active(())
    yield
    rules.set_active(())


def _m(dx=0.3, dy=0.0, yaw=0.0, mass=1.0, **kw):
    return Metrics(dx=dx, dy=dy, energy=0.0, fell=False, unstable=False,
                   duration=8.0, mass=mass, yaw=yaw, **kw)


def _steer(left, right, straight=None):
    # straight, left, right, then straight at half speed
    return [straight or _m(), left, right, _m()]


def _turn(yaw_towards, dx=0.2):
    # command -1 (left) wants yaw > 0, command +1 (right) wants yaw < 0
    return _m(dx=dx, yaw=yaw_towards)


def test_names_default_off_and_archive():
    assert not any(rules.active(n) for n in rules.NAMES)
    with pytest.raises(ValueError):
        rules.normalise(["nonsense"])
    assert rules.normalise(["slip", "worse_turn"]) == ("worse_turn", "slip")
    assert evolve.Archive(terrains="flat").rules == ()
    a = evolve.Archive(terrains="flat")
    state = dict(a.__dict__)
    del state["rules"]
    b = evolve.Archive.__new__(evolve.Archive)
    b.__setstate__(state)
    assert b.rules == ()


def test_no_rule_keeps_current_score():
    ms = _steer(_turn(1.0), _turn(-0.2), _m(tilt=0.4, slip=2.0, servo_ground=1.0))
    base = fitness.task_score(ms, "steer")
    full = max(fitness.up(ms[0].progress, ms[0]), 0.0)
    slow = max(fitness.up(ms[3].progress, ms[3]), 0.0)
    half = (fitness.SPEED_ASKED * full - abs(slow - fitness.SPEED_ASKED * full)
            - fitness.ENERGY_W * ms[3].energy / (ms[3].mass * fitness.G))
    expected = 0.4 * fitness.score(ms[0], "forward") + 0.2 * (
        fitness.up(0.2, ms[1]) + fitness.up(0.2 * 0.2, ms[2])) + 0.2 * half
    assert base == pytest.approx(expected)
    assert fitness.score(_m(tilt=0.4, slip=2.0, servo_ground=1.0)) == pytest.approx(0.3)


def test_worse_turn_lowers_one_sided_robot():
    ms = _steer(_turn(1.0, dx=0.5), _turn(0.0, dx=0.5))   # turns left only
    base = fitness.task_score(ms, "steer")
    rules.set_active(["worse_turn"])
    assert fitness.task_score(ms, "steer") < base
    both = _steer(_turn(1.0, dx=0.5), _turn(-1.0, dx=0.5))
    rules.set_active(())
    b2 = fitness.task_score(both, "steer")
    rules.set_active(["worse_turn"])
    assert fitness.task_score(both, "steer") == pytest.approx(b2)   # symmetric robot unchanged


def test_turn_forward_drops_reverse_curve():
    rev = _steer(_turn(1.0, dx=-0.5), _turn(-1.0, dx=-0.5))
    fwd = _steer(_turn(1.0, dx=0.5), _turn(-1.0, dx=0.5))
    base_rev = fitness.task_score(rev, "steer")
    rules.set_active(["turn_forward"])
    assert fitness.task_score(rev, "steer") < base_rev
    rules.set_active(())
    base_fwd = fitness.task_score(fwd, "steer")
    rules.set_active(["turn_forward"])
    assert fitness.task_score(fwd, "steer") == pytest.approx(base_fwd)


@pytest.mark.parametrize("rule,field", [("tilt", "tilt"), ("slip", "slip"),
                                        ("servo_ground", "servo_ground")])
def test_penalty_rules(rule, field):
    clean, dirty = _m(), _m(**{field: 0.5})
    assert fitness.score(clean) == fitness.score(dirty)      # off: ignored
    rules.set_active([rule])
    assert fitness.score(dirty) < fitness.score(clean)
    assert fitness.score(clean) == pytest.approx(0.3)
    rules.set_active([rule])


def test_episode_measures_new_metrics():
    morph = mo.decode(mo.encode(mo.template(2, wheels=False, yaw=True)))
    ep = Episode(morph, te.TERRAINS["flat"](), seconds=1.5)
    ctrl = np.full(co.CTRL_LENGTH, 0.5)
    m = ep.run(ctrl)
    assert 0.0 <= m.tilt < 0.5
    assert m.slip >= 0.0 and np.isfinite(m.slip)
    assert 0.0 <= m.servo_ground <= 1.0


def test_basal_keeps_a_share_of_a_known_body():
    m = _m(n_servos=6, n_parts=8)        # 8 modules, 2 of them without a servo
    base = fitness.task_score([m], "forward")
    assert base > 0
    rules.set_active(["basal"])
    f = 6 * rules.BASAL_SERVO_SHARE + 2 * rules.BASAL_PART_SHARE
    assert fitness.task_score([m], "forward") == pytest.approx(base * (1 - f))


def test_basal_is_charged_once_per_evaluation():
    straight = _m(n_servos=8, n_parts=8)
    ms = _steer(_turn(1.0), _turn(-1.0), straight=straight)
    base = fitness.task_score(ms, "steer")
    per_episode = fitness.score(straight, "forward")
    rules.set_active(["basal"])
    f = 8 * rules.BASAL_SERVO_SHARE       # every part carries a servo
    # one deduction for the whole evaluation, not one for each of its episodes
    assert fitness.task_score(ms, "steer") == pytest.approx(base * (1 - f))
    # and an episode's own score is untouched (basal is a task-level cost)
    assert fitness.score(straight, "forward") == pytest.approx(per_episode)


def test_episode_reports_the_basal_terms():
    morph = mo.decode(mo.encode(mo.template(2, wheels=False, yaw=True)))
    ep = Episode(morph, te.TERRAINS["flat"](), seconds=0.2)
    m = ep.run(np.full(co.CTRL_LENGTH, 0.5))
    assert m.n_servos == morph.n_servos
    assert m.mass == pytest.approx(ep.mass)
    assert m.mass > 0.0


def test_a_rule_name_train_accepts_is_stored(monkeypatch, tmp_path):
    assert rules.normalise(["tilt"]) == ("tilt",)
    with pytest.raises(ValueError, match="unknown rule"):
        rules.normalise(["walk"])          # removed in release 5
    train = _train()
    calls = []
    monkeypatch.setattr(train.evolve, "run",
                        lambda **kw: calls.append(kw) or evolve.Archive(terrains="flat"))
    monkeypatch.setattr(sys, "argv",
                        _TRAIN_ARGS + ["--out", str(tmp_path), "--rules", "tilt"])
    train.main()
    assert calls[-1]["score_rules"] == ("tilt",)


def _train():
    path = os.path.join(os.path.dirname(__file__), "..", "experiments", "train.py")
    spec = importlib.util.spec_from_file_location("train_rules", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_TRAIN_ARGS = ["train.py", "--init", "1", "--batches", "0", "--batch-size", "1",
               "--workers", "1", "--variants", "0", "--seconds", "1"]


def test_run_stores_its_rules_and_a_resume_refuses_another(tmp_path):
    a = evolve.run(terrains="flat", n_init=1, n_batches=0, batch_size=1,
                   budget_init=2, budget_child=2, workers=1, seed=9,
                   episode_seconds=0.3, variants=0, out_dir=str(tmp_path / "a"),
                   score_rules=("tilt",))
    assert a.rules == ("tilt",)
    path = str(tmp_path / "a" / "archive.pkl")
    with pytest.raises(ValueError, match="--rules"):
        evolve.run(resume=path, n_batches=0, workers=1, seed=9,
                   out_dir=str(tmp_path / "b"), score_rules=("slip",))
    again = evolve.run(resume=path, n_batches=0, workers=1, seed=9,
                       out_dir=str(tmp_path / "c"))
    assert again.rules == ("tilt",)


def _saved(tmp_path, score_rules, score=None, name="old.pkl"):
    a = evolve.Archive(terrains="flat", rules=tuple(score_rules), score=score or {})
    path = str(tmp_path / name)
    with open(path, "wb") as f:
        pickle.dump(a, f)
    return path


def test_archive_with_a_removed_rule_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="torso"):
        evolve.load_archive(_saved(tmp_path, ("torso",)))
    with pytest.raises(SystemExit, match="walk"):
        evolve.load_archive(_saved(tmp_path, ("walk",), name="b.pkl"))


def test_archive_with_the_absolute_basal_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="absolute"):
        evolve.load_archive(_saved(tmp_path, ("basal",), {"basal_mode": "absolute"}))
    with pytest.raises(SystemExit, match="absolute"):   # the old default, unrecorded
        evolve.load_archive(_saved(tmp_path, ("basal",), name="b.pkl"))


def test_archive_with_the_relative_basal_opens(tmp_path):
    a = evolve.load_archive(_saved(tmp_path, ("basal",), {"basal_mode": "relative"}))
    assert a.rules == ("basal",)
