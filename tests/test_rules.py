"""Optional score rules: off by default, each moves the score the intended way."""

import dataclasses
import importlib.util
import os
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


def test_basal_lowers_a_known_body_by_the_formula():
    m = _m(n_servos=6, mass=1.5)
    base = fitness.task_score([m], "forward")
    rules.set_active(["basal"])
    cost = rules.BASAL_PER_SERVO * 6 + rules.BASAL_PER_KG * 1.5
    assert cost > 0.0
    assert fitness.task_score([m], "forward") == pytest.approx(base - cost)


def test_basal_is_charged_once_per_evaluation():
    straight = _m(n_servos=8, mass=2.0)
    ms = _steer(_turn(1.0), _turn(-1.0), straight=straight)
    base = fitness.task_score(ms, "steer")
    per_episode = fitness.score(straight, "forward")
    rules.set_active(["basal"])
    cost = rules.BASAL_PER_SERVO * 8 + rules.BASAL_PER_KG * 2.0
    # one deduction for the whole evaluation, not one for each of its episodes
    assert fitness.task_score(ms, "steer") == pytest.approx(base - cost)
    # and an episode's own score is untouched (basal is a task-level cost)
    assert fitness.score(straight, "forward") == pytest.approx(per_episode)


def test_episode_reports_the_basal_terms():
    morph = mo.decode(mo.encode(mo.template(2, wheels=False, yaw=True)))
    ep = Episode(morph, te.TERRAINS["flat"](), seconds=0.2)
    m = ep.run(np.full(co.CTRL_LENGTH, 0.5))
    assert m.n_servos == morph.n_servos
    assert m.mass == pytest.approx(ep.mass)
    assert m.mass > 0.0


def _grounded(ms, share):
    return [dataclasses.replace(m, body_ground=share) for m in ms]


def test_walk_leaves_a_walking_robot_alone():
    ms = _steer(_turn(1.0, dx=0.5), _turn(-1.0, dx=0.5))
    assert all(m.body_ground == 0.0 for m in ms)
    base = fitness.task_score(ms, "steer")
    rules.set_active(["walk"])
    assert fitness.task_score(ms, "steer") == pytest.approx(base)


def test_walk_gives_no_credit_to_a_robot_on_its_torso():
    walking = _steer(_turn(1.0, dx=0.5), _turn(-1.0, dx=0.5))
    ms = _grounded(walking, 1.0)
    rules.set_active(["walk"])
    assert fitness.task_score(ms, "steer") == pytest.approx(0.0)
    # the rule is a steer-task rule: a single episode's forward score is untouched
    assert fitness.score(ms[1], "forward") == pytest.approx(
        fitness.score(walking[1], "forward"))


def test_walk_halves_credit_at_half_the_episode_on_the_ground():
    walking = _steer(_turn(1.0, dx=0.5), _turn(-1.0, dx=0.5))
    base = fitness.task_score(walking, "steer")
    rules.set_active(["walk"])
    assert base > 0.0
    assert fitness.task_score(_grounded(walking, 0.5), "steer") == pytest.approx(0.5 * base)


def test_walk_is_a_rule_name_train_accepts(monkeypatch, tmp_path):
    assert rules.normalise(["walk"]) == ("walk",)
    with pytest.raises(ValueError, match="unknown rule"):
        rules.normalise(["walking"])
    train = _train()
    calls = []
    monkeypatch.setattr(train.evolve, "run",
                        lambda **kw: calls.append(kw) or evolve.Archive(terrains="flat"))
    monkeypatch.setattr(sys, "argv",
                        _TRAIN_ARGS + ["--out", str(tmp_path), "--rules", "walk"])
    train.main()
    assert calls[-1]["score_rules"] == ("walk",)


def _train():
    path = os.path.join(os.path.dirname(__file__), "..", "experiments", "train.py")
    spec = importlib.util.spec_from_file_location("train_rules", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_TRAIN_ARGS = ["train.py", "--init", "1", "--batches", "0", "--batch-size", "1",
               "--workers", "1", "--variants", "0", "--seconds", "1"]


def test_walk_run_is_stored_and_a_resume_refuses_another_rule(tmp_path):
    a = evolve.run(terrains="flat", n_init=1, n_batches=0, batch_size=1,
                   budget_init=2, budget_child=2, workers=1, seed=9,
                   episode_seconds=0.3, variants=0, out_dir=str(tmp_path / "a"),
                   score_rules=("walk",))
    assert a.rules == ("walk",)
    path = str(tmp_path / "a" / "archive.pkl")
    with pytest.raises(ValueError, match="--rules"):
        evolve.run(resume=path, n_batches=0, workers=1, seed=9,
                   out_dir=str(tmp_path / "b"), score_rules=("tilt",))
    again = evolve.run(resume=path, n_batches=0, workers=1, seed=9,
                       out_dir=str(tmp_path / "c"))
    assert again.rules == ("walk",)
