"""Metrics.load and the score rule `electric`: torque held costs energy, not only work."""

import numpy as np
import pytest

from darwinbot import controller as co
from darwinbot import fastloop, fitness, power, rules
from darwinbot import morphology as mo
from darwinbot.sim import Episode, Metrics
from darwinbot.terrain import flat


@pytest.fixture(autouse=True)
def _no_rules():
    rules.set_active(())
    yield
    rules.set_active(())


def _metrics(**kw):
    base = dict(dx=1.0, dy=0.0, energy=0.0, fell=False, unstable=False,
                duration=8.0, mass=2.0, n_servos=4)
    return Metrics(**{**base, **kw})


def test_energy_matches_the_power_report():
    ep = Episode(mo.template(2), flat(), 2.0)
    ctrl = co.random_controller(np.random.default_rng(3))
    m = ep.run(ctrl)
    p = power.estimate(ep, ctrl, 2.0)
    watts = (p.mean_a - power.ELECTRONICS_A) * power.BATTERY_V
    assert not m.fell and m.load > 0
    assert fitness.electric_energy(m) == pytest.approx(watts * m.duration, rel=0.01)


def test_compiled_loop_sums_the_same_load(monkeypatch):
    if fastloop._info() is None:
        pytest.skip("compiled loop unavailable on this platform")
    ep = Episode(mo.template(3), flat(), 2.0)
    ctrl = co.random_controller(np.random.default_rng(5))
    monkeypatch.setenv("DARWINBOT_PY_LOOP", "1")
    ref = ep.run(ctrl)
    monkeypatch.delenv("DARWINBOT_PY_LOOP")
    assert fastloop.prepare(ep) is not None
    assert ep.run(ctrl).load == ref.load > 0


def test_holding_a_load_is_free_by_default_and_costs_under_the_rule():
    slack, holding = _metrics(), _metrics(load=16.0)
    assert fitness.score(slack) == fitness.score(holding)
    rules.set_active(["electric"])
    assert fitness.score(holding) < fitness.score(slack) < 1.0   # idle current is charged too


def test_the_rule_replaces_the_mechanical_term():
    rules.set_active(["electric"])
    assert fitness.score(_metrics(energy=50.0)) == fitness.score(_metrics(energy=0.0))


def test_steer_task_charges_it_in_every_episode():
    rules.set_active(["electric"])
    ms = [_metrics() for _ in range(4)]
    base = fitness.task_score(ms, "steer")
    for i in range(4):
        loaded = list(ms)
        loaded[i] = _metrics(load=16.0)
        assert fitness.task_score(loaded, "steer") < base
