"""Metrics.torso_ground (the torso volume on the ground) and rule `torso`."""
import numpy as np
import pytest

from darwinbot import controller as co
from darwinbot import fastloop, fitness, rules
from darwinbot import morphology as mo
from darwinbot.sim import Episode
from darwinbot.terrain import flat

LEGS = mo.encode(mo.template(2, wheels=False, yaw=True))
WHEELS = mo.encode(mo.template(1, wheels=True, yaw=True, wheel_rad=0.06))


def test_a_torso_on_the_ground_and_one_on_wheels():
    flat_body = mo.Morphology(0.4, 0.2, {0: mo.Node(0, "core")})
    m = Episode(flat_body, flat(), 2.0).run(co.random_controller(np.random.default_rng(0)))
    assert m.torso_ground > 0.8
    assert m.torso_ground <= m.body_ground

    wheels = mo.decode(WHEELS)
    ctrl = np.full(co.CTRL_LENGTH, 0.5)
    for act in wheels.layout():      # joints still, wheels undriven (tests/test_body_ground.py)
        b = co.node_base(act.slot)
        if act.kind != "wheel":
            ctrl[b + co.AMP1] = ctrl[b + co.AMP2] = 0.0
    m = Episode(wheels, flat(), 2.0).run(ctrl)
    assert m.torso_ground < 0.05


@pytest.mark.parametrize("genes", [LEGS, WHEELS])
def test_compiled_loop_counts_the_same_torso_ground(monkeypatch, genes):
    if fastloop._info() is None:
        pytest.skip("compiled loop unavailable on this platform")
    ep = Episode(mo.decode(genes), flat(), 2.0)
    ctrl = co.random_controller(np.random.default_rng(5))
    monkeypatch.setenv("DARWINBOT_PY_LOOP", "1")
    ref = ep.run(ctrl)
    monkeypatch.delenv("DARWINBOT_PY_LOOP")
    assert fastloop.prepare(ep) is not None
    assert ep.run(ctrl).torso_ground == ref.torso_ground
    assert 0.0 <= ref.torso_ground <= 1.0


def test_rule_torso_cuts_like_walk_with_the_torso_share():
    import dataclasses
    flat_body = mo.Morphology(0.4, 0.2, {0: mo.Node(0, "core")})
    base = Episode(flat_body, flat(), 0.5).run(np.full(co.CTRL_LENGTH, 0.5))
    m = dataclasses.replace(base, progress=0.5, dx=0.5, fell=False,
                            body_ground=0.8, torso_ground=0.5)
    try:
        rules.set_active(())
        assert fitness.walk_cut(0.5, m) == 0.0
        rules.set_active(("torso",))
        c = fitness.credit(0.5, m)
        assert c > 0
        assert fitness.walk_cut(0.5, m) == pytest.approx(0.5 * c)
        rules.set_active(("walk", "torso"))
        assert fitness.walk_cut(0.5, m) == pytest.approx(0.8 * c)
    finally:
        rules.set_active(())


def test_warp_refuses_the_torso_rule(tmp_path):
    from darwinbot import evolve
    with pytest.raises(ValueError, match="torso"):
        evolve.run(device="warp", score_rules=("torso",), out_dir=str(tmp_path))
