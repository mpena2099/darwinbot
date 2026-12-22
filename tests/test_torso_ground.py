"""Metrics.torso_ground: the share of ticks the torso volume touches the ground."""
import numpy as np
import pytest

from darwinbot import controller as co
from darwinbot import fastloop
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
