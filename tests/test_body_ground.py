"""
test_body_ground.py
-------------------
The share of control ticks the body itself (not a foot, wheel or tip) touches
the ground: measured in the Python loop and in the compiled one, near 1 for a
body lying on its torso, near 0 for one standing on its wheels, and the reason
a wheeled robot that drags its torso is named "belly" and no longer "roll".
"""

import mujoco
import numpy as np
import pytest

from darwinbot import builder
from darwinbot import controller as co
from darwinbot import evolve
from darwinbot import fastloop
from darwinbot import morphology as mo
from darwinbot.sim import Behaviour, Episode, body_geoms, touch_geoms
from darwinbot.terrain import flat

LEGS = mo.encode(mo.template(2, wheels=False, yaw=True))
WHEELS = mo.encode(mo.template(1, wheels=True, yaw=True, wheel_rad=0.06))


def _ctrl(morph, amp=0.0, wheel=0.5, sigma=0.5):
    """Mid genes everywhere; joints get `amp` on both harmonics, wheels `wheel`."""
    ctrl = np.full(co.CTRL_LENGTH, 0.5)
    for act in morph.layout():
        b = co.node_base(act.slot)
        if act.kind == "wheel":
            ctrl[b + co.OFFSET] = wheel
        else:
            ctrl[b + co.AMP1] = amp
            ctrl[b + co.AMP2] = amp
            ctrl[b + co.SIGMA] = sigma
    return ctrl


@pytest.mark.parametrize("genes", [LEGS, WHEELS])
def test_compiled_loop_counts_the_same_body_ground(monkeypatch, genes):
    """The bodies of tests/test_fastloop.py: the compiled loop counts the same
    ticks as the Python loop."""
    if fastloop._info() is None:
        pytest.skip("compiled loop unavailable on this platform")
    morph = mo.decode(genes)
    ep = Episode(morph, flat(), 2.0)
    ctrl = co.random_controller(np.random.default_rng(5))
    monkeypatch.setenv("DARWINBOT_PY_LOOP", "1")
    ref = ep.run(ctrl)
    monkeypatch.delenv("DARWINBOT_PY_LOOP")
    assert fastloop.prepare(ep) is not None
    fast = ep.run(ctrl)
    assert fast.body_ground == ref.body_ground
    assert 0.0 <= ref.body_ground <= 1.0


def test_a_body_on_its_torso_and_one_on_its_wheels():
    # no limbs at all: the torso itself rests on the ground
    flat_body = mo.Morphology(0.4, 0.2, {0: mo.Node(0, "core")})
    on_torso = Episode(flat_body, flat(), 2.0)
    assert on_torso.buildable
    m = on_torso.run(co.random_controller(np.random.default_rng(0)))
    assert m.body_ground > 0.8
    assert m.duty == 0.0             # no terminal point ever touches

    # wheels only, no drive: it stands on them and its body stays clear
    wheels = mo.decode(WHEELS)
    on_wheels = Episode(wheels, flat(), 2.0)
    m = on_wheels.run(_ctrl(wheels, amp=0.0, wheel=0.5))
    assert m.duty > 0.9 and m.wheel_share > 0.5
    assert m.body_ground < 0.05


def test_type_name_prefers_belly_over_roll():
    rolling = Behaviour(0.6, 0.3, 8.0, 0.9, 1.0, 4.0, 0.8)
    assert evolve.type_name(rolling).endswith("-belly")
    sliding = Behaviour(0.6, 0.3, 8.0, 0.9, 1.0, 4.0, 0.1)
    assert evolve.type_name(sliding).endswith("-roll")


def test_behaviour_of_takes_six_or_seven_values():
    old = Behaviour.of([0.6, 0.3, 8.0, 0.1, 2.5, 4.0])
    assert len(old) == 7 and old.body_ground == 0.0
    assert (old.duty, old.height, old.servos, old.wheel_share, old.cot, old.legs) == (
        0.6, 0.3, 8.0, 0.1, 2.5, 4.0)
    new = Behaviour.of([0.6, 0.3, 8.0, 0.1, 2.5, 4.0, 0.7])
    assert new.body_ground == 0.7
    assert Behaviour.of(old) is old


def _one_module(node):
    """A model of the core with a single module in slot 3."""
    morph = mo.Morphology(0.30, 0.20, {0: mo.Node(0, "core")})
    morph.nodes[1] = node
    xml, _ = builder.build_mjcf(morph, ranges={})
    return morph, mujoco.MjModel.from_xml_string(xml)


def _gid(model, name):
    g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert g >= 0, name
    return g


def _body_geom_ids(model, name):
    """Geom ids of the body called `name`."""
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    assert body >= 0, name
    first = model.body_geomadr[body]
    return list(range(first, first + model.body_geomnum[body]))


def _body_names(model, name):
    """Names of the geoms of a body (unnamed geoms as None)."""
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)
            for g in _body_geom_ids(model, name)]


def test_a_free_link_tip_and_its_cap_are_a_foot():
    morph, model = _one_module(mo.Node(1, "joint", 0, 3, 0.0, axis="pitch",
                                       length=0.10))
    body = set(body_geoms(model, morph))
    assert _gid(model, "tip1") not in body
    assert _gid(model, "cap1") not in body


def test_every_geom_of_a_claw_foot_is_a_foot():
    morph, model = _one_module(mo.Node(1, "foot", 0, 3, 0.0, foot_rad=0.02,
                                       foot_shape="claw"))
    body = set(body_geoms(model, morph))
    names = _body_names(model, "n1")
    assert "hub1" in names and sum(n is None for n in names) == 3   # the claws
    assert not any(_gid(model, n) in body for n in names if n is not None)
    assert not any(g in body for g in _body_geom_ids(model, "n1"))


@pytest.mark.parametrize("kind,names", [
    ("skid", ("skid1",)), ("tail", ("tail1", "tailtip1"))])
def test_a_passive_terminal_module_is_body(kind, names):
    morph, model = _one_module(mo.Node(1, kind, 0, 3, 0.0, length=0.08))
    body = set(body_geoms(model, morph))
    assert all(_gid(model, n) in body for n in names)


def test_a_segment_plate_is_body():
    morph, model = _one_module(mo.Node(1, "segment", 0, 1, 0.0, axis="pitch",
                                       length=0.12))
    assert _gid(model, "segment1") in set(body_geoms(model, morph))


def test_a_walker_standing_on_its_caps_has_duty():
    """The walker's tip boxes never reach the ground: it stands on the TPU caps
    of its free link ends, which now count as touches of their terminal point."""
    walker = mo.decode(LEGS)
    ep = Episode(walker, flat(), 2.0)
    m = ep.run(_ctrl(walker, amp=0.0))
    assert m.duty > 0.0
    assert m.body_ground < 0.05
    names = {mujoco.mj_id2name(ep.model, mujoco.mjtObj.mjOBJ_GEOM, int(g))
             for g in ep._cgeoms}
    assert any(n and n.startswith("cap") for n in names)


def test_terminal_touch_geoms_cover_the_whole_module():
    # a claw foot: every collision geom of the module body, hub included
    morph, model = _one_module(mo.Node(1, "foot", 0, 3, 0.0, foot_rad=0.02,
                                       foot_shape="claw"))
    geoms, tip = touch_geoms(model, morph)
    assert set(geoms) == set(_body_geom_ids(model, "n1"))
    assert set(tip) == {0}
    assert _gid(model, "hub1") in set(geoms)

    # a free link end: its tip box and its cap
    morph, model = _one_module(mo.Node(1, "joint", 0, 3, 0.0, axis="pitch",
                                       length=0.10))
    geoms, tip = touch_geoms(model, morph)
    assert {_gid(model, "tip1"), _gid(model, "cap1")} <= set(geoms)
    assert set(tip) == {0}
