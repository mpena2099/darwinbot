"""
test_splices.py
---------------
Links too long for the print bed are cut in two and bolted with straps.
"""

import itertools
from collections import Counter

import mujoco
import numpy as np
import pytest

from darwinbot import morphology as mo
from darwinbot import robot_file as rf
from darwinbot.export import (bom_rows, part_counts, plate_name, plate_part,
                              printed_plates, screw_counts)

BED_MM = 220.0


def _leg(bend, roll):
    return {"kind": "link", "length_mm": 120, "profile": "L", "bend_deg": bend,
            "roll_deg": roll}


def _pair():
    """A hip with a long bent leg on each side: one printed piece of 320 mm."""
    foot = {"slot": 0, "kind": "foot", "radius_mm": 12}
    doc = {"torso": {"length_mm": 200, "width_mm": 110}, "nodes": {
        "f": {"parent": "torso", "slot": 0, "kind": "joint", "axis": "pitch",
              "length_mm": 60},
        "fl": {"parent": "f", "slot": 1, **_leg(80, 270)},
        "flf": {"parent": "fl", **foot},
        "fr": {"parent": "f", "slot": 2, **_leg(-80, 90)},
        "frf": {"parent": "fr", **foot}}}
    return rf.parse(doc)[0]


def _single(length, width, kind="joint"):
    doc = {"torso": {"length_mm": 200, "width_mm": 110}, "nodes": {
        "a": {"parent": "torso", "slot": 0, "kind": kind, "length_mm": length,
              "width_mm": width}}}
    return rf.parse(doc)[0]


def _links(morph):
    return [i for i, n in morph.nodes.items() if n.kind == "link"]


def test_a_body_that_fits_is_not_cut():
    assert mo.splices(_single(120, 20)) == {}


def test_long_legs_are_cut_bolted_and_buildable():
    from darwinbot import sim
    from darwinbot.terrain import get_terrains
    m = _pair()
    cuts = mo.splices(m)
    assert sorted(cuts) == _links(m)
    assert mo.violations(m) == []
    ep = sim.Episode(m, get_terrains("flat")[0])
    assert ep.buildable
    for i in cuts:
        for face in (0, 1):
            assert mujoco.mj_name2id(ep.model, mujoco.mjtObj.mjOBJ_GEOM,
                                     f"strap{i}_{face}") >= 0


@pytest.mark.parametrize("body", [_pair, lambda: _single(200, 30)])
def test_every_printed_part_fits_the_bed(body):
    pytest.importorskip("build123d")
    from darwinbot import parts
    m = body()
    assert mo.splices(m)
    for key in part_counts(m)[0]:
        size = plate_part(key).bounding_box().size
        # lying on its best face: the two shorter sides are on the bed
        assert sorted((size.X, size.Y, size.Z))[1] <= BED_MM, plate_name(key)
    for i in mo.splices(m):
        size = parts.strap(round(m.nodes[i].width * 1000)).bounding_box().size
        assert size.X <= BED_MM


@pytest.mark.parametrize("profile, bend", [("straight", 0), ("L", 80), ("arc", -90)])
def test_the_two_sides_add_up_to_the_link(profile, bend):
    pytest.importorskip("build123d")
    from darwinbot import parts
    whole = parts.link(200, 30, 6, profile, bend)
    pieces = {"straight": 1, "L": 2, "arc": 3}[profile]
    at = 200 / pieces / 2
    near, far = (parts.link(200, 30, 6, profile, bend, cut=(0, at), side=s)
                 for s in ("near", "far"))
    pads = 2 * parts.STRAP_PAD * 2 * parts.STRAP_HALF_L * 30     # thicker under the straps
    holes = 4 * np.pi * (parts.M3 / 2) ** 2 * (6 + 2 * parts.STRAP_PAD)
    assert near.volume + far.volume == pytest.approx(whole.volume + pads - holes, rel=0.01)
    assert len(near.solids()) == len(far.solids()) == 1


@pytest.mark.parametrize("shape", mo.FOOT_SHAPES)
@pytest.mark.parametrize("radius", [12, 30])
def test_a_link_with_feet_prints_in_one_piece(shape, radius):
    pytest.importorskip("build123d")
    from darwinbot import parts
    foot = (radius, shape)
    assert len(parts.link(103, 20, 6, foot_r=foot).solids()) == 1
    side = (None, None, ((62, 90, *foot, 58), (-62, 40, *foot, 0)), ())
    assert len(parts.link(103, 20, 6, "L", -74, elbow=side).solids()) == 1


def test_a_plain_link_on_a_side_slot_is_joined_by_a_bar():
    pytest.importorskip("build123d")
    m = _single(90, 20)
    m.nodes[2] = mo.Node(2, "link", 1, 1, 0.0, length=0.08)
    m = mo.decode(mo.encode(m))
    keys = [k for i in (1, 2) for k in printed_plates(m, i, mo.splices(m))]
    assert len(keys) == 1
    assert len(plate_part(keys[0]).solids()) == 1


def test_a_long_straight_joint_is_cut_in_the_middle():
    m = _single(200, 30)
    assert mo.splices(m) == {1: (0, 0.1)}
    assert mo.violations(m) == []
    before = m.nodes[1].length
    assert mo.fit_rules(m).nodes[1].length == before


def test_a_joint_hung_on_a_link_is_cut_too():
    doc = {"torso": {"length_mm": 200, "width_mm": 110}, "nodes": {
        "a": {"parent": "torso", "slot": 0, "kind": "joint", "length_mm": 80},
        "b": {"parent": "a", "slot": 0, "kind": "joint", "length_mm": 200,
              "width_mm": 30}}}
    m = rf.parse(doc)[0]
    assert list(mo.splices(m)) == [2]
    assert mo.violations(m) == []


def test_a_link_with_no_room_for_straps_is_still_refused(monkeypatch):
    m = _single(200, 30)
    monkeypatch.setattr(mo.dims, "STRAP_HALF_L", 0.2)
    assert mo.splices(m) == {}
    assert any("does not fit" in v for v in mo.violations(m))


def test_the_bom_lists_straps_and_screws_for_every_cut(monkeypatch):
    m = _pair()
    cuts = mo.splices(m)
    rows = bom_rows(m)
    assert sum(q for item, q, _ in rows if item.startswith("link_strap_")) == 2 * len(cuts)
    names = [item for item, *_ in rows]
    for key in itertools.chain.from_iterable(
            printed_plates(m, i, cuts) for i in m.nodes
            if m.nodes[i].kind in ("joint", "link")):
        assert f"{plate_name(key)}.stl" in names

    def screws():
        return sum(q for q, _ in screw_counts(m, Counter(), Counter(), Counter()).values())

    bolted = screws()
    monkeypatch.setattr(mo, "splices", lambda morph: {})
    assert bolted - screws() == 4 * len(cuts)


def test_the_bolted_parts_do_not_clash():
    pytest.importorskip("build123d")
    import os
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
    import check_assembly
    m = _pair()
    clashes, _ = check_assembly.report(m, walk=False)
    assert [c for c in clashes
            if any(x.startswith("strap") or x.endswith("_far") for x in c[:2])] == []


def test_the_export_writes_the_cut_parts_and_says_how_to_join_them(tmp_path):
    pytest.importorskip("build123d")
    from darwinbot import controller as co
    from darwinbot.evolve import Elite
    from darwinbot.export import export_robot
    m = _pair()
    elite = Elite(mo.encode(m), co.random_controller(np.random.default_rng(0)), 0.0,
                  [0.0], 0)
    export_robot(elite, str(tmp_path), "pair")
    text = (tmp_path / "assembly.md").read_text()
    assert "## Bolted links" in text
    assert (tmp_path / "parts" / "link_strap_20.stl").exists()
    for name in (tmp_path / "parts").glob("link_*_far*.stl"):
        assert name.name in text
