import copy
import dataclasses
import json
import os
import pickle
import re
import subprocess
import sys

import numpy as np
import pytest
import yaml

from darwinbot import builder, controller, evolve, hardware, morphology, power

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = os.path.join(ROOT, "darwinbot", "profiles", "kits", "default.yaml")


def test_default_values_are_the_old_literals():
    assert controller.SERVO_SPEED == 4.71
    assert controller.LOAD_FULL_SCALE == 0.7
    assert controller.SERVO_TORQUE == 2.94 * 0.7
    assert builder.SERVO_MASS == 0.060
    assert hardware.SERVO.cradle_mass_plate == 0.0252
    assert hardware.SERVO.cradle_mass_link == 0.0198
    assert builder.PAYLOAD_MASS == 0.17
    assert builder.LINK_DENSITY == 1240.0
    assert builder.SHELL_DENSITY == 300.0
    assert (builder.JOINT_FRICTION, builder.JOINT_ARMATURE, builder.JOINT_KP,
            builder.WHEEL_KV) == (0.068, 0.027, 13.37, 2.0)
    assert builder.PLASTIC_FACTOR == 0.35
    assert morphology.SERVO_BOX == (0.045, 0.025, 0.035)
    assert morphology.SERVO_AXIS_OFFSET == 0.0125
    assert morphology.ELECTRONICS_BOX == (0.10, 0.06)
    assert morphology.PRINT_BODY_H == 0.0307
    assert (morphology.SERVO_STALL, morphology.PLA_STRENGTH,
            morphology.STRENGTH_SAFETY, morphology.BED) == (2.94, 50e6, 0.5, 0.22)
    assert (power.I_IDLE, power.I_STALL, power.ELECTRONICS_A) == (0.2, 2.7, 0.15)
    assert (power.BATTERY_AH, power.BATTERY_C, power.BATTERY_V) == (1.2, 20.0, 11.1)
    s = hardware.SERVO
    assert (s.length, s.width, s.height, s.body_height, s.z0, s.axis_x,
            s.clearance) == (45.4, 24.8, 35.0, 30.7, -15.5, 12.5, 0.4)
    assert s.tap_x == (5.0, -19.5) and s.tap_y == 10.2 and s.m2 == 2.4


def test_default_kit_resolves_to_the_old_single_file_profile():
    d = hardware.default_profile()
    assert list(d) == ["servo", "battery", "electronics", "material", "printer"]
    assert d == hardware.PROFILE and hardware.NAME == "default"
    assert d["servo"]["speed"] == 4.71 and d["servo"]["tap_x"] == [5.0, -19.5]
    assert d["servo"]["box"] == [0.045, 0.025, 0.035] and \
        len(d["servo"]) == 31 + len(hardware.SERVO_DEFAULTS) + 1      # + estimated
    assert d["servo"]["estimated"] is False
    assert d["battery"] == {"capacity_ah": 1.2, "c_rating": 20.0, "volts": 11.1}
    assert d["electronics"] == {
        "mass": 0.17, "current_a": 0.15, "box": [0.10, 0.06],
        **hardware.ELECTRONICS_DEFAULTS}
    assert d["electronics"]["holes"] == [58, 23] and d["electronics"]["hole_d"] == 3.2
    assert d["material"] == {"link_density": 1240.0, "shell_density": 300.0,
                             "limb_density": 300.0, "pla_strength": 50e6,
                             "strength_safety": 0.5, "plastic_factor": 0.35}
    assert d["printer"] == {"bed": 0.22}
    assert hardware.load(DEFAULT) == d


def test_kit_with_a_local_component_overrides_one_section(tmp_path):
    (tmp_path / "servos").mkdir()
    servo = copy.deepcopy(hardware.default_profile()["servo"])
    servo["speed"] = 6.0
    (tmp_path / "servos" / "fast.yaml").write_text(yaml.safe_dump(servo))
    kit = tmp_path / "my-kit.yaml"
    kit.write_text(open(DEFAULT).read().replace("sts3215-12v", "fast"))
    d = hardware.load(str(kit))
    base = hardware.default_profile()
    assert d["servo"]["speed"] == 6.0
    assert {k: v for k, v in d.items() if k != "servo"} == \
        {k: v for k, v in base.items() if k != "servo"}
    # a path entry, relative to the kit
    kit.write_text(open(DEFAULT).read().replace("sts3215-12v", "servos/fast.yaml"))
    assert hardware.load(str(kit))["servo"]["speed"] == 6.0


def test_old_inline_profile_still_loads(tmp_path):
    path = tmp_path / "old.yaml"
    path.write_text(yaml.safe_dump(hardware.default_profile(), sort_keys=False))
    assert hardware.load(str(path)) == hardware.default_profile()


def test_missing_component_and_unknown_key_name_section_and_file(tmp_path):
    kit = tmp_path / "k.yaml"
    kit.write_text(open(DEFAULT).read().replace("esp32", "nope"))
    with pytest.raises(ValueError, match=r"electronics component 'nope'"):
        hardware.load(str(kit))
    (tmp_path / "printers").mkdir()
    comp = tmp_path / "printers" / "bad.yaml"
    comp.write_text("bed: 0.2\nextra: 1\n")
    kit.write_text(open(DEFAULT).read().replace("bed-220mm", "bad"))
    with pytest.raises(ValueError, match=r"bad\.yaml.*printer\.extra"):
        hardware.load(str(kit))
    comp.write_text("{}\n")
    with pytest.raises(ValueError, match=r"bad\.yaml.*printer\.bed"):
        hardware.load(str(kit))


def test_parts_and_export_read_the_profile():
    pytest.importorskip("build123d")
    from darwinbot import export, parts
    assert parts.SERVO_L == 45.4 and parts.SERVO_AXIS_X == 12.5
    assert parts.BED_MM == 220.0 and parts.HORN_T == 3.0
    assert export.SERVO_BODY == (45.4, 24.8, 30.7)
    assert export.CRADLE_SLACK == 0.4 + 2.5


def _run(env_path, code):
    env = dict(os.environ, DARWINBOT_PROFILE=env_path, PYTHONPATH=ROOT)
    return subprocess.run([sys.executable, "-c", code], env=env,
                          capture_output=True, text=True)


def _write(tmp_path, mutate):
    data = copy.deepcopy(hardware.default_profile())
    mutate(data)
    path = tmp_path / "p.yaml"
    path.write_text(yaml.safe_dump(data))
    return str(path)


def test_changed_profile_changes_constants(tmp_path):
    def m(d):
        d["servo"]["speed"] = 5.5
        d["servo"]["mass"] = 0.07
    r = _run(_write(tmp_path, m),
             "from darwinbot import controller, builder;"
             "print(controller.SERVO_SPEED, builder.SERVO_MASS)")
    assert r.returncode == 0, r.stderr
    assert r.stdout.split()[0] == "5.5"
    assert float(r.stdout.split()[1]) == 0.07


def test_missing_and_unknown_keys_name_the_key(tmp_path):
    r = _run(_write(tmp_path, lambda d: d["servo"].pop("speed")),
             "import darwinbot.hardware")
    assert r.returncode != 0 and "servo.speed" in r.stderr
    r = _run(_write(tmp_path, lambda d: d["battery"].update(extra=1)),
             "import darwinbot.hardware")
    assert r.returncode != 0 and "battery.extra" in r.stderr
    r = _run(_write(tmp_path, lambda d: d.pop("printer")),
             "import darwinbot.hardware")
    assert r.returncode != 0 and "printer" in r.stderr


def test_archive_keeps_profile():
    a = evolve.Archive(terrains="flat")
    assert a.profile == hardware.PROFILE
    b = pickle.loads(pickle.dumps(a))
    assert b.profile == hardware.PROFILE


def test_old_archive_gets_default_profile():
    a = evolve.Archive(terrains="flat")
    state = dict(a.__dict__)
    state.pop("profile")
    b = evolve.Archive.__new__(evolve.Archive)
    b.__setstate__(state)
    assert b.profile == hardware.default_profile()


def test_merge_refuses_mixed_profiles():
    a = evolve.Archive(terrains="flat")
    b = evolve.Archive(terrains="flat")
    b.profile = copy.deepcopy(a.profile)
    b.profile["servo"]["speed"] = 9.0
    with pytest.raises(ValueError, match="profile"):
        evolve.merge([a, b])


def test_require_same_profile_is_a_no_op():
    hardware.require(copy.deepcopy(hardware.PROFILE))


def _old_inline():
    """The profile an archive from before the board keys stores."""
    d = copy.deepcopy(hardware.default_profile())
    for key in hardware.ELECTRONICS_DEFAULTS:
        del d["electronics"][key]
    return d


def test_old_electronics_profile_gets_the_esp32_defaults(tmp_path):
    old = _old_inline()
    assert set(old["electronics"]) == {"mass", "current_a", "box"}
    assert hardware.normalize(old) == hardware.default_profile()
    path = tmp_path / "old.yaml"
    path.write_text(yaml.safe_dump(old, sort_keys=False))
    assert hardware.load(str(path)) == hardware.default_profile()
    # the same hardware, so require() has nothing to restart
    hardware.require(old)


def test_board_keys_fail_with_the_section_style(tmp_path):
    kit = tmp_path / "k.yaml"
    kit.write_text(open(DEFAULT).read().replace("esp32", "board"))
    (tmp_path / "electronics").mkdir()
    comp = tmp_path / "electronics" / "board.yaml"
    base = hardware.default_profile()["electronics"]
    comp.write_text(yaml.safe_dump({**base, "mounting": 1}))
    with pytest.raises(ValueError, match=r"board\.yaml.*electronics\.mounting"):
        hardware.load(str(kit))
    comp.write_text(yaml.safe_dump({**base, "holes": [[1, 2, 3]]}))
    with pytest.raises(ValueError, match=r"board\.yaml.*electronics\.holes"):
        hardware.load(str(kit))
    comp.write_text(yaml.safe_dump({**base, "holes": [[-10, 0], [10, 0]]}))
    assert hardware.load(str(kit))["electronics"]["holes"] == [[-10, 0], [10, 0]]


def test_hole_points():
    assert hardware.hole_points((58, 23)) == [(-29, -11.5), (-29, 11.5), (29, -11.5), (29, 11.5)]
    assert hardware.hole_points(((1, 2), (3, 4))) == [(1, 2), (3, 4)]


def test_example_kit_changes_the_bom_and_the_plate():
    kit = os.path.join(ROOT, "examples", "kits", "pi-zero-2w", "pi-zero-2w.yaml")
    code = ("from darwinbot import export, morphology as mo, hardware\n"
            "rows = {i: (q, n) for i, q, n in export.bom_rows(mo.template(2))}\n"
            "print(sorted(rows))\n"
            "assert 'ESP32 servo driver board' not in rows\n"
            "screws = [v for k, v in rows.items() if k.startswith('M2.5 x ')]\n"
            "assert [q for q, _ in screws] == [4] and rows['M2.5 nut'][0] == 4\n"
            "assert hardware.ELECTRONICS.hole_d == 2.7\n")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True,
                         text=True, env={**os.environ, "DARWINBOT_PROFILE": kit,
                                         "PYTHONPATH": ROOT})
    assert out.returncode == 0, out.stderr[-800:]


def test_merge_accepts_profiles_that_differ_only_by_default_electronics_keys():
    from tests.test_evolve import _archive_with, _elite
    near = [0.9, 0.3, 8, 0.0, 1.0, 2]
    a = _archive_with(_elite(1.0, near))
    b = _archive_with(_elite(2.0, near))
    b.profile = copy.deepcopy(a.profile)
    for key in hardware.ELECTRONICS_DEFAULTS:
        b.profile["electronics"].pop(key, None)
    assert b.profile != a.profile
    assert evolve.merge([a, b]).profile == a.profile
    b.profile["electronics"]["mass"] += 0.1
    with pytest.raises(ValueError, match="profile"):
        evolve.merge([a, b])


MG996R = os.path.join(ROOT, "darwinbot", "profiles", "kits", "mg996r.yaml")


def test_mg996r_kit_loads_and_turns_off_load_feedback():
    code = ("import numpy as np\n"
            "from darwinbot import builder, controller as co, hardware, morphology as mo\n"
            "assert hardware.NAME == 'mg996r' and not co.LOAD_FEEDBACK\n"
            "assert co.SERVO_SPEED == 7.48 and co.WHEEL_SPEED == 6.0\n"
            "assert max(builder.JOINT_RANGE.values()) <= hardware.SERVO.travel\n"
            "p = co.Params(np.full(co.CTRL_LENGTH, 0.95), mo.template(2).layout())\n"
            "assert np.all(p.sigma == 0.0)\n")
    r = _run(MG996R, code)
    assert r.returncode == 0, r.stderr[-800:]


def test_mg996r_export_names_its_own_servos_and_pack(tmp_path):
    """The kit's servos take 6 V: no STS3215 or 3S pack in anything a builder reads."""
    out = tmp_path / "robot"
    code = ("import json, types\n"
            "import numpy as np\n"
            "from darwinbot import controller as co, morphology as mo\n"
            "from darwinbot.export import export_robot\n"
            "m = mo.template(2)\n"
            "i = max(m.nodes) + 1\n"
            "m.nodes[i] = mo.Node(i, 'wheel', 0, 3, 0)\n"
            "e = types.SimpleNamespace(morph=mo.encode(m), fitness=0.0,\n"
            "                          ctrl=np.full(co.CTRL_LENGTH, 0.5))\n"
            "n = mo.decode(e.morph).layout()\n"
            f"export_robot(e, {str(out)!r}, 'cheap', stl=False)\n"
            "print(len(n), sum(a.kind == 'wheel' for a in n))\n")
    r = _run(MG996R, code)
    assert r.returncode == 0, r.stderr[-800:]
    n, wheels = map(int, r.stdout.split()[-2:])
    assert wheels >= 1
    text = (out / "bom.md").read_text() + (out / "assembly.md").read_text()
    for wrong in ("3S", "11.1 V", "12.6 V", "on the bus", "is not used", "8 A or more"):
        assert wrong not in text, wrong
    assert text.count("Do not print or build this robot yet") == 2     # both files
    assert "2048 is 1500 us" in text
    assert text.count("STS3215") == 2       # only that warning names the other servo
    peak = float(re.search(r"1 s peak ([\d.]+) A", text)[1])
    supply = int(text.split("6 V supply of ")[1].split(" A")[0])
    assert supply >= 1.2 * peak
    assert f"{supply} A in total for the servos" in text
    assert f"| MG996R servo, 180 degree | {n - wheels} |" in text
    assert f"| MG996R servo, continuous rotation (360 degree) | {wheels} |" in text
    assert "2S LiPo battery 7.4 V" in text and "6 V regulator (UBEC)" in text
    ctl = json.loads((out / "control.json").read_text())
    assert ctl["driver"] == "pwm"
    assert [s["id"] for s in ctl["servos"]] == list(range(n))


def test_old_servo_profile_gets_the_sts3215_defaults(tmp_path):
    def m(d):
        for key in hardware.SERVO_DEFAULTS:
            d["servo"].pop(key, None)
    r = _run(_write(tmp_path, m),
             "from darwinbot import controller as co;"
             "print(co.LOAD_FEEDBACK, co.WHEEL_SPEED == co.SERVO_SPEED, co.WHEEL_DEADBAND)")
    assert r.returncode == 0, r.stderr
    assert r.stdout.split() == ["True", "True", "0.0"]


def test_travel_caps_the_joint_ranges(tmp_path):
    def m(d):
        d["servo"]["travel"] = 1.0
    r = _run(_write(tmp_path, m), "from darwinbot import builder; print(builder.JOINT_RANGE)")
    assert r.returncode == 0, r.stderr
    assert eval(r.stdout) == {"yaw": 0.9, "pitch": 1.0, "roll": 0.9}


def test_wheel_deadband_stops_slow_wheel_commands(tmp_path):
    def m(d):
        d["servo"]["wheel_deadband"] = 0.5
    code = ("import numpy as np\n"
            "from darwinbot import controller as co, morphology as mo\n"
            "lay = mo.template(2, wheels=True).layout()\n"
            "w = [a for a, act in enumerate(lay) if act.kind == 'wheel']\n"
            "assert w\n"
            "slow = co.Params(np.full(co.CTRL_LENGTH, 0.6), lay)\n"
            "fast = co.Params(np.full(co.CTRL_LENGTH, 0.95), lay)\n"
            "assert np.all(slow.offset[w] == 0.0), slow.offset[w]\n"
            "assert np.all(np.abs(fast.offset[w]) >= 0.5 * co.WHEEL_SPEED)\n")
    r = _run(_write(tmp_path, m), code)
    assert r.returncode == 0, r.stderr[-800:]


def test_an_archive_stored_before_the_estimated_key_keeps_its_profile():
    code = ("import copy\n"
            "from darwinbot import hardware as h\n"
            "assert h.SERVO.estimated\n"
            "old = copy.deepcopy(h.PROFILE)\n"
            "del old['servo']['estimated']\n"
            "old['electronics']['board_note'] = next(iter(h.RENAMED_TEXT))\n"
            "assert h.normalize(old) == h.PROFILE\n")
    r = _run(MG996R, code)
    assert r.returncode == 0, r.stderr[-800:]
    assert not hardware.SERVO.estimated     # the STS3215 kit carries no warning


def test_servo_ranges(tmp_path):
    """The MG996R brings its own physics variations; the default kit keeps the
    old ones; a profile stored before the key reads as having none."""
    from darwinbot import randomize
    assert randomize.DEFAULT == randomize.Ranges()
    kit = hardware.load(hardware._shipped().joinpath("kits", "mg996r.yaml"))
    r = kit["servo"]["ranges"]
    assert set(hardware.RANGE_KEYS) <= {f.name for f in dataclasses.fields(randomize.Ranges)}
    assert r["supply"][0] < 1.0 and r["torque"][0] < randomize.Ranges().torque[0]
    old = copy.deepcopy(kit)
    del old["servo"]["ranges"]
    assert hardware.normalize(old)["servo"]["ranges"] == {}
    for bad in ({"friction": [1, 1]}, {"torque": [2, 1]}, {"torque": 1}, {"latency": [0, 1.5]}):
        assert hardware.ranges_error(bad)


def test_supply_scales_every_servo_by_the_same_factor():
    from darwinbot import morphology as mo, randomize, terrain as te
    from darwinbot.sim import Episode
    m = Episode(mo.template(2, wheels=False), te.flat(), 0.1).model
    r = dataclasses.replace(randomize.NOMINAL, supply=(0.5, 0.9))
    f = randomize.perturb(m, np.random.default_rng(0), r).model.actuator_forcerange / m.actuator_forcerange
    assert 0.5 <= f.min() and f.max() <= 0.9 and np.ptp(f) < 1e-12
