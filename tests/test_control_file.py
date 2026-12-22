"""Tests for the control file export (no morphology dependency)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from darwinbot.control_file import make_control_file, read_control_file, write_control_file

# (slot, kind, axis) in servo order
LAYOUT = [(2, "joint", "pitch"), (5, "joint", "pitch"), (7, "joint", "roll"),
          (9, "wheel", "wheel"), (11, "wheel", "wheel")]
PARAMS = SimpleNamespace(omega=2 * np.pi * 1.4,
                         # steered and speed-clipped values, not what the file carries
                         amp1=np.array([0.1, 0.1, 0.1, 0, 0]),
                         amp2=np.array([0.01, 0.01, 0.0, 0, 0]),
                         offset=np.array([0.0, 0.0, 0.0, 1.0, -1.0]),
                         phase1=np.array([1.0, 2.0, 3.0, 0, 0]),
                         phase2=np.array([0.5, 1.5, 2.5, 0, 0]),
                         sigma=np.array([1.0, -1.0, 0.0, 0, 0]),
                         amp1_base=np.array([0.3, 0.3, 0.2, 0, 0]),
                         amp2_base=np.array([0.1, 0.05, 0.0, 0, 0]),
                         offset_base=np.array([-0.1, -0.1, 0.3, 4.0, -4.0]),
                         steer_gain=np.array([0.5, -0.5, 0.2, 0, 0]),
                         steer_shift=np.array([0.1, -0.2, 0.3, 2.0, -1.5]),
                         speed_gain=np.array([0.6, -0.4, 0.1, 0, 0]),
                         speed_shift=np.array([0.05, -0.15, 0.2, 1.0, -2.5]),
                         couple_k=np.array([1.2, 0.8, 0.0, 0, 0]),
                         couple_lag=np.array([0.0, -0.5, 0.0, 0, 0]),
                         partner=np.array([3, 0, -1, -1, -1]))
RANGES = {"pitch": 1.2, "roll": 0.9, "yaw": 0.9}
SIGNS = [1, -1, 1, 1, -1]


def _make():
    return make_control_file("test", 1.5, LAYOUT, PARAMS, RANGES, signs=SIGNS)


def test_round_trip(tmp_path):
    d = _make()
    write_control_file(d, tmp_path / "c.json")
    assert read_control_file(tmp_path / "c.json") == d


def test_ids_names_signs_frequency():
    d = _make()
    s = d["servos"]
    assert d["format"] == 5
    assert [x["id"] for x in s] == [1, 2, 3, 4, 5]
    assert [x["name"] for x in s] == ["s2_pitch", "s5_pitch", "s7_roll", "s9_wheel", "s11_wheel"]
    assert [x["sign"] for x in s] == SIGNS
    assert d["frequency"] == pytest.approx(1.4)
    assert s[0]["min"] == -1.2 and s[0]["max"] == 1.2 and s[0]["zero"] == 2048
    assert s[2]["min"] == -0.9


def test_position_servo_fields():
    s = _make()["servos"][1]
    assert s["mode"] == "position"
    assert (s["amp1"], s["phase1"], s["offset"]) == (0.3, 2.0, -0.1)
    assert (s["amp2"], s["phase2"], s["sigma"]) == (0.05, 1.5, -1.0)
    assert (s["steer_gain"], s["steer_shift"]) == (-0.5, -0.2)
    assert (s["speed_gain"], s["speed_shift"]) == (-0.4, -0.15)
    assert (s["couple_to"], s["couple_k"], s["couple_lag"]) == (0, 0.8, -0.5)
    assert "amp" not in s and "phase" not in s


def test_wheel_fields():
    s = _make()["servos"][4]
    assert s["mode"] == "wheel" and s["speed"] == -4.0
    assert (s["steer_gain"], s["steer_shift"]) == (0.0, -1.5)
    assert (s["speed_gain"], s["speed_shift"]) == (0.0, -2.5)
    assert (s["couple_to"], s["couple_k"], s["couple_lag"]) == (-1, 0.0, 0.0)
    assert "amp1" not in s and "sigma" not in s


def test_default_signs_are_one():
    d = make_control_file("t", 0, LAYOUT, PARAMS, RANGES)
    assert all(s["sign"] == 1 for s in d["servos"])


@pytest.mark.parametrize("old", [1, 6])
def test_rejects_other_formats(tmp_path, old):
    d = _make()
    d["format"] = old
    with pytest.raises(ValueError, match="format"):
        write_control_file(d, tmp_path / "c.json")
    (tmp_path / "bad.json").write_text(json.dumps(d))
    with pytest.raises(ValueError, match="only formats"):
        read_control_file(tmp_path / "bad.json")


def test_format_2_reads_with_zero_steering(tmp_path):
    d = _make()
    d["format"] = 2
    for s in d["servos"]:
        del s["steer_gain"]
        del s["steer_shift"]
        del s["speed_gain"]
        del s["speed_shift"]
    write_control_file(d, tmp_path / "c.json")
    r = read_control_file(tmp_path / "c.json")
    assert all(s["steer_gain"] == 0 and s["steer_shift"] == 0 for s in r["servos"])


def test_format_3_reads_with_zero_speed_genes(tmp_path):
    d = _make()
    d["format"] = 3
    for s in d["servos"]:
        del s["speed_gain"]
        del s["speed_shift"]
    write_control_file(d, tmp_path / "c.json")
    r = read_control_file(tmp_path / "c.json")
    assert all(s["speed_gain"] == 0 and s["speed_shift"] == 0 for s in r["servos"])
    assert r["servos"][1]["steer_gain"] == -0.5


def test_format_4_reads_with_zero_coupling(tmp_path):
    d = _make()
    d["format"] = 4
    for s in d["servos"]:
        del s["couple_to"]
        del s["couple_k"]
        del s["couple_lag"]
    write_control_file(d, tmp_path / "c.json")
    r = read_control_file(tmp_path / "c.json")
    assert all(s["couple_to"] == -1 and s["couple_k"] == 0 and s["couple_lag"] == 0
               for s in r["servos"])
    assert r["servos"][1]["speed_gain"] == -0.4


def test_rejects_missing_fields(tmp_path):
    for key in ("phase2", "sigma"):
        d = _make()
        del d["servos"][0][key]
        with pytest.raises(ValueError, match=key):
            write_control_file(d, tmp_path / "c.json")
    d = _make()
    del d["frequency"]
    with pytest.raises(ValueError, match="frequency"):
        write_control_file(d, tmp_path / "c.json")


def test_load_full_scale_field(tmp_path):
    d = _make()
    assert d["format"] == 5 and d["load_full_scale"] == 0.7
    del d["load_full_scale"]                 # optional: older files lack it
    write_control_file(d, tmp_path / "c.json")
    assert read_control_file(tmp_path / "c.json")["load_full_scale"] == 0.7
    d["load_full_scale"] = 1.5
    with pytest.raises(ValueError, match="load_full_scale"):
        write_control_file(d, tmp_path / "c.json")


def test_rejects_non_finite_numbers(tmp_path):
    for key, bad in (("amp1", float("nan")), ("min", float("inf")),
                     ("sign", float("-inf"))):
        d = _make()
        d["servos"][0][key] = bad
        with pytest.raises(ValueError, match="finite"):
            write_control_file(d, tmp_path / "c.json")
    for key, bad in (("frequency", float("nan")), ("ramp_time", float("inf")),
                     ("control_hz", float("-inf"))):
        d = _make()
        d[key] = bad
        with pytest.raises(ValueError, match=key):
            write_control_file(d, tmp_path / "c.json")
    d = _make()
    d["servos"][0]["amp1"] = float("nan")
    (tmp_path / "c.json").write_text(json.dumps(d))     # json.dumps writes NaN
    with pytest.raises(ValueError, match="finite"):
        read_control_file(tmp_path / "c.json")


def test_write_refuses_a_nan_json_cannot_carry(tmp_path):
    d = _make()
    d["fitness"] = float("nan")        # not a servo number: allow_nan=False catches it
    with pytest.raises(ValueError, match="JSON"):
        write_control_file(d, tmp_path / "c.json")


def test_rejects_a_bad_sign(tmp_path):
    d = _make()
    d["servos"][0]["sign"] = 0
    with pytest.raises(ValueError, match="sign"):
        write_control_file(d, tmp_path / "c.json")


def test_rejects_min_above_max(tmp_path):
    d = _make()
    d["servos"][0]["min"], d["servos"][0]["max"] = 2.0, -2.0
    with pytest.raises(ValueError, match="above max"):
        write_control_file(d, tmp_path / "c.json")


def test_rejects_a_bad_couple_to_index(tmp_path):
    d = _make()
    d["servos"][0]["couple_to"] = len(d["servos"])       # one past the last servo
    with pytest.raises(ValueError, match="couple_to"):
        write_control_file(d, tmp_path / "c.json")
    d = _make()
    d["servos"][0]["couple_to"] = -2
    with pytest.raises(ValueError, match="couple_to"):
        write_control_file(d, tmp_path / "c.json")


def test_servo_speed_field(tmp_path):
    d = _make()
    assert d["format"] == 5 and d["servo_speed"] == 4.71
    del d["servo_speed"]                     # optional: older files lack it
    write_control_file(d, tmp_path / "c.json")
    assert read_control_file(tmp_path / "c.json")["servo_speed"] == 4.71
    for bad in (0, -1.0, "4.71", True):
        d["servo_speed"] = bad
        with pytest.raises(ValueError, match="servo_speed"):
            write_control_file(d, tmp_path / "c.json")


def test_wheel_speed_field(tmp_path):
    d = _make()
    assert d["format"] == 5 and d["wheel_speed"] == 4.71
    d["wheel_speed"] = 6.0                    # a kit with slower wheels
    write_control_file(d, tmp_path / "c.json")
    r = read_control_file(tmp_path / "c.json")
    assert r["wheel_speed"] == 6.0 and r["servo_speed"] == 4.71
    del d["wheel_speed"]                      # optional: older files lack it
    write_control_file(d, tmp_path / "c.json")
    assert read_control_file(tmp_path / "c.json")["wheel_speed"] == 4.71
    for bad in (0, -1.0, "6.0", True):
        d["wheel_speed"] = bad
        with pytest.raises(ValueError, match="wheel_speed"):
            write_control_file(d, tmp_path / "c.json")


def test_driver_field(tmp_path):
    d = _make()
    assert "driver" not in d                # optional, absent means the servo bus
    d["driver"] = "pwm"
    write_control_file(d, tmp_path / "c.json")
    assert read_control_file(tmp_path / "c.json")["driver"] == "pwm"
    d["driver"] = "i2c"
    with pytest.raises(ValueError, match="driver"):
        write_control_file(d, tmp_path / "c.json")
