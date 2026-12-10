"""
test_firmware_parity.py
-----------------------
Compile the portable C++ controller core and check, tick by tick, that it
reproduces the targets and phases of darwinbot/controller.py (format 5
firmware rules, coupling included).
"""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from darwinbot import controller as co
from darwinbot import morphology as mo
from darwinbot.builder import JOINT_RANGE

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "firmware" / "core" / "darwin_control.cpp"
MAIN = ROOT / "firmware" / "test" / "parity_main.cpp"
COMPILERS = ("g++", "clang++", "c++")

LAYOUT = [mo.Actuator(1, "joint", "pitch"),
          mo.Actuator(2, "joint", "yaw"),
          mo.Actuator(3, "joint", "roll"),
          mo.Actuator(4, "wheel", "wheel"),
          mo.Actuator(5, "wheel", "wheel")]
SIGNS = (-1.0, 1.0, -1.0, -1.0, 1.0)      # one reversed wheel, one not
LIMITS = JOINT_RANGE      # same joint limits as the simulation
TICKS = 200

# Partner maps over LAYOUT: "ring" couples the three limb roots in a cycle,
# "tree" makes joints 1 and 2 follow joint 0 while it follows the last root.
# Wheels have no partner, as in controller.couple_partners.
PARTNERS = {
    "ring": np.array([2, 0, 1, -1, -1]),
    "tree": np.array([2, 0, 0, -1, -1]),
}


def _fmt(v):
    return f"{float(v):.9g}"


def _tick_lines(c, loads, limits):
    """One case line per tick, from a controller that starts at t = 0."""
    n = len(LAYOUT)
    lines = []
    for k, load in enumerate(loads):
        # One firmware tick: targets now, then five 4 ms phase substeps with
        # the load held, exactly as docs/formato-controle.md specifies.
        out = c.targets(k * co.CONTROL_DT)
        force = np.asarray(load) * co.SERVO_TORQUE
        for _ in range(5):
            c.advance(co.CONTROL_DT / 5, force)
        expected = [out[i] if act.kind == "wheel"
                    else np.clip(out[i], -limits[i], limits[i])
                    for i, act in enumerate(LAYOUT)]
        speeds = [out[i] * SIGNS[i] if act.kind == "wheel" else 0.0
                  for i, act in enumerate(LAYOUT)]
        # bus load / servo maximum torque: the simulation's full scale is
        # LOAD_FULL_SCALE of it, which the core divides out again
        row = ([load[i] * SIGNS[i] * co.LOAD_FULL_SCALE for i in range(n)]
               + expected + speeds + list(c.theta))
        lines.append(" ".join(_fmt(v) for v in row))
    return lines


def _write_case(path, ctrl, loads, command=0.0, speed=1.0, servo_speed=co.SERVO_SPEED,
                partners=None, prefix=None, wheel_speed=None):
    """Write a case file; expected targets come from controller.py.

    With prefix, the controller first runs those ticks, then a "reset" line,
    then the loads: the expected values after the reset are those of a fresh
    controller."""
    if partners is None:
        partners = np.full(len(LAYOUT), -1)
    c = co.Controller(ctrl, LAYOUT, command, speed, partners)
    p = c.params
    n = len(LAYOUT)
    limits = [LIMITS.get(a.axis, 0.0) for a in LAYOUT]

    lines = [" ".join(_fmt(v) for v in
                      (p.omega / (2 * np.pi), co.RAMP_TIME,
                       round(1 / co.CONTROL_DT), n, co.LOAD_FULL_SCALE,
                       command, speed, servo_speed))]
    if wheel_speed is not None:             # the wheel top speed the Python side used
        lines[0] += " " + _fmt(wheel_speed)
    if co.CLIP_MODE == "headroom":          # the clip mode the Python side used
        lines[0] += " headroom"
    for i, act in enumerate(LAYOUT):
        sign, lim = SIGNS[i], limits[i]
        if act.kind == "wheel":
            fields = (0, 0, 0, 0, 0, 0, p.steer_gain[i], p.steer_shift[i],
                      p.speed_gain[i], p.speed_shift[i], partners[i],
                      p.couple_k[i], p.couple_lag[i],
                      sign, 0, 0, 0, p.offset_base[i])
            lines.append("wheel " + " ".join(_fmt(v) for v in fields))
        else:
            fields = (p.amp1_base[i], p.phase1[i], p.offset_base[i],
                      p.amp2_base[i], p.phase2[i], p.sigma[i],
                      p.steer_gain[i], p.steer_shift[i],
                      p.speed_gain[i], p.speed_shift[i],
                      partners[i], p.couple_k[i], p.couple_lag[i],
                      sign, 2048, -lim, lim, 0)
            lines.append("position " + " ".join(_fmt(v) for v in fields))

    if prefix is not None:
        lines += _tick_lines(c, prefix, limits)
        lines.append("reset")
        c = co.Controller(ctrl, LAYOUT, command, speed, partners)
    lines += _tick_lines(c, loads, limits)

    path.write_text("\n".join(lines) + "\n")


def _run_case(tmp_path, ctrl, loads, command=0.0, speed=1.0,
              servo_speed=co.SERVO_SPEED, partners=None, prefix=None, wheel_speed=None):
    compiler = next((c for c in COMPILERS if shutil.which(c)), None)
    if compiler is None:
        pytest.skip("no C++ compiler found")
    case = tmp_path / "case.txt"
    _write_case(case, ctrl, loads, command, speed, servo_speed, partners, prefix,
                wheel_speed)
    exe = tmp_path / "parity"
    build = subprocess.run(
        [compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-o", str(exe),
         str(MAIN), str(CORE)],
        capture_output=True, text=True)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(exe), str(case)], capture_output=True, text=True,
                         timeout=60)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "max abs error" in run.stdout


def _genes(seed):
    rng = np.random.default_rng(seed)
    ctrl = co.random_controller(rng)
    for slot in (1, 2, 3):
        b = co.node_base(slot)
        ctrl[b + co.AMP1] = 0.7
        ctrl[b + co.AMP2] = 0.9          # second harmonic present
        ctrl[b + co.SIGMA] = 0.85        # Tegotae on
    ctrl[co.node_base(4) + co.OFFSET] = 0.7
    ctrl[co.node_base(5) + co.OFFSET] = 0.2      # a slower second wheel
    return rng, ctrl


def test_parity_random_genes_and_loads(tmp_path):
    rng, ctrl = _genes(3)
    p = co.Controller(ctrl, LAYOUT).params
    assert np.all(p.sigma[[0, 1, 2]] != 0)
    assert np.all(p.amp2[[0, 1, 2]] > 0)
    loads = rng.uniform(-1.0, 1.0, size=(TICKS, len(LAYOUT)))
    _run_case(tmp_path, ctrl, loads)


@pytest.mark.parametrize("kind", ["ring", "tree"])
def test_parity_with_coupled_joints(tmp_path, kind):
    """Random coupling genes on the partner maps of a real body: phases and
    targets must follow controller.py."""
    rng, ctrl = _genes(11)
    for slot in range(3):                    # random_controller starts at k = 0
        ctrl[co.node_base(slot) + co.COUPLE_K] = rng.uniform(0.2, 1.0)
    partners = PARTNERS[kind]
    p = co.Controller(ctrl, LAYOUT, partner=partners).params
    assert np.any(p.couple_k[:3] > 0.0)
    assert np.any(p.couple_lag[:3] != 0.0)
    loads = rng.uniform(-1.0, 1.0, size=(TICKS, len(LAYOUT)))
    _run_case(tmp_path, ctrl, loads, partners=partners)
    # the coupling really moves the phases, so the comparison above is not
    # vacuous
    free = co.Controller(ctrl, LAYOUT, partner=np.full(len(LAYOUT), -1))
    coupled = co.Controller(ctrl, LAYOUT, partner=partners)
    force = np.asarray(loads[0]) * co.SERVO_TORQUE
    for _ in range(TICKS):
        for _ in range(5):
            free.advance(co.CONTROL_DT / 5, force)
            coupled.advance(co.CONTROL_DT / 5, force)
    assert np.max(np.abs(coupled.theta - free.theta)) > 1e-2


def test_parity_with_every_couple_k_zero(tmp_path):
    """With k = 0 and the partner map in place, the core runs the old
    load-coupled CPG bit for bit."""
    rng, ctrl = _genes(12)
    for slot in (1, 2, 3):
        b = co.node_base(slot)
        ctrl[b + co.COUPLE_K] = 0.0
    partners = PARTNERS["ring"]
    p = co.Controller(ctrl, LAYOUT, partner=partners).params
    assert np.all(p.couple_k == 0.0)
    loads = rng.uniform(-1.0, 1.0, size=(TICKS, len(LAYOUT)))
    _run_case(tmp_path, ctrl, loads, partners=partners)
    coupled = co.Controller(ctrl, LAYOUT, partner=partners)
    free = co.Controller(ctrl, LAYOUT, partner=np.full(len(LAYOUT), -1))
    force = np.asarray(loads[0]) * co.SERVO_TORQUE
    for _ in range(TICKS):
        for _ in range(5):
            coupled.advance(co.CONTROL_DT / 5, force)
            free.advance(co.CONTROL_DT / 5, force)
    assert np.array_equal(coupled.theta, free.theta)


@pytest.mark.parametrize("command", [-1.0, 0.3, 1.0])
def test_parity_with_steering_commands(tmp_path, command):
    rng, ctrl = _genes(7)
    p = co.Controller(ctrl, LAYOUT, command).params
    assert np.any(p.steer_gain[[0, 1, 2]] != 0)
    assert np.any(p.steer_shift != 0)
    loads = rng.uniform(-1.0, 1.0, size=(TICKS, len(LAYOUT)))
    _run_case(tmp_path, ctrl, loads, command)


@pytest.mark.parametrize("command,speed", [(0.0, 0.0), (0.0, 0.5), (-0.6, 0.25), (1.0, 0.7)])
def test_parity_with_speed_commands(tmp_path, command, speed):
    rng, ctrl = _genes(8)
    for slot in (1, 2, 3):                 # speed genes away from the mid value
        b = co.node_base(slot)
        ctrl[b + co.SPEED_GAIN], ctrl[b + co.SPEED_SHIFT] = 0.9, 0.2
    ctrl[co.node_base(4) + co.SPEED_SHIFT] = 0.1
    ctrl[co.node_base(5) + co.SPEED_SHIFT] = 0.95
    p = co.Controller(ctrl, LAYOUT, command, speed).params
    full = co.Controller(ctrl, LAYOUT, command, 1.0).params
    assert np.any(p.amp1 != full.amp1) and np.any(p.offset != full.offset)
    loads = rng.uniform(-1.0, 1.0, size=(TICKS, len(LAYOUT)))
    _run_case(tmp_path, ctrl, loads, command, speed)


def test_parity_open_loop_when_sigma_is_zero(tmp_path):
    rng, ctrl = _genes(4)
    ctrl[[co.node_base(s) + co.SIGMA for s in (1, 2, 3)]] = 0.5   # sigma = 0
    assert np.all(co.Controller(ctrl, LAYOUT).params.sigma == 0.0)
    loads = rng.uniform(-1.0, 1.0, size=(TICKS, len(LAYOUT)))
    _run_case(tmp_path, ctrl, loads)


def test_parity_with_speed_clip_active(tmp_path):
    rng, ctrl = _genes(5)
    ctrl[0] = 1.0                        # 1.5 Hz
    for slot in (1, 2, 3):
        b = co.node_base(slot)
        ctrl[b + co.AMP1] = 1.0
        ctrl[b + co.AMP2] = 1.0
    p = co.Controller(ctrl, LAYOUT).params
    peak = (p.amp1 + 2 * p.amp2) * (p.omega + np.abs(p.sigma))
    assert np.allclose(peak[[0, 1, 2]], co.SERVO_SPEED)
    loads = rng.uniform(-1.0, 1.0, size=(TICKS, len(LAYOUT)))
    _run_case(tmp_path, ctrl, loads)


def test_parity_with_large_sigma_clip(tmp_path):
    rng, ctrl = _genes(7)
    for slot in (1, 2, 3):
        b = co.node_base(slot)
        ctrl[b + co.AMP1] = 1.0
        ctrl[b + co.AMP2] = 0.5
        ctrl[b + co.SIGMA] = 1.0          # largest load feedback
    p = co.Controller(ctrl, LAYOUT).params
    assert np.all(np.abs(p.sigma[[0, 1, 2]]) > 1.0)
    peak = (p.amp1 + 2 * p.amp2) * (p.omega + np.abs(p.sigma))
    assert np.allclose(peak[[0, 1, 2]], co.SERVO_SPEED)
    loads = rng.uniform(-1.0, 1.0, size=(TICKS, len(LAYOUT)))
    _run_case(tmp_path, ctrl, loads)


def test_wheel_speed_signs_reach_the_output(tmp_path):
    rng, ctrl = _genes(6)
    p = co.Controller(ctrl, LAYOUT).params
    assert p.offset[3] > 0 and SIGNS[3] < 0 and SIGNS[4] > 0
    loads = rng.uniform(-1.0, 1.0, size=(TICKS, len(LAYOUT)))
    _run_case(tmp_path, ctrl, loads)


def test_parity_with_a_slower_servo(tmp_path, monkeypatch):
    """The amplitude clip and the wheel clamp follow the control file's servo_speed."""
    rng, ctrl = _genes(9)
    ctrl[0] = 1.0
    for slot in (1, 2, 3):
        b = co.node_base(slot)
        ctrl[b + co.AMP1], ctrl[b + co.AMP2] = 1.0, 1.0
    ctrl[co.node_base(4) + co.OFFSET] = 1.0      # wheels at the end of their range
    ctrl[co.node_base(5) + co.OFFSET] = 0.0
    slow = 3.0
    monkeypatch.setattr(co, "SERVO_SPEED", slow)
    monkeypatch.setattr(co, "WHEEL_RANGE", (-slow, slow))
    p = co.Controller(ctrl, LAYOUT, 0.5).params
    assert np.allclose(((p.amp1 + 2 * p.amp2) * (p.omega + np.abs(p.sigma)))[[0, 1, 2]], slow)
    assert np.all(np.abs(p.offset[[3, 4]]) <= slow)
    loads = rng.uniform(-1.0, 1.0, size=(TICKS, len(LAYOUT)))
    _run_case(tmp_path, ctrl, loads, 0.5, 1.0, slow)


def test_parity_wheel_speed_below_servo_speed(tmp_path, monkeypatch):
    """A kit whose wheels are slower than its joints (MG996R wheels): the core
    clips only the wheels to wheel_speed and keeps servo_speed for the joints."""
    servo, wheel = 7.48, 6.0
    monkeypatch.setattr(co, "SERVO_SPEED", servo)
    monkeypatch.setattr(co, "WHEEL_SPEED", wheel)
    monkeypatch.setattr(co, "WHEEL_RANGE", (-wheel, wheel))
    monkeypatch.setattr(co, "WHEEL_STEER_RANGE", (-wheel, wheel))
    monkeypatch.setattr(co, "WHEEL_SPEED_RANGE", (-wheel, wheel))
    monkeypatch.setattr(co, "WHEEL_DEADBAND", 0.0)
    rng, ctrl = _genes(15)
    for slot in (1, 2, 3):                 # joints ask for more than wheel_speed
        b = co.node_base(slot)
        ctrl[b + co.AMP1], ctrl[b + co.AMP2] = 1.0, 1.0
    ctrl[co.node_base(4) + co.OFFSET] = 1.0      # wheels pushed past their top speed
    ctrl[co.node_base(5) + co.OFFSET] = -1.0
    ctrl[co.node_base(4) + co.STEER_SHIFT] = 1.0
    ctrl[co.node_base(5) + co.STEER_SHIFT] = 1.0
    p = co.Controller(ctrl, LAYOUT, 1.0).params
    assert np.any(np.abs(p.offset[[3, 4]]) == wheel)     # the wheel clamp is active
    assert np.all(np.abs(p.offset[[3, 4]]) <= wheel)
    loads = rng.uniform(-1.0, 1.0, size=(TICKS, len(LAYOUT)))
    _run_case(tmp_path, ctrl, loads, command=1.0, servo_speed=servo,
              wheel_speed=wheel)


def test_reset_restarts_the_controller(tmp_path):
    """Run some ticks, reset, run again: after the reset the core follows a
    fresh controller. The prefix must move the phases, or the reset is vacuous."""
    rng, ctrl = _genes(13)
    prefix = rng.uniform(-1.0, 1.0, size=(TICKS, len(LAYOUT)))
    loads = rng.uniform(-1.0, 1.0, size=(TICKS, len(LAYOUT)))
    _run_case(tmp_path, ctrl, loads, prefix=prefix)
    moved = co.Controller(ctrl, LAYOUT)
    fresh = co.Controller(ctrl, LAYOUT)
    force = np.asarray(prefix[0]) * co.SERVO_TORQUE
    for _ in range(TICKS):
        for _ in range(5):
            moved.advance(co.CONTROL_DT / 5, force)
    assert np.max(np.abs(moved.theta - fresh.theta)) > 1e-2


@pytest.fixture
def headroom():
    co.set_clip_mode("headroom")
    try:
        yield
    finally:
        co.set_clip_mode("command")


@pytest.mark.parametrize("command", [-0.8, 0.5])
def test_parity_headroom_clip(tmp_path, headroom, command):
    """The headroom clip mode: base amplitudes scaled by the stronger side's
    headroom before the steering command, the core does the same."""
    rng, ctrl = _genes(14)
    for slot in (1, 2, 3):
        b = co.node_base(slot)
        ctrl[b + co.AMP1] = 1.0
        ctrl[b + co.AMP2] = 1.0
        ctrl[b + co.STEER_GAIN] = 0.9        # steer gain 0.8, both sides steered
    p = co.Controller(ctrl, LAYOUT, command).params
    co.set_clip_mode("command")
    try:
        plain = co.Controller(ctrl, LAYOUT, command).params
    finally:
        co.set_clip_mode("headroom")
    assert np.any(p.amp1[[0, 1, 2]] != plain.amp1[[0, 1, 2]])   # not vacuous
    loads = rng.uniform(-1.0, 1.0, size=(TICKS, len(LAYOUT)))
    _run_case(tmp_path, ctrl, loads, command)
