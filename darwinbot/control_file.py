"""
control_file.py
---------------
Writes and reads the JSON control file of docs/formato-controle.md (format 5),
the hand-off from the evolved Tegotae CPG to the ESP32 firmware.

Format 3 adds the two steering genes to format 2, format 4 the two speed genes,
format 5 the coupling of each joint to its partner (couple_to, couple_k,
couple_lag). Files still carry the amplitudes and offsets without either
command; the firmware applies the steering and speed commands and only then the
servo speed clip. An older file may name an optional top-level clip_mode;
"command" still reads, the removed "headroom" is refused, and files written now
leave the field out. The optional wheel_speed
is a wheel module's top speed; files without it use servo_speed, and an absent
driver means the STS3215 bus.

No dependency on morphology or builder: it takes the actuator layout, the
controller parameters and the joint limits as plain data.
"""

import json
import math

from darwinbot.controller import (CONTROL_DT, LOAD_FEEDBACK, LOAD_FULL_SCALE, RAMP_TIME,
                                  SERVO_SPEED, WHEEL_SPEED)

FORMAT = 5
CONTROL_HZ = round(1 / CONTROL_DT)   # same as the simulation
ZERO = 2048
DRIVER = "bus" if LOAD_FEEDBACK else "pwm"   # a servo that reports no load is a PWM one
CLIP_MODES = ("command",)   # "headroom" was removed in v0.5.0 (C8)

_STEER_KEYS = ("steer_gain", "steer_shift")
_SPEED_KEYS = ("speed_gain", "speed_shift")
_COUPLE_KEYS = ("couple_to", "couple_k", "couple_lag")
_SERVO_KEYS = {
    "position": ("id", "name", "mode", "amp1", "phase1", "offset", "amp2", "phase2",
                 "sigma", "sign", "zero", "min", "max") + _STEER_KEYS + _SPEED_KEYS
                + _COUPLE_KEYS,
    "wheel": ("id", "name", "mode", "speed", "sign") + _STEER_KEYS + _SPEED_KEYS
             + _COUPLE_KEYS,
}
_TOP_KEYS = ("format", "robot", "fitness", "control_hz", "ramp_time", "frequency", "servos")


def make_control_file(robot_name, fitness, layout, params, joint_ranges, signs=None,
                      control_hz=CONTROL_HZ, ramp_time=RAMP_TIME,
                      load_full_scale=LOAD_FULL_SCALE, servo_speed=SERVO_SPEED,
                      wheel_speed=WHEEL_SPEED, driver=DRIVER) -> dict:
    """
    Build the control dict. layout items are (slot, kind, axis) in servo order
    (morphology.Actuator), params is controller.Params and signs the mounting
    sign of every servo (default 1). joint_ranges is either one symmetric limit
    per axis or one (lo, hi) per servo in layout order (None for a wheel).
    load_full_scale is the fraction of the
    servo maximum torque that the simulation treats as N = 1, servo_speed the
    no-load speed (rad/s) the joint amplitude clip uses, wheel_speed the top
    speed of a wheel module (rad/s). driver "bus" numbers the servos 1..n (bus
    IDs) and leaves the field out; "pwm" writes it and numbers them 0..n-1, the
    PCA9685 channels. The file is always the command clip mode.
    """
    servos = []
    n = len(layout)
    first = 0 if driver == "pwm" else 1
    partner = getattr(params, "partner", None)
    partner = [-1] * n if partner is None else partner
    couple_k = getattr(params, "couple_k", None)
    couple_k = [0.0] * n if couple_k is None else couple_k
    couple_lag = getattr(params, "couple_lag", None)
    couple_lag = [0.0] * n if couple_lag is None else couple_lag
    for i, (slot, kind, axis) in enumerate(layout):
        name = f"s{slot}_{axis}"
        sign = 1 if signs is None else int(signs[i])
        if kind == "wheel":
            servos.append({"id": i + first, "name": name, "mode": "wheel",
                           "speed": float(params.offset_base[i]), "sign": sign,
                           "steer_gain": float(params.steer_gain[i]),
                           "steer_shift": float(params.steer_shift[i]),
                           "speed_gain": float(params.speed_gain[i]),
                           "speed_shift": float(params.speed_shift[i]),
                           "couple_to": int(partner[i]),
                           "couple_k": float(couple_k[i]),
                           "couple_lag": float(couple_lag[i])})
        else:
            if isinstance(joint_ranges, dict):      # one symmetric limit per axis
                lo, hi = -float(joint_ranges[axis]), float(joint_ranges[axis])
            else:                                   # one (lo, hi) per servo
                lo, hi = (float(v) for v in joint_ranges[i])
            servos.append({"id": i + first, "name": name, "mode": "position",
                           "amp1": float(params.amp1_base[i]),
                           "phase1": float(params.phase1[i]),
                           "offset": float(params.offset_base[i]),
                           "amp2": float(params.amp2_base[i]),
                           "phase2": float(params.phase2[i]),
                           "sigma": float(params.sigma[i]),
                           "steer_gain": float(params.steer_gain[i]),
                           "steer_shift": float(params.steer_shift[i]),
                           "speed_gain": float(params.speed_gain[i]),
                           "speed_shift": float(params.speed_shift[i]),
                           "couple_to": int(partner[i]),
                           "couple_k": float(couple_k[i]),
                           "couple_lag": float(couple_lag[i]),
                           "sign": sign, "zero": ZERO, "min": lo, "max": hi})
    d = {"format": FORMAT, "robot": robot_name, "fitness": float(fitness),
         "control_hz": control_hz, "ramp_time": ramp_time,
         "load_full_scale": float(load_full_scale),
         "servo_speed": float(servo_speed),
         "wheel_speed": float(wheel_speed),
         "frequency": float(params.omega) / (2 * math.pi), "servos": servos}
    if driver != "bus":
        d["driver"] = driver
    return d


def write_control_file(d: dict, path) -> None:
    """Validate d, then write it as indented JSON."""
    _validate(d)
    with open(path, "w") as f:
        json.dump(d, f, indent=2, allow_nan=False)
        f.write("\n")


def read_control_file(path) -> dict:
    """Load and validate a control file (format 2 to 5); ValueError if malformed."""
    with open(path) as f:
        d = json.load(f)
    _validate(d)
    d.setdefault("load_full_scale", LOAD_FULL_SCALE)    # optional fields
    d.setdefault("servo_speed", SERVO_SPEED)
    d.setdefault("wheel_speed", d["servo_speed"])       # older files: no wheel top speed
    for s in d["servos"]:                               # older formats lack the genes
        for k in _STEER_KEYS + _SPEED_KEYS:
            s.setdefault(k, 0.0)
        s.setdefault("couple_to", -1)
        s.setdefault("couple_k", 0.0)
        s.setdefault("couple_lag", 0.0)
    return d


def _finite(value, where: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) \
            or not math.isfinite(value):
        raise ValueError(f"{where} must be a finite number, got {value!r}")


def _validate(d) -> None:
    if not isinstance(d, dict):
        raise ValueError("control file must be a JSON object")
    version = d.get("format")
    if version not in (2, 3, 4, FORMAT):
        raise ValueError(f"unsupported control file format {version!r}, "
                         f"only formats 2 to {FORMAT} are supported")
    for k in _TOP_KEYS:
        if k not in d:
            raise ValueError(f"control file missing field '{k}'")
    _finite(d["frequency"], "frequency")
    if d["frequency"] <= 0:
        raise ValueError(f"frequency must be positive, got {d['frequency']!r}")
    _finite(d["ramp_time"], "ramp_time")
    if d["ramp_time"] < 0:
        raise ValueError(f"ramp_time must be >= 0, got {d['ramp_time']!r}")
    _finite(d["control_hz"], "control_hz")
    if d["control_hz"] <= 0:
        raise ValueError(f"control_hz must be positive, got {d['control_hz']!r}")
    scale = d.get("load_full_scale", LOAD_FULL_SCALE)
    _finite(scale, "load_full_scale")
    if not 0 < scale <= 1:
        raise ValueError(f"load_full_scale must be in (0, 1], got {scale!r}")
    speed = d.get("servo_speed", SERVO_SPEED)
    _finite(speed, "servo_speed")
    if not speed > 0:
        raise ValueError(f"servo_speed must be a positive number, got {speed!r}")
    wheel = d.get("wheel_speed", speed)
    if isinstance(wheel, bool) or not isinstance(wheel, (int, float)) or not wheel > 0:
        raise ValueError(f"wheel_speed must be a positive number, got {wheel!r}")
    driver = d.get("driver", "bus")
    if driver not in ("bus", "pwm"):
        raise ValueError(f"driver must be 'bus' or 'pwm', got {driver!r}")
    clip = d.get("clip_mode", "command")
    if clip not in CLIP_MODES:
        raise ValueError(f"clip_mode {clip!r} is no longer supported; "
                         "export the robot again")
    lo_id, hi_id = (0, 15) if driver == "pwm" else (1, 253)
    ids = set()
    n = len(d["servos"])
    for s in d["servos"]:
        mode = s.get("mode")
        if mode not in _SERVO_KEYS:
            raise ValueError(f"servo {s.get('id')!r}: unknown mode {mode!r}")
        keys = _SERVO_KEYS[mode]
        if version < 5:                                 # older files lack coupling
            keys = tuple(k for k in keys if k not in _COUPLE_KEYS)
        if version < 4:                                 # older files lack speed
            keys = tuple(k for k in keys if k not in _SPEED_KEYS)
        if version < 3:                                 # and format 2 steering
            keys = tuple(k for k in keys if k not in _STEER_KEYS)
        for k in keys:
            if k not in s:
                raise ValueError(f"servo {s.get('id')!r} missing field '{k}'")
            if k not in ("id", "name", "mode"):
                _finite(s[k], f"servo {s.get('id')!r} {k}")
        if s["id"] in ids or not lo_id <= s["id"] <= hi_id:
            raise ValueError(f"servo id {s['id']!r} duplicated or outside "
                             f"{lo_id}..{hi_id}")
        ids.add(s["id"])
        if s["sign"] not in (-1, 1):
            raise ValueError(f"servo {s['id']!r} sign must be -1 or 1, got {s['sign']!r}")
        if mode == "position" and not s["min"] <= s["max"]:
            raise ValueError(f"servo {s['id']!r} has min {s['min']!r} "
                             f"above max {s['max']!r}")
        if "couple_to" in s:
            couple_to = s["couple_to"]
            if (isinstance(couple_to, bool) or not isinstance(couple_to, int)
                    or not -1 <= couple_to < n):
                raise ValueError(f"servo {s['id']!r} couple_to {couple_to!r} is not "
                                 f"an index in -1..{n - 1}")
