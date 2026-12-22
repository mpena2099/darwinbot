"""
hardware.py
-----------
One hardware kit, loaded once at import, that every module reads instead
of keeping its own literals: the servo, the battery, the electronics, the
printed material and the printer. A kit is a YAML file that names one
component per section (`servo: sts3215-12v`, a path, or an inline mapping);
the default is `darwinbot/profiles/kits/default.yaml`, or the file in
`DARWINBOT_PROFILE`. Components are YAML files in `darwinbot/profiles/<section
plural>/`, or in a folder of that name next to the kit.

The values are exposed twice: as frozen dataclasses (`hardware.SERVO.speed`,
`hardware.BATTERY.volts`, ...) for the code, and as the plain `PROFILE` dict
that an archive stores, so a checkpoint knows the hardware it was trained on.
`require(profile)` switches the whole process to another profile by re-running
the same command with `DARWINBOT_PROFILE` set; the experiment scripts call it
right after loading an archive.
"""

import copy
import hashlib
import os
import pathlib
import sys
import tempfile
from dataclasses import dataclass, field, fields
from importlib import resources

import yaml

ENV = "DARWINBOT_PROFILE"


@dataclass(frozen=True)
class Servo:
    speed: float
    stall_torque: float
    load_full_scale: float
    mass: float
    cradle_mass_plate: float
    cradle_mass_link: float
    current_idle: float
    current_stall: float
    joint_friction: float
    joint_armature: float
    joint_kp: float
    wheel_kv: float
    box: tuple
    axis_offset: float
    print_body_height: float
    length: float
    width: float
    height: float
    body_height: float
    z0: float
    axis_x: float
    clearance: float
    tap_x: tuple
    tap_y: float
    m2: float
    horn_bolt_circle: float
    horn_hole_yaw: float
    horn_n_holes: int
    horn_hole_d: float
    horn_bore_d: float
    horn_thickness: float

    # Optional keys (a profile without them is the STS3215 behaviour):
    load_feedback: bool = True   # False: the servo reports no load (a PWM hobby
                                 # servo), so every joint's sigma is 0
    travel: float = 0.0          # rad, +/- limit of a joint; 0 keeps the per-axis
                                 # defaults (builder.JOINT_RANGE)
    wheel_speed: float = 0.0     # rad/s, top speed of a wheel module; 0 = speed
    wheel_deadband: float = 0.0  # fraction of wheel_speed under which a wheel
                                 # command does not turn the wheel
    estimated: bool = False      # True: the case, horn and screw measures were never
                                 # taken from a real servo; an export warns about it
    ranges: dict = field(default_factory=dict)   # {randomize.Ranges field: [lo, hi]}
                                 # in place of the default physics variations


@dataclass(frozen=True)
class Battery:
    capacity_ah: float
    c_rating: float
    volts: float


@dataclass(frozen=True)
class Electronics:
    mass: float
    current_a: float
    box: tuple
    # Optional keys: a profile without them (an archive from before they
    # existed) gets ELECTRONICS_DEFAULTS, the values of the ESP32 board.
    board_name: str = "ESP32 servo driver board"   # BOM row of the board
    board_note: str = ("see docs/hardware-dados.md; the torso hole pattern is a "
                       "PLACEHOLDER, check it against your board before printing")
    board_label: str = "ESP32 board"    # what the screws that hold it are listed for
    holes: tuple = (58.0, 23.0)         # mm: [width, height] rectangle or [[x, y], ...]
    hole_d: float = 3.2                 # mm, clearance hole in the torso plate
    screw_d: float = 3.0                # mm, one screw per hole (M3)


@dataclass(frozen=True)
class Material:
    link_density: float
    shell_density: float
    limb_density: float
    pla_strength: float
    strength_safety: float
    plastic_factor: float


@dataclass(frozen=True)
class Printer:
    bed: float


ELECTRONICS_DEFAULTS = {
    "board_name": Electronics.board_name,
    "board_note": Electronics.board_note,
    "board_label": Electronics.board_label,
    "holes": list(Electronics.holes),
    "hole_d": Electronics.hole_d,
    "screw_d": Electronics.screw_d,
}
SERVO_DEFAULTS = {
    "load_feedback": Servo.load_feedback,
    "travel": Servo.travel,
    "wheel_speed": Servo.wheel_speed,
    "wheel_deadband": Servo.wheel_deadband,
    "ranges": {},
}
DEFAULTS = {"electronics": ELECTRONICS_DEFAULTS, "servo": SERVO_DEFAULTS}


def hole_points(holes):
    """[(x, y)] in mm of the board holes: a [width, height] rectangle centred on
    the origin, or the explicit list of points."""
    if len(holes) == 2 and not isinstance(holes[0], (list, tuple)):
        w, h = holes
        return [(sx * w / 2, sy * h / 2) for sx in (-1, 1) for sy in (-1, 1)]
    return [(x, y) for x, y in holes]


def holes_error(value):
    """Why `value` is not a hole pattern, or None."""
    def num(v):
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if not isinstance(value, (list, tuple)) or not value:
        return "must be [width, height] or a list of [x, y] points"
    if all(num(v) for v in value):
        if len(value) != 2 or min(value) <= 0:
            return "a rectangle is [width, height], both above zero"
        return None
    for pt in value:
        if (not isinstance(pt, (list, tuple)) or len(pt) != 2
                or not all(num(v) for v in pt)):
            return "must be [width, height] or a list of [x, y] points"
    return None


def ranges_error(value):
    """Why `value` is not a set of physics variations, or None."""
    if not isinstance(value, dict):
        return "must be a mapping"
    for key, r in value.items():
        if key not in RANGE_KEYS:
            return f"has the unknown key '{key}' (known: {', '.join(RANGE_KEYS)})"
        if (not isinstance(r, (list, tuple)) or len(r) != 2
                or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in r)
                or not 0 <= r[0] <= r[1]):
            return f"key '{key}' must be [low, high], with 0 <= low <= high"
        if key == "latency" and not all(isinstance(v, int) for v in r):
            return "key 'latency' takes whole control periods"
    return None


# The fields of randomize.Ranges a servo may set (friction, mass and plastic are
# not the servo's).
RANGE_KEYS = ("torque", "supply", "stiffness", "joint_loss", "latency", "damping")


# Descriptive text that changed with no change of hardware: stored text -> today's.
RENAMED_TEXT = {
    "ESP32 dev board, PCA9685 16-channel PWM driver (I2C), MPU-6050 IMU and a 6 V "
    "UBEC of 8 A or more; the torso hole pattern is a PLACEHOLDER, check it against "
    "your boards before printing":
    "ESP32 dev board, PCA9685 16-channel PWM driver (I2C) and MPU-6050 IMU; the torso "
    "hole pattern is a PLACEHOLDER, check it against your boards before printing",
}


def normalize(profile):
    """A copy of a plain profile with the optional keys it lacks filled in, so
    a profile stored before they existed equals the same hardware read today."""
    out = {}
    for name, data in profile.items():
        data = dict(data) if isinstance(data, dict) else data
        if isinstance(data, dict):
            for key, value in DEFAULTS.get(name, {}).items():
                data.setdefault(key, copy.copy(value))
            if name == "servo":     # the only PWM servo before the key existed is unmeasured
                data.setdefault("estimated", not data["load_feedback"])
            if name == "electronics":
                data["board_note"] = RENAMED_TEXT.get(data["board_note"], data["board_note"])
        out[name] = data
    return out


SECTIONS = {"servo": Servo, "battery": Battery, "electronics": Electronics,
            "material": Material, "printer": Printer}
_TUPLES = {"box", "tap_x"}


PLURALS = {"servo": "servos", "battery": "batteries", "electronics": "electronics",
           "material": "materials", "printer": "printers"}
DEFAULT_KIT = "default"


def _shipped():
    return resources.files("darwinbot").joinpath("profiles")


def _yaml(source):
    """(data, label) of a YAML path or importlib resource."""
    label = str(source)
    if hasattr(source, "read_text"):
        text = source.read_text(encoding="utf-8")
    else:
        with open(source, "r", encoding="utf-8") as f:
            text = f.read()
    return yaml.safe_load(text), label


def _section(name, data, cls, label):
    if not isinstance(data, dict):
        raise ValueError(f"hardware profile {label}: '{name}' must be a mapping")
    keys = {f.name for f in fields(cls)}
    data = normalize({name: data})[name]
    missing = sorted(keys - set(data))
    unknown = sorted(set(data) - keys)
    if missing:
        raise ValueError(f"hardware profile {label}: missing key '{name}.{missing[0]}'")
    if unknown:
        raise ValueError(f"hardware profile {label}: unknown key '{name}.{unknown[0]}'")
    if name == "electronics":
        why = holes_error(data["holes"])
        if why:
            raise ValueError(f"hardware profile {label}: 'electronics.holes' {why}")
    if name == "servo":
        why = ranges_error(data["ranges"])
        if why:
            raise ValueError(f"hardware profile {label}: 'servo.ranges' {why}")
    values = {}
    for f in fields(cls):
        value = data[f.name]
        if f.name == "holes":
            value = tuple(tuple(v) if isinstance(v, (list, tuple)) else v for v in value)
        values[f.name] = tuple(value) if f.name in _TUPLES else value
    return cls(**values)


def _component(section, entry, kit_dir, label):
    """The mapping of one kit entry: inline, a path to a YAML file relative to
    the kit, or a component name found next to the kit and then in the
    shipped profiles."""
    if isinstance(entry, dict):
        return entry, label
    if not isinstance(entry, str):
        raise ValueError(f"hardware profile {label}: '{section}' must be a "
                         "component name, a path or a mapping")
    if "/" in entry or entry.endswith((".yaml", ".yml")):
        path = kit_dir.joinpath(entry)
        if not path.is_file():
            raise ValueError(f"hardware profile {label}: {section} file "
                             f"'{entry}' not found ({path})")
    else:
        folder = PLURALS[section]
        candidates = [kit_dir.joinpath(folder, entry + ".yaml"),
                      _shipped().joinpath(folder, entry + ".yaml")]
        path = next((c for c in candidates if c.is_file()), None)
        if path is None:
            raise ValueError(
                f"hardware profile {label}: no {section} component '{entry}' "
                f"(looked in {candidates[0]} and {candidates[1]})")
    data, clabel = _yaml(path)
    return data, clabel


def _parse(source, kit_dir=None):
    """(plain dict, {section: dataclass}) of a kit file, validated. A kit
    entry is a component name, a path or an inline mapping; the plain dict is
    the resolved {section: {key: value}}."""
    data, label = _yaml(source)
    if kit_dir is None:
        kit_dir = pathlib.Path(source).resolve().parent
    if not isinstance(data, dict):
        raise ValueError(f"hardware profile {label}: the file must be a mapping")
    missing = sorted(set(SECTIONS) - set(data))
    unknown = sorted(set(data) - set(SECTIONS))
    if missing:
        raise ValueError(f"hardware profile {label}: missing key '{missing[0]}'")
    if unknown:
        raise ValueError(f"hardware profile {label}: unknown key '{unknown[0]}'")
    plain, parts = {}, {}
    for name, cls in SECTIONS.items():
        raw, clabel = _component(name, data[name], kit_dir, label)
        parts[name] = _section(name, raw, cls, clabel)
        plain[name] = normalize({name: raw})[name] if isinstance(raw, dict) else raw
    return plain, parts


def load(path):
    """Read and validate a kit file, returning its resolved plain dict."""
    return _parse(path)[0]


def default_profile():
    """The plain dict of the shipped default kit, whatever profile is active:
    what an archive from before profiles was trained on."""
    return _parse(_shipped().joinpath("kits", f"{DEFAULT_KIT}.yaml"),
                  _shipped().joinpath("kits"))[0]


def require(profile):
    """Make `profile` the active one. When it differs from the profile loaded
    at import, write it to a temporary YAML and re-exec this command with
    DARWINBOT_PROFILE set, so every module reads the same values."""
    profile = normalize(profile)
    if profile == PROFILE:
        return
    text = yaml.safe_dump(profile, sort_keys=False)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    path = os.path.join(tempfile.gettempdir(), f"darwinbot-profile-{digest}.yaml")
    try:
        with open(path, encoding="utf-8") as f:
            same = f.read() == text
    except FileNotFoundError:
        same = False
    if not same:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
    os.environ[ENV] = path
    print(f"[darwinbot] hardware profile differs: restarting with {path}", flush=True)
    os.execv(sys.executable, [sys.executable, *sys.argv])


_path = os.environ.get(ENV)
if _path:
    _source = _path
    NAME = os.path.splitext(os.path.basename(_path))[0]
else:
    _source = _shipped().joinpath("kits", f"{DEFAULT_KIT}.yaml")
    NAME = DEFAULT_KIT
PROFILE, _parts = _parse(_source, None if _path else _shipped().joinpath("kits"))
SERVO = _parts["servo"]
BATTERY = _parts["battery"]
ELECTRONICS = _parts["electronics"]
MATERIAL = _parts["material"]
PRINTER = _parts["printer"]
