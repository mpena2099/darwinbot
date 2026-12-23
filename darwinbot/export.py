"""
export.py
---------
Evolved robot -> build folder for the real DarwinBot: control.json, STL and STEP parts, bill of materials,
assembly notes and the MJCF used in simulation.

The body is a module tree (darwinbot/morphology.py), so everything is read by
walking the tree: one STL per distinct part (the extruded torso contour plate
or its tiles, one per link size and profile, elbow size, wheel radius and width, caster
wheel radius, foot shape and radius and spring flexure, servo cradle and
wedge, splice plates, one plate per spine segment size), and one assembly row per servo in
layout order. Mount positions on the plate are the core slot offsets of
Morphology.slot_frame, in mm.
"""

import csv
import os
import zlib
from collections import Counter
from typing import NamedTuple

import numpy as np

from darwinbot import builder, dims, hardware, power
from darwinbot import morphology as morpho
from darwinbot import urdf
from darwinbot.control_file import DRIVER, make_control_file, write_control_file
from darwinbot.controller import Controller, couple_partners
from darwinbot.fitness import UNSTABLE_SCORE
from darwinbot.inner import cpu_evaluator
from darwinbot.sim import Episode
from darwinbot.terrain import get_terrains

CORE_SLOTS = ("front", "back", "left-front", "left-middle", "left-rear",
              "right-front", "right-middle", "right-rear",
              "top front", "top rear", "bottom front", "bottom rear")
ELBOW_SLOTS = {1: "left elbow", 2: "right elbow"}


def link_name(profile, bend_deg, length, width, thick, axis=None, foot_r=None,
              tip_axis=None, elbow=()):
    """STL name of a link: profile and whole-degree bend when bent, then the
    U link fork axis, the tip cradle axis, the foot socket radius, the side fin
    trims for the elbow plates bolted on (0 when that side is plain) and the
    passive side modules printed with the link (distance, angle)."""
    name = f"link_{length}x{width}x{thick}"
    if profile != "straight":
        name += f"_{profile}{int(round(bend_deg))}"
    if axis:
        name += f"_u{axis[0]}"
    if tip_axis:
        name += f"_c{tip_axis[0][0]}" + (f"r{tip_axis[1]}" if tip_axis[1] else "")
    if foot_r:
        name += (f"_foot{foot_r}" if isinstance(foot_r, int)
                 else f"_foot{foot_r[1]}{foot_r[0]}" + (f"a{foot_r[2]}" if len(foot_r) > 2 and foot_r[2] else ""))
    if len(elbow) >= 2 and any(e is not None for e in elbow[:2]):
        name += "_e" + "_".join("0" if e is None else "x".join(str(v) for v in e)
                                for e in elbow[:2])
    for d, a, r, shape, *roll in (elbow[2] if len(elbow) > 2 else ()):
        name += f"_b{d}a{a}" + (f"{shape[0]}{r}" if r else "") + (
            f"x{roll[0]}" if roll and roll[0] else "")
    if len(elbow) > 3 and elbow[3]:
        name += "_k%05d" % (zlib.crc32(repr(elbow[3]).encode()) % 100000)
    return name


def has_elbows(elbow):
    """True when a link's `elbow` field carries anything: a fin trim for a
    bolted elbow plate or a side module printed with the link."""
    return any(e is not None for e in elbow[:2]) or any(elbow[2:])


# Servo and cradle measures (mm), defined in morphology.py with the helpers
# the simulation shares with the export; imported here under the same names.
from darwinbot.morphology import (CRADLE_GAP, CRADLE_SLACK, MIN_FIN, MOUNT_DROP,  # noqa: E402,F401
                                  SERVO_AXIS_X, SERVO_BODY, _mm, elbow_trim,
                                  plate_drop, servo_axis, servo_roll, torso_mounted)


def print_owner(morph, i):
    """Id of the node whose printed link also holds node i: a plain link
    (kind `link`) hung on a joint or another link is rigid with it, overlaps its
    end, and is printed as one piece with it (unless one of them is cut to fit
    the bed: print_piece)."""
    n = morph.nodes[i]
    while n.kind == "link" and morph.nodes[n.parent].kind in ("joint", "link"):
        i = n.parent
        n = morph.nodes[i]
    return i


def elbow_name(dist, angle, width, thick, axis=None):
    """STL name of an elbow plate, with the axis of the cradle at its far end."""
    name = f"elbow_{dist}mm_{angle}deg_{width}x{thick}"
    if axis:
        name += f"_c{axis[0][0]}" + (f"r{axis[1]}" if axis[1] else "")
    return name


def link_args(morph, i):
    """(length, width, thick, profile, bend, axis, foot_r, tip_axis, elbow) of
    the printed plate of node i, in whole millimetres and whole degrees.
    `elbow` is (right fin edge, left fin edge, side modules): a fin edge where
    an elbow plate of a side servo is bolted on the tip, and the passive side
    modules (distance, angle, foot radius, foot shape) that are printed as one
    piece with the link, a foot spigot at the end of each."""
    node = morph.nodes[i]
    cm = morph.child_map()
    cuts = morpho.splices(morph)
    free = i not in cm and node.kind != "spring"
    tip = tip_foot = None
    trims = {1: None, -1: None}
    bars, rigid = [], []
    for slot, c in sorted(cm.get(i, {}).items()):
        child = morph.nodes[c]
        if child.kind == "link" and node.kind in ("joint", "link"):
            off, rot = morph.rel_frame(child)
            args, cut = link_args(morph, c), ()
            if c in cuts:       # only its near side is printed with this link
                args, cut = _near_args(args), (_cut_mm(cuts[c]),)
            rigid.append((tuple(round(float(v) * 1000, 1) for v in off),
                          tuple(round(float(v), 4) for v in rot.reshape(9)),
                          args, *cut))
            if slot:            # the bar that joins it to this link's tip
                bars.append(((1 if slot == 1 else -1) * _mm(morpho.elbow_distance(child)),
                             int(round(np.degrees(morpho.elbow_angle(child)))), 0, ""))
            continue
        if not slot:
            tip = servo_axis(morph, c)
            tip = (tip, servo_roll(morph, c)) if tip else None
            if child.kind == "foot":
                tip_foot = _mm(child.foot_rad)
                if child.foot_shape != "sphere":
                    tip_foot = (tip_foot, child.foot_shape,
                                int(round(np.degrees(child.rot))) % 360)
            continue
        side = 1 if slot == 1 else -1
        dist = _mm(morpho.elbow_distance(child))
        angle = int(round(np.degrees(morpho.elbow_angle(child))))
        axis = servo_axis(morph, c)
        if axis:
            at, x0, x1 = elbow_trim(dist, angle, axis,
                                    servo_roll(morph, c, side))
            trims[side] = (side * at, x0, x1)
        elif child.kind == "spring":
            continue         # a flexure has its own plate; the TPU part is not drawn
        elif child.kind == "foot":
            bars.append((side * dist, angle, _mm(child.foot_rad), child.foot_shape,
                         int(round(np.degrees(child.rot))) % 360
                         if child.foot_shape != "sphere" else 0))
        else:
            bars.append((side * dist, angle, 0, ""))
    return (_mm(node.length), _mm(node.width),
            _mm(morpho.plate_thick(node)), node.profile,
            int(round(np.degrees(node.bend))) if node.profile != "straight" else 0,
            node.axis if node.kind == "joint" else None,
            _mm(morpho.section_radius(node)) if free else tip_foot, tip,
            (trims[1], trims[-1], tuple(bars), tuple(rigid)))


def _near_args(args):
    """link_args of the root side of a cut link: no tip, nothing hung on it."""
    return args[:6] + (None, None, (None, None, (), ()))


def _cut_mm(cut):
    """A morphology.splices entry in the millimetres parts.link takes."""
    return cut[0], _mm(cut[1])


def printed_plates(morph, i, cuts):
    """Keys of the plates printed for node i, in part_counts: link_args, plus
    ((piece, mm), side) for a link cut to fit the bed. The near side of a cut
    link hung on another one is part of that one's plate."""
    cut = cuts.get(i)
    if cut is None:
        return [link_args(morph, i)] if print_owner(morph, i) == i else []
    args, at = link_args(morph, i), _cut_mm(cut)
    far = args[:5] + (None,) + args[6:] + (at, "far")
    if print_owner(morph, i) != i:
        return [far]
    return [_near_args(args) + (at, "near"), far]


def print_piece(morph, i, cuts):
    """(node id, is a far side) of the printed plate that holds the tip of
    node i."""
    while i not in cuts and print_owner(morph, i) != i:
        i = morph.nodes[i].parent
    return i, i in cuts


def plate_name(key):
    """File name, without extension, of a plate of printed_plates."""
    length, width, thick, profile, bend, axis, foot, tip, elbow, *cut = key
    name = link_name(profile, bend, length, width, thick, axis, foot, tip, elbow)
    if cut:
        (k, at), side = cut
        pieces = {"straight": 1, "L": 2, "arc": 3}[profile]
        name += f"_{side}{int(round(k * length / pieces)) + at}"
    return name


def plate_part(key):
    """The build123d solid of a plate of printed_plates."""
    from darwinbot import parts
    length, width, thick, profile, bend, axis, foot, tip, elbow, *cut = key
    return parts.link(length, width, thick, profile, bend, axis=axis, foot_r=foot,
                      tip_axis=tip, elbow=elbow, cut=cut[0] if cut else None,
                      side=cut[1] if cut else None)


def straps(morph):
    """{width mm: count} of the straps of the cut links, two per cut."""
    out = Counter()
    for i in morpho.splices(morph):
        out[_mm(morph.nodes[i].width)] += 2
    return out


def elbow_args(morph, parent, child):
    """(distance, angle, width, thick, axis) of the plate that carries the
    side module `child` of `parent`."""
    p = morph.nodes[parent]
    c = morph.nodes[child]
    return (_mm(morpho.elbow_distance(c)),
            int(round(np.degrees(morpho.elbow_angle(c)))),
            _mm(p.width), _mm(morpho.plate_thick(p)),
            (servo_axis(morph, child),
             servo_roll(morph, child, 1 if c.slot == 1 else -1))
            if servo_axis(morph, child) else None)


def _rot_x(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# Rotation from the cradle's own frame (output axis along Z, servo body behind
# it along -X) to the module frame of a joint about each axis; the same turns
# as parts._axis_rot.
CRADLE_FRAME = {"pitch": np.eye(3), "yaw": _rot_x(-90.0),
                "roll": _rot_x(180.0) @ _rot_y(90.0)}
MAX_WEDGE_TILT = 20.0    # a steeper roll slides the foot out of the cradle caps


def cradle_name(axis, angle=0.0, foot="side"):
    """STL name of a standalone cradle: `cradle_<axis>`, with the wedge angle
    when a rolled torso mount shortens its foot, `_back` for a foot behind the
    servo (output axis vertical) and `_free` for a cradle without a foot."""
    if foot == "free":
        return f"cradle_{axis}_free"
    if foot == "back":
        return f"cradle_{axis}_back"
    return f"cradle_{axis}" + (f"_w{int(round(angle))}" if angle else "")


def wedge_name(angle):
    """STL name of a rolled-mount wedge."""
    return f"wedge_{int(round(angle))}"


class Mount(NamedTuple):
    """How the cradle of a servo on the torso bolts down."""
    kind:  str       # "side", "back" or "free"
    side:  int       # +1, or -1 when the cradle is turned over its length
    angle: float     # degrees of roll a wedge takes up; the sign follows `shift`
    drop:  float     # mm from the output axis to the foot face
    shift: float     # mm the foot slides along the output axis (0: centred)


FREE = Mount("free", 1, 0.0, 0.0, 0.0)


def torso_mount(morph, i):
    """The Mount of the servo at i when it hangs on the torso, else None.
    A `side` foot is on the cradle's own -Y (+Y when turned over), the side
    that points down, perpendicular to the output axis; on an edge slot rolled
    by anything but a right angle it is tilted by `angle` degrees, shortened to
    `drop` mm from the output axis and slid by `shift`, leaving room for a
    wedge on the tab. A `back` foot sits behind a servo whose output axis
    stands vertical. A `free` cradle has no foot: a face mount, a roll axis
    whose body would stand through the plate, or a roll steeper than a wedge
    takes up."""
    n = morph.nodes[i]
    if not torso_mounted(morph, i):
        return None
    if n.parent == 0 and n.slot in morpho.FACE_SLOTS:
        return FREE
    axis = servo_axis(morph, i)
    frame = morph.rel_frame(n)[1] @ CRADLE_FRAME[axis]
    flip = np.diag([1.0, -1.0, -1.0])
    z = frame @ np.array([0.0, 0.0, 1.0])
    full = plate_drop(morph)
    if abs(z[2]) > 1.0 - 1e-6:           # output axis vertical: foot behind
        return Mount("back", 1 if z[2] > 0 else -1, 0.0, full, 0.0)
    side = max((1, -1), key=lambda s: -(frame @ np.array([0.0, -s, 0.0]))[2])
    placed = frame if side > 0 else frame @ flip
    u = placed @ np.array([0.0, -1.0, 0.0])
    tilt = float(np.degrees(np.arccos(np.clip(-u[2], -1.0, 1.0))))
    if tilt < 0.5:
        return Mount("side", side, 0.0, full, 0.0)
    if tilt > MAX_WEDGE_TILT or axis == "roll":
        return FREE
    a = np.radians(tilt)
    # the pattern centre hangs plumb under the axis, drop / cos(tilt) below it
    drop = max((full - WEDGE_T - 0.5 * WEDGE_W * np.tan(a)) * np.cos(a),
               MOUNT_MIN_DROP)
    h = np.array([u[0], u[1], 0.0]) / np.hypot(u[0], u[1])
    slide = float((placed @ np.array([0.0, 0.0, 1.0])) @ h)     # +-cos(tilt)
    shift = -drop * np.sin(a) / slide
    return Mount("side", side, tilt * (1.0 if shift >= 0 else -1.0), float(drop),
                 float(shift))


def _layout_ranges(morph, layout):
    """Joint limits of every servo in layout order, as the simulation measures
    them (builder.joint_ranges); wheels get None."""
    ranges = builder.joint_ranges(morph)
    default = lambda a: (-builder.JOINT_RANGE[a.axis], builder.JOINT_RANGE[a.axis])
    return [ranges.get(a.slot, default(a)) if a.kind == "joint" else None
            for a in layout]


def foot_name(shape, radius):
    """STL name of a foot: the sphere keeps its old name."""
    return f"foot_{radius}" if shape == "sphere" else f"foot_{shape}_{radius}"


# Stack-up constants, equal to parts.WALL, parts.PLATE_T (parts needs build123d,
# the bill of materials does not).
FLOOR_T = dims.MOUNT_FOOT_T_MM            # cradle foot, under the servo on a torso tab
PLATE_T = dims.PLATE_T_MM            # torso plate and splice strip
CRADLE_BACK = dims.CRADLE_BACK_MM       # parts.CRADLE_BACK: cradle back wall behind the axis
WEDGE_T = dims.WEDGE_T_MM            # thinnest edge of a rolled-mount wedge
WEDGE_W = dims.WEDGE_W_MM           # wedge side (parts.MOUNT_SIDE + 2 * parts.WALL + 2)
BACK_FOOT_X = dims.BACK_FOOT_X_MM       # M3 pattern of a back foot behind the axis (parts.BACK_FOOT_X)
MOUNT_MIN_DROP = 12.0    # shortest cradle foot: it merges into the sleeve below
TONGUE_T = dims.TONGUE_T_MM          # elbow tongue lapped on a link tip (parts.TONGUE_T)
NUT_T = 2.4              # M3 nut
M3_LENGTHS = (6, 8, 10, 12, 16, 20, 25, 30)


def screw_length(stack_mm):
    """Shortest stock M3 screw that crosses the stack and reaches a nut."""
    need = stack_mm + NUT_T
    return next((L for L in M3_LENGTHS if L >= need), M3_LENGTHS[-1])


def mount_positions_mm(morph):
    """(x, y, yaw in degrees) on the torso plate of every used core slot, in
    mm. The yaw is the attachment angle of the child on the core, in the
    frame of the slot; it turns the tab footprint and the mounting pattern.
    A face mount (top or bottom) has the yaw about the vertical and a fourth
    element True: it is drilled through the plate, with no edge tab. A servo
    whose output axis stands vertical bolts down behind itself: its mount
    carries a fifth element, how far behind the axis the holes are."""
    out = []
    for slot, child in sorted(morph.child_map().get(0, {}).items()):
        off, rot = morph.slot_frame(morph.nodes[0], slot, morph.nodes[child])
        x, y = float(off[0]) * 1000, float(off[1]) * 1000
        if slot in morpho.FACE_SLOTS:      # local X is vertical: read the yaw off Y
            out.append((x, y, float(np.degrees(np.arctan2(-rot[0, 1], rot[1, 1]))),
                        True))
        else:
            m = (x, y, float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0]))))
            if (seat := torso_mount(morph, child)) and seat.kind == "back":
                m += (False, BACK_FOOT_X)
            out.append(m)
    return out


def segment_mounts_mm(morph, seg_id):
    """(x, y, yaw in degrees) mounts on the plate of one segment, in mm and in
    the frame of the plate: the spine servo at its near end, then every used
    slot. Slot offsets of Morphology.slot_frame minus the plate centre."""
    node = morph.nodes[seg_id]
    centre = morpho.segment_center(node)
    out = [(-node.length * 500.0, 0.0, 180.0)]
    for slot, child in sorted(morph.child_map().get(seg_id, {}).items()):
        off, rot = morph.slot_frame(node, slot, morph.nodes[child])
        out.append(((float(off[0]) - centre[0]) * 1000,
                    (float(off[1]) - centre[1]) * 1000,
                    float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0])))))
    return out


def segment_parts(morph):
    """{(length mm, width mm): mounts} of the spine plates, one entry per size;
    equal sizes share one STL carrying the mounts of all of them."""
    out = {}
    for i, n in morph.nodes.items():
        if n.kind == "segment":
            mounts = out.setdefault((_mm(n.length), _mm(n.width)), [])
            for m in segment_mounts_mm(morph, i):
                if all(max(abs(a - b) for a, b in zip(m, k, strict=True)) > 0.5
                       for k in mounts):
                    mounts.append(m)
    return out


def part_counts(morph):
    """Printed parts needed, keyed by whole millimetres: links by
    (length, width, thick, profile, bend deg, fork axis, foot radius, tip
    cradle axis), elbow plates by (distance, angle deg, width, thick, cradle
    axis), cradles by (axis, wedge angle, has a foot) for the servos on the torso, wedges
    by angle, feet by (shape, radius), wheels by (radius, width), springs by (width,
    blade), tails by length and caster wheels by radius; skids and spikes as
    plain counts."""
    cm = morph.child_map()
    cuts = morpho.splices(morph)
    links, wheels = Counter(), Counter()
    feet, elbows, springs, tails = Counter(), Counter(), Counter(), Counter()
    cradles, wedges, casters = Counter(), Counter(), Counter()
    skids = spikes = 0
    for i, n in morph.nodes.items():
        if n.kind in ("joint", "link", "spring"):
            links.update(printed_plates(morph, i, cuts))
            if n.kind == "spring":
                springs[(_mm(n.width), _mm(n.thick))] += 1
            for slot, child in sorted(cm.get(i, {}).items()):
                if slot and servo_axis(morph, child):
                    elbows[elbow_args(morph, i, child)] += 1
            if i not in cm and n.kind != "spring":
                feet[("sphere", _mm(morpho.section_radius(n)))] += 1
        mount = torso_mount(morph, i)
        if mount:
            cradles[(servo_axis(morph, i), int(round(mount.angle)),
                     mount.kind)] += 1
            if mount.angle:
                wedges[abs(int(round(mount.angle)))] += 1
        if n.kind == "wheel":
            wheels[(_mm(n.wheel_rad), _mm(n.wheel_width))] += 1
        elif n.kind == "caster":
            casters[_mm(n.wheel_rad)] += 1
        elif n.kind == "foot":
            feet[(n.foot_shape, _mm(n.foot_rad))] += 1
        elif n.kind == "tail":
            tails[_mm(n.length)] += 1
        elif n.kind == "skid":
            skids += 1
        elif n.kind == "spike":
            spikes += 1
    return (links, wheels, feet, elbows, springs, tails, skids, spikes,
            casters, cradles, wedges)


FOOT_R, FOOT_MIN_R, HUB_LEN = 9.0, 8.6, 12.0    # parts.FOOT_R, FOOT_MIN_R, hub length
RISER_FLANGE_T = 3.0                             # parts.RISER_FLANGE_T
MIN_RISER = 1.0


def foot_back_mm(node):
    """How far the printed foot reaches back along its own X from the module
    origin, in mm: the stem of a sphere foot, the hub behind a blade, pad or
    claw. Equal to the bounding box of parts.foot."""
    r = max(_mm(node.foot_rad), FOOT_MIN_R)
    return {"sphere": 10.0 * r / FOOT_R, "blade": r + HUB_LEN,
            "pad": r / 6 + HUB_LEN, "claw": HUB_LEN}[node.foot_shape]


class Riser(NamedTuple):
    """Printed post under a passive module on a core face slot."""
    height: int      # mm from the plate face to the module's back face
    side:   int      # +1 on top of the plate, -1 under it
    x:      float    # mm on the plate
    y:      float
    yaw:    float    # degrees, as the plate's mount pattern


def riser(morph, i):
    """The Riser under node i, or None. A foot on a face slot of the core has nothing between it and the plate: the simulation welds it
    to the torso volume, the printed robot needs a post from the plate to it."""
    n = morph.nodes[i]
    if i == 0 or n.parent != 0 or n.slot not in morpho.FACE_SLOTS \
            or n.kind != "foot":
        return None
    off, rot = morph.slot_frame(morph.nodes[0], n.slot, n)
    u = rot[:, 0]
    side = 1 if n.slot in (8, 9) else -1
    if u[2] * side <= 0.5:
        return None
    base = float(off[2]) * 1000.0 - u[2] * foot_back_mm(n)
    face = -plate_drop(morph) if side > 0 else -(plate_drop(morph) + PLATE_T)
    height = int(np.floor((base - face) * side))     # never into the foot hub
    if height < MIN_RISER:
        return None
    yaw = float(np.degrees(np.arctan2(-rot[0, 1], rot[1, 1])))
    return Riser(height, side, float(off[0]) * 1000, float(off[1]) * 1000, yaw)


def risers(morph):
    """{height mm: count} of the printed posts of a robot."""
    return Counter(r.height for i in morph.nodes if (r := riser(morph, i)))


def torso_polygon_mm(morph):
    """Torso contour vertices in mm, for the printable plate."""
    return [(x * 1000, y * 1000) for x, y in morph.torso_polygon()]


def torso_size_mm(morph):
    """Bounding box (x, y) of the torso contour in mm."""
    poly = torso_polygon_mm(morph)
    return (max(x for x, _ in poly) - min(x for x, _ in poly),
            max(y for _, y in poly) - min(y for _, y in poly))


def _torso_names(morph):
    """STL names of the torso pieces, plus (span mm, count) for each splice."""
    from darwinbot import parts
    _, _, tw, th, nx, ny = parts.tile_plan(
        torso_polygon_mm(morph), mount_positions_mm(morph))
    if nx == 1 and ny == 1:
        return ["torso_plate.stl"], Counter()
    spans = Counter()
    if nx > 1:
        spans[int(round(th))] += (nx - 1) * ny
    if ny > 1:
        spans[int(round(tw))] += (ny - 1) * nx
    return [f"torso_tile_{i + 1}.stl" for i in range(nx * ny)], spans


def bom_rows(morph, supply=0):
    """Bill of materials as (item, quantity, note) rows. supply: amperes the 6 V
    supply of a PWM kit must carry (power.supply_amps), 0 when not estimated."""
    n = morph.n_servos
    (links, wheels, feet, elbows, springs, tails, skids, spikes,
     casters, cradles, wedges) = part_counts(morph)
    torso, splices = _torso_names(morph)
    if DRIVER == "pwm":
        n_wheels = sum(a.kind == "wheel" for a in morph.layout())
        rows = [("MG996R servo, 180 degree", n - n_wheels, "PWM servo at 6 V, for the joints")]
        if n_wheels:
            rows.append(("MG996R servo, continuous rotation (360 degree)", n_wheels,
                         "PWM servo at 6 V, for the wheels"))
    else:
        rows = [("Feetech STS3215 servo, 12 V (C018)", n, "bus servo, ID 1..%d" % n)]
    size = torso_size_mm(morph)
    rows += [(name, 1, f"PLA, {size[0]:.0f} x {size[1]:.0f} mm") for name in torso]
    sizes = Counter((_mm(s.length), _mm(s.width))
                    for s in morph.nodes.values() if s.kind == "segment")
    for (length, width), q in sorted(sizes.items()):
        rows.append((f"segment_plate_{length}x{width}.stl", q,
                     "PLA, second torso plate behind a spine servo"))
    for key, q in sorted(links.items(), key=lambda kv: str(kv[0])):
        note = "PLA" + (" with the next servo's cradle" if key[7] else "")
        note += ", one side of a bolted link" if len(key) > 9 else ""
        rows.append((f"{plate_name(key)}.stl", q, note))
    for width, q in sorted(straps(morph).items()):
        rows.append((f"link_strap_{width}.stl", q,
                     "PLA, two across every cut link"))
    for (width, blade), q in sorted(springs.items()):
        rows.append((f"spring_{width}x{blade}.stl", q, "TPU, flexure"))
    for (axis, angle, kind), q in sorted(cradles.items()):
        rows.append((f"{cradle_name(axis, angle, kind)}.stl", q,
                     "PLA, no foot: this mount has no flat side to bolt down"
                     if kind == "free" else "PLA, one per servo on the torso"))
    for angle, q in sorted(wedges.items()):
        rows.append((f"{wedge_name(angle)}.stl", q,
                     "PLA, takes up a rolled torso mount"))
    for (dist, angle, width, thick, axis), q in sorted(
            elbows.items(), key=lambda kv: str(kv[0])):
        rows.append((f"{elbow_name(dist, angle, width, thick, axis)}.stl", q,
                     "PLA, one per side module"))
    for (shape, radius), q in sorted(feet.items()):
        rows.append((f"{foot_name(shape, radius)}.stl", q, "TPU"))
    for height, q in sorted(risers(morph).items()):
        rows.append((f"riser_{height}.stl", q,
                     "PLA, post from the torso plate to a module on a face slot"))
    for (r, w), q in sorted(wheels.items()):
        rows.append((f"wheel_{r}x{w}.stl", q, "PLA"))
        rows.append((f"Rubber O-ring tyre, wheel_{r}x{w}", q, f"fits rim of radius {r} mm"))
    for r, q in sorted(casters.items()):
        rows.append((f"caster_wheel_{r}.stl", q, "PLA"))
        rows.append((f"Rubber O-ring tyre, caster_wheel_{r}", q,
                     f"fits rim of radius {r} mm"))
    if casters:
        q = sum(casters.values())
        rows.append(("caster_fork.stl", q, "PLA, one per caster"))
        rows.append(("M3 x 20 bolt as caster axle", q, "one per caster"))
    for length, q in sorted(tails.items()):
        rows.append((f"tail_{length}.stl", q, "PLA"))
    if tails:
        grams = 1000.0 * sum(n.tail_mass for n in morph.nodes.values()
                              if n.kind == "tail")
        rows.append(("M3 nuts as counterweight", sum(tails.values()),
                     f"{grams:.1f} g total, one set per tail"))
    if skids:
        rows.append(("skid.stl", skids, "PLA, low-friction pad"))
    if spikes:
        rows.append(("spike.stl", spikes, "TPU, high-friction tip"))
    for span, q in sorted(splices.items()):
        rows.append((f"splice_plate_{span}.stl", q, "PLA, across a torso cut"))
    screws = screw_counts(morph, elbows, springs, splices)
    rows.append((hardware.ELECTRONICS.board_name, 1, hardware.ELECTRONICS.board_note))
    rows.append(("M2 x 6 countersunk screw", 4 * n,
                 "through the cap of every cradle, into the tapped face of its servo"))
    if DRIVER == "pwm":
        rows += [("2S LiPo battery 7.4 V", 1,
                  f"{1000 * hardware.BATTERY.capacity_ah:.0f} mAh, never wired straight to "
                  "the servos: they take 6 V"),
                 ("6 V regulator (UBEC)", "as needed",
                  (f"{supply} A in total for the servos (1 s peak plus 25%); " if supply else "")
                  + "with several, give each its own group of servos and never join their outputs"),
                 ("5 V regulator (UBEC)", 1, "for the ESP32 alone, so a servo peak cannot reset it"),
                 ("1000 uF 10 V capacitor", "as needed", "one across each 6 V regulator's output")]
    else:
        rows += [("3S LiPo battery 11.1 V", 1, "1000 to 1500 mAh, feeds the servos directly"),
                 ("Step-down regulator", 1, "from 12.6 V to the board supply")]
    for length, (q, what) in sorted(screws.items()):
        rows.append((f"M3 x {length} screw", q, what))
    rows.append(("M3 nut", sum(q for q, _ in screws.values()),
                 "one per screw"))
    rows += board_screw_rows()
    return rows


def screw_counts(morph, elbows, springs, splices):
    """{M3 screw length: (count, where used)}, from the stack-up at each joint:
    every cradle foot bolts to a torso tab, each elbow plate bolts on a link
    end, each spring has two blocks bolted to their neighbours, splices join
    two tiles, and the board sits on the torso. Four screws per interface. A
    link tip cradle and a link root are printed as one piece with the link, so
    they need no screw of their own."""
    use = {}
    def add(stack, n, what):
        L = screw_length(stack)
        q, w = use.get(L, (0, []))
        use[L] = (q + n, w + [what] if what not in w else w)
    for i in morph.nodes:
        mount = torso_mount(morph, i)
        if mount and mount.kind != "free":
            wedge = WEDGE_T + np.tan(np.radians(abs(mount.angle))) * WEDGE_W
            add(PLATE_T + FLOOR_T + (wedge if mount.angle else 0.0), 4,
                "cradle on torso")
    for q in risers(morph).values():
        add(PLATE_T + RISER_FLANGE_T, 4 * q, "riser on torso")
    for (_dist, _angle, _width, thick, _axis), q in elbows.items():
        add(2 * thick + TONGUE_T, 4 * q, "elbow on link")
    for (_width, blade), q in springs.items():
        add(2 * max(6, blade), 8 * q, "spring blocks")
    for _span, q in splices.items():
        add(2 * PLATE_T, 4 * q, "torso splice")
    for i in morpho.splices(morph):
        add(2 * (dims.STRAP_T_MM + dims.STRAP_PAD_MM) + _mm(morpho.plate_thick(morph.nodes[i])), 4,
            "link straps")
    if board_screws_are_m3():
        add(PLATE_T, len(hardware.hole_points(hardware.ELECTRONICS.holes)),
            hardware.ELECTRONICS.board_label)
    return {L: (q, ", ".join(w)) for L, (q, w) in use.items()}


def board_screws_are_m3():
    return hardware.ELECTRONICS.screw_d == 3.0


def board_screw_rows():
    """BOM rows of the screws that hold a board whose screws are not M3: they
    do not share the M3 lengths and nuts of the joints. Empty for M3."""
    if board_screws_are_m3():
        return []
    e = hardware.ELECTRONICS
    n = len(hardware.hole_points(e.holes))
    size = f"M{e.screw_d:g}"
    length = screw_length(PLATE_T)
    return [(f"{size} x {length} screw", n, e.board_label),
            (f"{size} nut", n, "one per screw")]


def printed_parts(rows):
    """Number of printed pieces (rows that are .stl files)."""
    return sum(q for item, q, _ in rows if item.endswith(".stl"))


WARNING = [
    "> **Do not print or build this robot yet.** The case, horn and screw measures of",
    "> this servo come from a datasheet, not from a real one, and the cradle has the",
    "> STS3215 shape: its back cap needs a pivot this servo does not have.", ""]


def _warning():
    return WARNING if hardware.SERVO.estimated else []


def _write_bom(rows, out_dir, title):
    with open(os.path.join(out_dir, "bom.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "quantity", "note"])
        w.writerows(rows)
    lines = [f"# Bill of materials: {title}", "", *_warning(),
             "| Item | Qty | Note |", "|---|---|---|"]
    lines += [f"| {i} | {q} | {n} |" for i, q, n in rows]
    with open(os.path.join(out_dir, "bom.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


def parent_chain(morph, node_id):
    """Path from the core to a node in words, e.g. 'core right-front > joint pitch'."""
    path = []
    i = node_id
    while i != 0:
        path.append(i)
        i = morph.nodes[i].parent
    words = []
    for i in reversed(path):
        n = morph.nodes[i]
        w = f"{n.kind} {n.axis}" if n.kind in ("joint", "spring") else n.kind
        if n.kind == "segment":
            w = f"spine servo {n.axis}"
        on_torso = morph.nodes[n.parent].kind in ("core", "segment")
        notes = []
        if not on_torso and n.slot:
            notes.append(ELBOW_SLOTS[n.slot])
        if n.rot:
            notes.append(f"rolled {np.degrees(n.rot):.0f} deg")
        if notes:
            w += f" ({', '.join(notes)})"
        if on_torso:
            base = "core" if n.parent == 0 else "spine plate"
            words.append(f"{base} {CORE_SLOTS[n.slot]}")
        words.append(w)
    return " > ".join(words)


def servo_signs(morph, layout):
    """Mounting sign of every servo: -1 for flipped joints. A wheel servo turns
    its horn, which sits on the hub side of the servo; positive then means
    about the hub direction. The simulation spins the wheel about the local
    axle sign morph.wheel_axis_sign, so the mounting sign is the product of
    that axle sign and the side of the hub."""
    frames = morph.frames()
    out = []
    for act in layout:
        n = morph.nodes[act.slot]
        if act.kind == "joint":
            out.append(-1 if n.flip else 1)
        else:
            pos, rot = frames[act.slot]
            hub = morph.wheel_hub(n, pos, rot)
            side = 1 if hub[1] >= 0 else -1
            out.append(int(morph.wheel_axis_sign(rot)) * side)
    return out


def _write_assembly(morph, ctl, layout, out_dir):
    w, h = torso_size_mm(morph)
    pwm = ctl.get("driver") == "pwm"
    lines = [f"# Assembly: {ctl['robot']}", "", *_warning(),
             f"Torso plate bounding box: {w:.0f} x {h:.0f} mm.", "",
             "Plug each servo into the PCA9685 channel of the table. The servos take 6 V "
             "from the regulator, never the battery voltage." if pwm else
             "Set each servo ID on the bus before mounting (one servo at a time).", "",
             "Slide each servo into its cradle from the open side, up to the cap, and drive the "
             "four M2 screws through the cap. A pitch or yaw joint takes its second horn last, "
             "through the opening in the cap.", "",
             f"| {'Channel' if pwm else 'Servo ID'} | Node slot | Position | Axis | Link | Sign | Mount |", "|---|---|---|---|---|---|---|"]
    for s, act in zip(ctl["servos"], layout, strict=True):
        n = morph.nodes[act.slot]
        link = (f"{_mm(n.length)} mm"
                if act.kind == "joint" and n.kind == "joint" else "-")
        mount = torso_mount(morph, act.slot)
        if mount:
            part = (f"{cradle_name(servo_axis(morph, act.slot), mount.angle, mount.kind)}"
                    ".stl")
            if mount.angle:
                part += f" on {wedge_name(abs(mount.angle))}.stl"
        elif n.slot:
            part = "printed in the elbow plate"
        else:
            part = "printed in the link tip"
        lines.append(f"| {s['id']} | {act.slot} | {parent_chain(morph, act.slot)} | "
                     f"{act.axis} | {link} | {s['sign']} | {part} |")
    cuts = morpho.splices(morph)
    if cuts:
        lines += ["", "## Bolted links", "",
                  "These links are too long for the print bed. Butt the two parts "
                  "end to end, put a strap on each face across the joint and close "
                  "it with four M3 screws and nuts.", "",
                  "| Node slot | Position | Near side | Far side | Straps |",
                  "|---|---|---|---|---|"]
        for i in sorted(cuts):
            j = i if print_owner(morph, i) == i else \
                print_piece(morph, morph.nodes[i].parent, cuts)[0]
            plates = printed_plates(morph, j, cuts)
            near = plate_name(plates[0] if j == i or j not in cuts else plates[-1])
            far = plate_name(printed_plates(morph, i, cuts)[-1])
            lines.append(f"| {i} | {parent_chain(morph, i)} | {near}.stl | {far}.stl | "
                         f"2 x link_strap_{_mm(morph.nodes[i].width)}.stl |")
    posts = [(i, r) for i in morph.nodes if (r := riser(morph, i))]
    if posts:
        lines += ["", "## Risers", "",
                  "| Node slot | Position | Part |", "|---|---|---|"]
        for i, r in posts:
            lines.append(f"| {i} | {parent_chain(morph, i)} | riser_{r.height}.stl, "
                         f"{'on top of' if r.side > 0 else 'under'} the torso plate, "
                         "four M3 screws through the face mount |")
    lines += ["",
              "## Mount orientation", "",
              "Each joint turns about one axis of its own module: pitch about the module's",
              "Z axis, yaw about its Y axis and roll about X, the direction of the link.",
              "Sign 1 follows the axis, sign -1 reverses it (the mirrored copy of a limb",
              "uses -1 where the original uses 1). A positive control value then turns the",
              "joint by the right hand rule about that axis, and wheels roll forward.",
              "If a joint moves the wrong way, flip its sign in control.json.", "",
              "## Calibration", ""]
    lines += ["Send each joint a 1500 us pulse (0 rad), then screw its horn on with the link as",
              "close as it gets to the straight rest pose (in line with the slot it hangs",
              "from). The 25 teeth of the horn are 14.4 degrees apart, so a joint can end up",
              "7 degrees off. Correct the rest with `zero` in control.json: 2048 is 1500 us,",
              "and one degree is 11.4 counts. These servos report no position, so set it by",
              "eye or with a protractor. A wheel servo must stand still at 1500 us: trim its",
              "potentiometer until it does.", ""] if pwm else [
              "control.json ships with zero = 2048 for every position servo. With the robot",
              "in its straight rest pose (every link in line with the slot it hangs from),",
              "read each servo position in the firmware calibration mode and write it to",
              "`zero`. See docs/formato-controle.md.", ""]
    with open(os.path.join(out_dir, "assembly.md"), "w") as f:
        f.write("\n".join(lines))


def _write_organic(morph, out_dir) -> dict:
    """Hollowed links in parts_organic/ (organic.hollow); returns {file name:
    volume ratio}. Parts with a fork or a printed cradle are left solid, and
    every elbow plate carries a servo cradle, so elbows stay solid too."""
    from darwinbot import organic, parts
    d = os.path.join(out_dir, "parts_organic")
    os.makedirs(d, exist_ok=True)
    links, _, _, elbows = part_counts(morph)[:4]
    ratios = {}
    for key, _q in sorted(links.items(), key=lambda kv: str(kv[0])):
        length, width, thick, profile, bend, axis, foot, tip, elbow = key[:9]
        if len(key) > 9 or axis or foot or tip or has_elbows(elbow):
            continue
        name = f"{link_name(profile, bend, length, width, thick)}.stl"
        tip_pt = parts._link_path_mm(length, profile, bend)[-1]
        part, ratios[name] = organic.hollow(
            parts.link(length, width, thick, profile, bend),
            (0.0, 0.0), tip_pt, parts._boss_d(width) / 2 + 1)
        parts.export_stl(part, os.path.join(d, name))
    for dist, angle, width, thick, axis in sorted(
            elbows, key=str):
        if axis:
            continue
        name = f"{elbow_name(dist, angle, width, thick)}.stl"
        part, ratios[name] = organic.hollow(
            parts.elbow_plate(dist, angle, width, thick),
            (0.0, 0.0), (0.0, dist), parts._boss_d(width) / 2 + 1)
        parts.export_stl(part, os.path.join(d, name))
    return ratios


def _write_stls(morph, out_dir):
    """Every distinct part, as a mesh to print (parts/*.stl) and as a solid to
    edit in a CAD program (step/*.step, same names)."""
    from darwinbot import parts
    d, solids = os.path.join(out_dir, "parts"), os.path.join(out_dir, "step")
    os.makedirs(d, exist_ok=True)
    os.makedirs(solids, exist_ok=True)

    def out(name, part):
        parts.export_step(part, os.path.join(solids, name[:-len(".stl")] + ".step"))
        parts.export_stl(part, os.path.join(d, name))
    links, wheels, feet, elbows, springs, tails, skids, spikes, \
        casters, cradles, wedges = part_counts(morph)
    torso, splices = _torso_names(morph)
    tiles = parts.torso_tiles(torso_polygon_mm(morph), mount_positions_mm(morph))
    for name, tile in zip(torso, tiles, strict=True):
        out(name, tile)
    for (length, width), mounts in sorted(segment_parts(morph).items()):
        half = [(length / 2, 0), (length / 2, width / 2), (0, width / 2),
                (-length / 2, width / 2), (-length / 2, 0),
                (-length / 2, -width / 2), (0, -width / 2),
                (length / 2, -width / 2)]
        out(f"segment_plate_{length}x{width}.stl",
            parts.torso_plate(half, mounts, electronics=False))
    for span in sorted(splices):
        out(f"splice_plate_{span}.stl", parts.splice_plate(span))
    for key in sorted(links, key=str):
        out(f"{plate_name(key)}.stl", plate_part(key))
    for width in sorted(straps(morph)):
        out(f"link_strap_{width}.stl", parts.strap(width))
    for width, blade in sorted(springs):
        out(f"spring_{width}x{blade}.stl", parts.spring(width, blade))
    seats = {(servo_axis(morph, i), int(round(m.angle)), m.kind): m
             for i in morph.nodes if (m := torso_mount(morph, i))}
    for axis, angle, kind in sorted(cradles):
        m = seats[(axis, angle, kind)]
        out(f"{cradle_name(axis, angle, kind)}.stl",
            parts.cradle(axis, kind != "free", 1, m.drop, m.shift,
                         back=kind == "back"))
    for angle in sorted(wedges):
        out(f"{wedge_name(angle)}.stl", parts.wedge(angle))
    for dist, angle, width, thick, axis in sorted(elbows, key=str):
        out(f"{elbow_name(dist, angle, width, thick, axis)}.stl",
            parts.elbow_plate(dist, angle, width, thick, axis=axis,
                              trim=elbow_trim(dist, angle, *axis)[0]))
    for height in sorted(risers(morph)):
        out(f"riser_{height}.stl", parts.riser(height))
    for shape, radius in sorted(feet):
        out(f"{foot_name(shape, radius)}.stl", parts.foot(radius, shape))
    for r, w in sorted(wheels):
        out(f"wheel_{r}x{w}.stl", parts.wheel(r, w))
    for r in sorted(casters):
        out(f"caster_wheel_{r}.stl", parts.caster_wheel(r))
    if casters:
        out("caster_fork.stl", parts.caster_fork())
    for length in sorted(tails):
        out(f"tail_{length}.stl", parts.tail_bar(length))
    if skids:
        out("skid.stl", parts.skid())
    if spikes:
        out("spike.stl", parts.spike())


def _wiring(est):
    """How to feed hobby servos; nothing for a servo bus that runs off the pack."""
    if DRIVER != "pwm":
        return []
    stall = est.n_servos * power.I_STALL
    return ["", f"The servos need a 6 V supply of {power.supply_amps(est)} A or more in total "
            f"(the 1 s peak plus 25%). All {est.n_servos} stalled at once would draw {stall:.0f} A.", "",
            "- One regulator cannot always carry that. Split the servos into groups, one",
            "  regulator per group, and never join the outputs of two regulators.",
            "- Join every ground: regulators, PCA9685, ESP32 and pack.",
            "- Feed the servos' 6 V through the V+ terminal block of the PCA9685 only up to the",
            "  current its board is rated for; wire the rest straight from the regulators.",
            "- Put a 1000 uF capacitor across the output of each 6 V regulator.",
            "- Give the ESP32 its own 5 V regulator, so a servo peak cannot reset it."]


def _write_power(lines, out_dir):
    """Append the power section to the bill of materials and the guide."""
    for f in ("bom.md", "assembly.md"):
        with open(os.path.join(out_dir, f), "a") as h:
            h.write("\n## Power\n\n" + "\n".join(lines) + "\n")


def export_robot(elite, out_dir, name, stl=True, payload=0.0, organic=False,
                 seconds: float = 10.0) -> dict:
    """Write the build folder for elite into out_dir; returns a small summary."""
    morph = morpho.decode(elite.morph)
    os.makedirs(out_dir, exist_ok=True)
    flat = get_terrains("flat")[0]
    xml, layout = builder.build_mjcf(morph, flat.assets, flat.world,
                                    payload=payload)
    with open(os.path.join(out_dir, "robot.xml"), "w") as f:
        f.write(xml)
    urdf.write_urdf(morph, os.path.join(out_dir, "robot.urdf"), payload)

    ctl = make_control_file(name, elite.fitness, layout,
                            Controller(elite.ctrl, layout,
                                       partner=couple_partners(morph)).params,
                            _layout_ranges(morph, layout), signs=servo_signs(morph, layout))
    write_control_file(ctl, os.path.join(out_dir, "control.json"))

    est = power.estimate(Episode(morph, flat, seconds, payload), elite.ctrl,
                         seconds)
    rows = bom_rows(morph, power.supply_amps(est))
    _write_bom(rows, out_dir, name)
    _write_assembly(morph, ctl, layout, out_dir)
    _write_power(power.report_lines(est) + _wiring(est), out_dir)
    if stl:
        _write_stls(morph, out_dir)
    info = {"servos": morph.n_servos, "printed_parts": printed_parts(rows),
            "power": est}
    if stl and organic:
        info["organic"] = _write_organic(morph, out_dir)
    return info


def organic_ratios(morph, out_dir) -> dict:
    """Hollow the plates of morph into out_dir/parts_organic/ and return
    {file name: kept-material ratio}, as export_robot(organic=True) does."""
    return _write_organic(morph, out_dir)


def organic_factors(morph, ratios: dict) -> dict:
    """builder.mass_factors keys for the hollowed parts in ratios (from
    organic_ratios): ("link", node id) for each printed link whose STL is
    hollowed, ("elbow", child id) for each elbow plate that is. Parts are named
    as _write_organic names them, so a part it leaves solid keeps its density."""
    cm = morph.child_map()
    cuts = morpho.splices(morph)
    factors = {}
    for i, n in morph.nodes.items():
        if n.kind not in ("joint", "link", "spring"):
            continue
        if print_owner(morph, i) == i and i not in cuts:
            length, width, thick, profile, bend, axis, foot, tip, elbow = link_args(morph, i)
            name = f"{link_name(profile, bend, length, width, thick)}.stl"
            if not (axis or foot or tip or has_elbows(elbow)) and name in ratios:
                factors[("link", n.id)] = ratios[name]
        for slot, c in sorted(cm.get(i, {}).items()):
            if not slot:
                continue
            dist, angle, width, thick, axis = elbow_args(morph, i, c)
            name = f"{elbow_name(dist, angle, width, thick)}.stl"
            if axis is None and name in ratios:
                factors[("elbow", morph.nodes[c].id)] = ratios[name]
    return factors


def organic_check(morph, ctrl, ratios: dict, terrains: str, seconds: float,
                  task: str = "forward", payload: float = 0.0, variants: int = 0):
    """(solid score, hollow score) of one controller on the terrains of an
    archive: the same evaluation as training, once with the printed masses and
    once inside builder.mass_factors with the hollowed ones."""
    def run():
        episodes, score = cpu_evaluator(morph, get_terrains(terrains), seconds,
                                        payload, variants, 0, task)
        if not episodes[0].buildable:
            return UNSTABLE_SCORE
        return float(score(ctrl)[0])

    solid = run()
    with builder.mass_factors(organic_factors(morph, ratios)):
        hollow = run()
    return solid, hollow
