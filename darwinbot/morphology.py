"""
morphology.py
-------------
Body genome: a tree of real modules (Karl Sims / Revolve2 style).

Modules
  core   root, torso plate + ESP32 + LiPo. The torso is an 8-vertex star-shaped
         polygon extruded to TORSO_HEIGHT, one vertex per old box direction
         (front, corners and side midpoints). 8 slots sit on the contour:
         0 front, 1 back, 2..4 left side (front, middle, rear), 5..7 right side.
         4 more sit on the flat faces: 8 top-front, 9 top-rear, 10 bottom-front,
         11 bottom-rear. A face child points straight up or down and ANGLE
         yaws it about the vertical by +/-180 degrees; OFFSET slides it across
         the torso (a bottom mount may not sit over the electronics)
  segment a spine servo (a hinge like a joint) at the node origin followed by a
         second torso plate, a LENGTH x WIDTH x SEGMENT_HEIGHT box. Its 8 slots
         use the core placement rule on that plate; slot 1 faces the parent and
         is never used. Segments attach only to core or segment slots 0 and 1,
         at most MAX_SEGMENTS per body, and carry no electronics
  joint  one STS3215 servo + a printed link. Slots: 0 tip, 1 left, 2 right
         (the side slots are an elbow at the end of the link)
  link   passive printed link, same slots as the joint
  spring passive TPU flexure: a passive hinge plus a printed link, same slots
         as a link. It bends only about its blade's thin axis (local Y), so the
         AXIS gene is ignored and the slot roll sets the bending direction
  wheel  servo in wheel mode + wheel, terminal
  foot   TPU tip, terminal, one of FOOT_SHAPES. A joint or link with no child
         ends in an implicit spherical foot.
  tail   printed bar with a counterweight at the tip, terminal
  skid   low-friction pad, terminal
  spike  high-friction TPU tip, terminal
  caster free wheel on a passive hinge, terminal

Every slot also has a continuous roll in [0, 2*pi) around the slot direction,
so a child can point anywhere. A joint turns about its pitch (local Z), yaw
(local Y) or roll (local X) axis; local X is the direction of the link. `flip`
negates the axis, which is how a mirrored copy keeps "same signal, mirrored
motion".

A joint, link or spring keeps its path length `length` whatever its PROFILE:
  straight  one piece along local X
  L         two equal pieces, the second turned by `bend` about local Z
  arc       three equal pieces, turned by bend/2 at each inner joint
The tip is the end of that path, with the accumulated rotation (link_tip).

Genome: MAX_NODES blocks of BLOCK_GENES genes in [0, 1], one per node slot.
The block index is the stable slot id of the node (the controller is indexed
by it). Block 0 is always the core. A block is
  [ACTIVE, PARENT, SLOT, ROT, TYPE, AXIS, LENGTH, WHEEL, FLIP,
   WIDTH, THICK, OFFSET, ANGLE, PROFILE, BEND]
(for the core, LENGTH and WHEEL hold body length and width, and the unused
genes PARENT, SLOT, ROT, TYPE, AXIS, FLIP, WIDTH and THICK hold the contour
factors in CONTOUR_RANGE; PROFILE and BEND are unused). LENGTH is the
link length (40..200 mm); WIDTH and THICK are the link section (12..30 mm by
3..10 mm, and for a spring THICK is the TPU blade, 2..8 mm); WHEEL is the wheel
radius or, for a foot, the foot radius; ROT is
the slot roll in [0, 2*pi). PROFILE is one of PROFILES and BEND the signed bend
of an L or arc link in BEND_RANGE (whole degrees in the genome, radians in
code); both are ignored by other kinds. For a foot, the otherwise unused AXIS
gene picks the foot shape. OFFSET and ANGLE are attachment fractions in
[0, 1] whose meaning depends on the parent:
  * core contour slots: OFFSET slides the mount along the contour by +/-30%
    of the edge to the next or previous vertex and ANGLE yaws it by up to
    +/-60 degrees; face slots: see core above;
  * joint/link tip: OFFSET and ANGLE are ignored;
  * joint/link sides (elbow): OFFSET sets the elbow distance (45..80 mm) and
    ANGLE the elbow angle (30..150 degrees), so 0.5 is a 90 degree elbow.

decode() accepts any vector and always returns a body that respects
MAX_NODES, MAX_SERVOS and MAX_DEPTH: blocks that are inactive, unreachable,
clash on a slot or break a limit are dropped. Mutation works on the tree
(decode, edit, encode), so a repaired genome is just encode(decode(genes)).

Frames: X forward, Y left, Z up in the torso frame.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from darwinbot import dims, hardware

MAX_NODES  = 20
MAX_SERVOS = 16
MAX_LEGS   = 8          # descriptor scale of n_legs (normalise clips)
MAX_DEPTH  = 5      # core is depth 0; spine segments do not add depth (see Morphology.depth)
MAX_SEGMENTS = 6    # spine plates per body

LENGTH_RANGE = (0.04, 0.20)               # m, joint / link length
FOOT_LINK_MIN = 0.07                      # m: a link that ends in a foot cap needs room for its spigot
CRADLE_LINK_MIN = 0.066                   # m: a link that carries a servo at its tip needs room for
                                          # the U fork at its root and the child's cradle at its tip
LINK_WIDTH_RANGE = (0.012, 0.030)         # m, link width
LINK_THICK_RANGE = (0.003, 0.010)         # m, link thickness
SPRING_BLADE_RANGE = (0.002, 0.008)       # m, TPU blade thickness of a spring
FOOT_RANGE = (0.008, 0.03)                # m, TPU foot radius
TAIL_MASS_RANGE = (0.0, 0.10)             # kg, counterweight at the tip of a tail
TAIL_TIP_RADIUS = 0.012                   # m
TAIL_BAR_SIZE = dims.TAIL_BAR_SIZE        # m, width and thickness of the tail bar
SKID_SIZE = dims.SKID_SIZE                # m, low-friction pad
SKID_RADIUS = 0.015                       # m, contact radius of a skid
SPIKE_LENGTH = dims.SPIKE_LENGTH           # m
SPIKE_RADIUS = dims.SPIKE_RADIUS           # m
ELBOW_RANGE = (0.045, 0.08)               # m, side slot offset from the link axis; under 45 mm the
                                          # child's printed cradle reaches back over the link axis
WHEEL_RANGE_M = (0.03, 0.10)              # m, wheel radius
WHEEL_HORN_GAP = 0.003                    # m, the horn's thickness: the wheel disc sits on it
WHEEL_WIDTH_RANGE = dims.WHEEL_WIDTH_RANGE    # m, wheel width; 10 mm is the least that holds the horn
                                          # screws (14 mm circle) and the 4 mm O-ring groove with 3 mm walls
CASTER_RANGE = (0.015, 0.035)             # m, free caster wheel radius
CASTER_FORK_SIZE = (0.02, 0.02, 0.02)     # m, printed fork box of a caster
CASTER_WHEEL_T = dims.CASTER_WHEEL_T        # m, caster wheel thickness
BODY_BOUNDS = [
    (0.15, 0.40),   # body_length (m)
    (0.10, 0.25),   # body_width  (m)
]
TORSO_HEIGHT = 0.06                       # m
CONTOUR_RANGE = (0.4, 1.4)                # contour factor of a torso vertex
ELECTRONICS_BOX = tuple(hardware.ELECTRONICS.box)   # m, ESP32 + LiPo footprint, centred
SERVO_BOX = tuple(hardware.SERVO.box)     # m, length along the link, width, height
# The STS3215 output axis sits 12.5 mm from the body centre, towards one end
# (docs/hardware-dados.md): a module frame is the joint axis, so the servo
# body sits behind it, along local -X, away from the link it drives.
SERVO_AXIS_OFFSET = hardware.SERVO.axis_offset          # m
SERVO_CENTRE = np.array([-SERVO_AXIS_OFFSET, 0.0, 0.0])   # in the module frame


def servo_box(axis: str) -> Tuple[np.ndarray, np.ndarray]:
    """Half extents and centre of a servo body in its module frame, for a
    joint turning about `axis` (pitch, yaw, roll; a wheel turns about local Y
    like a yaw joint). The STS3215 output axis runs through its 35 mm height,
    centred on it (the link clasps both horns), and sits SERVO_AXIS_OFFSET
    from the body centre along the 45 mm length: behind the axis along -X,
    or below it (-Z) for a roll joint, whose axis is X itself."""
    L, W, H = SERVO_BOX
    if axis == "pitch":
        return np.array([L, W, H]) / 2, SERVO_CENTRE.copy()
    if axis == "roll":
        return np.array([H, W, L]) / 2, np.array([0.0, 0.0, -SERVO_AXIS_OFFSET])
    return np.array([L, H, W]) / 2, SERVO_CENTRE.copy()


ELBOW_BOSS_R = dims.ELBOW_BOSS_R    # m, round end of a printed elbow plate (parts.END_BOSS_D / 2)

# Printed parts as parts.py draws them (mm there, m here): the simulation
# collides these shapes, so a body it accepts is a body whose parts assemble.
PRINT_BODY_H   = hardware.SERVO.print_body_height   # parts.SERVO_BODY_H: servo body along its output axis
PRINT_WALL     = dims.PRINT_WALL    # air and wall around the servo
FORK_ARM_T     = dims.ARM_T         # parts.ARM_T: U link arm, one on each horn face
FORK_ARM_GAP   = dims.ARM_GAP       # parts.ARM_GAP: air between a cradle cap and an arm
FORK_HORN_T    = dims.HORN_T        # parts.HORN_T
FORK_ARM_HALF_W = dims.ARM_HALF_W   # parts.ARM_W: half width of an arm across the link plane
FORK_BRIDGE_X  = dims.BRIDGE_X      # parts.BRIDGE_X: where the U link crosses the servo front
FORK_BRIDGE_T  = dims.BRIDGE_T      # parts.BRIDGE_T
STRUT_HALF_W   = dims.STRUT_HALF_W  # parts.STRUT_HW: half width of an elbow strut along the link
TONGUE_HALF_H  = dims.TONGUE_HALF_H # parts.TONGUE_Z
TONGUE_HALF_W  = dims.TONGUE_HALF_W # parts.TONGUE_W: elbow tongue half width along the link
FIN_HALF_W     = dims.FIN_HALF_W    # parts.FIN_W: the link tip fin a tongue is bolted to
TONGUE_T       = 0.001              # parts.TONGUE_T (0.45 mm) and the 0.1 mm it stands out, thick enough to collide
TAB_SIZE       = (0.0512, 0.0306)   # m, torso tab under a servo (parts torso_plate)
PLATE_THICK    = dims.PLATE_THICK   # parts.PLATE_T


def cradle_box(axis: str) -> Tuple[np.ndarray, np.ndarray]:
    """Half extents and centre, in the module frame of a joint about `axis`,
    of the printed cradle around a servo: its body, the air around it and the
    wall (caps included). The sleeve is trimmed to a circle in front of the
    output axis, which this box does not follow by up to a millimetre."""
    pl, pw = hardware.SERVO.length / 1000.0, hardware.SERVO.width / 1000.0
    half = np.array([pl / 2, pw / 2, PRINT_BODY_H / 2]) + PRINT_WALL
    if axis == "pitch":
        return half, SERVO_CENTRE.copy()
    if axis == "roll":
        return half[[2, 1, 0]], np.array([0.0, 0.0, -SERVO_AXIS_OFFSET])
    return half[[0, 2, 1]], SERVO_CENTRE.copy()


def fork_boxes(axis: str, width: float, thick: float) -> List[Tuple[np.ndarray, np.ndarray]]:
    """(centre, half extents) boxes, in the module frame, of the U fork at the
    root of a joint's link: one arm on each horn face of the servo and the
    bridge across its front (parts._u_root). A roll joint's link has only the
    arm on the main horn face: the other side is the servo's far end, where
    the parent holds the servo."""
    d = PRINT_BODY_H / 2 + FORK_HORN_T + FORK_ARM_GAP
    hw = max(FORK_ARM_HALF_W, width / 2 + 0.001)
    t, bx = FORK_ARM_T, FORK_BRIDGE_X
    front = bx + FORK_BRIDGE_T
    out = []
    if axis == "roll":
        z1 = bx + t
        return [(np.array([d + t / 2, 0.0, (z1 - hw) / 2]),
                 np.array([t / 2, hw, (z1 + hw) / 2]))]
    for s in (-1.0, 1.0):
        arm_c = np.array([(front - hw) / 2, 0.0, 0.0])
        arm_h = np.array([(front + hw) / 2, hw, hw])
        if axis == "pitch":
            arm_c[2], arm_h[2] = s * (d + t / 2), t / 2
        else:
            arm_c[1], arm_h[1] = s * (d + t / 2), t / 2
        out.append((arm_c, arm_h))
    bridge_c = np.array([(bx + front) / 2, 0.0, 0.0])
    if axis == "pitch":
        out.append((bridge_c, np.array([FORK_BRIDGE_T / 2, hw, d + t])))
    else:
        out.append((bridge_c, np.array([FORK_BRIDGE_T / 2, d + t, hw])))
    return out
SEGMENT_LENGTH_RANGE = (0.08, 0.22)      # m, spine plate length
SEGMENT_WIDTH_RANGE = (0.08, 0.22)       # m, spine plate width
SEGMENT_HEIGHT = 0.03                    # m, spine plate thickness
ELBOW_OFFSET = (0.05 - ELBOW_RANGE[0]) / (ELBOW_RANGE[1] - ELBOW_RANGE[0])

# Printability: a part must print on a common bed and survive the servo stall torque.
SERVO_STALL = hardware.SERVO.stall_torque       # N*m, STS3215 (12 V) stall torque
PLA_STRENGTH = hardware.MATERIAL.pla_strength   # Pa, printed PLA
STRENGTH_SAFETY = hardware.MATERIAL.strength_safety   # link bending stress must stay below half of PLA
BED = hardware.PRINTER.bed               # m, largest part that fits a common print bed

# Spring (see docs/hardware-dados.md, "Mola de TPU"): a TPU blade bending at
# one end. E is not verified yet.
E_TPU = 26e6             # Pa, printed TPU
SPRING_FLEX_LEN = dims.SPRING_FLEX_LEN  # m, free blade length
SPRING_DAMPING = 0.02    # N*m*s/rad

TYPE_KINDS = ("joint", "link", "wheel", "foot", "spring",
              "tail", "skid", "spike", "caster", "segment")    # from the TYPE gene
SERVO_JOINT_KINDS = ("joint", "segment")   # modules driven like a joint
AXES = ("pitch", "yaw", "roll")
AXIS_LOCAL = {"pitch": (0.0, 0.0, 1.0), "yaw": (0.0, 1.0, 0.0),
              "roll": (1.0, 0.0, 0.0)}
PROFILES = ("straight", "L", "arc")                     # from the PROFILE gene
BEND_RANGE = (-90.0, 90.0)      # degrees, signed bend of an L or arc link
FOOT_SHAPES = ("sphere", "blade", "pad", "claw")        # from the foot AXIS gene
CLAW_SPREAD = np.radians(30.0)  # claw toes spread around local X, in local XY
CLAW_LENGTH = 1.5               # times foot radius, length of a claw capsule
CLAW_RADIUS = 0.2               # times foot radius, radius of a claw capsule

(ACTIVE, PARENT, SLOT, ROT, TYPE, AXIS, LENGTH, WHEEL, FLIP,
 WIDTH, THICK, OFFSET, ANGLE, PROFILE, BEND) = range(15)
BLOCK_GENES  = 15
MORPH_LENGTH = MAX_NODES * BLOCK_GENES
# Core block genes that no core field needs hold the 8 contour factors.
CONTOUR_GENES = (PARENT, SLOT, ROT, TYPE, AXIS, FLIP, WIDTH, THICK)

# Core slot -> contour vertex. Slot 0 is front (+X), then counter-clockwise.
CORE_VERTEX = {0: 0, 2: 1, 3: 2, 4: 3, 1: 4, 7: 5, 6: 6, 5: 7}

# Core face slots (top-front, top-rear, bottom-front, bottom-rear) follow the
# 8 contour slots. FACE_X is the fraction of the front or rear vertex radius.
FACE_SLOTS = {8: (1.0, 1.0), 9: (-1.0, 1.0), 10: (1.0, -1.0), 11: (-1.0, -1.0)}
FACE_X = 0.5
FACE_Y = 0.8            # fraction of the half width at the mount's x

N_SLOTS = {"core": 12, "joint": 3, "link": 3, "wheel": 0, "foot": 0,
           "spring": 3, "tail": 0, "skid": 0, "spike": 0, "caster": 0,
           "segment": 8}


def _body_options():
    """The active body limits (imported here: body_options reads BED and MAX_SERVOS)."""
    from darwinbot import body_options
    return body_options.active()


def _max_servos() -> int:
    return min(MAX_SERVOS, _body_options().max_servos)


def _bed() -> float:
    """Print bed side in metres, from the active body options."""
    opts = _body_options()
    return BED if opts.bed_mm == BED * 1000.0 else opts.bed_mm / 1000.0


def is_joint(kind: str) -> bool:
    """True for every module driven as a position servo joint."""
    return kind in SERVO_JOINT_KINDS


def segment_center(node: "Node") -> np.ndarray:
    """Centre of a segment plate in the node frame."""
    half, centre = servo_box(node.axis)
    return np.array([centre[0] + half[0] + node.length / 2, 0.0, 0.0])


def segment_box(node: "Node") -> Tuple[np.ndarray, np.ndarray]:
    """Centre and half extents of a segment plate in the node frame."""
    return segment_center(node), np.array(
        [node.length / 2, node.width / 2, SEGMENT_HEIGHT / 2])


class Actuator(NamedTuple):
    """One entry of the actuator layout, in model order."""
    slot: int       # stable node slot id
    kind: str       # "joint" or "wheel"
    axis: str       # pitch / yaw / roll for joints, "wheel" for wheels


ActuatorLayout = List[Actuator]


@dataclass
class Node:
    id:       int
    kind:     str
    parent:   int = -1
    slot:     int = 0              # slot used on the parent
    rot:      float = 0.0          # roll of the slot, radians
    axis:     str = "pitch"        # joint and spring only
    length:   float = 0.08         # joint, link and spring
    wheel_rad: float = 0.045       # wheel and caster radius
    wheel_width: float = 0.020     # wheel only, along its axle
    flip:     bool = False         # joint and spring only
    width:    float = 0.020        # joint, link and spring
    thick:    float = 0.006        # joint and link; spring: blade thickness
    foot_rad: float = 0.02         # foot only
    foot_shape: str = "sphere"     # foot only, one of FOOT_SHAPES
    tail_mass: float = 0.0         # tail only, counterweight mass
    offset:   float = 0.5          # attachment fraction along the parent slot
    angle:    float = 0.5          # attachment yaw / elbow angle fraction
    profile:  str = "straight"     # joint, link and spring, one of PROFILES
    bend:     float = 0.0          # joint, link and spring: signed bend, radians


def _rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def _ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def _rx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def _half_width(poly: List[Tuple[float, float]], x: float) -> float:
    """Half width of the torso contour at `x`: the smaller |y| of the polygon
    edge crossings of that x, so a star-shaped contour never puts a face mount
    past its own edge. 0 when the line misses the polygon."""
    ys = []
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1], strict=True):
        if (x1 - x) * (x2 - x) <= 0 and x1 != x2:
            ys.append(abs(y1 + (y2 - y1) * (x - x1) / (x2 - x1)))
    return min(ys) if ys else 0.0


def section_radius(node: Node) -> float:
    """Radius of a link cross-section (width x thickness), for contact and reach."""
    return float(np.hypot(node.width, plate_thick(node)) / 2.0)


def elbow_distance(node: Node) -> float:
    """Distance from the link axis to the side slot of an elbow child."""
    return _scale(node.offset, *ELBOW_RANGE)


def elbow_angle(node: Node) -> float:
    """Angle of the side slot in the link plane, radians."""
    return _scale(node.angle, np.radians(30.0), np.radians(150.0))


SPRING_SEGMENT_THICK = 0.006   # m, the PLA link printed after a spring's TPU blade


def plate_thick(node: Node) -> float:
    """Thickness of the printed PLA plate of a limb segment. A spring's THICK
    gene is its TPU blade, so its PLA segment uses a fixed thickness."""
    return SPRING_SEGMENT_THICK if node.kind == "spring" else node.thick


def spring_stiffness(node: Node) -> float:
    """Rotational stiffness of a spring, N*m/rad: a TPU blade bending at its
    base, k = E * (width * blade^3 / 12) / free length. THICK is the blade."""
    inertia = node.width * node.thick ** 3 / 12.0
    return E_TPU * inertia / SPRING_FLEX_LEN


def link_path(node: Node) -> List[np.ndarray]:
    """Polyline of a link in the node frame, starting at the origin. The path
    length is always `length`: one piece for a straight link, two for L and
    three for an arc, each one turned by bend / inner joints about local Z."""
    pieces = {"straight": 1, "L": 2, "arc": 3}.get(node.profile, 1)
    step = node.length / pieces
    turn = node.bend / (pieces - 1) if pieces > 1 else 0.0
    points = [np.zeros(3)]
    angle = 0.0
    for k in range(pieces):
        if k:
            angle += turn
        points.append(points[-1] + _rz(angle) @ np.array([step, 0, 0]))
    return points


def link_tip(node: Node) -> Tuple[np.ndarray, np.ndarray]:
    """End point of a link in the node frame and its accumulated rotation."""
    turn = node.bend if node.profile in ("L", "arc") else 0.0
    return link_path(node)[-1], _rz(turn)


def foot_reach(node: Node) -> float:
    """Bounding radius of a foot shape around its origin, for contact and reach.
    A pad's cylinder axis is along local X (the limb direction), so its flat
    face looks down when the limb points down."""
    r = node.foot_rad
    if node.foot_shape == "blade":
        return float(np.hypot(r, r / 2))      # 2r x r/3 x r box
    if node.foot_shape == "pad":
        return float(np.hypot(r, r / 6))      # disc radius r, height r/3
    if node.foot_shape == "claw":
        return (CLAW_LENGTH + CLAW_RADIUS) * r
    return r


def foot_lowest(node: Node, rot: np.ndarray) -> float:
    """Lowest point of a foot shape along world Z, relative to its origin."""
    r = node.foot_rad
    down = rot[2]                              # world Z in the node frame
    if node.foot_shape == "blade":
        return -float(np.abs(down) @ np.array([r, r / 6, r / 2]))
    if node.foot_shape == "pad":               # disc: axis X, half height r/6
        az = abs(float(down[0]))
        return -(r / 6 * az + r * np.sqrt(max(0.0, 1 - az * az)))
    if node.foot_shape == "claw":
        low = 0.0
        for a in (-CLAW_SPREAD, 0.0, CLAW_SPREAD):
            end = np.array([np.cos(a), np.sin(a), 0.0]) * CLAW_LENGTH * r
            low = min(low, float(down @ end))
        return low - CLAW_RADIUS * r
    return -r


@dataclass
class Morphology:
    body_length: float
    body_width:  float
    nodes: Dict[int, Node] = field(default_factory=dict)
    contour: Tuple[float, ...] = (1.0,) * 8

    # structure ----------------------------------------------------------
    def child_map(self) -> Dict[int, Dict[int, int]]:
        out: Dict[int, Dict[int, int]] = {}
        for n in self.nodes.values():
            if n.parent >= 0:
                out.setdefault(n.parent, {})[n.slot] = n.id
        return out

    @property
    def order(self) -> List[int]:
        """Node ids in depth first order, children by slot. Model order."""
        cm = self.child_map()
        out: List[int] = []

        def visit(i):
            out.append(i)
            for s in sorted(cm.get(i, {})):
                visit(cm[i][s])
        visit(0)
        return out

    def depth(self, i: int) -> int:
        """Modules between the core and node i, not counting spine segments:
        the spine is a chain of up to MAX_SEGMENTS plates, and a limb on its
        last plate is as deep as one on the core."""
        d = 0
        while self.nodes[i].parent >= 0:
            d += self.nodes[i].kind != "segment"
            i = self.nodes[i].parent
        return d

    @property
    def max_depth(self) -> int:
        return max(self.depth(i) for i in self.nodes)

    def free_slots(self) -> List[Tuple[int, int]]:
        taken = {(n.parent, n.slot) for n in self.nodes.values() if n.parent >= 0}
        return [(i, s) for i, n in self.nodes.items()
                for s in range(N_SLOTS[n.kind])
                if (i, s) not in taken and not (n.kind == "segment" and s == 1)]

    def copy(self) -> "Morphology":
        return Morphology(self.body_length, self.body_width,
                          {i: Node(**vars(n)) for i, n in self.nodes.items()},
                          tuple(self.contour))

    # counts ------------------------------------------------------------
    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_joints(self) -> int:
        return sum(is_joint(n.kind) for n in self.nodes.values())

    @property
    def n_wheels(self) -> int:
        return sum(n.kind == "wheel" for n in self.nodes.values())

    @property
    def n_segments(self) -> int:
        return sum(n.kind == "segment" for n in self.nodes.values())

    @property
    def n_springs(self) -> int:
        return sum(n.kind == "spring" for n in self.nodes.values())

    @property
    def n_servos(self) -> int:
        return self.n_joints + self.n_wheels

    @property
    def n_legs(self) -> int:
        """Limbs on the torso (core and every segment) that have a servo joint
        and no wheel. A segment itself is a spine joint, not a limb."""
        kids: Dict[int, list] = {}
        for i, n in self.nodes.items():
            kids.setdefault(n.parent, []).append(i)

        def kinds(i):
            yield self.nodes[i].kind
            for j in kids.get(i, []):
                yield from kinds(j)

        limbs = []
        for i, n in self.nodes.items():
            if n.kind not in ("core", "segment"):
                continue
            for c in kids.get(i, []):
                if self.nodes[c].kind != "segment":
                    limbs.append(set(kinds(c)))
        return sum(any(is_joint(k) for k in s) and "wheel" not in s
                   for s in limbs)

    def layout(self) -> ActuatorLayout:
        out = []
        for i in self.order:
            n = self.nodes[i]
            if is_joint(n.kind):
                out.append(Actuator(i, "joint", n.axis))
            elif n.kind == "wheel":
                out.append(Actuator(i, "wheel", "wheel"))
        return out

    # geometry (rest pose) ------------------------------------------------
    def torso_polygon(self) -> List[Tuple[float, float]]:
        """The 8 contour vertices in the torso frame, counter-clockwise from
        the front: front midpoint, front-left corner, left midpoint, and so on.
        A contour of all ones is the old body_length x body_width rectangle."""
        l, w = self.body_length / 2, self.body_width / 2
        box = [(l, 0.0), (l, w), (0.0, w), (-l, w),
               (-l, 0.0), (-l, -w), (0.0, -w), (l, -w)]
        return [(float(factor * x), float(factor * y))
                for factor, (x, y) in zip(self.contour, box, strict=True)]

    def segment_polygon(self, node: Node) -> List[Tuple[float, float]]:
        """The 8 contour vertices of a segment plate in its own frame, with
        the core numbering and all contour factors 1."""
        l, w = node.length / 2, node.width / 2
        box = [(l, 0.0), (l, w), (0.0, w), (-l, w),
               (-l, 0.0), (-l, -w), (0.0, -w), (l, -w)]
        return [(float(x), float(y)) for x, y in box]

    def slot_frame(self, parent: Node, slot: int,
                   child: Optional[Node] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Offset and rotation of a slot in the frame of its parent. The
        child's offset and angle place it along the slot; tips ignore them."""
        offset = 0.5 if child is None else child.offset
        angle = 0.5 if child is None else child.angle
        yaw = (2.0 * angle - 1.0) * np.radians(60.0)
        if parent.kind == "core" and slot in FACE_SLOTS:
            # Face mount: the child's X points straight up (top) or down
            # (bottom), then ANGLE yaws it about the vertical. The take-X-to-
            # +-Z turn is a rotation about Y, which keeps local Y horizontal,
            # and local Z horizontal too, so the joint frame stays defined.
            side, up = FACE_SLOTS[slot]
            poly = self.torso_polygon()
            x = FACE_X * poly[0 if side > 0 else 4][0]
            y = (2.0 * offset - 1.0) * FACE_Y * _half_width(poly, x)
            turn = _ry(-up * np.pi / 2)
            return (np.array([x, y, up * TORSO_HEIGHT / 2]),
                    _rz((2.0 * angle - 1.0) * np.pi) @ turn)
        if parent.kind in ("core", "segment"):
            if parent.kind == "core":
                poly, base = self.torso_polygon(), np.zeros(3)
            else:
                poly, base = self.segment_polygon(parent), segment_center(parent)
            k = CORE_VERTEX[slot]
            t = (2.0 * offset - 1.0) * 0.3
            a = poly[k]
            b = poly[(k + 1) % 8] if t >= 0 else poly[(k - 1) % 8]
            f = abs(t)
            x, y = a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
            return (base + np.array([x, y, 0]),
                    _rz(float(np.arctan2(y, x)) + yaw))
        if slot == 0:
            tip, rot = link_tip(parent)
            return tip, rot
        side = 1.0 if slot == 1 else -1.0
        tip, trot = link_tip(parent)
        d = elbow_distance(child) if child is not None else _scale(0.5, *ELBOW_RANGE)
        a = elbow_angle(child) if child is not None else _scale(
            0.5, np.radians(30.0), np.radians(150.0))
        return (tip + trot @ np.array([0, side * d, 0]), trot @ _rz(side * a))

    def rel_frame(self, node: Node) -> Tuple[np.ndarray, np.ndarray]:
        """Offset and rotation of a node in the frame of its parent."""
        off, rot = self.slot_frame(self.nodes[node.parent], node.slot, node)
        return off, rot @ _rx(node.rot)

    def frames(self) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
        out = {0: (np.zeros(3), np.eye(3))}
        for i in self.order[1:]:
            n = self.nodes[i]
            pp, pr = out[n.parent]
            off, rot = self.rel_frame(n)
            out[i] = (pp + pr @ off, pr @ rot)
        return out

    def wheel_axis_sign(self, rot: np.ndarray) -> float:
        """Sign of the local Y axle so that positive speed rolls forward
        (spin about world +Y)."""
        return -1.0 if rot[1, 1] < -0.5 else 1.0

    def wheel_hub(self, node: Node, pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
        """Wheel centre offset from the node origin, in the node frame: the
        wheel sits on the outer side of its servo."""
        half_t = node.wheel_width / 2
        s = 1.0
        if abs(rot[1, 1]) > 0.5:
            s = np.sign(rot[1, 1]) * (-1.0 if pos[1] < 0 else 1.0)
        return np.array([0.0, s * (servo_box("yaw")[0][1] + WHEEL_HORN_GAP + half_t), 0.0])

    def caster_hub(self, node: Node, pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
        """Caster wheel centre offset from the node origin, in the node frame:
        the wheel hangs below its fork, on the outer side."""
        half_t = CASTER_WHEEL_T / 2
        s = 1.0
        if abs(rot[1, 1]) > 0.5:
            s = np.sign(rot[1, 1]) * (-1.0 if pos[1] < 0 else 1.0)
        return np.array([0.0, s * (CASTER_FORK_SIZE[1] / 2 + half_t),
                         -CASTER_FORK_SIZE[2] / 2 - node.wheel_rad])

    def terminal_points(self) -> List[Tuple[int, np.ndarray, float]]:
        """
        Ground contact candidates at rest, torso frame: (node id, point,
        radius) for every wheel, foot and other terminal module, and for every
        free tip of a joint, link or spring.
        """
        fr = self.frames()
        cm = self.child_map()
        out = []
        for i in self.order:
            n = self.nodes[i]
            pos, rot = fr[i]
            if n.kind == "wheel":
                out.append((i, pos + rot @ self.wheel_hub(n, pos, rot), n.wheel_rad))
            elif n.kind == "caster":
                out.append((i, pos + rot @ self.caster_hub(n, pos, rot),
                            n.wheel_rad))
            elif n.kind == "foot":
                out.append((i, pos.copy(), foot_reach(n)))
            elif n.kind == "tail":
                out.append((i, pos + rot @ np.array([n.length, 0, 0]),
                            TAIL_TIP_RADIUS))
            elif n.kind == "skid":
                out.append((i, pos.copy(), SKID_RADIUS))
            elif n.kind == "spike":
                out.append((i, pos + rot @ np.array([SPIKE_LENGTH, 0, 0]),
                            SPIKE_RADIUS))
            elif n.kind == "segment":
                out.append((i, pos + rot @ segment_center(n),
                            SEGMENT_HEIGHT / 2))
            elif n.kind in ("joint", "link", "spring") and i not in cm:
                tip, _ = link_tip(n)
                out.append((i, pos + rot @ tip, section_radius(n)))
        return out

    @property
    def n_terminals(self) -> int:
        return len(self.terminal_points())

    @property
    def max_reach(self) -> float:
        """Largest distance from the torso centre to any point of the body."""
        r_xy = max(float(np.hypot(x, y)) for x, y in self.torso_polygon())
        r = float(np.hypot(r_xy, TORSO_HEIGHT / 2))
        for i, (pos, rot) in self.frames().items():
            n = self.nodes[i]
            r = max(r, float(np.linalg.norm(pos)))
            if n.kind in ("joint", "link", "spring"):
                for p in link_path(n):
                    r = max(r, float(np.linalg.norm(pos + rot @ p))
                            + section_radius(n))
            elif n.kind == "segment":
                centre, half = segment_box(n)
                corners = np.array([[sx, sy, sz] for sx in (-1, 1)
                                    for sy in (-1, 1) for sz in (-1, 1)]) * half
                r = max(r, max(float(np.linalg.norm(pos + rot @ (centre + c)))
                               for c in corners))
        for _, p, rad in self.terminal_points():
            r = max(r, float(np.linalg.norm(p)) + rad)
        return r

    def lowest_z(self) -> float:
        """Lowest point of the body relative to the torso centre at rest."""
        low = -TORSO_HEIGHT / 2
        unit = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                         for sz in (-1, 1)])
        for i, (pos, rot) in self.frames().items():
            n = self.nodes[i]
            if n.kind in ("joint", "wheel", "segment"):
                half, centre = servo_box("yaw" if n.kind == "wheel" else n.axis)
                corners = unit * half + centre
                low = min(low, float((pos + corners @ rot.T)[:, 2].min()))
            if n.kind == "segment":
                centre, half = segment_box(n)
                box = np.array([[sx, sy, sz] for sx in (-1, 1)
                                for sy in (-1, 1) for sz in (-1, 1)]) * half
                low = min(low, float((pos + (centre + box) @ rot.T)[:, 2].min()))
            if n.kind in ("joint", "link", "spring"):
                r = section_radius(n)
                for p in link_path(n):
                    low = min(low, float((pos + rot @ p)[2]) - r)
            elif n.kind == "wheel":
                c = pos + rot @ self.wheel_hub(n, pos, rot)
                az = abs(float((rot @ np.array([0.0, 1.0, 0.0]))[2]))
                half = n.wheel_width / 2
                low = min(low, float(c[2] - half * az
                                     - n.wheel_rad * np.sqrt(max(0.0, 1 - az * az))))
            elif n.kind == "caster":
                c = pos + rot @ self.caster_hub(n, pos, rot)
                az = abs(float((rot @ np.array([0.0, 1.0, 0.0]))[2]))
                half = CASTER_WHEEL_T / 2
                low = min(low, float(pos[2] - abs(rot[2]) @ (np.array(CASTER_FORK_SIZE) / 2)),
                          float(c[2] - half * az
                                - n.wheel_rad * np.sqrt(max(0.0, 1 - az * az))))
            elif n.kind == "foot":
                low = min(low, pos[2] + foot_lowest(n, rot))
            elif n.kind == "tail":
                tip = pos + rot @ np.array([n.length, 0, 0])
                bar = np.array([n.length / 2, TAIL_BAR_SIZE[0] / 2, TAIL_BAR_SIZE[1] / 2])
                mid = pos + rot @ np.array([n.length / 2, 0, 0])
                low = min(low, float(mid[2] - abs(rot[2]) @ bar),
                          tip[2] - TAIL_TIP_RADIUS)
            elif n.kind == "skid":
                low = min(low, float(pos[2] - abs(rot[2]) @ (np.array(SKID_SIZE) / 2)))
            elif n.kind == "spike":
                tip = pos + rot @ np.array([SPIKE_LENGTH, 0, 0])
                low = min(low, pos[2] - SPIKE_RADIUS, tip[2] - SPIKE_RADIUS)
        return low


# --------------------------------------------------------------------------
# Genome <-> tree
# --------------------------------------------------------------------------

def _pick(u: float, n: int) -> int:
    return min(int(np.clip(u, 0.0, 1.0) * n), n - 1)


def _bin(i: int, n: int) -> float:
    return (i + 0.5) / n


def _scale(u: float, lo: float, hi: float) -> float:
    return lo + float(np.clip(u, 0.0, 1.0)) * (hi - lo)


def _unscale(v: float, lo: float, hi: float) -> float:
    return float(np.clip((v - lo) / (hi - lo), 0.0, 1.0))


def _inside(x: float, y: float, poly: List[Tuple[float, float]]) -> bool:
    """Point-in-polygon test (ray casting) for a simple polygon."""
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1], strict=True):
        if (y1 > y) != (y2 > y):
            if x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
                inside = not inside
    return inside


MAX_MOUNT_TILT = 20.0     # degrees a printed wedge takes up under a rolled cradle


def _rx_deg(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry_deg(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


# cradle frame (output axis along Z, body behind it along -X) in the module
# frame of a joint about each axis, as export.CRADLE_FRAME
_CRADLE_FRAME = {"pitch": np.eye(3), "yaw": _rx_deg(-90.0),
                 "roll": _rx_deg(180.0) @ _ry_deg(90.0)}


def mount_tilt(morph: "Morphology", i: int) -> Optional[float]:
    """Degrees a torso or segment mount of the servo at i is rolled away from
    a cradle foot lying flat on the plate, 0 when the output axis stands
    vertical (the foot then sits behind the body), or None when the module is
    not a servo bolted to a plate. export.torso_mount turns the same angle
    into a wedge."""
    n = morph.nodes[i]
    axis = "yaw" if n.kind == "wheel" else (n.axis if n.kind in ("joint", "segment") else None)
    if axis is None or n.parent < 0 or morph.nodes[n.parent].kind not in ("core", "segment"):
        return None
    frame = morph.rel_frame(n)[1] @ _CRADLE_FRAME[axis]
    if abs((frame @ np.array([0.0, 0.0, 1.0]))[2]) > 1.0 - 1e-6:
        return 0.0
    tilts = []
    for s in (1.0, -1.0):
        u = frame @ np.array([0.0, -s, 0.0])
        tilts.append(float(np.degrees(np.arccos(np.clip(-u[2], -1.0, 1.0)))))
    return min(tilts)


def _bundle_length(morph: "Morphology", i: int) -> float:
    """Summed path length of the link `i` and the plain links hung on it (and
    on those), which print as one piece with it; 0 for a link that is itself
    printed with its owner."""
    n = morph.nodes[i]
    if n.kind == "link" and morph.nodes[n.parent].kind in ("joint", "link"):
        return 0.0
    cm = morph.child_map()
    total, stack = 0.0, [i]
    while stack:
        k = stack.pop()
        total += morph.nodes[k].length
        stack += [c for c in cm.get(k, {}).values() if morph.nodes[c].kind == "link"]
    return total


def _extent(n: Node) -> float:
    """Footprint of one link plate on the bed: the longer side of its path's
    bounding box plus the width."""
    pts = link_path(n)
    return max(max(p[i] for p in pts) - min(p[i] for p in pts)
               for i in (0, 1)) + n.width


def _plain_length(morph: "Morphology", cm: dict, i: int) -> float:
    """Length of the link `i` and of the plain links hung on it through links."""
    return morph.nodes[i].length + sum(
        _plain_length(morph, cm, c) for c in cm.get(i, {}).values()
        if morph.nodes[c].kind == "link")


def _cuts_of(morph: "Morphology", cm: dict, n: Node) -> List[Tuple[int, float]]:
    """(k, s) where `n` may be cut, one per piece of its path with room for the
    straps: the range end nearest the middle of the link, in whole mm."""
    parent = morph.nodes[n.parent]
    start = (FORK_BRIDGE_X + FORK_BRIDGE_T + dims.ROOT_FLARE + 0.0005 if n.kind == "joint"
             else max(ELBOW_BOSS_R, parent.width / 2) + 0.0005)
    kid = cm.get(n.id, {}).get(0)
    end = (dims.CRADLE_BACK + dims.ROOT_FLARE + 0.0005
           if kid is not None and morph.nodes[kid].kind in ("joint", "segment", "wheel")
           else ELBOW_BOSS_R + 0.0005)
    pieces = len(link_path(n)) - 1
    step = n.length / pieces
    out = []
    for k in range(pieces):
        lo = (start if k == 0 else 0.002) + dims.STRAP_HALF_L
        hi = step - (end if k == pieces - 1 else 0.002) - dims.STRAP_HALF_L
        lo, hi = int(np.ceil(lo * 1000 - 1e-6)), int(np.floor(hi * 1000 + 1e-6))
        if lo <= hi:
            mid = int(round((n.length / 2 - k * step) * 1000))
            out.append((k, lo / 1000, min(max(mid, lo), hi) / 1000))
    return out


def _piece(morph: "Morphology", cm: dict, root: int, cuts: dict, far: bool):
    """(span, plain links printed in it) of one rigid printed piece: a joint or
    link with the plain links hung on it, or (`far`) what lies beyond the cut
    of `root`. A cut link below adds only its near stub."""
    def stub(i):
        k, s = cuts[i]
        return k * morph.nodes[i].length / (len(link_path(morph.nodes[i])) - 1) + s
    n = morph.nodes[root]
    if root in cuts and not far:
        return stub(root) + n.width, []
    total = n.length - (stub(root) if far else 0.0)
    links, stack = [], [root]
    while stack:
        for c in cm.get(stack.pop(), {}).values():
            if morph.nodes[c].kind != "link":
                continue
            links.append(c)
            if c in cuts:
                total += stub(c)
            else:
                total += morph.nodes[c].length
                stack.append(c)
    if not links and not far:
        return _extent(n), links
    return total + n.width, links


def _splice(morph: "Morphology"):
    """(cuts, over): `splices(morph)` and the pieces that no cut brings under
    the bed, as (root id, is the far side, span in m, plain links in it)."""
    cm = morph.child_map()
    bed = _bed()
    cuts: Dict[int, Tuple[int, float]] = {}
    over = []
    todo = [(i, False) for i, n in sorted(morph.nodes.items())
            if n.kind == "joint" or n.kind == "link"
            and morph.nodes[n.parent].kind not in ("joint", "link")]
    for root, far in todo:          # grows: every cut adds its far piece
        while True:
            span, links = _piece(morph, cm, root, cuts, far)
            if span <= bed + 1e-9:
                break
            cands = [c for c in links
                     if c not in cuts and _cuts_of(morph, cm, morph.nodes[c])]
            if cands:       # the longest limb of links, at its smallest stub
                c = min(cands, key=lambda c: (-_plain_length(morph, cm, c), c))
                k, lo, _ = _cuts_of(morph, cm, morph.nodes[c])[0]
                cuts[c] = (k, lo)
            elif (not far and root not in cuts
                  and (rooms := _cuts_of(morph, cm, morph.nodes[root]))):
                c, n = root, morph.nodes[root]       # the link itself, mid way
                step = n.length / (len(link_path(n)) - 1)
                k, _, s = min(rooms, key=lambda r: abs(r[0] * step + r[2] - n.length / 2))
                cuts[c] = (k, s)
            else:
                over.append((root, far, span, links))
                break
            todo.append((c, True))
    return cuts, over


def splices(morph: "Morphology") -> Dict[int, Tuple[int, float]]:
    """Where the printed links of `morph` are cut to fit the print bed and
    bolted back with straps: node id of a joint or link -> (k, s), the piece of
    its path and the distance in metres from the start of that piece to the
    plane, which is perpendicular to it. A body whose parts all fit gets {}."""
    return _splice(morph)[0]


# Module kinds whose printed parts do not assemble yet: the repair turns them
# into their nearest buildable kind and violations rejects them.
DISABLED_KINDS = ("spring",)


def spawn_bounds(morph: Morphology) -> Tuple[float, float, float]:
    """Extents of the body along X, Y and Z at the spawn pose (m), the largest
    one being the size `--body max-size` limits."""
    pts: List[Tuple[np.ndarray, float]] = []

    def add(p, radius=0.0):
        pts.append((np.asarray(p, dtype=float), radius))

    for x, y in morph.torso_polygon():
        add((x, y, TORSO_HEIGHT / 2))
        add((x, y, -TORSO_HEIGHT / 2))
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                        for sz in (-1, 1)])
    for i, (pos, rot) in morph.frames().items():
        n = morph.nodes[i]
        add(pos)
        if n.kind in ("joint", "link", "spring"):
            for p in link_path(n):
                add(pos + rot @ p, section_radius(n))
        elif n.kind == "segment":
            centre, half = segment_box(n)
            for c in corners * half:
                add(pos + rot @ (centre + c))
    for _, p, radius in morph.terminal_points():
        add(p, radius)
    arr = np.array([p for p, _ in pts])
    pad = np.array([r for _, r in pts])[:, None]
    return tuple(float((arr + pad).max(axis=0)[k] - (arr - pad).min(axis=0)[k])
                 for k in range(3))


def violations(morph: Morphology) -> List[str]:
    """Printability checks: link bending strength, bed footprint, elbow reach,
    room for a servo cradle at a link tip, no servo on a torso face,
    room for the electronics inside the torso contour, and the active body
    options (module kinds, servo count, legs, overall size and bed)."""
    out: List[str] = []
    opts = _body_options()
    bed = _bed()
    cuts, over = _splice(morph)
    bad = sorted({n.kind for n in morph.nodes.values() if not opts.allows(n.kind)})
    if bad:
        out.append(f"modules the body options forbid: {', '.join(bad)}")
    if morph.n_servos > opts.max_servos:
        out.append(f"{morph.n_servos} servos, more than the {opts.max_servos} allowed")
    legs = morph.n_legs
    if legs < opts.min_legs or (opts.max_legs is not None and legs > opts.max_legs):
        upper = "no upper bound" if opts.max_legs is None else str(opts.max_legs)
        out.append(f"{legs} legs outside the {opts.min_legs}..{upper} allowed")
    if opts.max_size_mm is not None:
        size = max(spawn_bounds(morph)) * 1000.0
        if size > opts.max_size_mm + 1e-6:
            out.append(f"body is {size:.0f} mm across, more than the "
                       f"{opts.max_size_mm:.0f} mm allowed")
    poly = morph.torso_polygon()
    hx, hy = ELECTRONICS_BOX[0] / 2, ELECTRONICS_BOX[1] / 2
    probes = [(sx * hx, sy * hy) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
    probes += [(sx * hx, 0.0) for sx in (-1.0, 1.0)]
    probes += [(0.0, sy * hy) for sy in (-1.0, 1.0)]
    if not all(_inside(x, y, poly) for x, y in probes):
        out.append("torso contour does not hold the electronics")
    for i, n in morph.nodes.items():
        if n.kind in DISABLED_KINDS:
            out.append(f"#{i} {n.kind}: no printed part assembles yet")
        if (n.kind in ("joint", "segment", "wheel") and n.parent >= 0
                and morph.nodes[n.parent].kind == "core" and n.slot in FACE_SLOTS):
            out.append(f"#{i} {n.kind}: a servo on a torso face passes through the plate")
        tilt = mount_tilt(morph, i)
        if tilt is not None and (tilt > MAX_MOUNT_TILT or (
                tilt >= 0.5 and n.kind != "wheel" and n.axis == "roll")):
            out.append(f"#{i} {n.kind}: mount rolled {tilt:.0f} degrees, more than a "
                       f"printed wedge takes up")
        if n.kind == "segment":
            extent = max(n.length, n.width)
            if extent > bed + 1e-9:
                out.append(f"#{i} segment: {extent * 1000:.0f} mm plate does "
                           f"not fit the {bed * 1000:.0f} mm bed")
            continue
        if n.kind not in ("joint", "link", "spring"):
            continue
        modulus = n.width * plate_thick(n) ** 2 / 6.0
        stress = SERVO_STALL / modulus if modulus > 0 else np.inf
        limit = PLA_STRENGTH * STRENGTH_SAFETY
        if stress > limit:
            out.append(f"#{i} {n.kind}: bending stress {stress / 1e6:.1f} MPa "
                       f"above the {limit / 1e6:.1f} MPa limit")
        extent = _extent(n)
        if extent > bed + 1e-9 and i not in cuts:
            out.append(f"#{i} {n.kind}: {extent * 1000:.0f} mm "
                       f"({n.profile}) does not fit the "
                       f"{bed * 1000:.0f} mm bed")
        servo_kids = [c for s, c in morph.child_map().get(i, {}).items() if s == 0
                      if morph.nodes[c].kind in ("joint", "segment", "wheel")]
        if servo_kids and n.length < CRADLE_LINK_MIN - 1e-9:
            out.append(f"#{i} {n.kind}: {n.length * 1000:.0f} mm is too short to "
                       f"carry a servo cradle (>= {CRADLE_LINK_MIN * 1000:.0f} mm)")
        foot_kids = [c for s, c in morph.child_map().get(i, {}).items() if s == 0
                     if morph.nodes[c].kind == "foot"]
        if foot_kids and n.length < FOOT_LINK_MIN - 1e-9:
            out.append(f"#{i} {n.kind}: {n.length * 1000:.0f} mm is too short to "
                       f"hold a foot (>= {FOOT_LINK_MIN * 1000:.0f} mm)")
        if n.slot in (1, 2) and morph.nodes[n.parent].kind in (
                "joint", "link", "spring"):
            parent_width = morph.nodes[n.parent].width
            if elbow_distance(n) + parent_width > bed + 1e-9:
                out.append(f"#{i} {n.kind}: elbow {elbow_distance(n) * 1000:.0f} + "
                           f"{parent_width * 1000:.0f} mm does not fit the "
                           f"{bed * 1000:.0f} mm bed")
    for i, far, span, links in over:
        if far or links:
            out.append(f"#{i} {morph.nodes[i].kind}: the links printed in one piece "
                       f"with it span {span * 1000:.0f} mm, more than the "
                       f"{bed * 1000:.0f} mm bed")
    return out


def _segment_slot(kind: str, slot: int) -> bool:
    """True where a segment may attach: front or back of the core or a segment."""
    return kind in ("core", "segment") and slot in (0, 1)


def decode(genes: np.ndarray) -> Morphology:
    """Genome -> body. Total: any vector in [0, 1] gives a valid body."""
    genes = np.asarray(genes, dtype=float)
    assert genes.shape == (MORPH_LENGTH,), genes.shape
    blocks = genes.reshape(MAX_NODES, BLOCK_GENES)

    contour = tuple(round(_scale(blocks[0, g], *CONTOUR_RANGE), 6)
                    for g in CONTOUR_GENES)
    morph = Morphology(round(_scale(blocks[0, LENGTH], *BODY_BOUNDS[0]), 6),
                       round(_scale(blocks[0, WHEEL], *BODY_BOUNDS[1]), 6),
                       {0: Node(0, "core")}, contour)
    kinds = {0: "core"}
    for i in range(1, MAX_NODES):
        kinds[i] = TYPE_KINDS[_pick(blocks[i, TYPE], len(TYPE_KINDS))]

    # Who claims which slot: the lowest block id wins a clash. A segment only
    # claims the front or back of the core or of another segment, and no child
    # ever claims slot 1 of a segment (it faces the parent).
    claims: Dict[Tuple[int, int], int] = {}
    for i in range(1, MAX_NODES):
        b = blocks[i]
        if b[ACTIVE] <= 0.5:
            continue
        p = _pick(b[PARENT], MAX_NODES)
        if p == i or N_SLOTS[kinds[p]] == 0:
            continue
        s = _pick(b[SLOT], N_SLOTS[kinds[p]])
        if kinds[p] == "segment" and s == 1:
            continue
        if kinds[i] == "segment" and not _segment_slot(kinds[p], s):
            continue
        claims.setdefault((p, s), i)
    kids: Dict[int, List[Tuple[int, int]]] = {}
    for (p, s), i in claims.items():
        kids.setdefault(p, []).append((s, i))

    servos, segments = 0, 0
    frontier = [0]
    dep = {0: 0}
    for _ in range(MAX_DEPTH + MAX_SEGMENTS):
        nxt = []
        for p in frontier:
            for s, i in sorted(kids.get(p, [])):
                kind = kinds[i]
                if dep[p] + (kind != "segment") > MAX_DEPTH:
                    continue
                if is_joint(kind) or kind == "wheel":
                    if servos >= MAX_SERVOS:
                        continue
                    servos += 1
                if kind == "segment":
                    if segments >= MAX_SEGMENTS:
                        continue
                    segments += 1
                morph.nodes[i] = _node_from_block(i, kind, p, s, blocks[i])
                dep[i] = dep[p] + (kind != "segment")
                nxt.append(i)
        frontier = nxt
    _ensure_servo(morph)
    return morph


def _node_from_block(i, kind, parent, slot, b) -> Node:
    thick_range = SPRING_BLADE_RANGE if kind == "spring" else LINK_THICK_RANGE
    n = Node(i, kind, parent, slot,
             rot=float((np.clip(b[ROT], 0.0, 1.0) % 1.0) * 2 * np.pi),
             width=round(_scale(b[WIDTH], *LINK_WIDTH_RANGE), 6),
             thick=round(_scale(b[THICK], *thick_range), 6),
             offset=round(_scale(b[OFFSET], 0.0, 1.0), 6),
             angle=round(_scale(b[ANGLE], 0.0, 1.0), 6))
    if kind in ("joint", "spring"):
        # a spring always bends about its blade's thin axis (local Y)
        n.axis = AXES[_pick(b[AXIS], 3)] if kind == "joint" else "yaw"
        n.flip = bool(b[FLIP] > 0.5)
    if kind == "segment":
        n.axis = AXES[_pick(b[AXIS], 3)]
        n.flip = bool(b[FLIP] > 0.5)
        n.length = round(_scale(b[LENGTH], *SEGMENT_LENGTH_RANGE), 6)
        n.width = round(_scale(b[WIDTH], *SEGMENT_WIDTH_RANGE), 6)
    if kind in ("joint", "link", "spring"):
        n.profile = PROFILES[_pick(b[PROFILE], len(PROFILES))]
        n.bend = round(float(np.radians(_scale(b[BEND], *BEND_RANGE))), 6)
    if kind in ("joint", "link", "spring", "tail"):
        n.length = round(_scale(b[LENGTH], *LENGTH_RANGE), 6)
    if kind == "wheel":
        n.wheel_rad = round(_scale(b[WHEEL], *WHEEL_RANGE_M), 6)
        n.wheel_width = round(_scale(b[WIDTH], *WHEEL_WIDTH_RANGE), 6)
    if kind == "caster":
        n.wheel_rad = round(_scale(b[WHEEL], *CASTER_RANGE), 6)
    if kind == "foot":
        n.foot_rad = round(_scale(b[WHEEL], *FOOT_RANGE), 6)
        n.foot_shape = FOOT_SHAPES[_pick(b[AXIS], len(FOOT_SHAPES))]
    if kind == "tail":
        n.tail_mass = round(_scale(b[WHEEL], *TAIL_MASS_RANGE), 6)
    return n


def encode(morph: Morphology) -> np.ndarray:
    """Body -> canonical genome (inverse of decode)."""
    blocks = np.zeros((MAX_NODES, BLOCK_GENES))
    blocks[0, ACTIVE] = 1.0
    blocks[0, LENGTH] = _unscale(morph.body_length, *BODY_BOUNDS[0])
    blocks[0, WHEEL] = _unscale(morph.body_width, *BODY_BOUNDS[1])
    for k, g in enumerate(CONTOUR_GENES):
        blocks[0, g] = _unscale(morph.contour[k], *CONTOUR_RANGE)
    for i, n in morph.nodes.items():
        if i == 0:
            continue
        b = blocks[i]
        b[ACTIVE] = 1.0
        b[PARENT] = _bin(n.parent, MAX_NODES)
        b[SLOT] = _bin(n.slot, N_SLOTS[morph.nodes[n.parent].kind])
        b[ROT] = _unscale(n.rot, 0.0, 2 * np.pi)
        b[TYPE] = _bin(TYPE_KINDS.index(n.kind), len(TYPE_KINDS))
        b[AXIS] = (_bin(FOOT_SHAPES.index(n.foot_shape), len(FOOT_SHAPES))
                   if n.kind == "foot" else _bin(AXES.index(n.axis), 3))
        b[LENGTH] = _unscale(n.length, *(SEGMENT_LENGTH_RANGE
                                         if n.kind == "segment" else LENGTH_RANGE))
        if n.kind in ("joint", "link", "spring"):
            b[PROFILE] = _bin(PROFILES.index(n.profile), len(PROFILES))
            b[BEND] = _unscale(float(np.degrees(n.bend)), *BEND_RANGE)
        if n.kind == "foot":
            b[WHEEL] = _unscale(n.foot_rad, *FOOT_RANGE)
        elif n.kind == "tail":
            b[WHEEL] = _unscale(n.tail_mass, *TAIL_MASS_RANGE)
        elif n.kind == "caster":
            b[WHEEL] = _unscale(n.wheel_rad, *CASTER_RANGE)
        else:
            b[WHEEL] = _unscale(n.wheel_rad, *WHEEL_RANGE_M)
        b[FLIP] = 0.75 if n.flip else 0.25
        if n.kind == "wheel":
            b[WIDTH] = _unscale(n.wheel_width, *WHEEL_WIDTH_RANGE)
        else:
            b[WIDTH] = _unscale(n.width, *(SEGMENT_WIDTH_RANGE
                                          if n.kind == "segment" else LINK_WIDTH_RANGE))
        b[THICK] = _unscale(n.thick, *(SPRING_BLADE_RANGE if n.kind == "spring"
                                       else LINK_THICK_RANGE))
        b[OFFSET] = _unscale(n.offset, 0.0, 1.0)
        b[ANGLE] = _unscale(n.angle, 0.0, 1.0)
    return blocks.reshape(-1)


def _free_id(morph: Morphology) -> Optional[int]:
    for i in range(1, MAX_NODES):
        if i not in morph.nodes:
            return i
    return None


def _drop_subtree(morph: Morphology, root: int):
    stack = [root]
    while stack:
        k = stack.pop()
        stack += [c for c, n in morph.nodes.items() if n.parent == k]
        del morph.nodes[k]


def _ensure_servo(morph: Morphology):
    """A body without servos is a brick: hang a default joint on the core. If
    every contour slot is taken, the first core child (and what hangs from it) is
    dropped; if every node id is used, one passive leaf is."""
    if morph.n_servos:
        return
    taken = morph.child_map().get(0, {})
    if all(s in taken for s in range(8)):
        _drop_subtree(morph, taken[min(s for s in taken if s < 8)])
        taken = morph.child_map().get(0, {})
    if _free_id(morph) is None:
        parents = {n.parent for n in morph.nodes.values()}
        _drop_subtree(morph, max(k for k in morph.nodes if k != 0 and k not in parents))
        taken = morph.child_map().get(0, {})
    i = _free_id(morph)
    slot = next(s for s in (3, 2, 4, 6, 5, 7, 0, 1) if s not in taken)
    morph.nodes[i] = Node(i, "joint", 0, slot, 3 * np.pi / 2)


def prune(morph: Morphology) -> Morphology:
    """Enforce the limits in place by dropping deepest leaves first."""
    while True:
        parents = {n.parent for n in morph.nodes.values()}
        leaves = [i for i in morph.nodes if i != 0 and i not in parents]
        if morph.max_depth > MAX_DEPTH:
            drop = [i for i in leaves if morph.depth(i) > MAX_DEPTH]
        elif morph.n_nodes > MAX_NODES:
            drop = leaves
        elif morph.n_servos > _max_servos():
            drop = [i for i in leaves if is_joint(morph.nodes[i].kind)
                    or morph.nodes[i].kind == "wheel"]
            drop = drop or leaves
        else:
            break
        del morph.nodes[max(drop, key=lambda i: (morph.depth(i), i))]
    _ensure_servo(morph)
    return morph


def _circular(a: float, b: float) -> float:
    """Signed difference a - b of two angles, in [-pi, pi)."""
    return float((a - b + np.pi) % (2.0 * np.pi) - np.pi)


def _mount_roll_ok(morph: Morphology, n: Node) -> bool:
    tilt = mount_tilt(morph, n.id)
    return tilt is None or not (tilt > MAX_MOUNT_TILT or (
        tilt >= 0.5 and n.kind != "wheel" and n.axis == "roll"))


def _snap_mount_roll(morph: Morphology, n: Node):
    """Turn the roll of a servo on the torso (or on a segment plate) to the
    nearest one its printed cradle can be bolted down at: the cradle foot lies
    flat when the roll is a multiple of 90 degrees, and a wedge takes up to
    MAX_MOUNT_TILT of tilt on either side (a roll joint takes none). The
    roll that lays the foot flat has a closed form: it brings the cradle's
    own -Y (turned about the slot axis) onto the down direction."""
    if _mount_roll_ok(morph, n):
        return
    axis = "yaw" if n.kind == "wheel" else n.axis
    slot_rot = morph.slot_frame(morph.nodes[n.parent], n.slot, n)[1]
    w = slot_rot.T @ np.array([0.0, 0.0, -1.0])
    reach = 1.0 if axis == "roll" else MAX_MOUNT_TILT - 5.0     # degrees off flat to aim for
    best = None
    for s in (1.0, -1.0):
        v = _CRADLE_FRAME[axis] @ np.array([0.0, -s, 0.0])
        flat = float(np.arctan2(w[2] * v[1] - w[1] * v[2],
                                w[1] * v[1] + w[2] * v[2]))
        d = _circular(n.rot, flat)
        if best is None or abs(d) < abs(best[1]):
            best = (flat, d)
    flat, d = best
    limit = np.radians(0.0 if axis == "roll" else reach)
    old = n.rot
    n.rot = float((flat + float(np.clip(d, -limit, limit))) % (2.0 * np.pi))
    if not _mount_roll_ok(morph, n):
        n.rot = float(flat % (2.0 * np.pi))
        if not _mount_roll_ok(morph, n):
            n.rot = old


def _fit_contour(morph: Morphology):
    """Raise the smallest contour factors until the electronics fit inside."""
    def holds():
        poly = morph.torso_polygon()
        hx, hy = ELECTRONICS_BOX[0] / 2, ELECTRONICS_BOX[1] / 2
        probes = [(sx * hx, sy * hy) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
        probes += [(sx * hx, 0.0) for sx in (-1.0, 1.0)]
        probes += [(0.0, sy * hy) for sy in (-1.0, 1.0)]
        return all(_inside(x, y, poly) for x, y in probes)
    floor = min(morph.contour)
    while not holds() and floor < CONTOUR_RANGE[1]:
        floor = round(min(floor + 0.05, CONTOUR_RANGE[1]), 6)
        morph.contour = tuple(max(c, floor) for c in morph.contour)


def _fit_link(morph: Morphology, n: Node, servo_tip: bool, foot_tip: bool = False):
    """Lengths and sections a link must have to be printed: strong enough for
    the stall torque, long enough for the cradle it carries."""
    limit = PLA_STRENGTH * STRENGTH_SAFETY
    need = 6.0 * SERVO_STALL / limit * 1.001           # width * thickness^2, m^3
    t_range = LINK_THICK_RANGE
    if n.kind == "spring":
        n.width = max(n.width, round(float(np.ceil(
            need / plate_thick(n) ** 2 * 1e6) / 1e6), 6))
    else:
        thick = float(np.sqrt(need / n.width))
        if thick > t_range[1]:
            n.thick = t_range[1]
            n.width = max(n.width, round(float(np.ceil(need / n.thick ** 2 * 1e6) / 1e6), 6))
        elif thick > n.thick:
            n.thick = round(float(np.ceil(thick * 1e6) / 1e6), 6)
    if servo_tip:
        n.length = max(n.length, round(float(np.ceil(CRADLE_LINK_MIN * 1e6) / 1e6), 6))
    elif foot_tip:
        n.length = max(n.length, round(float(np.ceil(FOOT_LINK_MIN * 1e6) / 1e6), 6))


def _shrink_link(n: Node):
    """Shorten a link whose plate alone does not fit the bed."""
    for _ in range(40):
        if _extent(n) <= _bed() + 1e-9 or n.length <= CRADLE_LINK_MIN:
            break
        n.length = max(round(n.length * 0.95, 6), LENGTH_RANGE[0])


def _turn_torso_wheel(morph: Morphology, k: int) -> bool:
    """Turn a wheel bolted straight to the torso until its printed parts clear
    the plate it sits on: the mount angle steps around the slot, each tried
    with both flat cradle poses, and a pose is kept only where the cradle sits
    flat and no clash involves the wheel. False (values restored) if none."""
    from darwinbot import builder
    n = morph.nodes[k]
    if n.kind != "wheel" or morph.nodes[n.parent].kind not in ("core", "segment"):
        return False
    angle, rot = n.angle, n.rot
    for a in np.linspace(0.0, 1.0, 9):
        n.angle = float(a)
        for r in (0.0, np.pi / 2):
            n.rot = float(r)
            _snap_mount_roll(morph, n)
            if _mount_roll_ok(morph, n) and not any(
                    k in pair for pair in builder.spawn_clashes(morph)):
                return True
    n.angle, n.rot = angle, rot
    return False


def fit_clashes(morph: Morphology, tries: int = 12) -> Morphology:
    """Cut away what does not assemble: while printed parts clash in the spawn
    pose, a torso wheel is first turned clear; otherwise the module (with what
    hangs from it) that is later in the tree or has the higher id among the
    first clashing pair is dropped. Slow next to fit_rules (it builds the
    model), so only the generators call it."""
    from darwinbot import builder
    for _ in range(tries):
        try:
            pairs = builder.spawn_clashes(morph)
        except Exception:       # a body MuJoCo cannot compile; a long run must not die here
            return morph
        if not pairs:
            break
        a, b = pairs[0]
        cand = [k for k in (a, b) if k > 0 and k in morph.nodes]
        if not cand:
            break
        # prefer a leaf-most, highest-id module
        k = max(cand, key=lambda i: (morph.depth(i), i))
        if _turn_torso_wheel(morph, k):
            continue
        _drop_subtree(morph, k)
        _ensure_servo(morph)
        fit_rules(morph)
    return morph


def _leg_roots(morph: Morphology) -> List[int]:
    """Root module of every limb on the torso or a spine plate."""
    cm = morph.child_map()
    return [c for i, n in morph.nodes.items() if n.kind in ("core", "segment")
            for c in cm.get(i, {}).values() if morph.nodes[c].kind != "segment"]


def _is_leg(morph: Morphology, root: int) -> bool:
    """Same rule as `Morphology.n_legs`: a limb with a servo joint, no wheel."""
    cm, kinds, stack = morph.child_map(), set(), [root]
    while stack:
        i = stack.pop()
        kinds.add(morph.nodes[i].kind)
        stack.extend(cm.get(i, {}).values())
    return any(is_joint(k) for k in kinds) and "wheel" not in kinds


def _to_foot(n: Node) -> None:
    n.kind = "foot"
    n.foot_rad = float(np.clip(n.wheel_rad, *FOOT_RANGE))
    n.foot_shape = "sphere"


def _to_link(n: Node) -> None:
    n.kind, n.axis, n.flip = "link", "pitch", False


def _drop_disallowed(morph: Morphology) -> None:
    """Turn a module no active option allows into the nearest allowed one: a
    wheel into a foot, a passive module into a printed link, a spine segment
    into a joint (dropping what no longer sits on it)."""
    opts = _body_options()
    for i in sorted(morph.nodes):
        n = morph.nodes[i]
        if i == 0 or opts.allows(n.kind):
            continue
        if n.kind == "wheel":
            _to_foot(n)
        elif n.kind == "segment":
            n.kind = "joint"
            n.length = float(np.clip(n.length, *LENGTH_RANGE))
            n.width = float(np.clip(n.width, *LINK_WIDTH_RANGE))
            for s, c in list(morph.child_map().get(i, {}).items()):
                if s >= N_SLOTS["joint"] or morph.nodes[c].kind == "segment":
                    _drop_subtree(morph, c)
        else:
            _to_link(n)


def _fit_servos(morph: Morphology) -> None:
    """Drop the subtrees of the extra servos, plain servos before spine ones."""
    while morph.n_servos > _max_servos():
        servos = [i for i, n in morph.nodes.items() if is_joint(n.kind) or n.kind == "wheel"]
        drop = max(servos, key=lambda i: (morph.nodes[i].kind == "segment",
                                          morph.depth(i), i))
        _drop_subtree(morph, drop)


def _free_servo(morph: Morphology) -> bool:
    """Make room for one more servo without losing a leg: a wheel becomes a
    foot (the limb then counts as a leg), or one joint of a limb that has two
    or more becomes a link."""
    for _i, n in sorted(morph.nodes.items()):
        if n.kind == "wheel":
            _to_foot(n)
            return True
    cm = morph.child_map()
    for root in _leg_roots(morph):
        if not _is_leg(morph, root):
            continue
        joints, stack = [], [root]
        while stack:
            i = stack.pop()
            if morph.nodes[i].kind == "joint":
                joints.append(i)
            stack.extend(cm.get(i, {}).values())
        if len(joints) > 1:
            _to_link(morph.nodes[max(joints, key=lambda i: (morph.depth(i), i))])
            return True
    return False


def _add_leg(morph: Morphology) -> bool:
    """Hang one default joint on a free side slot of the core."""
    if morph.n_servos >= _max_servos() and not _free_servo(morph):
        return False
    i = _free_id(morph)
    if i is None:
        return False
    taken = morph.child_map().get(0, {})
    slots = [s for s in (3, 2, 4, 6, 5, 7, 0, 1) if s not in taken]
    if not slots:
        return False
    morph.nodes[i] = Node(i, "joint", 0, slots[0], 3 * np.pi / 2)
    return True


def _fit_legs(morph: Morphology) -> None:
    """Drop limbs beyond `max_legs`, then add default joints up to `min_legs`."""
    opts = _body_options()
    if opts.min_legs == 0 and opts.max_legs is None:
        return
    legs = [r for r in _leg_roots(morph) if _is_leg(morph, r)]
    while opts.max_legs is not None and len(legs) > opts.max_legs:
        _drop_subtree(morph, legs.pop())
    if morph.n_servos == 0:
        _ensure_servo(morph)
    while len(legs) < opts.min_legs and _add_leg(morph):
        legs = [r for r in _leg_roots(morph) if _is_leg(morph, r)]


def fit_rules(morph: Morphology) -> Morphology:
    """Repair in place what `violations` would throw away, changing as little
    as possible: the active body options (module kinds, servo count, legs) are
    applied first, then servos on a torso face become passive, rolls are turned
    to ones a printed wedge takes up, links get the section, length and cradle
    room they need, and a contour too small for the electronics grows. A body
    that already follows the rules is left as it is."""
    _drop_disallowed(morph)
    _fit_servos(morph)
    _fit_contour(morph)
    for i in sorted(morph.nodes):
        n = morph.nodes[i]
        if (n.kind in ("joint", "wheel") and n.parent == 0
                and n.slot in FACE_SLOTS):
            n.kind = "link" if n.kind == "joint" else "foot"
            n.axis, n.flip = "pitch", False
        if n.kind in DISABLED_KINDS:      # no printed part yet: the nearest buildable kind
            n.kind, n.axis, n.flip = "link", "pitch", False
    cm = morph.child_map()
    for i in sorted(morph.nodes):
        n = morph.nodes[i]
        if n.kind in ("joint", "segment", "wheel"):
            _snap_mount_roll(morph, n)
        if n.kind in ("joint", "link", "spring"):
            kid = cm.get(i, {}).get(0)
            _fit_link(morph, n, kid is not None
                      and morph.nodes[kid].kind in ("joint", "segment", "wheel"),
                      kid is not None and morph.nodes[kid].kind == "foot")
    for i in sorted(morph.nodes):
        if morph.nodes[i].kind == "spring":
            _shrink_link(morph.nodes[i])
    # pieces no cut brings under the bed: shorten, then drop plain links
    for i in sorted({root for root, *_ in _splice(morph)[1]}):
        if i not in morph.nodes:
            continue
        # a far piece belongs to the group of the joint or link that owns it
        while (morph.nodes[i].kind == "link"
               and morph.nodes[morph.nodes[i].parent].kind in ("joint", "link")):
            i = morph.nodes[i].parent
        n = morph.nodes[i]
        stack, group = [i], []
        while stack:
            k = stack.pop()
            group.append(k)
            stack += [c for c in cm.get(k, {}).values() if morph.nodes[c].kind == "link"]
        for k in group:
            _shrink_link(morph.nodes[k])
        bundle = _bundle_length(morph, i)
        span = bundle + n.width
        if bundle > n.length + 1e-9 and span > _bed():
            scale = (_bed() - n.width - 1e-4) / (span - n.width)
            for k in group:
                m = morph.nodes[k]
                kid = cm.get(k, {}).get(0)
                kind = morph.nodes[kid].kind if kid is not None else ""
                floor = (CRADLE_LINK_MIN if kind in ("joint", "segment", "wheel")
                         else FOOT_LINK_MIN if kind == "foot" else LENGTH_RANGE[0])
                m.length = max(round(m.length * scale, 6), round(float(np.ceil(floor * 1e6) / 1e6), 6))
            if _bundle_length(morph, i) + n.width > _bed():    # still too long: cut the plain links off
                for k in group[1:]:
                    if k in morph.nodes and morph.nodes[k].kind == "link":
                        _drop_subtree(morph, k)
                cm = morph.child_map()      # the dropped nodes are gone from the map
    _ensure_servo(morph)
    _fit_legs(morph)
    return morph


# --------------------------------------------------------------------------
# Mirroring and templates
# --------------------------------------------------------------------------

def mirror_slot(kind: str, slot: int) -> int:
    """Slot on the other side of the XZ plane."""
    if kind in ("core", "segment"):
        if slot >= 8:                   # face slots lie on the mid plane
            return slot
        return slot + 3 if 2 <= slot <= 4 else slot - 3 if slot >= 5 else slot
    return {1: 2, 2: 1}.get(slot, slot)


# (source id, new id, mirrored) of every node copy_subtree made since the last
# mutate() began, in order. evolve reads it right after a mutation to carry the
# controller genes of a copied limb to its twin (--mirror-ctrl).
copy_log: list = []


def copy_subtree(morph: Morphology, root: int, parent: int, slot: int,
                 mirror: bool = False,
                 source: Optional[Morphology] = None) -> Optional[int]:
    """
    Copy the subtree under `root` onto a free slot of `parent`, breadth first,
    stopping where a limit is hit (so a partial copy is still a valid body).
    mirror=True reflects it across the XZ plane: sides swapped, rolls
    negated, pitch and roll axes flipped. `source` is the body the subtree
    comes from (default: `morph` itself; another body for a graft). Returns
    the new root id or None.
    """
    source = morph if source is None else source
    opts, servos_limit = _body_options(), _max_servos()
    if (parent, slot) in {(n.parent, n.slot) for n in morph.nodes.values()}:
        return None
    if morph.nodes[parent].kind == "segment" and slot == 1:
        return None
    base = (morph.depth(parent) + (source.nodes[root].kind != "segment")
            - source.depth(root))
    cm = source.child_map()
    queue = [(root, parent, slot)]
    new_root = None
    while queue:
        src, par, sl = queue.pop(0)
        node = source.nodes[src]
        i = _free_id(morph)
        if i is None or base + source.depth(src) > MAX_DEPTH:
            continue
        if not opts.allows(node.kind):
            continue
        parent_kind = morph.nodes[par].kind
        if parent_kind == "segment" and sl == 1:
            continue
        if node.kind == "segment" and (
                not _segment_slot(parent_kind, sl)
                or morph.n_segments >= MAX_SEGMENTS):
            continue
        if (is_joint(node.kind) or node.kind == "wheel") \
                and morph.n_servos >= servos_limit:
            continue
        new = Node(**vars(node))
        new.id, new.parent, new.slot = i, par, sl
        if mirror:
            new.rot = (-node.rot) % (2 * np.pi)
            new.bend = -node.bend
            if par == 0 or morph.nodes[par].kind == "segment":
                # contour position and yaw mirror around the torso
                new.offset = round(1.0 - node.offset, 6)
                new.angle = round(1.0 - node.angle, 6)
            if node.kind in ("joint", "spring", "segment") \
                    and node.axis != "yaw":
                new.flip = not node.flip
        morph.nodes[i] = new
        if source is morph:
            copy_log.append((src, i, bool(mirror)))
        new_root = i if new_root is None else new_root
        for s, c in sorted(cm.get(src, {}).items()):
            queue.append((c, i, mirror_slot(node.kind, s) if mirror else s))
    return new_root


def template(n_pairs: int = 2, wheels: bool = False, yaw: bool = False,
             thigh: float = 0.10, shin: float = 0.10, wheel_rad: float = 0.05,
             body_length: float = 0.40, body_width: float = 0.20,
             axes: Tuple[str, str] = ("pitch", "pitch")) -> Morphology:
    """
    Mirrored leg pairs on the core sides, like the old fixed genome:
    [yaw joint] -> hip joint (thigh) -> elbow -> knee joint (shin) -> [wheel].
    The right leg is a mirror copy of the left one; pairs beyond MAX_NODES or
    MAX_SERVOS are left out. The hip and knee axes are `axes` (pitch by
    default). Positive pitch lifts the thigh and swings the shin outward,
    positive yaw swings the foot forward.
    """
    morph = Morphology(body_length, body_width, {0: Node(0, "core")})
    wheels = wheels and _body_options().allow_wheels
    chain = []                       # (kind, slot on the parent, fields)
    if yaw:
        chain.append(("joint", 0, dict(axis="yaw", length=0.07)))
    chain.append(("joint", 0, dict(axis=axes[0], length=thigh, flip=True)))
    chain.append(("joint", 1, dict(axis=axes[1], length=shin, flip=True,
                                   offset=ELBOW_OFFSET)))
    if wheels:
        chain.append(("wheel", 0, dict(wheel_rad=wheel_rad)))
    for core_slot in {1: (3,), 2: (2, 4), 3: (2, 3, 4)}[n_pairs]:
        servos = sum(k in ("joint", "wheel") for k, _, _ in chain)
        if (morph.n_nodes + 2 * len(chain) > MAX_NODES
                or morph.n_servos + 2 * servos > _max_servos()):
            break                    # a pair that does not fit is left out
        parent, first = 0, None
        for kind, slot, fields in chain:
            i = _free_id(morph)
            first = i if first is None else first
            morph.nodes[i] = Node(i, kind, parent, core_slot if parent == 0 else slot,
                                  3 * np.pi / 2 if parent == 0 else 0.0, **fields)
            parent = i
        copy_subtree(morph, first, 0, mirror_slot("core", core_slot), mirror=True)
    return morph


def _random_contour(rng: np.random.Generator) -> Tuple[float, ...]:
    """Half the random bodies get a free contour, half the old rectangle."""
    if rng.random() < 0.5:
        return tuple(round(float(rng.uniform(*CONTOUR_RANGE)), 6) for _ in range(8))
    return (1.0,) * 8


def _random_seed(rng: np.random.Generator) -> Morphology:
    wheels = bool(rng.random() < 0.35) and _body_options().allow_wheels
    yaw = bool(rng.random() < 0.5)
    n_pairs = int(rng.integers(1, 4))
    while n_pairs > 1 and 2 * n_pairs * (2 + yaw + wheels) > _max_servos():
        n_pairs -= 1
    axes = tuple(str(rng.choice(AXES, p=[0.6, 0.25, 0.15])) for _ in range(2))
    morph = template(n_pairs, wheels, yaw, axes=axes,
                     thigh=round(float(rng.uniform(*LENGTH_RANGE)), 6),
                     shin=round(float(rng.uniform(*LENGTH_RANGE)), 6),
                     wheel_rad=round(float(rng.uniform(0.03, 0.05)), 6),
                     body_length=round(float(rng.uniform(
                         0.30 if n_pairs > 1 else 0.15, 0.40)), 6),
                     body_width=round(float(rng.uniform(*BODY_BOUNDS[1])), 6))
    morph.contour = _random_contour(rng)
    return morph


# --------------------------------------------------------------------------
# Random bodies and mutation
# --------------------------------------------------------------------------

def _random_node(rng, kind: str, parent: int, slot: int) -> Node:
    n = Node(0, kind, parent, slot, float(rng.uniform(0, 2 * np.pi)))
    if kind in ("joint", "spring", "segment"):
        if kind == "joint":
            n.axis = str(rng.choice(AXES, p=[0.6, 0.25, 0.15]))
        elif kind == "segment":
            n.axis = str(rng.choice(AXES))
        else:
            n.axis = "yaw"
        n.flip = bool(rng.random() < 0.5)
    if kind in ("joint", "link", "spring", "tail"):
        n.length = round(float(rng.uniform(*LENGTH_RANGE)), 6)
    if kind == "segment":
        n.length = round(float(rng.uniform(*SEGMENT_LENGTH_RANGE)), 6)
        n.width = round(float(rng.uniform(*SEGMENT_WIDTH_RANGE)), 6)
    if kind in ("joint", "link", "spring"):
        n.profile = str(rng.choice(PROFILES, p=[0.6, 0.2, 0.2]))
        if n.profile != "straight":
            n.bend = round(float(np.radians(rng.uniform(*BEND_RANGE))), 6)
    if kind == "spring":
        n.thick = round(float(rng.uniform(*SPRING_BLADE_RANGE)), 6)
    if kind == "tail":
        n.tail_mass = round(float(rng.uniform(*TAIL_MASS_RANGE)), 6)
    if kind == "wheel":
        n.wheel_rad = round(float(rng.uniform(*WHEEL_RANGE_M)), 6)
        n.wheel_width = round(float(rng.uniform(*WHEEL_WIDTH_RANGE)), 6)
    if kind == "caster":
        n.wheel_rad = round(float(rng.uniform(*CASTER_RANGE)), 6)
    if kind == "foot":
        n.foot_rad = round(float(rng.uniform(*FOOT_RANGE)), 6)
        n.foot_shape = str(rng.choice(FOOT_SHAPES))
    return n


def _add_random(morph: Morphology, rng, p: int, s: int) -> Optional[int]:
    i = _free_id(morph)
    if i is None or morph.depth(p) + 1 > MAX_DEPTH:
        return None
    kinds = tuple(k for k in TYPE_KINDS if k != "segment")
    probs = [0.45, 0.14, 0.10, 0.18, 0.05, 0.03, 0.02, 0.02, 0.01]
    opts = _body_options()
    allowed = [(k, w) for k, w in zip(kinds, probs, strict=True)
               if k not in DISABLED_KINDS and opts.allows(k)
               and not _face_blocked(p, s, k)]
    if not allowed:
        return None
    weights = np.array([w for _, w in allowed])
    kind = str(rng.choice([k for k, _ in allowed], p=weights / weights.sum()))
    if (is_joint(kind) or kind == "wheel") and morph.n_servos >= _max_servos():
        kind = "link" if rng.random() < 0.5 else "foot"
    node = _random_node(rng, kind, p, s)
    node.id = i
    morph.nodes[i] = node
    return i


def _add_segment(morph: Morphology, rng, p: int, s: int) -> Optional[int]:
    """A segment on a core or segment front/back slot, within the limit."""
    i = _free_id(morph)
    if (i is None or morph.n_segments >= MAX_SEGMENTS
            or not _body_options().allow_segments
            or not _segment_slot(morph.nodes[p].kind, s)):
        return None
    node = _random_node(rng, "segment", p, s)
    node.id = i
    morph.nodes[i] = node
    return i


# share of limbs that are a single wheel bolted to the torso; DARWINBOT_WHEEL_LIMB_P
# overrides it for the single-change gate (the draw is made either way, so 0.15 is unchanged)
WHEEL_LIMB_P = float(os.environ.get("DARWINBOT_WHEEL_LIMB_P", "0.15"))


def _grow_limb(morph: Morphology, rng, slot: int) -> Optional[int]:
    """A chain of 1 to 3 joints or links from a core slot, maybe a wheel/foot,
    or one wheel bolted straight to the torso."""
    if (rng.random() < WHEEL_LIMB_P and _body_options().allow_wheels
            and morph.n_servos < _max_servos()):
        i = _free_id(morph)
        if i is not None:
            morph.nodes[i] = _random_node(rng, "wheel", 0, slot)
            morph.nodes[i].id = i
            return i
    parent, sl, first = 0, slot, None
    for step in range(int(rng.integers(1, 4))):
        i = _free_id(morph)
        if i is None or morph.n_servos >= _max_servos():
            break
        node = _random_node(rng, "joint" if rng.random() < 0.8 else "link", parent, sl)
        if step == 0 and rng.random() < 0.7:
            node.rot = 3 * np.pi / 2   # side limbs start pointing down
        node.id = i
        morph.nodes[i] = node
        first = i if first is None else first
        parent, sl = i, (0 if rng.random() < 0.4 else int(rng.integers(1, 3)))
    if parent and rng.random() < 0.5:
        _add_random(morph, rng, parent, sl)
    return first


def _random_tree(rng: np.random.Generator) -> Morphology:
    morph = Morphology(round(float(rng.uniform(*BODY_BOUNDS[0])), 6),
                       round(float(rng.uniform(*BODY_BOUNDS[1])), 6),
                       {0: Node(0, "core")}, _random_contour(rng))
    if rng.random() < 0.1:          # one spine segment in about one body in ten
        slots = [s for s in (0, 1) if s not in morph.child_map().get(0, {})]
        if slots:
            _add_segment(morph, rng, 0, slots[int(rng.integers(len(slots)))])
    for _ in range(int(rng.integers(1, 4))):
        slot = int(rng.choice([2, 3, 4, 0, 1], p=[.25, .15, .25, .2, .15]))
        if slot in morph.child_map().get(0, {}):
            continue
        first = _grow_limb(morph, rng, slot)
        if first is not None and slot >= 2 and rng.random() < 0.8:
            copy_subtree(morph, first, 0, mirror_slot("core", slot), mirror=True)
    return prune(morph)


def random_morphology(rng: np.random.Generator) -> np.ndarray:
    """Half template seeds (mirrored leg pairs), half small random trees."""
    morph = _random_seed(rng) if rng.random() < 0.5 else _random_tree(rng)
    return encode(fit_clashes(fit_rules(prune(morph))))


BIG_STEP_P = 0.2      # share of parameter steps that are large jumps
SMALL_STEP, BIG_STEP = 0.1, 0.4     # step sizes in normalised gene units


def _jitter(value: float, lo: float, hi: float, rng) -> float:
    """Gaussian step in normalised units, clipped to the gene range; one step
    in five is a large jump, so sizes can leave the neighbourhood they start in."""
    sigma = BIG_STEP if rng.random() < BIG_STEP_P else SMALL_STEP
    u = _unscale(value, lo, hi) + rng.normal(0.0, sigma)
    return round(_scale(float(np.clip(u, 0.0, 1.0)), lo, hi), 6)


def _jitter_angle(value: float, rng) -> float:
    """Like _jitter for an angle in [0, 2 pi): the step wraps around."""
    sigma = BIG_STEP if rng.random() < BIG_STEP_P else SMALL_STEP
    u = (_unscale(value, 0.0, 2 * np.pi) + rng.normal(0.0, sigma)) % 1.0
    return round(_scale(u, 0.0, 2 * np.pi), 6) % (2 * np.pi)


def _op_param(morph, rng):
    n = morph.nodes[int(rng.choice(list(morph.nodes)))]
    if n.kind == "core":
        what = str(rng.choice(["length", "width", "contour"]))
        if what == "length":
            morph.body_length = _jitter(morph.body_length, *BODY_BOUNDS[0], rng)
        elif what == "width":
            morph.body_width = _jitter(morph.body_width, *BODY_BOUNDS[1], rng)
        else:
            k = int(rng.integers(len(morph.contour)))
            contour = list(morph.contour)
            contour[k] = _jitter(contour[k], *CONTOUR_RANGE, rng)
            morph.contour = tuple(contour)
        return
    choices = ["rot", "offset", "angle"]
    if n.kind in ("joint", "link", "spring"):
        choices += ["length"] * 2 + ["width", "thick", "profile"]
        if n.profile != "straight":
            choices += ["bend"]
    if n.kind == "segment":
        choices += ["length"] * 2 + ["width", "axis", "flip"]
    if n.kind == "tail":
        choices += ["length"] * 2 + ["tail_mass"]
    if n.kind == "joint":
        choices += ["axis", "flip"]
    if n.kind == "spring":
        choices += ["flip"]       # the axis is fixed: see _node_from_block
    if n.kind in ("wheel", "caster"):
        choices += ["wheel_rad"] * 2
    if n.kind == "wheel":
        choices += ["wheel_width"]
    if n.kind == "foot":
        choices += ["foot_rad", "foot_shape"]
    what = str(rng.choice(choices))
    if what == "rot":
        n.rot = _jitter_angle(n.rot, rng)
    elif what == "length":
        span = SEGMENT_LENGTH_RANGE if n.kind == "segment" else LENGTH_RANGE
        n.length = _jitter(n.length, *span, rng)
    elif what == "width":
        span = SEGMENT_WIDTH_RANGE if n.kind == "segment" else LINK_WIDTH_RANGE
        n.width = _jitter(n.width, *span, rng)
    elif what == "thick":
        n.thick = _jitter(n.thick, *(SPRING_BLADE_RANGE if n.kind == "spring"
                                     else LINK_THICK_RANGE), rng)
    elif what == "offset":
        n.offset = _jitter(n.offset, 0.0, 1.0, rng)
    elif what == "angle":
        n.angle = _jitter(n.angle, 0.0, 1.0, rng)
    elif what == "profile":
        n.profile = str(rng.choice(PROFILES))
        if n.profile == "straight":
            n.bend = 0.0
        elif not n.bend:
            n.bend = round(float(np.radians(rng.uniform(*BEND_RANGE))), 6)
    elif what == "bend":
        n.bend = round(float(np.radians(_jitter(
            float(np.degrees(n.bend)), *BEND_RANGE, rng))), 6)
    elif what == "axis":
        n.axis = str(rng.choice(AXES))
    elif what == "flip":
        n.flip = not n.flip
    elif what == "wheel_rad":
        span = CASTER_RANGE if n.kind == "caster" else WHEEL_RANGE_M
        n.wheel_rad = _jitter(n.wheel_rad, *span, rng)
    elif what == "wheel_width":
        n.wheel_width = _jitter(n.wheel_width, *WHEEL_WIDTH_RANGE, rng)
    elif what == "tail_mass":
        n.tail_mass = _jitter(n.tail_mass, *TAIL_MASS_RANGE, rng)
    elif what == "foot_shape":
        n.foot_shape = str(rng.choice(FOOT_SHAPES))
    else:
        n.foot_rad = _jitter(n.foot_rad, *FOOT_RANGE, rng)


def _op_type(morph, rng):
    """Swap the type of a limb segment, or of a leaf (also wheel and foot)."""
    parents = {n.parent for n in morph.nodes.values()}
    cand = [i for i, n in morph.nodes.items() if i != 0
            and (n.kind in ("joint", "link", "spring", "segment")
                 or i not in parents)]
    if not cand:
        return
    i = int(rng.choice(cand))
    n = morph.nodes[i]
    opts = _body_options()
    kinds = ["joint", "link", "spring"] + (
        ["wheel", "foot", "tail", "skid", "spike", "caster"]
        if i not in parents else [])
    if n.kind == "segment":
        kinds.append("segment")
    elif (morph.n_segments < MAX_SEGMENTS and opts.allow_segments
          and _segment_slot(morph.nodes[n.parent].kind, n.slot)):
        kinds.append("segment")
    kinds = [k for k in kinds if k not in DISABLED_KINDS]
    if not opts.is_default():
        kinds = [k for k in kinds if opts.allows(k)]
    kinds = [k for k in kinds if not _face_blocked(n.parent, n.slot, k)]
    kinds = [k for k in kinds if k != n.kind]
    if not kinds:
        return
    kind = str(rng.choice(kinds))
    if (is_joint(kind) or kind == "wheel") \
            and not (is_joint(n.kind) or n.kind == "wheel") \
            and morph.n_servos >= _max_servos():
        return
    new = _random_node(rng, kind, n.parent, n.slot)
    new.id, new.rot = i, n.rot
    new.offset, new.angle = n.offset, n.angle
    if kind in ("joint", "link", "spring", "tail") \
            and n.kind in ("joint", "link", "spring", "tail"):
        new.length = n.length
    if kind in ("joint", "link", "spring") \
            and n.kind in ("joint", "link", "spring"):
        new.width = n.width
        range_ = SPRING_BLADE_RANGE if kind == "spring" else LINK_THICK_RANGE
        new.thick = round(float(np.clip(n.thick, *range_)), 6)
    morph.nodes[i] = new
    kids = morph.child_map().get(i, {})
    bad = [c for s, c in kids.items()
           if (s == 1 if kind == "segment" else s >= N_SLOTS[kind])
           or (kind != "segment" and morph.nodes[c].kind == "segment")]
    for c in bad:
        _drop_subtree(morph, c)


def _op_add(morph, rng):
    """A new module, sometimes with one more behind it, in a free slot. About
    one add in ten is a spine segment when a front or back slot is free."""
    free = [fs for fs in morph.free_slots() if morph.depth(fs[0]) < MAX_DEPTH]
    if not free:
        return
    seg = [fs for fs in free
           if _segment_slot(morph.nodes[fs[0]].kind, fs[1])]
    if (seg and morph.n_segments < MAX_SEGMENTS and _body_options().allow_segments
            and rng.random() < 0.1):
        _add_segment(morph, rng, *seg[int(rng.integers(len(seg)))])
        return
    p, s = free[int(rng.integers(len(free)))]
    i = _add_random(morph, rng, p, s)
    if i is not None and morph.nodes[i].kind in ("joint", "link", "spring") \
            and rng.random() < 0.4:
        slots = [(p2, s2) for p2, s2 in morph.free_slots() if p2 == i]
        if slots:
            _add_random(morph, rng, *slots[int(rng.integers(len(slots)))])


def _op_remove(morph, rng):
    cand = [i for i in morph.nodes if i != 0]
    if not cand:
        return
    cm = morph.child_map()
    stack, gone = [int(rng.choice(cand))], []
    while stack:
        i = stack.pop()
        gone.append(i)
        stack.extend(cm.get(i, {}).values())
    for i in gone:
        del morph.nodes[i]


def _op_mirror(morph, rng):
    """Duplicate a subtree on the opposite side (left/right)."""
    taken = {(n.parent, n.slot) for n in morph.nodes.values()}
    cand = []
    for i, n in morph.nodes.items():
        if i == 0:
            continue
        ms = mirror_slot(morph.nodes[n.parent].kind, n.slot)
        if ms != n.slot and (n.parent, ms) not in taken:
            cand.append((i, ms))
    if cand:
        i, ms = cand[int(rng.integers(len(cand)))]
        copy_subtree(morph, i, morph.nodes[i].parent, ms, mirror=True)


def _op_copy(morph, rng):
    """Copy a subtree to another free slot."""
    cand = [i for i in morph.nodes if i != 0]
    free = morph.free_slots()
    if not cand or not free:
        return
    i = int(rng.choice(cand))
    free = [fs for fs in free if not _face_blocked(fs[0], fs[1], morph.nodes[i].kind)]
    if not free:
        return
    p, s = free[int(rng.integers(len(free)))]
    q = p
    while q >= 0 and q != i:          # a subtree cannot grow inside itself
        q = morph.nodes[q].parent
    if q != i:
        copy_subtree(morph, i, p, s)


def _op_scale(morph, rng):
    """Stretch or shrink a whole limb: every length in a subtree times one
    factor between 1/2 and 2, so long-legged and stubby bodies are one step
    away instead of many."""
    cand = [i for i in morph.nodes if i != 0]
    if not cand:
        return
    factor = float(np.exp(rng.uniform(-np.log(2), np.log(2))))
    cm = morph.child_map()
    stack = [int(rng.choice(cand))]
    while stack:
        n = morph.nodes[stack.pop()]
        stack.extend(cm.get(n.id, {}).values())
        if n.kind == "segment":
            n.length = round(float(np.clip(
                n.length * factor, *SEGMENT_LENGTH_RANGE)), 6)
        elif n.kind in ("joint", "link", "spring", "tail"):
            n.length = round(float(np.clip(n.length * factor, *LENGTH_RANGE)), 6)


MUTATIONS = ((_op_param, 0.30), (_op_type, 0.15), (_op_add, 0.2),
             (_op_remove, 0.1), (_op_mirror, 0.15), (_op_copy, 0.05),
             (_op_scale, 0.05))
# Optional biases on the add/remove pair; "default" keeps MUTATIONS as is.
MUTATION_BIASES = {"remove": {_op_add: 0.10, _op_remove: 0.25}}
_mutation_bias = "default"


def set_mutation_bias(bias: str = "default") -> None:
    """Operator weights of later mutations; workers get the run's value too."""
    global _mutation_bias
    if bias != "default" and bias not in MUTATION_BIASES:
        raise ValueError(f"mutation_bias must be one of {('default', *MUTATION_BIASES)}")
    _mutation_bias = bias


# Opt-in: with face_fix on, add, type and copy never leave a joint or wheel on a
# core face slot (FACE_SLOTS), where fit_rules would turn it into a link or foot.
_face_fix = False


def set_face_fix(on: bool) -> None:
    """Forbid joints and wheels on the core face slots in later mutations."""
    global _face_fix
    _face_fix = bool(on)


def _face_blocked(parent: int, slot: int, kind: str) -> bool:
    """True when face_fix forbids a module of this kind in this slot."""
    return (_face_fix and parent == 0 and slot in FACE_SLOTS
            and kind in ("joint", "wheel"))


def mutation_weights(bias: Optional[str] = None) -> np.ndarray:
    """Probabilities of the mutation operators; None uses the current bias."""
    override = MUTATION_BIASES.get(_mutation_bias if bias is None else bias, {})
    return np.array([override.get(op, p) for op, p in MUTATIONS])


def mutate(genes: np.ndarray, rng: np.random.Generator,
           n_ops: Optional[int] = None, mirror_p: float = 0.0,
           mutation_bias: Optional[str] = None) -> np.ndarray:
    """Apply 1 to 3 tree operators to the decoded body, then repair. With
    mirror_p > 0, that share of mutations copies the limb that changed onto its
    mirror slot afterwards, so a symmetric body can stay symmetric (and a
    mutation can build one); no extra random number is drawn at 0."""
    morph = decode(genes)
    copy_log.clear()
    before = morph.copy() if mirror_p > 0 else None
    probs = mutation_weights(mutation_bias)
    for _ in range(n_ops or int(rng.integers(1, 4))):
        op, _ = MUTATIONS[int(rng.choice(len(MUTATIONS), p=probs / probs.sum()))]
        op(morph, rng)
        prune(morph)
    if mirror_p > 0 and rng.random() < mirror_p:
        _mirror_changed(morph, before, rng)
    return encode(fit_clashes(fit_rules(morph)))


_NODE_GENES = ("kind", "axis", "rot", "length", "width", "thick", "wheel_rad",
               "wheel_width", "flip", "foot_rad", "foot_shape", "tail_mass",
               "offset", "angle", "profile", "bend")


def _subtree_ids(morph: Morphology, root: int) -> List[int]:
    """Every node id of the subtree under `root`, the root included."""
    cm, out, stack = morph.child_map(), [], [root]
    while stack:
        i = stack.pop()
        out.append(i)
        stack.extend(cm.get(i, {}).values())
    return out


def _subtree_key(morph: Morphology, root: int, cm) -> tuple:
    """Signature of a subtree that does not depend on node ids, for comparing
    a body with itself before and after a mutation."""
    return (tuple(getattr(morph.nodes[root], f) for f in _NODE_GENES),
            tuple((s,) + _subtree_key(morph, c, cm)
                  for s, c in sorted(cm.get(root, {}).items())))


def _mirror_changed(morph: Morphology, before: Morphology, rng) -> None:
    """Copy one limb on the torso (core, or a segment plate) that changed since
    `before` onto its mirror slot, replacing the subtree there or filling the
    free slot. Slots that are their own mirror are left alone and a copy that
    would not fit is skipped, as in _op_mirror / copy_subtree."""
    cm, bcm = morph.child_map(), before.child_map()
    cand = []
    for p, kids in cm.items():
        kind = morph.nodes[p].kind
        if kind not in ("core", "segment"):
            continue
        for s, c in kids.items():
            if mirror_slot(kind, s) == s:
                continue
            old = bcm.get(p, {}).get(s)
            if old is None or _subtree_key(before, old, bcm) != _subtree_key(morph, c, cm):
                cand.append((p, s, c))
    if not cand:
        return
    p, s, c = cand[int(rng.integers(len(cand)))]
    ms = mirror_slot(morph.nodes[p].kind, s)
    twin = cm.get(p, {}).get(ms)
    src, gone = _subtree_ids(morph, c), _subtree_ids(morph, twin) if twin is not None else []
    servos = sum(is_joint(morph.nodes[k].kind) or morph.nodes[k].kind == "wheel"
                 for k in src)
    lost = sum(is_joint(morph.nodes[k].kind) or morph.nodes[k].kind == "wheel"
               for k in gone)
    if (morph.n_nodes - len(gone) + len(src) > MAX_NODES
            or morph.n_servos - lost + servos > _max_servos()):
        return
    if twin is not None:
        _drop_subtree(morph, twin)
    copy_subtree(morph, c, p, ms, mirror=True)


def _mirrored(morph: Morphology, i: int, j: int, cm) -> bool:
    """True when the subtree at `i` is the mirror image of the one at `j`
    across the XZ plane, with the values copy_subtree(mirror=True) writes."""
    a, b = morph.nodes[i], morph.nodes[j]
    if a.kind != b.kind or a.axis != b.axis or a.foot_shape != b.foot_shape:
        return False
    d = (a.rot + b.rot) % (2 * np.pi)
    if min(d, 2 * np.pi - d) > 1e-6:
        return False
    flush = morph.nodes[a.parent].kind in ("core", "segment")
    pairs = [(a.length, b.length), (a.width, b.width), (a.thick, b.thick),
             (a.wheel_rad, b.wheel_rad), (a.wheel_width, b.wheel_width),
             (a.foot_rad, b.foot_rad), (a.tail_mass, b.tail_mass),
             (a.offset, 1.0 - b.offset if flush else b.offset),
             (a.angle, 1.0 - b.angle if flush else b.angle),
             (a.bend, -b.bend)]
    if any(abs(x - y) > 1e-6 for x, y in pairs):
        return False
    if a.flip != (b.flip != (a.kind in ("joint", "spring", "segment")
                             and a.axis != "yaw")):
        return False
    ka, kb = cm.get(i, {}), cm.get(j, {})
    return (len(ka) == len(kb) and all(
        mirror_slot(b.kind, s) in ka
        and _mirrored(morph, ka[mirror_slot(b.kind, s)], c, cm)
        for s, c in kb.items()))


def symmetry(morph: Morphology) -> float:
    """Share of the core's top-level limbs that have a mirrored twin on their
    mirror slot: same kinds in the same tree shape and every continuous
    parameter at its mirrored value (within 1e-6). A limb on a slot that is its
    own mirror counts when it matches its own mirror image, and a body with no
    limbs gives 1.0. Pure function, for counting the symmetric robots in an
    archive; the score never reads it."""
    cm = morph.child_map()
    kids = cm.get(0, {})
    if not kids:
        return 1.0
    ok = sum(1 for s, c in kids.items() if mirror_slot("core", s) in kids
             and _mirrored(morph, c, kids[mirror_slot("core", s)], cm))
    return ok / len(kids)


def graft(genes: np.ndarray, donor: np.ndarray,
          rng: np.random.Generator) -> np.ndarray:
    """
    Crossover between two bodies: a limb of `donor` (a whole subtree) is copied
    onto a free slot of `genes`, mirrored onto the opposite torso side as well
    when that side is free, as in Sims (1994). Cutting two trees in half and
    swapping the halves would mostly give broken bodies; a graft keeps both
    pieces whole. Returns `genes` unchanged when no limb or slot fits.
    """
    morph, other = decode(genes), decode(donor)
    limbs = [i for i in other.nodes if i != 0]
    free = [fs for fs in morph.free_slots() if morph.depth(fs[0]) < MAX_DEPTH]
    if not limbs or not free:
        return encode(morph)
    root = int(rng.choice(limbs))
    p, s = free[int(rng.integers(len(free)))]
    new = copy_subtree(morph, root, p, s, source=other)
    if new is not None and p == 0 and rng.random() < 0.5:
        ms = mirror_slot("core", s)
        if ms != s:
            copy_subtree(morph, new, 0, ms, mirror=True)
    return encode(fit_clashes(fit_rules(prune(morph))))


def keeps_locked(child: np.ndarray, parent: np.ndarray, locked) -> bool:
    """True when every locked node of `parent` is still in `child`, unchanged
    and on the same parent and slot. Node 0 locks the torso: its length,
    width and contour. The rest of the body may change around them."""
    if not locked:
        return True
    a, b = decode(child), decode(parent)
    for i in locked:
        if i == 0:
            if (a.body_length, a.body_width, a.contour) != (
                    b.body_length, b.body_width, b.contour):
                return False
        elif i in b.nodes and a.nodes.get(i) != b.nodes[i]:
            return False
    return True


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

def summary(m: Morphology) -> str:
    poly = m.torso_polygon()
    size_x = max(x for x, _ in poly) - min(x for x, _ in poly)
    size_y = max(y for _, y in poly) - min(y for _, y in poly)
    contour = " ".join(f"{c:.2f}" for c in m.contour)
    lines = [f"torso {size_x:.2f} x {size_y:.2f} m, contour {contour}, "
             f"{m.n_nodes} modules, {m.n_servos} servos, {m.n_wheels} wheels, "
             f"{m.n_terminals} ground points, depth {m.max_depth}"]
    cm = m.child_map()

    def show(i, indent):
        n = m.nodes[i]
        desc = "core"
        if n.kind != "core":
            desc = n.kind
            if n.kind in ("joint", "spring"):
                desc += f" {n.axis}{'-' if n.flip else ''} {n.length * 1000:.0f}mm"
            elif n.kind == "link":
                desc += f" {n.length * 1000:.0f}mm"
            elif n.kind == "segment":
                desc += (f" {n.axis}{'-' if n.flip else ''} "
                         f"{n.length * 1000:.0f}x{n.width * 1000:.0f}mm")
            elif n.kind in ("wheel", "caster"):
                desc += f" r={n.wheel_rad * 1000:.0f}mm"
            elif n.kind == "tail":
                desc += f" {n.length * 1000:.0f}mm {n.tail_mass * 1000:.0f}g"
            elif n.kind == "foot":
                desc += f" {n.foot_shape} r={n.foot_rad * 1000:.0f}mm"
            if n.kind in ("joint", "link", "spring") and n.profile != "straight":
                desc += f" {n.profile} {np.degrees(n.bend):+.0f}deg"
            desc += f" (slot {n.slot}, roll {np.degrees(n.rot):.0f} deg)"
        lines.append("  " * indent + f"#{i} {desc}")
        for s in sorted(cm.get(i, {})):
            show(cm[i][s], indent + 1)
    show(0, 1)
    return "\n".join(lines)


# --- printed-part helpers shared by the simulation (builder) and the export ---
# Servo and cradle measures in mm, equal to parts.SERVO_*, parts.CRADLE_T,
# parts.CRADLE_GAP and parts.MOUNT_DROP (parts needs build123d, this does not).
SERVO_BODY = (hardware.SERVO.length, hardware.SERVO.width, hardware.SERVO.body_height)      # length, width, body height
SERVO_AXIS_X = hardware.SERVO.axis_x
CRADLE_SLACK = hardware.SERVO.clearance + dims.CRADLE_T_MM              # servo clearance plus cradle wall
MIN_FIN = 1.0                         # thinnest link tip fin left under a tongue
CRADLE_GAP = dims.CRADLE_GAP_MM   # parts.CRADLE_GAP
MOUNT_DROP = dims.MOUNT_DROP_MM   # torso plate face below a joint axis (parts.MOUNT_DROP)


def _mm(m):
    return int(round(m * 1000))


def servo_roll(morph, i, side=1):
    """Whole degrees the module of servo i is rolled about its own X, as the
    frame its cradle is drawn in: on the other side of a link (slot 2) the
    elbow plate is printed turned over, so the roll gains half a turn."""
    deg = int(round(np.degrees(morph.nodes[i].rot))) + (180 if side < 0 else 0)
    return (deg + 180) % 360 - 180


def elbow_trim(dist, angle, axis, roll=0):
    """(at, x0, x1) of the link tip fin under the tongue of an elbow plate, whole
    mm in the tip frame: the fin ends at `at` from the link axis, the nearest
    point of the child's cradle for this distance and angle less the clearance
    (never under MIN_FIN, which leaves the clash the check reports when the
    cradle reaches back to the link), and the plate beside the fin is cut away
    from x0 to x1, the span of that cradle along the link."""
    L, W, H = SERVO_BODY
    half = {"pitch": (L / 2, W / 2, H / 2), "yaw": (L / 2, H / 2, W / 2),
            "roll": (H / 2, W / 2, L / 2)}[axis]
    centre = (0.0, 0.0, -SERVO_AXIS_X) if axis == "roll" else (-SERVO_AXIS_X, 0.0, 0.0)
    r, a = np.radians(roll), np.radians(angle)
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    pts = np.array([[centre[0] + sx * (half[0] + CRADLE_SLACK),
                     centre[1] + sy * (half[1] + CRADLE_SLACK),
                     centre[2] + sz * (half[2] + CRADLE_SLACK)]
                    for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    world = pts @ (rz @ rx).T
    ys = dist + world[:, 1]
    xs = world[:, 0]
    at = max(int(np.floor(min(ys) - CRADLE_GAP)), int(MIN_FIN))
    return at, int(np.floor(min(xs) - 1.0)), int(np.ceil(max(xs) + 1.0))


def servo_axis(morph, i):
    """Module axis of the servo at node i, or None for a passive module."""
    n = morph.nodes[i]
    if n.kind == "wheel":
        return "yaw"
    if n.kind in ("joint", "segment"):
        return n.axis
    return None


def torso_mounted(morph, i):
    """True when the servo at i is bolted to the torso: its cradle is a part
    of its own, not the tip of a link or the end of an elbow."""
    n = morph.nodes[i]
    return servo_axis(morph, i) is not None and morph.nodes[n.parent].kind in (
        "core", "segment")


def plate_drop(morph):
    """How far below the joint plane the top of the torso plate is, in mm, for
    this robot: MOUNT_DROP, or lower when a servo on a torso edge hangs below
    that (a roll joint stands 35 mm of body below its axis) so no cradle or
    servo reaches into the plate. Face mounts sit above or below the torso and
    are not counted."""
    L, W, H = SERVO_BODY
    need = 0.0
    for i, n in morph.nodes.items():
        axis = servo_axis(morph, i) if i else None
        if not axis or not torso_mounted(morph, i) or (
                n.parent == 0 and n.slot in FACE_SLOTS):
            continue
        off, rot = morph.rel_frame(n)
        half = {"pitch": (L / 2, W / 2, H / 2), "yaw": (L / 2, H / 2, W / 2),
                "roll": (H / 2, W / 2, L / 2)}[axis]
        centre = np.array((0.0, 0.0, -SERVO_AXIS_X) if axis == "roll"
                          else (-SERVO_AXIS_X, 0.0, 0.0))
        corners = np.array([centre + np.array((sx, sy, sz)) * (
            np.array(half) + CRADLE_SLACK)
            for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        low = float(off[2] * 1000.0 + (corners @ rot.T)[:, 2].min())
        need = max(need, -low)
    return max(MOUNT_DROP, float(np.ceil(need + 0.5)))
