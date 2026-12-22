"""
sim.py
------
Episode: one morphology on one terrain, compiled once and replayed for as
many controllers as needed. The inner optimisation loop evaluates hundreds
of controllers per body, so compiling the model only once matters.

The controller runs at 50 Hz like the ESP32: servo targets are recomputed
every CONTROL_DT and held in between, while the controller's phase state
is integrated every physics step from the actuator forces (load feedback). A body whose robot geoms already touch
at spawn (overlapping legs) is not buildable and is never simulated.
"""

import math
from typing import NamedTuple, Optional
from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np
from numba import njit

from darwinbot import ablate, body_options, fastloop
from darwinbot import morphology as morpho
from darwinbot.builder import (AssemblyRules, build_mjcf, joint_ranges, plastic_factor,
                               spawn_x)
from darwinbot.controller import (CONTROL_DT, RAMP_TIME, SERVO_TORQUE, Controller,
                                  advance_phases, couple_partners)
from darwinbot.morphology import Morphology, violations
from darwinbot.terrain import Terrain

EPISODE_SECONDS = 8.0
UPRIGHT_MIN     = 0.5     # torso z-axis . world z below this (60 deg) is a fall
HEIGHT_MAX      = 1.5     # clip of the height descriptor (torso z / body reach)
COT_MIN, COT_MAX = 0.1, 100.0   # range of the cost of transport descriptor (log scale)
COT_DX_MIN      = 0.05    # m: a robot that barely moves gets the cost of this distance
TURN_RADIUS     = 0.1     # m: a turn in place counts as an arc of this radius
# MuJoCo resets the simulation on NaN or huge values, so a blow up shows up
# only in these warning counters (and in time jumping back), not in the state.
BLOWUP_WARNINGS = (mujoco.mjtWarning.mjWARN_BADQACC,
                   mujoco.mjtWarning.mjWARN_BADQVEL,
                   mujoco.mjtWarning.mjWARN_BADQPOS)


@dataclass
class Metrics:
    dx:       float   # forward displacement of the torso (m)
    dy:       float   # signed lateral displacement (m)
    energy:   float   # mechanical work done by all actuators (J)
    fell:     bool
    unstable: bool    # physics blew up (NaN or runaway velocity)
    duration: float   # simulated seconds before the episode ended
    mass:     float   # total robot mass (kg)
    n_servos: int = 0       # servos of the body (joints, segments and wheels)
    duty:     float = 0.0   # mean fraction of control ticks a terminal point touches the ground
    height:   float = 0.0   # mean torso z / body reach, clipped to 0..HEIGHT_MAX
    wheel_share: float = 0.0   # share of terminal contact time that belongs to wheels
    yaw:      float = 0.0   # net change of the torso heading (rad, unwrapped)
    upright:  float = 1.0   # mean cosine of the torso tilt over the control ticks
    progress: Optional[float] = None   # forward progress the score counts (m), see below
    tilt:     float = 0.0   # mean torso tilt over the control ticks (rad)
    slip:     float = 0.0   # mean over ticks of the summed horizontal speed (m/s) of non-wheel terminals that touched the ground on two consecutive ticks
    servo_ground: float = 0.0   # share of control ticks a servo housing touches the ground
    body_ground: float = 0.0    # share of control ticks the body (not a terminal point) touches the ground
    n_parts:      int = 0       # modules other than the core (n_nodes - 1)
    torso_ground: float = 0.0   # share of control ticks the torso volume touches the ground
    load:     float = 0.0   # time integral of the servos' torque over the stall torque, summed (s): what they draw current for

    def __post_init__(self):
        # progress = 2 * (x_end - x_mid): only the second half of the episode
        # counts, so a one-time drop of the torso is mostly ignored and a steady
        # gait keeps its dx. An episode that ended in a fall before the
        # half-way step has no progress (the simulators set 0); a Metrics built
        # without one takes dx.
        if self.progress is None:
            self.progress = self.dx


def cost_of_transport(m: "Metrics", task: str = "forward") -> float:
    """Mechanical work per weight and distance (no unit), clipped to the
    descriptor range: low is efficient. Robots that go backwards or stay put
    are charged as if they had moved COT_DX_MIN. For the "turn" task the
    distance is the arc swept at TURN_RADIUS. Unstable or non-finite metrics
    give COT_MAX, never NaN."""
    if task == "turn":
        distance = max(abs(m.yaw) * TURN_RADIUS, COT_DX_MIN)
    else:
        distance = max(m.dx, COT_DX_MIN)
    cot = m.energy / (m.mass * 9.81 * distance)
    if m.unstable or not np.isfinite(cot):
        return COT_MAX
    return float(np.clip(cot, COT_MIN, COT_MAX))


def wrap_angle(a):
    """Angle wrapped to [-pi, pi). Works on floats and on JAX arrays."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def control_hold(timestep: float) -> int:
    """Physics steps per controller update."""
    return max(1, round(CONTROL_DT / timestep))


def terminal_geoms(model: mujoco.MjModel, morph: Morphology):
    """
    MuJoCo geom id of every terminal point of the body (feet, wheels, free
    tips), in morph.terminal_points() order, and a bool array marking wheels.
    """
    geoms, wheel = [], []
    for i, _, _ in morph.terminal_points():
        is_wheel = morph.nodes[i].kind == "wheel"
        tip = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"tip{i}")
        if tip >= 0:                 # the last piece of a joint, link or spring
            geoms.append(tip)
            wheel.append(is_wheel)
            continue
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                 f"{'w' if is_wheel else 'n'}{i}")
        first = model.body_geomadr[body]
        # physical geoms only: the look-only bracket and horn have contype 0
        own = [g for g in range(first, first + model.body_geomnum[body])
               if model.geom_contype[g] != 0
               and not (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("hub")]
        # Foot and terminal shapes: prefer a non-box geom for contact; a free
        # tip was already resolved by its name above.
        non_box = [g for g in own if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX]
        geoms.append(non_box[0] if non_box else
                     max(own, key=lambda g: abs(model.geom_pos[g][0])
                         + model.geom_size[g][0]))
        wheel.append(is_wheel)
    return np.array(geoms, dtype=int), np.array(wheel, dtype=bool)


def touch_geoms(model: mujoco.MjModel, morph: Morphology):
    """
    Geom ids that make a terminal point count as touching the ground for duty,
    with the terminal index of each. A foot or wheel module is touched by any
    collision geom of its body (hubs and claw capsules included), a free tip by
    its tip and cap, and any other terminal point by its terminal_geoms geom.
    These are for the duty touch count only; positions, slip and wheel share
    keep terminal_geoms.
    """
    tgeoms, _ = terminal_geoms(model, morph)
    geoms, tip = [], []
    for j, (i, _, _) in enumerate(morph.terminal_points()):
        kind = morph.nodes[i].kind
        if kind in ("foot", "wheel"):
            own = [g for g in _body_geoms_of(
                model, f"{'w' if kind == 'wheel' else 'n'}{i}")
                if model.geom_contype[g] != 0]
        elif mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"tip{i}") >= 0:
            own = [g for g in (mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)
                               for n in (f"tip{i}", f"cap{i}")) if g >= 0]
        else:
            own = [int(tgeoms[j])]
        geoms.extend(own)
        tip.extend([j] * len(own))
    return np.array(geoms, dtype=int), np.array(tip, dtype=int)


def servo_geoms(model: mujoco.MjModel) -> np.ndarray:
    """MuJoCo geom ids of the servo housings (`servo{i}`)."""
    return np.array([g for g in range(model.ngeom)
                     if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "")
                     .startswith("servo")], dtype=int)


def _body_geoms_of(model: mujoco.MjModel, name: str) -> range:
    """Geom ids of the robot body called `name` (empty when it does not exist)."""
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if body < 0:
        return range(0)
    first = model.body_geomadr[body]
    return range(first, first + model.body_geomnum[body])


def body_geoms(model: mujoco.MjModel, morph: Morphology) -> np.ndarray:
    """MuJoCo geom ids of the robot's body: every collision geom of a robot
    part or of the torso volume (never the terrain, which sits on the world
    body) that is not a foot, wheel or free tip. A foot or wheel module is a
    terminal point as a whole, so its hubs and claw capsules count too; a
    skid, caster, tail, spike or segment plate is a terminal point for duty
    but still part of the body that drags."""
    feet = np.zeros(model.ngeom, dtype=bool)
    for i, _, _ in morph.terminal_points():
        kind = morph.nodes[i].kind
        if kind in ("foot", "wheel"):
            for g in _body_geoms_of(model, f"{'w' if kind == 'wheel' else 'n'}{i}"):
                feet[g] = True
        # a free tip was resolved by its name in terminal_geoms
        for geom in (f"tip{i}", f"cap{i}"):
            g = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom)
            if g >= 0:
                feet[g] = True
    return np.array([g for g in range(model.ngeom)
                     if model.geom_contype[g] and model.geom_bodyid[g] != 0
                     and not feet[g]], dtype=int)


class Behaviour(NamedTuple):
    """What a body does on the nominal flat episode: the record stored in the
    archive and read by name everywhere. The field order is the order of the
    `behaviour` array of old archives and checkpoints; body_ground was added
    after it, so an old record of six values still loads."""
    duty:        float   # mean fraction of control ticks a terminal point touches the ground
    height:      float   # mean torso z / body reach, clipped to 0..HEIGHT_MAX
    servos:      float   # number of servos
    wheel_share: float   # share of terminal contact time that belongs to wheels
    cot:         float   # cost of transport
    legs:        float   # number of legs
    body_ground: float = 0.0   # share of control ticks the body (not a terminal point) touches the ground

    @classmethod
    def of(cls, values) -> "Behaviour":
        """A Behaviour from any sequence of six or seven numbers (a tuple or
        array from an old archive, a list); six get body_ground 0.0. A
        Behaviour passes through."""
        if isinstance(values, cls):
            return values
        v = [float(x) for x in values[:7]]
        return cls(*(v if len(v) == 7 else v + [0.0]))


def behaviour(touch: np.ndarray, wheel: np.ndarray, zsum: float, ticks: int,
              reach: float):
    """(duty, height, wheel_share) from per-terminal touch tick counts."""
    if ticks <= 0:
        return 0.0, 0.0, 0.0
    duty = float(np.mean(touch)) / ticks if len(touch) else 0.0
    total = float(np.sum(touch))
    share = float(np.sum(touch[wheel])) / total if total > 0 else 0.0
    height = float(np.clip(zsum / ticks / reach, 0.0, HEIGHT_MAX))
    return duty, height, share


_PRINTED_ONLY = ("cradle", "fork", "strut", "tongue", "elbow", "tab", "plate")


def _servo_clashes(morph, model, data) -> list:
    """Ablation `assembly`: only overlaps that involve a servo body and no
    printed-only part (cradle, fork, strut, tongue, elbow, tab, plate) count."""
    rules = AssemblyRules(morph, model)
    return [c for c in rules.clashes(model, data, fixed=True)
            if "servo" in (rules.role[c[0]], rules.role[c[1]])
            and not {rules.role[c[0]], rules.role[c[1]]} & set(_PRINTED_ONLY)]


def is_buildable(model: mujoco.MjModel, morph: Morphology) -> bool:
    """True when the printed parts of the body assemble in the spawn pose: no
    two robot geoms overlap except where the design laps them (a servo in its
    cradle, a link in the U fork around its servo, an elbow on its link tip;
    see builder.AssemblyRules), and every elbow strut or tongue reaches the
    link it is bolted to (the fin under it bridges the gap). The parent filter
    of MuJoCo is switched off, so a part that cuts into the one it is mounted
    on counts, and pairs of parts that cannot move against each other are
    measured one by one. With the body option live-servos, every servo joint
    must also keep LIVE_SERVO_SPAN of usable range (builder.joint_ranges, which
    the Episode that calls this has just measured, so it is cached)."""
    data = mujoco.MjData(model)
    flags = model.opt.disableflags
    model.opt.disableflags = flags | mujoco.mjtDisableBit.mjDSBL_FILTERPARENT
    try:
        mujoco.mj_forward(model, data)
        if ablate.active("assembly"):
            fits = not _servo_clashes(morph, model, data)
        else:
            rules = AssemblyRules(morph, model)
            fits = not rules.clashes(model, data, fixed=True, first=True) \
                and not rules.floating(model, data)
    finally:
        model.opt.disableflags = flags
    if not fits:
        return False
    return not body_options.active().live_servos or _servos_live(morph)


LIVE_SERVO_SPAN = math.radians(8.0)   # least usable range of a servo, both ways summed


def _servos_live(morph: Morphology) -> bool:
    """True when every servo joint (joint or spine segment) has at least
    LIVE_SERVO_SPAN of usable range in total, from builder.joint_ranges."""
    ranges = joint_ranges(morph)
    return all(ranges[i][1] - ranges[i][0] >= LIVE_SERVO_SPAN
               for i, n in morph.nodes.items() if morpho.is_joint(n.kind))


@njit(cache=True)
def _bad_state(qacc, qvel) -> bool:
    """A non-finite acceleration or a runaway velocity (|qvel| > 1e3)."""
    for a in qacc:
        if not math.isfinite(a):
            return True
    for v in qvel:
        if abs(v) > 1e3:
            return True
    return False


class Episode:
    def __init__(self, morph: Morphology, terrain: Terrain,
                 seconds: float = EPISODE_SECONDS, payload: float = 0.0,
                 buildable: Optional[bool] = None):
        """buildable: the answer for this body when another Episode of it has
        already computed it (the check does not depend on the terrain)."""
        xml, self.layout = build_mjcf(morph, terrain.assets, terrain.world,
                                      payload=payload,
                                      spawn_x=spawn_x(morph, terrain),
                                      ground_z=terrain.spawn_z,
                                      terrain_friction=terrain.friction)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data  = mujoco.MjData(self.model)
        self.xml   = xml
        self.morph = morph
        self.terrain = terrain
        self.payload = payload
        self.n_steps = int(seconds / self.model.opt.timestep)
        self.torso = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.mass  = float(self.model.body_subtreemass[self.torso])
        self.hold  = control_hold(self.model.opt.timestep)
        self.buildable = (is_buildable(self.model, morph) and not violations(morph)
                          if buildable is None else buildable)
        self.reach = morph.max_reach
        self._robot = self.model.geom_contype == 2
        self._tgeoms, self._twheel = terminal_geoms(self.model, morph)
        self._cgeoms, self._ctip = touch_geoms(self.model, morph)
        self._hit = np.zeros(self.model.ngeom, dtype=bool)
        self._sgeoms = servo_geoms(self.model)
        self._bgeoms = body_geoms(self.model, morph)
        self._torso_geoms = np.flatnonzero(self.model.geom_contype == 4)
        # hard-plastic robot geoms (builder's _special_geom at priority 2, not the
        # ground): the ones --plastic-range re-scales in a randomised variant
        plastic_fr = round(plastic_factor() * terrain.friction, 4)
        self.plastic_geoms = ((self.model.geom_priority == 2)
                              & (self.model.geom_bodyid != 0)
                              & np.isclose(self.model.geom_friction[:, 0], plastic_fr,
                                           atol=1e-4))
        self._k = 0
        assert self.model.nu == len(self.layout)

    def reset(self, ctrl: np.ndarray, model=None, command: float = 0.0,
              speed: float = 1.0) -> Controller:
        model = model or self.model
        mujoco.mj_resetData(model, self.data)
        mujoco.mj_forward(model, self.data)
        self._k = 0
        for w in BLOWUP_WARNINGS:
            self.data.warning[w].number = 0
        return Controller(ctrl, self.layout, command, speed,
                          couple_partners(self.morph))

    def _blew_up(self, t_prev: float) -> bool:
        """True when the last mj_step diverged: a MuJoCo warning fired (it has
        already reset the state), time went backwards, or the state is bad."""
        d = self.data
        return (any(d.warning[w].number > 0 for w in BLOWUP_WARNINGS)
                or d.time < t_prev or _bad_state(d.qacc, d.qvel))

    def step(self, controller: Controller):
        if self._k % self.hold == 0:
            self.data.ctrl[:] = controller.targets(self.data.time)
        self._k += 1
        mujoco.mj_step(self.model, self.data)
        controller.advance(self.model.opt.timestep, self.data.actuator_force)

    def _touching(self) -> np.ndarray:
        """Per terminal point: any contact with a non-robot geom right now."""
        d = self.data
        g = d.contact.geom[:d.ncon]
        a, b = g[:, 0], g[:, 1]
        hit = self._hit
        hit[:] = False
        hit[a[~self._robot[b]]] = True
        hit[b[~self._robot[a]]] = True
        return hit[self._tgeoms]

    def _loop_py(self, controller, sim_model, variant):
        """The per-step loop in Python (the reference of fastloop.run_loop,
        selected with DARWINBOT_PY_LOOP=1, and the fallback when the compiled
        loop cannot be set up). Returns the quantities the metrics are built
        from."""
        m, d = self.model, self.data
        queue = (deque([np.zeros(m.nu)] * variant.latency)
                 if variant is not None and variant.latency > 0 else None)
        xmat, xpos = d.xmat[self.torso], d.xpos[self.torso]
        force, velocity, qacc, qvel = (d.actuator_force, d.actuator_velocity,
                                       d.qacc, d.qvel)
        warnings = [d.warning[w] for w in BLOWUP_WARNINGS]
        dt = m.opt.timestep
        hold = self.hold
        step = mujoco.mj_step
        theta, omega, sigma = controller.theta, controller.omega, controller.params.sigma
        couple_k, couple_lag = controller.params.couple_k, controller.params.couple_lag
        partner = controller.params.partner
        energy = load = 0.0
        mid, x_mid = self.n_steps // 2, None
        yaw, prev = 0.0, math.atan2(xmat[3], xmat[0])
        fell = unstable = False
        t_prev = 0.0
        touch = np.zeros(len(self._tgeoms))
        zsum, upsum, ticks = 0.0, 0.0, 0
        tiltsum, slipsum, sgsum = 0.0, 0.0, 0
        bgsum = 0
        tgsum = 0
        prev_pos = np.zeros((len(self._tgeoms), 2))
        prev_touch = np.zeros(len(self._tgeoms), dtype=bool)
        tick_dt = hold * dt
        feet = ~self._twheel

        for n in range(1, self.n_steps + 1):
            if self._k % hold == 0:
                target = controller.targets(d.time)
                if queue is not None:
                    queue.append(target)
                    target = queue.popleft()
                d.ctrl[:] = target
            self._k += 1
            step(sim_model, d)
            advance_phases(theta, omega, sigma, force, dt, SERVO_TORQUE,
                           couple_k, couple_lag, partner)
            energy += float(np.abs(force * velocity).sum()) * dt
            load += float(np.minimum(1.0, np.abs(force) / SERVO_TORQUE).sum()) * dt
            # Per-step wrapped differences: the sum is the unwrapped heading change.
            now = math.atan2(xmat[3], xmat[0])
            yaw += float(wrap_angle(now - prev))
            prev = now
            if (warnings[0].number or warnings[1].number or warnings[2].number
                    or d.time < t_prev or _bad_state(qacc, qvel)):
                unstable = True
                break
            t_prev = d.time
            if n == mid:
                x_mid = float(xpos[0])
            if n % hold == 0:          # behaviour sampled once per control tick
                now_touch = self._touching()
                for j in range(len(touch)):
                    for k in range(len(self._cgeoms)):
                        if self._ctip[k] == j and self._hit[self._cgeoms[k]]:
                            touch[j] += 1.0
                            break
                sgsum += bool(self._hit[self._sgeoms].any())
                bgsum += bool(self._hit[self._bgeoms].any())
                tgsum += bool(self._hit[self._torso_geoms].any())
                pos = d.geom_xpos[self._tgeoms, :2]
                on = now_touch & prev_touch & feet
                if on.any():
                    slipsum += float(np.linalg.norm(pos[on] - prev_pos[on], axis=1).sum()) / tick_dt
                prev_pos, prev_touch = pos.copy(), now_touch
                zsum += float(xpos[2])
                upsum += float(xmat[8])
                tiltsum += math.acos(min(1.0, max(-1.0, float(xmat[8]))))
                ticks += 1
            if xmat[8] < UPRIGHT_MIN:
                # The tick a fall is seen on still counts in the behaviour
                # sample (as the compiled loop and the GPU ones do).
                fell = True
                break

        return (energy, yaw, fell, unstable, x_mid, touch, zsum, upsum, ticks,
                tiltsum, slipsum, sgsum, bgsum, tgsum, load)

    def run(self, ctrl: np.ndarray, variant=None, command: float = 0.0,
            speed: float = 1.0) -> Metrics:
        """
        Simulate one episode. With a randomize.Variant the perturbed model is
        stepped instead (same sizes, so the MjData is reused) and every new
        command reaches the servos variant.latency control periods late; until
        the first one arrives the targets stay at zero.

        The loop is the hot path of training: MuJoCo views and constants are
        bound once and the per-step phase update and state check are compiled
        (Numba), with the same operations in the same order as the NumPy
        versions, so the results match them bit for bit.
        """
        m, d = self.model, self.data
        sim_model = variant.model if variant is not None else m
        controller = self.reset(ctrl, sim_model, command, speed)
        x0, y0 = d.xpos[self.torso][:2].copy()
        prep = fastloop.prepare(self)
        if prep is not None and prep.consistent(d):
            latency = variant.latency if variant is not None and variant.latency > 0 else 0
            out, touch = fastloop.run(self, prep, controller, sim_model, latency,
                                      SERVO_TORQUE, RAMP_TIME, UPRIGHT_MIN)
            energy, yaw = float(out[0]), float(out[1])
            fell, unstable = bool(out[2]), bool(out[3])
            x_mid = None if math.isnan(out[4]) else float(out[4])
            zsum, upsum, ticks = float(out[5]), float(out[6]), int(out[7])
            tiltsum, slipsum, sgsum = float(out[8]), float(out[9]), int(out[10])
            bgsum = int(out[12])
            tgsum = int(out[13])
            load = float(out[14])
            self._k = int(out[11])
            touch = touch.copy()
        else:
            (energy, yaw, fell, unstable, x_mid, touch, zsum, upsum, ticks,
             tiltsum, slipsum, sgsum, bgsum, tgsum, load) = self._loop_py(controller, sim_model, variant)

        x, y = d.xpos[self.torso][:2]
        duty, height, share = behaviour(touch, self._twheel, zsum, ticks, self.reach)
        return Metrics(
            dx=float(x - x0) if not unstable else 0.0,
            dy=float(y - y0) if not unstable else 0.0,
            progress=(0.0 if unstable or (x_mid is None and fell) else
                      float(x - x0) if x_mid is None else 2.0 * float(x - x_mid)),
            energy=energy, fell=fell, unstable=unstable,
            duration=float(d.time), mass=self.mass,
            n_servos=self.morph.n_servos,
            n_parts=self.morph.n_nodes - 1,
            duty=duty, height=height, wheel_share=share,
            yaw=yaw if not unstable else 0.0,
            upright=upsum / ticks if ticks else 1.0,
            tilt=tiltsum / ticks if ticks else 0.0,
            slip=slipsum / ticks if ticks else 0.0,
            servo_ground=sgsum / ticks if ticks else 0.0,
            body_ground=bgsum / ticks if ticks else 0.0,
            torso_ground=tgsum / ticks if ticks else 0.0,
            load=load,
        )
