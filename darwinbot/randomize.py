"""
randomize.py
------------
Domain randomisation: perturb a compiled MuJoCo model so a gait cannot rely
on details the real robot will not reproduce (exact friction, mass, servo
strength, command latency).

The base model is never modified: `perturb` returns a copy plus the command
latency to apply. Ranges follow the tolerances in docs/hardware-dados.md; the
servo of the active kit may replace its own (`ranges` in its profile).
"""

import copy
import dataclasses
from dataclasses import dataclass
from typing import Optional

import mujoco
import numpy as np

from darwinbot import hardware


@dataclass(frozen=True)
class Ranges:
    friction:   tuple = (0.7, 1.3)    # scale on every geom's sliding friction
    mass:       tuple = (0.9, 1.1)    # scale per body (inertia scaled with it)
    torque:     tuple = (0.85, 1.15)  # scale on actuator force limits
    stiffness:  tuple = (0.85, 1.15)  # scale on position-servo gain kp
    joint_loss: tuple = (0.7, 1.5)    # scale on joint friction loss (gear play)
    latency:    tuple = (0, 2)        # whole control periods of command delay
    damping:    tuple = (0.8, 1.2)    # scale on servo damping (motor back-EMF)
    plastic:    tuple = (1.0, 1.0)    # extra scale on the hard-plastic geoms' friction
    supply:     tuple = (1.0, 1.0)    # one extra scale on every servo's torque: the
                                      # supply voltage drops for all of them at once


DEFAULT = Ranges(**{k: tuple(v) for k, v in hardware.SERVO.ranges.items()})
NOMINAL = Ranges((1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (0, 0), (1, 1), (1, 1))

# --plastic-range LO,HI: absolute plastic friction factors (builder.PLASTIC_FACTOR
# is the nominal one). None keeps the default randomisation.
PLASTIC_RANGE: Optional[tuple] = None


def set_plastic_range(value) -> None:
    global PLASTIC_RANGE
    PLASTIC_RANGE = None if value is None else (float(value[0]), float(value[1]))


def active_ranges() -> Ranges:
    """DEFAULT, or DEFAULT with the plastic range of --plastic-range turned into
    scales on the nominal plastic factor."""
    if PLASTIC_RANGE is None:
        return DEFAULT
    from darwinbot import builder
    pf = builder.PLASTIC_FACTOR
    lo, hi = PLASTIC_RANGE
    return dataclasses.replace(DEFAULT, plastic=(lo / pf, hi / pf))


@dataclass(frozen=True)
class Variant:
    model:   mujoco.MjModel
    latency: int        # control periods to delay each new command


def perturb(model: mujoco.MjModel, rng: np.random.Generator,
            r: Ranges = DEFAULT, plastic: Optional[np.ndarray] = None) -> Variant:
    """plastic: boolean mask over geoms whose friction gets the extra r.plastic
    scale (one draw per variant); no draw when it is None or r.plastic is (1, 1),
    nor for r.supply (1, 1)."""
    m = copy.copy(model)    # MjModel copy is deep: arrays are duplicated

    m.geom_friction[:, 0] *= rng.uniform(*r.friction)

    mass_scale = rng.uniform(*r.mass, size=m.nbody)
    mass_scale[0] = 1.0                                  # world body
    m.body_mass[:] *= mass_scale
    m.body_inertia[:] *= mass_scale[:, None]
    # derived constants (subtree masses, inverse weights) follow the varied masses
    mujoco.mj_setConst(m, mujoco.MjData(m))

    m.actuator_forcerange[:] *= rng.uniform(*r.torque, size=(m.nu, 1))

    # Position actuators: force = kp * ctrl - kp * qpos, so kp lives in both
    # gainprm[0] and biasprm[1]. Velocity actuators have biasprm[1] == 0.
    is_pos = m.actuator_biasprm[:, 1] != 0
    kp_scale = rng.uniform(*r.stiffness, size=m.nu)
    m.actuator_gainprm[is_pos, 0] *= kp_scale[is_pos]
    m.actuator_biasprm[is_pos, 1] *= kp_scale[is_pos]

    m.dof_frictionloss[:] *= rng.uniform(*r.joint_loss, size=m.nv)

    dofs = m.jnt_dofadr[m.actuator_trnid[:, 0]]       # one driven joint per actuator
    m.dof_damping[dofs] *= rng.uniform(*r.damping, size=m.nu)

    latency = int(rng.integers(r.latency[0], r.latency[1] + 1))
    if plastic is not None and tuple(r.plastic) != (1.0, 1.0):
        m.geom_friction[plastic, 0] *= rng.uniform(*r.plastic)
    if tuple(r.supply) != (1.0, 1.0):
        # Less voltage lowers the stall torque and the no-load speed by the same
        # share, so the slope between them (dof_damping) stays.
        m.actuator_forcerange[:] *= rng.uniform(*r.supply)
    return Variant(m, latency)


def draw(episode, rng: np.random.Generator) -> Variant:
    """One variant of an Episode's model under the active ranges, --plastic-range
    included: the draw training, validation, pruning and re-scoring all use."""
    return perturb(episode.model, rng, active_ranges(), episode.plastic_geoms)
