"""
sim_gpu.py
----------
BatchEpisode: the same body and terrain as sim.Episode, simulated with MJX on
the GPU. The whole CMA-ES population runs as one vmap batch, so one compiled
model evaluates hundreds of controllers at once.

The scan never stops early: a done flag freezes dx, dy, energy and duration at
the step the robot fell (or the physics blew up), so the metrics mean the same
as sim.Episode. Servo targets update at 50 Hz and are held in between, as
there. The per-joint phases ride in the scan carry and are integrated every
physics step from the actuator forces, as in sim.Episode. A non-buildable body skips the MJX compile. JAX and MJX are imported here only; the CPU path does not need
the optional extra.
"""

import os
from typing import List

# In jaxlib 0.6.2, the last one for Python 3.10, this XLA pass takes all the
# memory of the machine on a scan over mjx.step (0.12.2 compiles it). XLA reads
# the variable once, when jax starts its backend.
if "xla_disable_hlo_passes" not in os.environ.get("XLA_FLAGS", ""):
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "")
                               + " --xla_disable_hlo_passes=simplify-while-loops")

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from darwinbot.builder import build_mjcf, spawn_x
from darwinbot.controller import (CTRL_LENGTH, RAMP_TIME, SERVO_TORQUE, Params,
                                  couple_partners)
from darwinbot.morphology import Morphology, violations
from darwinbot.sim import (EPISODE_SECONDS, UPRIGHT_MIN, Metrics, behaviour,
                           body_geoms, control_hold, is_buildable,
                           servo_geoms, terminal_geoms, touch_geoms,
                           wrap_angle)
from darwinbot.terrain import Terrain

BATCH_ALIGN = 8          # pad small batches so x0 reuses the compiled shape
# MJX evaluates every geom pair that may collide, far apart or not, and gives the
# solver a slot for each contact they could make. A small robot has thousands of
# pairs of its own parts, a few dozen of them near each other; without this limit
# an episode on the CPU took 30 times as long. Per pair type and per contact type,
# nearest first; the pairs with the ground are all evaluated.
MAX_NEAR = 128


def _mjx_model(xml: str) -> mujoco.MjModel:
    """The model MJX compiles. MJX has no cylinder-mesh collision, so a robot
    cylinder (a foot's socket hub, a wheel) keeps its ground contact but leaves
    the robot's self-collision with the mesh parts (torso plates, contour
    prism); the CPU model keeps it. A separate copy, so every geom mask that
    sim.py derives from the CPU model stays the same."""
    model = mujoco.MjModel.from_xml_string(xml.replace("</mujoco>", f"""<custom>
      <numeric name="max_geom_pairs" data="{MAX_NEAR}"/>
      <numeric name="max_contact_points" data="{MAX_NEAR}"/></custom></mujoco>"""))
    cyl = model.geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER
    if (model.geom_type == mujoco.mjtGeom.mjGEOM_MESH).any():
        robot = cyl & (model.geom_contype == 2)
        model.geom_contype[robot] = 0
        model.geom_conaffinity[robot] &= ~2
    return model


class BatchEpisode:
    def __init__(self, morph: Morphology, terrain: Terrain,
                 seconds: float = EPISODE_SECONDS, payload: float = 0.0):
        xml, self.layout = build_mjcf(morph, terrain.assets, terrain.world,
                                      payload=payload,
                                      spawn_x=spawn_x(morph, terrain),
                                      ground_z=terrain.spawn_z,
                                      terrain_friction=terrain.friction)
        model = mujoco.MjModel.from_xml_string(xml)
        self.dt = float(model.opt.timestep)
        self.buildable = is_buildable(model, morph) and not violations(morph)
        self.mass = float(model.body_subtreemass[
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")])
        self.n_servos = morph.n_servos
        self.n_parts = morph.n_nodes - 1
        if not self.buildable:
            return
        self.model = mjx.put_model(_mjx_model(xml))
        self.hold = control_hold(self.dt)
        self.n_steps = int(seconds / self.dt)
        self.torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
        self.reach = morph.max_reach
        self.robot = jnp.asarray(model.geom_contype == 2)
        tgeoms, self.twheel = terminal_geoms(model, morph)
        self.tgeoms = jnp.asarray(tgeoms, dtype=int)
        cgeoms, ctip = touch_geoms(model, morph)
        self.cgeoms = jnp.asarray(cgeoms, dtype=int)
        self.ctip = jnp.asarray(ctip, dtype=int)
        self.n_tips = len(tgeoms)
        self.sgeoms = jnp.asarray(servo_geoms(model), dtype=int)
        self.bgeoms = jnp.asarray(body_geoms(model, morph), dtype=int)
        self.trgeoms = jnp.asarray(np.flatnonzero(model.geom_contype == 4), dtype=int)
        self.feet = jnp.asarray(~np.asarray(self.twheel))
        # Coupling partners: the same for the whole batch, so they are closed
        # over instead of passed to every vmap lane. A safe index (0) and a
        # mask stand in for -1 (no partner).
        partner = couple_partners(morph)
        self.partner = partner
        self.psafe = jnp.asarray(np.maximum(partner, 0))
        self.pjoined = jnp.asarray(partner >= 0)
        self.d0 = mjx.forward(self.model, mjx.make_data(self.model))
        self._run = jax.jit(jax.vmap(self._episode))

    def _episode(self, omega, amp1, phase1, offset, amp2, phase2, sigma,
                 couple_k, couple_lag):
        mx, torso, dt = self.model, self.torso, self.dt
        x0 = self.d0.xpos[torso, 0]
        y0 = self.d0.xpos[torso, 1]
        yaw0 = jnp.arctan2(self.d0.xmat[torso, 1, 0], self.d0.xmat[torso, 0, 0])

        def body(carry, k):
            d, theta, held, dx, dy, energy, duration, done, unstable, touch, zsum, upsum, ticks, yaw, prev, x_mid, reached, prev_pos, prev_touch, tiltsum, slipsum, sgsum, bgsum, tgsum, loadsum = carry
            t = d.time
            ramp = jnp.minimum(1.0, t / RAMP_TIME)
            new = ramp * (offset + amp1 * jnp.sin(theta + phase1)
                          + amp2 * jnp.sin(2.0 * theta + phase2))
            held = jnp.where(k % self.hold == 0, new, held)   # 50 Hz hold
            d = mjx.step(mx, d.replace(ctrl=held))
            load = jnp.clip(d.actuator_force / SERVO_TORQUE, -1.0, 1.0)
            rate = omega - sigma * load * jnp.cos(theta)
            # Coupling, as controller.advance_phases: every term reads the
            # phases from the start of the step; the reaction of j on its
            # partner p is scattered back into p.
            th_p = theta[self.psafe]
            on = (couple_k != 0.0) & self.pjoined
            rate = rate + jnp.where(
                on, couple_k * jnp.sin(th_p - theta - couple_lag), 0.0)
            react = jnp.where(
                on, couple_k * jnp.sin(theta - th_p + couple_lag), 0.0)
            rate = rate.at[self.psafe].add(react)
            theta = theta + dt * rate
            work = jnp.abs(d.actuator_force * d._impl.actuator_velocity).sum() * dt
            loadsum = jnp.where(done, loadsum, loadsum + jnp.abs(load).sum() * dt)
            blew_up = ~jnp.isfinite(d.qacc).all() | (jnp.abs(d.qvel).max() > 1e3)
            falling = ~blew_up & (d.xmat[torso, 2, 2] < UPRIGHT_MIN)
            ended = blew_up | falling
            first = ended & ~done
            dx = jnp.where(done, dx, d.xpos[torso, 0] - x0)
            dy = jnp.where(done, dy, d.xpos[torso, 1] - y0)
            energy = jnp.where(done, energy, energy + work)
            # Same as Episode: accumulate wrapped per-step heading differences.
            now = jnp.arctan2(d.xmat[torso, 1, 0], d.xmat[torso, 0, 0])
            yaw = jnp.where(done, yaw, yaw + wrap_angle(now - prev))
            duration = jnp.where(done, duration, d.time)
            unstable = jnp.where(first, blew_up, unstable)
            # Behaviour is sampled once per control tick, while the episode runs.
            # The tick a fall is seen on still counts, as in Episode.run; a blow
            # up does not.
            sample = ((k + 1) % self.hold == 0) & ~(done | (ended & ~falling))
            now_touch = self._hits(d, self.tgeoms)
            # Duty: a terminal point touches when any of its touch geoms does.
            duty = jnp.any(
                (self.ctip[None, :] == jnp.arange(self.n_tips)[:, None])
                & self._hits(d, self.cgeoms)[None, :], axis=1)
            touch = touch + sample * duty
            # As in Episode: servo housing and body contact, tilt angle and foot
            # slip speed per tick.
            sgsum = sgsum + sample * jnp.any(self._hits(d, self.sgeoms))
            bgsum = bgsum + sample * jnp.any(self._hits(d, self.bgeoms))
            tgsum = tgsum + sample * jnp.any(self._hits(d, self.trgeoms))
            pos = d.geom_xpos[self.tgeoms, :2]
            on = now_touch & prev_touch & self.feet
            slipsum = slipsum + sample * jnp.sum(
                jnp.where(on, jnp.linalg.norm(pos - prev_pos, axis=1), 0.0)) / (self.hold * dt)
            prev_pos = jnp.where(sample, pos, prev_pos)
            prev_touch = jnp.where(sample, now_touch, prev_touch)
            tiltsum = tiltsum + sample * jnp.arccos(jnp.clip(d.xmat[torso, 2, 2], -1.0, 1.0))
            zsum = zsum + sample * d.xpos[torso, 2]
            upsum = upsum + sample * d.xmat[torso, 2, 2]
            ticks = ticks + sample
            # Half-way mark, as in Episode: only if the episode is still running.
            at_mid = (k + 1 == self.n_steps // 2) & ~(done | ended)
            x_mid = jnp.where(at_mid, d.xpos[torso, 0] - x0, x_mid)
            reached = reached | at_mid
            return (d, theta, held, dx, dy, energy, duration, done | ended, unstable,
                    touch, zsum, upsum, ticks, yaw, now, x_mid, reached,
                    prev_pos, prev_touch, tiltsum, slipsum, sgsum, bgsum, tgsum, loadsum), None

        carry = (self.d0, jnp.zeros_like(amp1), jnp.zeros_like(amp1), 0.0, 0.0, 0.0, 0.0,
                 False, False, jnp.zeros(len(self.tgeoms)), 0.0, 0.0, 0, 0.0, yaw0, 0.0, False,
                 jnp.zeros((len(self.tgeoms), 2)), jnp.zeros(len(self.tgeoms), dtype=bool),
                 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        (d, _, _, dx, dy, energy, duration, done, unstable, touch, zsum, upsum,
         ticks, yaw, _, x_mid, reached, _, _, tiltsum, slipsum, sgsum, bgsum,
         tgsum, loadsum), _ = (
            jax.lax.scan(body, carry, jnp.arange(self.n_steps)))
        # Same convention as Episode: a blow up reports no displacement.
        # A where, not a product: the blown-up values may already be NaN.
        def keep(v):
            return jnp.where(unstable, 0.0, v)
        # As in Episode, a blow up is reported as unstable, not as a fall.
        # progress = 2 * (x_end - x_mid) if the half-way step was reached, 0 after
        # a fall before it.
        progress = jnp.where(reached, 2.0 * (dx - x_mid), jnp.where(done, 0.0, dx))
        return (keep(dx), keep(dy), energy, done & ~unstable, unstable, duration,
                touch, zsum, upsum, ticks, keep(yaw), keep(progress),
                tiltsum, slipsum, sgsum, bgsum, tgsum, loadsum)

    def _hits(self, d, geoms):
        """Per geom: any active contact with a non-robot geom."""
        c = d._impl.contact
        a, b = c.geom[:, 0], c.geom[:, 1]
        active = c.dist < 0
        t = geoms[:, None]
        hit = ((a[None] == t) & ~self.robot[b][None]) | ((b[None] == t) & ~self.robot[a][None])
        return jnp.any(hit & active[None], axis=1)

    def run_batch(self, ctrls: np.ndarray, command: float = 0.0,
                  speed: float = 1.0) -> List[Metrics]:
        ctrls = np.asarray(ctrls, dtype=float).reshape(-1, CTRL_LENGTH)
        n = len(ctrls)
        assert n > 0
        pad = -n % BATCH_ALIGN
        if pad:
            ctrls = np.concatenate([ctrls, np.repeat(ctrls[-1:], pad, axis=0)])
        ps = [Params(c, self.layout, command, speed,
                     self.partner) for c in ctrls]

        def stack(name):
            return jnp.asarray(np.stack([getattr(p, name) for p in ps]))

        out = self._run(
            jnp.asarray([p.omega for p in ps]),
            *(stack(n) for n in ("amp1", "phase1", "offset", "amp2", "phase2",
                                 "sigma", "couple_k", "couple_lag")),
        )
        dx, dy, energy, fell, unstable, duration, touch, zsum, upsum, ticks, yaw, progress, tiltsum, slipsum, sgsum, bgsum, tgsum, loadsum = (
            np.asarray(v) for v in out)
        beh = [behaviour(touch[i], self.twheel, float(zsum[i]), int(ticks[i]), self.reach)
               for i in range(n)]
        return [
            Metrics(dx=float(dx[i]), dy=float(dy[i]), energy=float(energy[i]),
                    fell=bool(fell[i]), unstable=bool(unstable[i]),
                    duration=float(duration[i]), mass=self.mass,
                    n_servos=self.n_servos, n_parts=self.n_parts,
                    duty=beh[i][0], height=beh[i][1], wheel_share=beh[i][2],
                    yaw=float(yaw[i]), progress=float(progress[i]),
                    upright=float(upsum[i] / ticks[i]) if ticks[i] else 1.0,
                    tilt=float(tiltsum[i] / ticks[i]) if ticks[i] else 0.0,
                    slip=float(slipsum[i] / ticks[i]) if ticks[i] else 0.0,
                    servo_ground=float(sgsum[i] / ticks[i]) if ticks[i] else 0.0,
                    body_ground=float(bgsum[i] / ticks[i]) if ticks[i] else 0.0,
                    torso_ground=float(tgsum[i] / ticks[i]) if ticks[i] else 0.0,
                    load=float(loadsum[i]))
            for i in range(n)
        ]
