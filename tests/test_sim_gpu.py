"""
test_sim_gpu.py
---------------
MJX batch episodes against the CPU reference, plus a tiny GPU CMA-ES run.
Skipped when the optional jax/mjx extra is not installed.
"""

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("mujoco.mjx")

from darwinbot import controller as co
from darwinbot import morphology as mo
from darwinbot import sim_gpu
from darwinbot import terrain as te
from darwinbot.inner import optimise_controller
from darwinbot.sim import Episode
from darwinbot.sim_gpu import BatchEpisode

# Four-legged body, yaw hips, no wheels.
MORPH = mo.template(2, wheels=False, yaw=True)


@pytest.fixture(scope="module")
def batch():
    return BatchEpisode(MORPH, te.flat(), seconds=1.0)


def test_batch_matches_cpu(batch):
    rng = np.random.default_rng(0)
    ctrls = rng.uniform(0.0, 1.0, (4, co.CTRL_LENGTH))
    cpu = Episode(MORPH, te.flat(), seconds=1.0)
    for got, ref in zip(batch.run_batch(ctrls), (cpu.run(c) for c in ctrls), strict=True):
        assert got.fell == ref.fell
        assert abs(got.dx - ref.dx) < 0.05, (got.dx, ref.dx)
        assert abs(got.yaw - ref.yaw) < 0.1, (got.yaw, ref.yaw)
        assert abs(got.duty - ref.duty) < 0.1, (got.duty, ref.duty)
        assert abs(got.height - ref.height) < 0.05, (got.height, ref.height)


def test_coupling_matches_cpu(batch):
    """Nonzero couple_k on a body with partners: phases, and so the targets,
    follow the CPU advance_phases."""
    rng = np.random.default_rng(3)
    ctrls = rng.uniform(0.0, 1.0, (4, co.CTRL_LENGTH))
    ctrls[:, 1 + co.COUPLE_K::co.CTRL_PER_NODE] = 0.4
    assert (co.couple_partners(MORPH) >= 0).any()
    cpu = Episode(MORPH, te.flat(), seconds=1.0)
    ref = [cpu.run(c) for c in ctrls]
    for got, r in zip(batch.run_batch(ctrls), ref, strict=True):
        assert got.fell == r.fell
        assert abs(got.dx - r.dx) < 0.05, (got.dx, r.dx)
        assert abs(got.yaw - r.yaw) < 0.1, (got.yaw, r.yaw)
        assert abs(got.duty - r.duty) < 0.1, (got.duty, r.duty)
        assert abs(got.height - r.height) < 0.05, (got.height, r.height)
    # The case is not vacuous: the same controller with k = 0 moves otherwise.
    plain = ctrls.copy()
    plain[:, 1 + co.COUPLE_K::co.CTRL_PER_NODE] = 0.0
    assert abs(cpu.run(plain[0]).dx - ref[0].dx) > 1e-4


def test_gpu_optimise_returns_finite(batch, monkeypatch):
    # Reuse the compiled batch above: one compile for the whole file.
    monkeypatch.setattr(sim_gpu, "BatchEpisode", lambda *a, **k: batch)
    res = optimise_controller(MORPH, [te.flat()], budget=8, popsize=4,
                              device="gpu", seconds=1.0)
    assert np.isfinite(res.fitness)


def test_contact_slots_are_bounded(batch):
    """Without the limits of _mjx_model a robot has over ten thousand."""
    n_types = len(set(np.asarray(batch.d0._impl.contact.dim).tolist()))
    assert batch.d0._impl.contact.dist.shape[0] <= sim_gpu.MAX_NEAR * n_types


def test_load_matches_the_cpu(batch):
    ctrl = co.random_controller(np.random.default_rng(0))
    ref = Episode(MORPH, te.flat(), 1.0).run(ctrl)
    assert batch.run_batch(ctrl[None])[0].load == pytest.approx(ref.load, rel=0.05, abs=0.02)
