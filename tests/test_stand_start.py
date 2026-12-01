"""--stand-start: a random new body learns to stand before its gait is searched."""

import numpy as np
import pytest

from darwinbot import controller as co
from darwinbot import evolve, inner
from darwinbot import morphology as mo


def _body():
    return mo.template(1, wheels=True)


def test_stand_start_only_moves_joint_offsets():
    morph = _body()
    ctrl = co.random_controller(np.random.default_rng(7))
    start = inner.stand_value(morph, ctrl, seconds=0.4)
    out, evals = inner.stand_start(morph, ctrl, 20, seconds=0.4, seed=3)
    assert evals > 0
    joints = [a for a in morph.layout() if a.kind == "joint"]
    wheels = [a for a in morph.layout() if a.kind == "wheel"]
    assert joints and wheels
    genes = inner.stand_genes(morph)
    assert np.array_equal(genes, [co.node_base(a.slot) + co.OFFSET for a in joints])
    assert np.all((out[genes] >= 0.0) & (out[genes] <= 1.0))
    changed = set(np.flatnonzero(out != ctrl))
    assert changed <= set(genes)
    for a in wheels:
        b = co.node_base(a.slot)
        assert np.array_equal(out[b:b + co.CTRL_PER_NODE],
                              ctrl[b:b + co.CTRL_PER_NODE])
    # the offsets learnt raise, or at least keep, the standing score
    assert inner.stand_value(morph, out, seconds=0.4) >= start


def test_stand_start_is_stored_and_its_evaluations_are_counted(tmp_path):
    a = evolve.run(terrains="flat", n_init=1, n_batches=0, batch_size=1,
                   budget_init=2, budget_child=2, workers=1, seed=5,
                   episode_seconds=0.3, variants=0, out_dir=str(tmp_path / "a"),
                   stand_start=20)
    assert a.search["stand_start"] == 20
    assert a.evals >= 20
    with pytest.raises(ValueError, match="stand_start"):
        evolve.run(stand_start=-1, out_dir=str(tmp_path / "b"))


def test_a_child_keeps_its_inherited_controller(tmp_path):
    genes = mo.encode(_body())
    ctrl = co.random_controller(np.random.default_rng(2))
    job = (genes, ctrl, "flat", 2, 0.25, 5, 0.3, "cpu", None, 0, None,
           "forward", 0.0, {"stand_start": 20})
    out = evolve._work(job)
    assert out[4] < 20          # no pre-search for a body with a parent's controller
