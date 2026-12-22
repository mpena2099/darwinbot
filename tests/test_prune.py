"""experiments/prune.py on a tiny archive: the pool gives the serial result."""

import sys

import numpy as np

sys.path.insert(0, "experiments")

from darwinbot import controller as ctrl   # noqa: E402
from darwinbot import morphology as mo   # noqa: E402
from darwinbot import evolve   # noqa: E402
import prune   # noqa: E402


def _archive():
    """One flat 1 s robot with a 4-joint template body and a random controller."""
    a = evolve.Archive(terrains="flat", seconds=1.0, variants=0, task="forward")
    rng = np.random.default_rng(0)
    e = evolve.Elite(mo.encode(mo.template(2)), rng.random(ctrl.CTRL_LENGTH), 0.1, [0.1], 0)
    assert a.insert(e)
    return a


def test_workers_1_and_2_prune_the_same_body():
    a = _archive()
    name = a.names()[next(iter(a.cells))]
    one = prune.prune_all(a, [name], budget=4, tol=0.02, seed=0, workers=1)
    two = prune.prune_all(a, [name], budget=4, tol=0.02, seed=0, workers=2)
    assert len(one) == len(two) == 1
    assert np.array_equal(one[0].morph, two[0].morph)
    assert np.array_equal(one[0].ctrl, two[0].ctrl)
    assert one[0].fitness == two[0].fitness
    assert one[0].scores == two[0].scores
    assert np.isfinite(one[0].fitness)
    assert len(one[0].scores) == 1       # one terrain: fitness and scores from one evaluation


def test_a_cut_is_judged_on_a_draw_the_search_did_not_see(monkeypatch):
    """A search score far above the floor does not save a cut whose held-out score fell."""
    a = _archive()
    name = a.names()[next(iter(a.cells))]
    real = prune.optimise_controller

    def lucky(*args, **kw):
        r = real(*args, **kw)
        r.fitness = 99.0
        return r
    monkeypatch.setattr(prune, "optimise_controller", lucky)
    n = len(mo.decode(a.cells[a.find(name)].morph).nodes)
    monkeypatch.setattr(prune, "_held_out",
                        lambda m, ctrl, a, seed: 1.0 if len(m.nodes) == n else 0.5)
    out, = prune.prune_all(a, [name], budget=4, tol=0.02, seed=0, workers=1)
    assert len(mo.decode(out.morph).nodes) == n


def test_the_uncut_body_scores_as_the_controller_search_scores_it():
    a = _archive()
    a.variants = 2
    e = next(iter(a.cells.values()))
    m = mo.decode(e.morph)
    fit, _ = prune._score(prune._episodes(m, a, 3), e.ctrl, a, 3)
    _, run = prune.cpu_evaluator(m, prune.get_terrains("flat", seed=3), a.seconds,
                                 a.payload, 2, 3, a.task)
    assert fit == run(e.ctrl)[0]
