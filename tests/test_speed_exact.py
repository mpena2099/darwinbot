"""Speed savings that must not change a seeded run (#157)."""
import numpy as np

from darwinbot import builder, evolve, inner, morphology as morpho, sim
from darwinbot.terrain import get_terrains


def _body():
    return morpho.decode(morpho.random_morphology(np.random.default_rng(3)))


def test_unbuildable_body_builds_no_mjcf(monkeypatch):
    morph = _body()
    monkeypatch.setattr(inner, "violations", lambda m: ["too long"])

    def boom(*a, **k):
        raise AssertionError("build_mjcf called")
    monkeypatch.setattr(builder, "build_mjcf", boom)
    monkeypatch.setattr(sim, "build_mjcf", boom)
    res = inner.optimise_controller(morph, get_terrains("flat"), budget=4,
                                    seconds=0.5, seed=1)
    assert res.evals == 0 and res.fitness == inner.UNSTABLE_SCORE


def test_buildability_once_per_body(monkeypatch):
    morph = _body()
    calls = []
    real = sim.is_buildable
    monkeypatch.setattr(sim, "is_buildable",
                        lambda *a: calls.append(1) or real(*a))
    terrains = get_terrains("flat") * 3
    eps, _ = inner.cpu_evaluator(morph, terrains, 0.5, 0.0, 0, 1, "forward")
    assert len(eps) == 3 and len(calls) == 1
    assert len({e.buildable for e in eps}) == 1


def test_identical_children_counted(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(evolve, "offspring",
                        lambda parent, donor, graft, rng, *a: (np.array(parent), "same"))
    evolve.run(terrains="flat", n_init=2, n_batches=2, batch_size=2,
               budget_init=4, budget_child=4, workers=1,
               episode_seconds=0.5, variants=0, out_dir=str(tmp_path))
    out = capsys.readouterr().out
    assert "identical children: 4 of 4" in out
