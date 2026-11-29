"""--novel-class: extra inner-loop budget for children of a body class with no good elite."""
import numpy as np
import pytest

from darwinbot import evolve
from darwinbot import morphology as morpho


def _genes(seed):
    return morpho.random_morphology(np.random.default_rng(seed))


def test_body_class_fields():
    m = morpho.decode(_genes(1))
    legs, wheels, band, segs, passive = evolve.body_class(m)
    assert legs == m.n_legs and segs >= 0 and isinstance(passive, bool)
    assert band == ((m.n_servos - 1) // 4 if m.n_servos else -1)


def test_novel_budget_off_and_known():
    g = _genes(2)
    cls = evolve.body_class(morpho.decode(g))
    assert evolve.novel_budget(g, 120, None, 3.0) == 120          # off: no known set
    assert evolve.novel_budget(g, 120, {cls}, 1.0) == 120         # off: factor 1
    assert evolve.novel_budget(g, 120, {cls}, 3.0) == 120         # class already known
    assert evolve.novel_budget(g, 120, set(), 3.0) == 360         # new class
    assert evolve.novel_budget(g, 120, set(), 1.5) == 180


def test_known_classes_floor():
    class A:                         # minimal stand-in for an archive's grid
        class _grid:
            pass
    g1, g2 = _genes(3), _genes(4)
    A._grid.data = staticmethod(lambda: {"solution": [g1, g2], "objective": [0.5, 0.1]})
    assert evolve.known_classes(A) == {evolve.body_class(morpho.decode(g1))}
    A._grid = None
    assert evolve.known_classes(A) == set()


def test_run_rejects_factor_below_one(tmp_path):
    with pytest.raises(ValueError, match="novel_class"):
        evolve.run(terrains="flat", out_dir=str(tmp_path), n_batches=1, novel_class=0.5)
