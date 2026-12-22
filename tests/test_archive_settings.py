"""What an archive keeps when it is saved, merged, copied or resumed."""

import pickle

import numpy as np
import pytest

from darwinbot import controller as ctrl
from darwinbot import evolve
from darwinbot import morphology as mo


def _archive(seed=0, fitness=0.1, **search):
    a = evolve.Archive(terrains="flat", seconds=1.0, variants=1, task="forward", search=search)
    rng = np.random.default_rng(seed)
    e = evolve.Elite(mo.encode(mo.template(2)), rng.random(ctrl.CTRL_LENGTH), fitness,
                     [fitness], 0)
    assert a.insert(e)
    return a, evolve.elite_id(e.morph, e.ctrl)


def test_a_saved_archive_holds_no_leftover_memory():
    a, _ = _archive()
    store = a._grid._store
    empty = ~store._props["occupied"]
    store._fields["solution"][empty] = 7.25     # what np.empty may leave behind
    before = {c: (e.fitness, e.ctrl.tobytes()) for c, e in a.cells.items()}
    b = pickle.loads(pickle.dumps(a))
    for name, values in b._grid._store._fields.items():
        assert not values[empty].any(), name
    assert {c: (e.fitness, e.ctrl.tobytes()) for c, e in b.cells.items()} == before
    # an empty cell still takes a robot with a negative score
    other = evolve.Elite(mo.encode(mo.template(3)), np.zeros(ctrl.CTRL_LENGTH), -5.0, [-5.0], 0,
                         evolve.Behaviour(0.9, 0.9, 12.0, 0.0, 5.0, 6.0))
    assert b.insert(other)
    assert len(b.cells) == 2


def test_like_keeps_the_search_options():
    a, _ = _archive(plastic_range=(0.2, 0.4))
    assert a.like().search == {"plastic_range": (0.2, 0.4)}


def test_merge_refuses_islands_scored_differently():
    a, _ = _archive()
    b, _ = _archive(1, plastic_range=(0.2, 0.4))
    with pytest.raises(ValueError, match="--plastic-range"):
        evolve.merge([a, b])


def test_merge_keeps_the_rescores_of_the_elites_it_keeps():
    a, lost = _archive(0, 0.1)
    b, won = _archive(1, 0.3)
    a.reeval = {lost: [0.2, [0.0]]}
    b.reeval = {won: [0.4, [0.2]]}
    out = evolve.merge([a, b])
    assert out.reeval == {won: [0.4, [0.2]]}
    out.reeval[won][1].append(0.0)
    assert b.reeval == {won: [0.4, [0.2]]}      # the islands are untouched


def test_resume_keeps_the_options_that_change_the_score(tmp_path):
    a, _ = _archive(plastic_range=(0.2, 0.4), variant_mode="first")
    path = tmp_path / "archive.pkl"
    path.write_bytes(pickle.dumps(a))
    kw = dict(resume=str(path), n_batches=0, workers=1, seed=0)
    out = evolve.run(out_dir=str(tmp_path / "b"), **kw)
    assert out.search["plastic_range"] == (0.2, 0.4)
    assert out.search["variant_mode"] == "first"
    with pytest.raises(ValueError, match="--plastic-range"):
        evolve.run(out_dir=str(tmp_path / "c"), plastic_range=(0.3, 0.7), variants=1, **kw)
