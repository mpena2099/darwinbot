"""
test_evolve.py
--------------
MAP-Elites cells, archive replacement and a tiny end to end run.
"""

import os
import pickle

import numpy as np
import pytest

from darwinbot import ablate, rules
from darwinbot import controller as co
from darwinbot import evolve
from darwinbot import morphology as mo


GENES = np.full(mo.MORPH_LENGTH, 0.5)
CTRL = np.zeros(co.CTRL_LENGTH)


def _elite(fitness, behaviour, genes=GENES, born=0):
    return evolve.Elite(genes, CTRL, fitness, [fitness], born,
                        np.array(behaviour, dtype=float))


def test_cell_of_is_deterministic_and_in_range():
    cell = evolve.cell_of([0.5, 0.7, 8, 0.0, 1.0, 2])
    assert cell == evolve.cell_of([0.5, 0.7, 8, 0.0, 1.0, 2])
    assert 0 <= cell < evolve.N_CELLS
    assert 0 <= evolve.cell_of([5.0, 9.0, 99, 0.0, 1.0, 2]) < evolve.N_CELLS   # clipped


def test_insert_keeps_best_per_cell():
    behaviour = [0.9, 0.3, 8, 0.0, 1.0, 2, 0.0]
    cell = evolve.cell_of(behaviour)
    archive = evolve.Archive(terrains="flat")

    assert archive.insert(_elite(1.0, behaviour))
    assert not archive.insert(_elite(0.5, behaviour))
    assert archive.cells[cell].fitness == 1.0
    assert archive.insert(_elite(2.0, behaviour))
    assert archive.best().fitness == 2.0
    assert len(archive.cells) == 1
    # the behaviour vector survives the round trip through the ribs archive
    assert np.allclose(archive.cells[cell].behaviour, behaviour)


def test_like_keeps_run_settings_but_no_cells():
    a = evolve.Archive(terrains="flat", ablate=(ablate.NAMES[0],), rules=(rules.NAMES[0],),
                       locked=(0,), plugin={"name": "p.py", "sha256": "abc"})
    assert a.insert(_elite(1.0, [0.9, 0.3, 8, 0.0, 1.0, 2]))
    b = a.like()
    assert b.cells == {}
    assert b.terrains == "flat"
    assert b.ablate == a.ablate and b.rules == a.rules and b.locked == a.locked
    assert b.profile == a.profile and b.profile is not a.profile
    assert b.plugin == a.plugin and b.plugin is not a.plugin


def test_run_writes_archive(tmp_path):
    archive = evolve.run(n_init=2, n_batches=1, batch_size=2,
                         budget_init=6, budget_child=4, workers=1,
                         out_dir=str(tmp_path))

    path = tmp_path / "archive.pkl"
    assert path.exists()
    assert archive.cells
    assert all(len(e.behaviour) == 7 for e in archive.cells.values())
    assert len(archive.history) == 2
    with open(path, "rb") as f:
        loaded = pickle.load(f)
    assert isinstance(loaded, evolve.Archive)
    # every elite has a lineage record; children point to an earlier elite
    assert loaded.lineage
    for e in loaded.cells.values():
        chain = loaded.ancestors(e)
        assert chain and chain[-1][1][0] is None
        assert all(rec[1] <= e.born for _, rec in chain)


def test_lineage_survives_parent_eviction():
    a = evolve.Archive(terrains="flat")
    rng = np.random.default_rng(0)
    morph = mo.encode(mo.template(2))
    beh = np.array([0.6, 0.3, 8.0, 0.0, 1.0, 2.0])
    old = evolve.Elite(morph, rng.random(evolve.ctrl.CTRL_LENGTH), 0.1, [0.1], 0, beh)
    new = evolve.Elite(morph, rng.random(evolve.ctrl.CTRL_LENGTH), 0.5, [0.5], 1, beh)
    pid = evolve.elite_id(old.morph, old.ctrl)
    assert a.insert(old)
    assert a.insert(new, parent=pid)          # same cell: the parent is evicted
    assert len(a.cells) == 1
    chain = a.ancestors(next(iter(a.cells.values())))
    assert [uid for uid, _ in chain][1] == pid and chain[1][1][0] is None


def test_type_name_bins():
    assert evolve.type_name([0.9, 0.2, 8, 0.0, 1.0, 2]) == "8servos-low-crawl"
    assert evolve.type_name([0.3, 0.2, 8, 0.0, 1.0, 2]) == "8servos-low-trot"
    assert evolve.type_name([0.05, 0.2, 8, 0.0, 1.0, 2]) == "8servos-low-belly"
    assert evolve.type_name([0.6, 0.5, 12, 0.0, 1.0, 2]) == "12servos-mid-walk"
    assert evolve.type_name([0.3, 1.0, 16, 0.0, 1.0, 2]) == "16servos-high-trot"
    assert evolve.type_name([0.9, 0.2, 4, 0.8, 1.0, 2]) == "4servos-low-roll"   # wheels win


def test_names_round_trip_with_parse():
    archive = evolve.Archive(terrains="flat")
    rng = np.random.default_rng(3)
    for i in range(40):
        archive.insert(_elite(float(i), [rng.uniform(), rng.uniform(0, 1.5),
                                         int(rng.integers(4, 17)), rng.choice([0.0, 1.0]),
                                         rng.uniform(0.1, 100), int(rng.integers(0, 9))]))
    names = archive.names()
    assert len(set(names.values())) == len(names)          # unique
    for cell, name in names.items():
        assert archive.find(name) == cell
    assert all(evolve._NAME.match(n).group(4) for n in names.values())   # always suffixed


def _at(i):
    """Behaviour vector sitting on the centroid of cell i."""
    duty, height, servos, legs, cot = evolve._centroids()[i]
    return [duty, height * evolve.HEIGHT_MAX, servos * mo.MAX_SERVOS, 0.0,
            evolve.COT_MIN * (evolve.COT_MAX / evolve.COT_MIN) ** cot, legs * mo.MAX_LEGS]


def _two_cells_of_one_type():
    by_name = {}
    for i in range(evolve.N_CELLS):
        by_name.setdefault(evolve.type_name(_at(i)), []).append(i)
    return next((n, c[:2]) for n, c in by_name.items() if len(c) > 1)


def test_uids_are_assigned_in_insert_order_and_names_carry_them():
    name, (i, j) = _two_cells_of_one_type()
    archive = evolve.Archive(terrains="flat")
    archive.insert(_elite(1.0, _at(i)))
    archive.insert(_elite(2.0, _at(j)))
    names = archive.names()
    assert names[evolve.cell_of(_at(i))] == f"{name}-0"
    assert names[evolve.cell_of(_at(j))] == f"{name}-1"
    assert sorted(e.uid for e in archive.cells.values()) == [0, 1]
    assert archive.next_uid == 2
    with pytest.raises(ValueError, match="ambiguous"):
        archive.find(name)


def test_names_do_not_change_when_a_same_type_robot_arrives():
    name, (i, j) = _two_cells_of_one_type()
    archive = evolve.Archive(terrains="flat")
    archive.insert(_elite(1.0, _at(i)))
    before = archive.names()[evolve.cell_of(_at(i))]
    archive.insert(_elite(2.0, _at(j)))
    assert archive.names()[evolve.cell_of(_at(i))] == before == f"{name}-0"
    assert archive.find(name + "-0") == evolve.cell_of(_at(i))


def test_a_rejected_insert_does_not_use_a_uid():
    archive = evolve.Archive(terrains="flat")
    assert archive.insert(_elite(2.0, _at(5)))
    assert not archive.insert(_elite(1.0, _at(5)))          # worse, same cell
    assert archive.next_uid == 1
    assert archive.insert(_elite(3.0, _at(5)))              # better: replaces, new uid
    assert [e.uid for e in archive.cells.values()] == [1]


def test_find_by_uid_and_by_renamed_type(capsys):
    archive = evolve.Archive(terrains="flat")
    archive.insert(_elite(1.0, _at(3)))
    cell = evolve.cell_of(_at(3))
    uid = archive.cells[cell].uid
    assert archive.find(str(uid)) == cell
    current = evolve.type_name(_at(3))
    assert archive.find(f"{current}-{uid}") == cell
    assert capsys.readouterr().out == ""
    # the body was pruned: the type part is stale, the uid still names the robot
    assert archive.find(f"99servos-low-roll-{uid}".replace("99", "5")) == cell
    assert f"now {current}-{uid}" in capsys.readouterr().out
    with pytest.raises(ValueError, match="uid 77"):
        archive.find("77")


def test_replaced_elites_keep_their_uid_in_another_archive():
    import dataclasses
    archive = evolve.Archive(terrains="flat")
    archive.insert(_elite(1.0, _at(3)))
    archive.insert(_elite(1.0, _at(9)))
    elite = archive.cells[evolve.cell_of(_at(9))]
    other = archive.like()
    assert other.insert(dataclasses.replace(elite, fitness=5.0))
    assert other.cells[evolve.cell_of(_at(9))].uid == elite.uid
    assert other.next_uid == archive.next_uid


def test_old_archive_without_uids_is_numbered_on_load(tmp_path):
    import pickle
    archive = evolve.Archive(terrains="flat")
    for i in (30, 4, 17):
        archive.insert(_elite(1.0, _at(i)))
    archive.uids, archive.next_uid = {}, 0          # as pickled before uids
    state = archive.__dict__.copy()
    del state["uids"], state["next_uid"]
    archive.__dict__.clear()
    archive.__setstate__(state)
    path = tmp_path / "old.pkl"
    with open(path, "wb") as f:
        pickle.dump(archive, f)
    loaded = evolve.load_archive(path)
    cells = sorted(loaded.cells)
    assert [loaded.cells[c].uid for c in cells] == [0, 1, 2]    # sorted cell order
    assert loaded.next_uid == 3
    again = evolve.load_archive(path)
    assert [again.cells[c].uid for c in cells] == [0, 1, 2]     # deterministic


def test_merge_gives_colliding_uids_new_numbers():
    a, b = evolve.Archive(terrains="flat"), evolve.Archive(terrains="flat")
    a.insert(_elite(1.0, _at(3)))
    b.insert(_elite(1.0, _at(9)))                    # also uid 0
    b.insert(_elite(1.0, _at(20)))                   # uid 1
    out = evolve.merge([a, b])
    by_cell = {c: e.uid for c, e in out.cells.items()}
    assert by_cell[evolve.cell_of(_at(3))] == 0       # the first archive keeps its uids
    assert sorted(by_cell.values()) == sorted(set(by_cell.values()))
    assert len(by_cell) == 3
    again = evolve.merge([a, b])
    assert {c: e.uid for c, e in again.cells.items()} == by_cell
    assert out.next_uid == 3


def test_parse_rejects_bad_names():
    assert evolve.parse_cell_name("8servos-low-crawl") == ("8servos-low-crawl", None)
    assert evolve.parse_cell_name("8servos-low-crawl-17") == ("8servos-low-crawl", 17)
    assert evolve.parse_cell_name("17") == (None, 17)
    for bad in ("6legs-2wheels-14servos", "8servos-tiny-crawl", "x", ""):
        with pytest.raises(ValueError):
            evolve.parse_cell_name(bad)


def test_novelty_selection_prefers_isolated_elites():
    centroids = evolve._centroids()
    corner = np.ones(evolve.N_DESCRIPTORS)
    order = np.argsort(np.linalg.norm(centroids - corner, axis=1))
    archive = evolve.Archive(terrains="flat")
    for i in order[:30]:                       # a dense cluster in one corner ...
        archive.insert(_elite(1.0, _at(int(i))))
    loner = int(order[-1])                     # ... and one elite on the far side
    archive.insert(_elite(1.0, _at(loner)))

    data = archive._grid.data()
    loner_row = int(np.flatnonzero(data["index"] == loner)[0])
    nov = archive.novelty()
    assert nov[loner_row] == nov.max()

    n = 3000
    hits = lambda mode: np.mean(archive.sample_elites(
        n, np.random.default_rng(0), mode)["index"] == loner)
    assert hits("uniform") < 0.06                    # about 1 / 31
    assert hits("novelty") > 3 * hits("uniform")


def test_ctrl_c_stops_cleanly_and_keeps_the_archive(tmp_path, monkeypatch, capsys):
    calls = []
    real = evolve.Archive.stats

    def interrupted(self):
        calls.append(1)
        if len(calls) == 2:           # second batch: the user presses Ctrl+C
            raise KeyboardInterrupt
        return real(self)

    monkeypatch.setattr(evolve.Archive, "stats", interrupted)
    archive = evolve.run(n_init=2, n_batches=3, batch_size=2, budget_init=4,
                         budget_child=4, workers=1, episode_seconds=0.5,
                         variants=0, out_dir=str(tmp_path))

    assert archive.cells
    with open(tmp_path / "archive.pkl", "rb") as f:
        assert isinstance(pickle.load(f), evolve.Archive)
    out = capsys.readouterr().out
    assert "stopped, archive saved at batch 1" in out
    assert "Traceback" not in out


def test_run_logs_novelty_and_uniform_selection(tmp_path):
    archive = evolve.run(n_init=3, n_batches=1, batch_size=2, budget_init=4,
                         budget_child=4, workers=1, episode_seconds=0.5,
                         variants=0, out_dir=str(tmp_path),
                         parent_selection="uniform")
    assert all("novelty" in h for h in archive.history)
    # every batch records the code that ran it
    assert all(h["code"] == evolve.code_version() != "" for h in archive.history)


def test_grid_archive_from_before_cvt_is_rejected():
    from ribs.archives import GridArchive
    state = dict(evolve.Archive(terrains="flat").__dict__)
    state["_grid"] = GridArchive(solution_dim=1, dims=(2,), ranges=[(0, 1)])
    with pytest.raises(ValueError, match="older body model"):
        evolve.Archive.__new__(evolve.Archive).__setstate__(state)


def test_old_archive_is_rejected():
    archive = evolve.Archive(terrains="flat")
    state = dict(archive.__dict__)
    state.pop("body_model")
    with pytest.raises(ValueError, match="older body model"):
        evolve.Archive.__new__(evolve.Archive).__setstate__(state)


def test_variants_deterministic_and_per_terrain():
    from darwinbot.inner import optimise_controller
    from darwinbot.terrain import get_terrains
    morph = mo.decode(np.full(mo.MORPH_LENGTH, 0.5))
    terrains = get_terrains("terrain")
    kw = dict(budget=4, seed=5, seconds=1.0, variants=2)
    a = optimise_controller(morph, terrains, **kw)
    b = optimise_controller(morph, terrains, **kw)
    assert a.fitness == b.fitness
    assert np.array_equal(a.ctrl, b.ctrl)
    assert len(a.scores) == len(terrains)


def test_gpu_rejects_variants():
    from darwinbot.inner import optimise_controller
    from darwinbot.terrain import get_terrains
    morph = mo.decode(np.full(mo.MORPH_LENGTH, 0.5))
    with pytest.raises(ValueError, match="CPU only"):
        optimise_controller(morph, get_terrains("flat"), device="gpu", variants=2)


def test_validate_runs_on_tiny_archive(tmp_path):
    import subprocess
    import sys
    evolve.run(n_init=2, n_batches=0, batch_size=2, budget_init=6,
               workers=1, episode_seconds=1.0, out_dir=str(tmp_path))
    # the scripts must import this checkout, not the editable install of another one
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=root)
    r = subprocess.run([sys.executable, "experiments/validate.py", "--archive",
                        str(tmp_path / "archive.pkl"), "--n", "2"],
                       capture_output=True, text=True, env=env, cwd=root)
    assert r.returncode in (0, 1), r.stderr
    assert "mean loss" in r.stdout


def test_lineage_tool_orders_ancestors_oldest_first():
    import importlib.util
    spec = importlib.util.spec_from_file_location("lineage", "experiments/lineage.py")
    lineage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lineage)

    a = evolve.Archive(terrains="flat")
    rng = np.random.default_rng(1)
    morph = mo.encode(mo.template(2))
    pid = None
    for batch, beh in enumerate(([0.9, 0.3, 8.0, 0.0, 1.0, 2.0], [0.6, 0.3, 8.0, 0.0, 1.0, 2.0],
                                 [0.3, 0.3, 8.0, 0.0, 1.0, 2.0])):
        e = evolve.Elite(morph, rng.random(evolve.ctrl.CTRL_LENGTH), 0.1 * batch,
                         [0.1 * batch], batch, np.array(beh))
        assert a.insert(e, parent=pid)
        pid = evolve.elite_id(e.morph, e.ctrl)
    steps = lineage.chain(a, e)
    assert [b for b, _, _ in steps] == [0, 1, 2]
    assert [t.split("-")[-1] for _, _, t in steps] == ["crawl", "walk", "trot"]
    rows = lineage.overview(a)
    assert rows[:, 1].max() == 3


def test_archive_task_and_payload_roundtrip_and_old_pickles_load():
    a = evolve.Archive(terrains="flat", task="turn", payload=0.3)
    b = pickle.loads(pickle.dumps(a))
    assert (b.task, b.payload) == ("turn", 0.3)

    state = dict(a.__dict__)                  # an archive saved before the fields
    del state["task"], state["payload"]
    old = evolve.Archive.__new__(evolve.Archive)
    old.__setstate__(state)
    assert (old.task, old.payload) == ("forward", 0.0)


def test_run_with_turn_task(tmp_path):
    archive = evolve.run(n_init=2, n_batches=1, batch_size=2, budget_init=4,
                         budget_child=4, workers=1, episode_seconds=1.0,
                         variants=0, task="turn", payload=0.1,
                         out_dir=str(tmp_path))
    assert archive.cells
    assert (archive.task, archive.payload) == ("turn", 0.1)
    with pytest.raises(ValueError):
        evolve.run(task="fly", out_dir=str(tmp_path))


def test_train_presets_run_in_sequence_and_resume(tmp_path):
    import subprocess
    import sys
    cmd = [sys.executable, "experiments/train.py", "--preset", "turn,step",
           "--init", "2", "--batches", "1", "--batch-size", "2",
           "--budget-init", "4", "--budget-child", "4", "--workers", "1",
           "--variants", "0", "--seconds", "1", "--out", str(tmp_path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for name, task in (("turn", "turn"), ("step", "steer")):
        with open(tmp_path / name / "archive.pkl", "rb") as f:
            assert pickle.load(f).task == task
    again = subprocess.run(cmd[:4] + cmd[6:], capture_output=True, text=True)
    assert "resuming" in again.stdout


def test_insert_records_no_self_loop_in_lineage():
    a = evolve.Archive(terrains="flat")
    e = _elite(1.0, [0.6, 0.3, 8.0, 0.0, 1.0, 2.0])
    uid = evolve.elite_id(e.morph, e.ctrl)
    assert a.insert(e, parent=uid)
    assert a.lineage[uid][0] is None
    assert len(a.ancestors(e)) == 1


def test_unbuildable_results_never_enter_the_archive(monkeypatch, tmp_path):
    """Every body of the first batch is unbuildable: the run draws new random
    bodies until one works, and no evals == 0 result is inserted."""
    calls = {"n": 0}

    def fake_work(job):
        calls["n"] += 1
        genes = job[0]
        if calls["n"] <= 3:                       # the whole first batch
            return (genes, CTRL, -5.0, [-5.0], 0, np.zeros(5), job[10], False)
        return (genes, CTRL, 1.0, [1.0], 3,
                np.array([0.6, 0.3, 8.0, 0.0, 1.0, 2.0]), job[10], False)

    class FakePool:
        def __init__(self, *a): pass
        def imap_unordered(self, f, tasks): return map(f, tasks)
        def close(self): pass
        def join(self): pass

    monkeypatch.setattr(evolve, "_work", fake_work)
    monkeypatch.setattr(evolve.multiprocessing, "Pool", FakePool)
    archive = evolve.run(terrains="flat", n_init=3, n_batches=1, batch_size=2,
                         workers=1, variants=0, out_dir=str(tmp_path))
    assert archive.cells
    assert all(e.fitness == 1.0 for e in archive.cells.values())
    assert all(rec[2] == 1.0 for rec in archive.lineage.values())


def test_a_failing_body_is_counted_and_does_not_stop_the_run(monkeypatch, tmp_path, capsys):
    real = evolve.optimise_controller
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 2:
            raise ValueError("boom")
        return real(*a, **k)

    class FakePool:             # runs _work in this process, where the patch is
        def __init__(self, *a): pass
        def imap_unordered(self, f, tasks): return map(f, tasks)
        def close(self): pass
        def join(self): pass

    monkeypatch.setattr(evolve, "optimise_controller", flaky)
    monkeypatch.setattr(evolve.multiprocessing, "Pool", FakePool)
    archive = evolve.run(terrains="flat", n_init=3, n_batches=1, batch_size=3,
                         budget_init=4, budget_child=4, workers=1, variants=0,
                         episode_seconds=1.0, out_dir=str(tmp_path))
    out = capsys.readouterr().out
    assert archive.cells and "ValueError: boom" in out
    assert any(l.startswith("batch") and l.endswith("failed 1") for l in out.splitlines())


def test_a_batch_where_every_body_fails_stops_the_run(monkeypatch, tmp_path):
    def broken(*a, **k):
        raise ValueError("boom")

    monkeypatch.setattr(evolve, "optimise_controller", broken)
    with pytest.raises(RuntimeError, match="failed"):
        evolve.run(terrains="flat", n_init=2, n_batches=1, batch_size=2, workers=1,
                   variants=0, episode_seconds=1.0, out_dir=str(tmp_path))


def test_run_stops_when_no_body_is_buildable(monkeypatch, tmp_path):
    def unbuildable(job):
        return (job[0], CTRL, -5.0, [-5.0], 0, None, job[10], False)

    class FakePool:
        def __init__(self, *a): pass
        def imap_unordered(self, f, tasks): return map(f, tasks)
        def close(self): pass
        def terminate(self): pass
        def join(self): pass

    monkeypatch.setattr(evolve, "_work", unbuildable)
    monkeypatch.setattr(evolve.multiprocessing, "Pool", FakePool)
    monkeypatch.setattr(evolve, "MAX_SEED_TRIES", 2)
    with pytest.raises(RuntimeError, match="--body"):
        evolve.run(terrains="flat", n_init=2, n_batches=1, batch_size=2, workers=1,
                   variants=0, episode_seconds=0.5, body="no-wheels",
                   out_dir=str(tmp_path))
    assert not (tmp_path / "archive.pkl").exists()


def test_pool_is_terminated_when_the_run_raises(monkeypatch, tmp_path):
    class FakePool:
        terminated = False
        def __init__(self, *a): pass
        def imap_unordered(self, f, tasks): return map(f, tasks)
        def close(self): pass
        def terminate(self): FakePool.terminated = True
        def join(self): pass

    def boom(self):
        raise RuntimeError("boom")

    monkeypatch.setattr(evolve.multiprocessing, "Pool", FakePool)
    monkeypatch.setattr(evolve.Archive, "stats", boom)
    with pytest.raises(RuntimeError, match="boom"):
        evolve.run(terrains="flat", n_init=2, n_batches=1, batch_size=2, workers=1,
                   variants=0, episode_seconds=0.5, out_dir=str(tmp_path))
    assert FakePool.terminated


def test_budget_grows_with_joints_up_to_a_cap():
    few, many = mo.template(1), mo.template(2)
    assert evolve.scaled_budget(100, few) == 100 * max(1, few.n_joints / evolve.BUDGET_JOINTS) \
        or few.n_joints > evolve.BUDGET_JOINTS
    big = mo.Morphology(0.4, 0.2, {0: mo.Node(0, "core")})
    for i in range(1, 17):
        big.nodes[i] = mo.Node(i, "joint", 0 if i <= 8 else i - 8, 0 if i <= 8 else 0)
    assert evolve.scaled_budget(100, big) == round(100 * evolve.BUDGET_SCALE_MAX)
    one = mo.Morphology(0.4, 0.2, {0: mo.Node(0, "core"), 1: mo.Node(1, "joint", 0, 0)})
    assert evolve.scaled_budget(100, one) == 100
    assert evolve.scaled_budget(100, many) >= evolve.scaled_budget(100, one)


def test_legs_axis_separates_leg_counts():
    base = [0.5, 0.1, 8.0, 0.0, 5.0]
    assert evolve.cell_of(base + [2.0]) != evolve.cell_of(base + [6.0])


def _archive_with(*elites, history=()):
    a = evolve.Archive(terrains="flat")
    for e in elites:
        a.insert(e)
    a.history = list(history)
    return a


def test_merge_keeps_the_best_elite_of_every_cell():
    near, far = [0.9, 0.3, 8, 0.0, 1.0, 2], [0.1, 1.2, 4, 0.0, 30.0, 0]
    a = _archive_with(_elite(1.0, near))
    b = _archive_with(_elite(2.0, near, genes=np.full(mo.MORPH_LENGTH, 0.4)),
                      _elite(0.5, far))
    out = evolve.merge([a, b])
    assert len(out.cells) == 2
    assert out.cells[evolve.cell_of(near)].fitness == 2.0
    assert out.cells[evolve.cell_of(far)].fitness == 0.5
    assert a.cells[evolve.cell_of(near)].fitness == 1.0      # inputs untouched
    assert set(a.lineage) | set(b.lineage) <= set(out.lineage)


def test_merge_counts_shared_history_once():
    common = [{"batch": 0, "evals": 100}, {"batch": 1, "evals": 200}]
    a = _archive_with(_elite(1.0, [0.9, 0.3, 8, 0.0, 1.0, 2]),
                      history=common + [{"batch": 2, "evals": 260}])
    b = _archive_with(_elite(1.5, [0.9, 0.3, 8, 0.0, 1.0, 2]),
                      history=common + [{"batch": 2, "evals": 250}])
    a.batch, a.evals, b.batch, b.evals = 3, 260, 3, 250
    out = evolve.merge([a, b])
    assert out.batch == 3
    assert out.evals == 200 + 60 + 50
    assert out.history[:2] == common and out.history[-1]["merged"] == 2
    assert len(out.history) == 3


def test_merge_refuses_different_setups():
    a = evolve.Archive(terrains="flat")
    b = evolve.Archive(terrains="terrain")
    with pytest.raises(ValueError, match="terrains"):
        evolve.merge([a, b])
    with pytest.raises(ValueError):
        evolve.merge([])


def test_merged_islands_resume(tmp_path):
    runs = []
    for i in range(2):
        out = tmp_path / f"island{i}"
        runs.append(evolve.run(n_init=2, n_batches=1, batch_size=2, budget_init=6,
                               budget_child=4, workers=1, seed=i, out_dir=str(out)))
    merged = evolve.merge(runs)
    assert len(merged.cells) >= max(len(r.cells) for r in runs)
    path = tmp_path / "merged.pkl"
    with open(path, "wb") as f:
        pickle.dump(merged, f)
    again = evolve.run(n_batches=1, batch_size=2, budget_child=4, workers=1,
                       out_dir=str(tmp_path / "next"), resume=str(path))
    assert again.batch == merged.batch + 1


def test_rescore_keeps_cells_and_lineage(tmp_path):
    import sys
    sys.path.insert(0, "experiments")
    from rescore_archive import rescore
    archive = evolve.run(n_init=2, n_batches=1, batch_size=2, budget_init=6,
                         budget_child=4, workers=1, out_dir=str(tmp_path),
                         episode_seconds=1.0, variants=0)
    out = rescore(archive, workers=1)
    assert set(out.cells) == set(archive.cells)
    assert out.lineage == archive.lineage and out.batch == archive.batch
    assert out.history[-1]["rescored"] and len(out.history) == len(archive.history) + 1
    for c, e in out.cells.items():
        assert np.allclose(e.ctrl, archive.cells[c].ctrl)


def test_servo_count_is_an_archive_axis():
    base = [0.6, 0.5, 6, 0.0, 1.0, 4]
    assert evolve.cell_of(base) != evolve.cell_of([0.6, 0.5, 16, 0.0, 1.0, 4])
    archive = evolve.Archive(terrains="flat")
    archive.insert(_elite(1.0, base))
    archive.insert(_elite(0.5, [0.6, 0.5, 16, 0.0, 1.0, 4]))
    assert len(archive.cells) == 2


def test_archive_with_four_axes_is_refused():
    from ribs.archives import CVTArchive
    old = evolve.Archive(terrains="flat")
    old._grid = CVTArchive(solution_dim=1, centroids=np.random.default_rng(0).uniform(size=(5, 4)),
                           ranges=[(0.0, 1.0)] * 4)
    state = old.__dict__.copy()
    with pytest.raises(ValueError, match="archive axes"):
        evolve.Archive.__new__(evolve.Archive).__setstate__(state)


def test_body_without_actuator_gets_its_behaviour():
    from darwinbot.inner import behaviour_vector, optimise_controller
    from darwinbot.sim import Episode
    from darwinbot.terrain import flat
    morph = mo.Morphology(0.20, 0.12, {0: mo.Node(0, "core"),
                                     1: mo.Node(1, "skid", 0, 1)})
    ep = Episode(morph, flat(), 1.0)
    assert ep.buildable
    r = optimise_controller(morph, [flat()], budget=4, seed=1, seconds=1.0)
    assert r.evals == 1
    assert r.behaviour is not None
    expected = behaviour_vector(morph, ep.run(r.ctrl), "steer")
    assert np.allclose(r.behaviour, expected)


def test_behaviour_is_a_named_tuple_and_reads_old_arrays():
    from darwinbot.sim import Behaviour
    b = Behaviour.of(np.array([0.6, 0.3, 8.0, 0.1, 2.5, 4.0]))
    assert (b.duty, b.height, b.servos, b.wheel_share, b.cot, b.legs) == (
        0.6, 0.3, 8.0, 0.1, 2.5, 4.0)
    assert Behaviour.of(b) is b
    assert evolve.type_name(np.array(b)) == evolve.type_name(b)
    assert np.allclose(evolve.normalise(list(b)), evolve.normalise(b))
    # an elite pickled with a plain array loads with the named record
    rng = np.random.default_rng(0)
    el = evolve.Elite(mo.random_morphology(rng), rng.random(evolve.ctrl.CTRL_LENGTH),
                      0.1, [0.1], 0, b)
    state = dict(el.__dict__, behaviour=np.array(b))
    old = evolve.Elite.__new__(evolve.Elite)
    old.__setstate__(state)
    assert isinstance(old.behaviour, Behaviour) and old.behaviour == b
    assert pickle.loads(pickle.dumps(el)).behaviour == b


def test_longest_first_only_reorders_the_batch():
    rng = np.random.default_rng(3)
    tasks = [(mo.random_morphology(rng), None, "flat", 40, 0.25, i, 4.0, "cpu",
              None, 0, None, "steer", 0.0) for i in range(8)]
    ordered = evolve.longest_first(tasks)
    assert sorted(id(t) for t in ordered) == sorted(id(t) for t in tasks)
    costs = [evolve.job_cost(t) for t in ordered]
    assert costs == sorted(costs, reverse=True)
    assert evolve.longest_first([]) == []


def _tiny_run(out, monkeypatch, trace_dir=None):
    if trace_dir is None:
        monkeypatch.delenv("DARWINBOT_TRACE", raising=False)
    else:
        monkeypatch.setenv("DARWINBOT_TRACE", str(trace_dir))
    return evolve.run(n_init=2, n_batches=1, batch_size=2, budget_init=6,
                      budget_child=5, workers=1, seed=3, out_dir=str(out),
                      variants=1)


def test_trace_leaves_the_archive_unchanged_and_files_agree(tmp_path, monkeypatch):
    import json
    plain = _tiny_run(tmp_path / "a", monkeypatch)
    tdir = tmp_path / "trace"
    traced = _tiny_run(tmp_path / "b", monkeypatch, tdir)
    ca, cb = plain.cells, traced.cells
    assert ca.keys() == cb.keys()
    for k in ca:
        assert ca[k].fitness == cb[k].fitness
        assert np.array_equal(ca[k].morph, cb[k].morph)
        assert np.array_equal(ca[k].ctrl, cb[k].ctrl)

    lines = [json.loads(x) for x in (tdir / "bodies.jsonl").read_text().splitlines()]
    assert len(lines) == 2 + 2
    assert {x["origin"] for x in lines} <= {"random", "mutate", "graft", "same"}
    for rec in lines:
        if rec["file"] is None:
            continue
        z = np.load(tdir / rec["file"])
        n = len(z["fitness"])
        assert n == rec["evals"]
        assert z["cand"].shape == (n, len(z["active"]))
        assert z["metrics"].shape[:3] == (n, len(z["terrains"]), int(z["variants"]))
        assert z["metrics"].shape[3] == len(z["commands"])
        assert z["metrics"].shape[4] == len(z["fields"])
        assert z["task_scores"].shape == z["metrics"].shape[:3]
        assert z["scores"].shape == (n, len(z["terrains"]))
        assert z["gen"][0] == -1 and z["fitness"].max() == rec["fitness"]
    assert any(x["parent"] and x["changed_slots"] is not None for x in lines)


def test_trace_off_writes_nothing(tmp_path, monkeypatch):
    _tiny_run(tmp_path / "a", monkeypatch)
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == ["archive.pkl"]


def test_graft_that_fits_no_slot_is_a_mutation(monkeypatch):
    rng = np.random.default_rng(0)
    parent = mo.random_morphology(rng)
    mutant = np.array(parent) + 1e-3
    monkeypatch.setattr(mo, "mutate", lambda genes, rng, mirror_p=0.0: mutant)
    monkeypatch.setattr(mo, "graft", lambda genes, donor, rng: np.array(genes))
    child, origin = evolve.offspring(parent, parent, True, rng)
    assert origin == "mutate" and child is mutant
    grown = np.array(parent)
    grown[0] += 0.1
    monkeypatch.setattr(mo, "graft", lambda genes, donor, rng: grown)
    child, origin = evolve.offspring(parent, parent, True, rng)
    assert origin == "graft" and child is grown


def test_stats_on_an_empty_archive():
    s = evolve.Archive(terrains="flat").stats()
    assert (s["cells"], s["best"], s["mean"], s["qd_score"], s["symmetric"]) == (
        0, None, 0.0, 0.0, 0)


def test_stats_counts_the_symmetric_elites():
    archive = evolve.Archive(terrains="flat")
    rng = np.random.default_rng(4)
    for i in range(3):
        archive.insert(_elite(float(i), [rng.uniform(), rng.uniform(0, 1.5),
                                         int(rng.integers(4, 17)), rng.choice([0.0, 1.0]),
                                         rng.uniform(0.1, 100), int(rng.integers(0, 9))]))
    expected = sum(1 for e in archive.cells.values()
                   if mo.symmetry(mo.decode(e.morph)) == 1.0)
    assert archive.stats()["symmetric"] == evolve.count_symmetric(archive) == expected


def test_default_episode_length_is_the_simulator_one():
    import inspect
    from darwinbot import sim
    assert inspect.signature(evolve.run).parameters["episode_seconds"].default == sim.EPISODE_SECONDS


def test_resume_refuses_other_rules_and_reports_search_options(tmp_path, monkeypatch, capsys):
    _tiny_run(tmp_path / "a", monkeypatch)
    path = str(tmp_path / "a" / "archive.pkl")
    with pytest.raises(ValueError, match="--rules"):
        evolve.run(resume=path, n_batches=0, workers=1, seed=3,
                   out_dir=str(tmp_path / "b"), score_rules=("tilt",))
    again = evolve.run(resume=path, n_batches=0, workers=1, seed=3,
                       out_dir=str(tmp_path / "c"), mirror_p=0.3)
    assert "resume: --mirror-p 0.3 differs from the archive's 0.0" in capsys.readouterr().out
    assert again.search["mirror_p"] == 0.3
    again = evolve.run(resume=path, n_batches=0, workers=1, seed=3,
                       out_dir=str(tmp_path / "e"), batch_size=5, budget_child=7,
                       deterministic=True)
    out = capsys.readouterr().out
    assert "resume: --batch-size 5 differs from the archive's" in out
    assert "resume: --budget-child 7 differs from the archive's" in out
    assert "resume: --deterministic" in out
    assert again.search["batch_size"] == 5 and again.search["deterministic"] is True
    # a resume that repeats the archive's rules is accepted (none given: kept)
    evolve.run(resume=path, n_batches=0, workers=1, seed=3,
               out_dir=str(tmp_path / "d"), score_rules=())


def test_archive_without_search_field_still_loads(tmp_path):
    old = evolve.Archive(terrains="flat")
    old.__dict__.pop("search")
    path = tmp_path / "old.pkl"
    with open(path, "wb") as f:
        pickle.dump(old, f)
    assert evolve.load_archive(str(path)).search == {}


def test_load_archive_reports_a_body_model_error(tmp_path):
    old = evolve.Archive(terrains="flat")
    old.__dict__.pop("body_model")
    path = tmp_path / "old.pkl"
    with open(path, "wb") as f:
        pickle.dump(old, f)
    with pytest.raises(SystemExit, match="Train a new archive"):
        evolve.load_archive(path)


def test_load_archive_keeps_unrelated_value_errors(tmp_path, monkeypatch):
    path = tmp_path / "broken.pkl"
    path.write_bytes(b"")

    def broken(f):
        raise ValueError("broken record")

    monkeypatch.setattr(evolve.pickle, "load", broken)
    with pytest.raises(ValueError, match="broken record"):
        evolve.load_archive(path)
