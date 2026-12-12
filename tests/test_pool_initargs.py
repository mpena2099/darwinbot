"""Worker pools outside evolve.run keep the archive's settings (#151):
pool_initargs is the full _init_worker tuple evolve.run passes, so a spawned
worker does not reset the rules, clip mode, face fix or plastic range."""

import multiprocessing

from darwinbot import controller as co
from darwinbot import evolve, morphology as mo, randomize, rules


def _worker_state():
    return (rules.active("worse_turn"), co.CLIP_MODE, mo._face_fix,
            randomize.PLASTIC_RANGE)


def test_spawned_pool_sees_the_archive_settings():
    a = evolve.Archive(terrains="flat", rules=("worse_turn",),
                       search={"clip_mode": "headroom", "face_fix": True,
                               "plastic_range": (0.2, 0.4)})
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(1, evolve._init_worker, evolve.pool_initargs(a)) as pool:
        assert pool.apply(_worker_state) == (True, "headroom", True, (0.2, 0.4))
