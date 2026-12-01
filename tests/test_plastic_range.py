"""--plastic-range: the hard-plastic geoms get their own friction factor per variant."""

import dataclasses

import mujoco
import numpy as np
import pytest

from darwinbot import builder, evolve, randomize
from darwinbot import morphology as mo
from darwinbot.sim import Episode
from darwinbot.terrain import flat


def _foot_body(seed_start=0):
    """A buildable random body with at least one foot, found by seed."""
    for seed in range(seed_start, seed_start + 400):
        morph = mo.decode(mo.random_morphology(np.random.default_rng(seed)))
        if any(n.kind == "foot" for n in morph.nodes.values()):
            ep = Episode(morph, flat(), seconds=0.2)
            if ep.buildable:
                return ep
    raise AssertionError("no buildable body with a foot in 400 seeds")


@pytest.fixture(scope="module")
def episode():
    return _foot_body()


def test_nominal_plastic_range_draws_nothing_extra(episode):
    mask = episode.plastic_geoms
    assert mask.any()
    r1 = np.random.default_rng(3)
    with_mask = randomize.perturb(episode.model, r1, randomize.DEFAULT, mask)
    r2 = np.random.default_rng(3)
    without = randomize.perturb(episode.model, r2, randomize.DEFAULT)
    assert np.array_equal(with_mask.model.geom_friction, without.model.geom_friction)
    assert with_mask.latency == without.latency
    assert r1.random() == r2.random()          # no draw was taken from the generator


def test_plastic_mask_selects_the_torso_and_not_feet_or_ground(episode):
    model, mask = episode.model, episode.plastic_geoms
    assert mask[model.geom_contype == 4].all()          # torso volume
    assert (model.geom_contype == 4).any()
    assert not mask[model.geom_bodyid == 0].any()        # ground
    assert not mask[model.geom_priority == 0].any()      # TPU feet and wheels
    feet = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            for g in range(model.ngeom)]
    foot_geoms = [g for g, name in enumerate(feet) if "foot" in name]
    for g in foot_geoms:
        assert not mask[g]


def test_plastic_range_scales_only_the_plastic_geoms(episode):
    mask = episode.plastic_geoms
    base = randomize.perturb(episode.model, np.random.default_rng(7),
                             randomize.DEFAULT).model.geom_friction[:, 0]
    r = dataclasses.replace(randomize.DEFAULT, plastic=(2, 2))
    scaled = randomize.perturb(episode.model, np.random.default_rng(7), r,
                               mask).model.geom_friction[:, 0]
    assert np.array_equal(scaled[mask], 2 * base[mask])
    assert np.array_equal(scaled[~mask], base[~mask])


def test_active_ranges_turns_absolute_factors_into_scales():
    try:
        randomize.set_plastic_range((0.3, 0.7))
        pf = builder.PLASTIC_FACTOR
        assert randomize.active_ranges().plastic == pytest.approx((0.3 / pf, 0.7 / pf))
    finally:
        randomize.set_plastic_range(None)
    assert randomize.active_ranges() is randomize.DEFAULT


def test_plastic_range_needs_variants(tmp_path):
    with pytest.raises(ValueError, match="plastic-range"):
        evolve.run(plastic_range=(0.3, 0.7), variants=0, out_dir=str(tmp_path / "p"))
