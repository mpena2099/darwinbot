## What changes

## Checklist

- [ ] A line under `## [Unreleased]` in `CHANGELOG.md` (Added, Changed, Fixed or Removed, with this PR's number), or the `no-changelog` label for a change with no effect on behaviour
- [ ] `pytest tests -q` passes
- [ ] A change to the score, the search or an archive axis: the gate result is linked (two seeds, the same machine time, QD score not lower; see `AGENTS.md`)
- [ ] A change to the genome or the physics: `BODY_MODEL` raised, with a `MIGRATIONS` entry
- [ ] A change to `sim.py`: mirrored in `fastloop.py`, `sim_gpu.py` and `sim_warp.py`
