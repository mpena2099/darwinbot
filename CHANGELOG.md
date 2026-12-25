# Changelog

All notable changes to DarwinBot. Each release page on GitHub carries the archives, snapshots and export packages.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow [Semantic Versioning](https://semver.org/): a release with new robots or features raises the minor number (`v0.4.0`), a release with only fixes raises the patch number (`v0.4.1`). Version 1.0.0 waits for a robot built and walking. The first three releases were tagged `showcase-1` to `showcase-3`.

## [Unreleased]

### Added

- `gap` for every environment with an obstacle (`--terrains "steps:gap=0.05"`) starts each robot that far from the first one, whatever its size: without it slow robots meet the obstacles late or not at all. Off by default: trained with a 5 cm gap on every obstacle, robots crossed fewer obstacles than on the `terrain` preset (four pairs of runs) (#178, #PRNUM).
- Score rule `electric` (`--rules electric`): charges the electrical energy of the servos in place of their mechanical work, so holding a load is no longer free; new metric `Metrics.load`. Experimental, off by default (#179).
- A servo profile may set its own physics variations (`ranges`), with a new one, `supply`, that weakens all the servos at once. The MG996R kit uses it: new archives of that kit train (with `--variants`) and validate under wider variations, estimates until a servo is measured. Existing archives keep the old ones, and `merge_archives.py` refuses to mix the two (#180).
- An export also writes every printed part as a STEP file (`step/`), an exact solid that CAD programs open and edit (#181).
- `tools/part_stress.py`: stress of the printed parts on their real shape, with gmsh and CalculiX (#181).
- Bolted links: a link too long for the print bed is printed in two parts joined by two straps and four M3 screws, in the simulation and in the export, so the bed no longer limits how far a limb reaches; evolution no longer shortens such links (#183).

### Fixed

- The plate of a link met its fork and the cradle at its tip at a square corner, where printed PLA cracks first: it now widens into both. At stall torque the peak there falls from 80 to 35 MPa (#185).
- The printed servo cradles had no caps, in every export so far, so the M2 screws held nothing. A cradle now has one real cap, away from the main horn, with four countersunk M2 screws and an opening that lets the 20 mm horn through; the servo slides in from the other side. The simulation carries the new cradle mass (#184).
- The cradle of a roll servo at the tip of a link was printed apart from the link: the plate now ends on a flange behind the cradle's cap (#184).
- Printed links came apart, in every export so far: the spigot that holds a sphere or pad foot was not joined to its link, and a plain link on the side of another one had no bar to join it, though the simulation draws one. Both are now one solid, and the leftover end of the plate around a foot is gone (#183).
- The U fork of a pitch or yaw link broke under the stall torque of the STS3215: its bridge is now as wide as its arms. The simulation gives the fork its mass, which it left out. `BODY_MODEL` 29: migrate older archives, and do not print a robot exported before this (#182).
- `--device gpu` (MJX) exhausted the memory of the machine with jaxlib 0.6.2, the last one for Python 3.10: one compiler pass never finished on the episode loop. `sim_gpu.py` turns that pass off, and an episode compiles and runs in about 4 GB (#179).
- MJX evaluated every pair of the robot's parts, thousands of them, at every step. It now keeps the 128 nearest pairs and contacts of each type (#179).

## [0.5.1] - 2026-12-22

Fixes from a review of the whole project after v0.5.0: how robots are judged, what an archive keeps, the MG996R assembly guide and the PWM firmware. No new robots, and a training run gives the same results. The packages of the four MG996R robots attached here replace those of v0.5.0: same parts and controller, corrected guide and bill of materials.

### Fixed

- `prune.py` judged a cut by the best score of its own controller search against an unsearched score of the uncut body, on different physics variants, which favoured cutting. Both are now scored on a second draw that no search has seen, and the limit stays fixed at the uncut body's score (#174).
- `validate.py`, `strip_test.py`, `prune.py` and `rescore_archive.py` use the archive's `--plastic-range`, as training does (#174).
- `validate.py`: a gain on one ground no longer pays for a loss on another in the mean loss (#174).
- A resume without `--plastic-range` or `--variant-mode` keeps the archive's value, and another value is refused, because it changes the score; `merge` refuses islands that differ in them and keeps the `--reeval` records of every island. Polished and pruned archives keep their search options (#174).
- Saved archives no longer carry leftover process memory (such as local paths) in their empty cells (#174).
- Export with the MG996R kit: `bom.md` and `assembly.md` state the current the 6 V supply must carry and how to split it (they asked for a single regulator of 8 A), explain `zero` as the trim of each joint (they said it was not used), and warn that the kit's measures are not from a real servo (#175).
- Firmware, PWM kit: the joints get their first pulse one at a time instead of all at once, move at limited speed when the gait starts or restarts, and start at their `zero` trim; a PCA9685 reset by a voltage dip is configured again; new serial command `off` cuts the pulses. Untested on hardware (#176).
- Firmware, STS3215 bus: the battery cut-off needs three low readings in a row, so a short dip no longer drops the robot (#176).

## [0.5.0] - 2026-12-22

Release 5: a cheap hardware kit built on MG996R hobby servos, and four robots evolved for it, one with wheels and three with legs only. Simulation only: the kit's measures come from the datasheet, so do not print one of these robots until a real servo has been measured. The v0.4.0 robots on STS3215 servos stay the main showcase. The snapshot (`mg996r.snap.pkl`), the four robots as an archive (`v0.5.0-robots.pkl`), the archives of the two runs (`v0.5.0-archive.pkl` and `v0.5.0-archive-no-wheels.pkl`) and a print package for each robot are attached to the release.

| Robot | Servos | Body | Validation |
|---|---|---|---|
| `7servos-low-roll-103` | 7 | two wheels on legs and one leg | PASS |
| `8servos-low-walk-209` | 8 | four legs | PASS |
| `12servos-low-trot-132` | 12 | six legs | PASS |
| `12servos-low-trot-104` | 12 | six legs | PASS |

All four turn both ways on every trained ground. Numbers and limits: [Results](https://mpena2099.github.io/darwinbot/results/#the-mg996r-robots-v050).

### Added

- `--ablate feedback`: trains with the load feedback off, as on a servo that reports nothing back (#128).
- MG996R kit (`profiles/kits/mg996r.yaml`): MG996R hobby servos at 6 V on the joints, their continuous-rotation version on the wheels, a 2S pack and an ESP32 with a PCA9685 PWM driver. Optional servo keys `load_feedback`, `travel`, `wheel_speed` and `wheel_deadband`, whose defaults keep the STS3215 behaviour (#129).
- Firmware: `driver: pwm` drives the servos through a PCA9685 (joint and wheel pulses, limp on torque off), an MPU-6050 reports roll and pitch in the telemetry, and the control file carries `wheel_speed` and `driver` (#130).
- MG996R profile: case, axis and horn measures from the datasheet, cradle masses from the cradle volume; the case-screw pattern is an estimate (#133).
- `--device gpu` and `--device warp` simulate the coupled oscillators and train again; the Warp coupling parity test passes on a GPU (#132).

### Changed

- Training speed, same results: a body that breaks a printing rule is rejected before any MJCF is built, the spawn buildability check runs once per body instead of once per terrain, and `evolve.run` prints how many children equal their parent (#157).
- Lint step 2, part 1: `raise ... from` inside `except` (B904), unused loop variables renamed (B007); no behaviour change (#139).
- Lint step 2, part 2: every `zip` is `strict=True` (B905), so lists of different lengths raise instead of being cut short; the three pairwise `zip(x, x[1:])` loops keep `strict=False` (#139).
- `showcase.py` no longer polishes by default; `--polish` runs the stage, which pays after a physics change such as a measured servo profile (#165).

### Fixed

- Export with the MG996R kit: the bill of materials, the assembly guide and the power report named the STS3215 on a 3S pack, which would feed 11.1 V to 6 V servos. They now list the MG996R servos (180 degree and continuous rotation), the 2S pack and the 6 V regulator, and `control.json` carries `"driver": "pwm"` with PCA9685 channels from 0 (#172).
- `make_readme_figures.py` and `terrain_sheet.py` draw a grid whose last row is not full again (#172).
- MJX (`--device gpu`): MuJoCo MJX has no cylinder-mesh collision, so the model it compiles drops the robot cylinders' self-collision with the mesh parts (they keep their ground contact); the MJX parity tests run again (part of #138).
- MuJoCo Warp (`--device warp`): a robot whose fall landed on a behaviour sample kept counting every later sample, so its height, tilt, duty and body contact took in the time it lay fallen (part of #138).

### Removed

- Score rules `walk` and `torso`, and the absolute `--basal-mode` (relative only now); an archive that stored one stops on load with a message naming it (C8, #145).
- Search options `--dns`, `--parent-selection`, `--novel-class`, `--stand-start` and `--clip-mode headroom`, and the score option `--basal-scale`, and the archive axes `body` and `c300`; an archive that stored a non-default value stops on load with a message naming it (C8, #145).

## [0.4.2] - 2026-12-12

A fixes release from a whole-project review: clearer errors on bad input, worker pools that keep the archive's settings, and tighter CI permissions. No robot or score change.

### Fixed

- Worker pools outside `evolve.run` now use `evolve.pool_initargs` with `evolve._init_worker`, so `migrate_archive.py`, `validate.py`, `strip_test.py`, `rescore_archive.py` and `polish.py` keep the archive's rules, clip mode, face fix and plastic range (#151).
- `controller.advance_phases` takes the servo torque as an argument, so the Numba cache no longer freezes `SERVO_TORQUE` (#152).
- The `worse_turn` rule's docstring now matches its 0.4/0.4/0.2 score with the half-speed term (#155).
- The tests, firmware and changelog workflows declare `permissions: contents: read` (#156).
- `tools/kaggle/islands.py set_constant` uses a function replacement, so backslash escapes in a value stay escapes instead of becoming real newlines (#149).
- `evolve.run` stops with a clear error after `MAX_SEED_TRIES` seeding batches with no elite, and `body_options.parse` rejects impossible servo, leg, size and bed limits (#150).
- `Archive.stats` returns zeros for an empty archive, `evolve.run` terminates and joins its pool on any exception, `plugins.load` uses `os.path.splitext` for the module name, and `load_archive` only turns body-model and axes errors into "Train a new archive" (#153).
- `control_file` writes with `allow_nan=False` and rejects non-finite numbers, a sign outside {-1, 1}, `min` above `max` and an invalid `couple_to` (#154).

## [0.4.1] - 2026-12-12

A fixes release: the code is linted in CI. No behaviour change.

### Added

- Lint: `ruff check` with the F and E9 rules (`[tool.ruff]` in `pyproject.toml`, `ruff` in the new `dev` extra) and a `lint` job in CI (#137).

### Fixed

- Unused imports and variables found by the linter; no behaviour change (#137).

## [0.4.0] - 2026-12-12

Release 4: four new robots that cross rough ground, steps and rubble and turn both ways, picked by eye from a five-day run of 21 islands (246 cells, 92 body types, body model 28). The snapshot, the four robots as an archive (`v0.4.0-robots.pkl`), the merged archive of the run (`v0.4.0-archive.pkl`) and a print package for each robot are attached to the release.

| Robot | Servos | Gait | Validation |
|---|---|---|---|
| `6servos-low-belly-430` | 6 | belly crawler on two wheels | fails only on body contact (64%) |
| `7servos-low-belly-79` | 7 | belly crawler on one wheel | fails only on body contact (84%) |
| `12servos-low-roll-488` | 12 | wheels on legs | PASS |
| `12servos-low-trot-415` | 12 | trot, no wheels | PASS |

Each robot is pruned (`experiments/prune.py`); the longer controller search (`polish.py`) did not improve any of them and is not used. From this release on, versions follow semver: `v0.4.0` replaces the `showcase-N` tags.

### Added

- Release workflow: a tag `vX.Y.Z` publishes the GitHub release with that version's CHANGELOG section, and fails when the tag and `pyproject.toml` disagree; pull request template; `SECURITY.md`.
- Rule `walk` (opt-in, off by default): a steer episode keeps only `1 - body_ground` of its straight progress and turn credit, so a robot that walks earns it and one that slides on its torso does not (#122).
- Rule `torso` (opt-in, off by default): `Metrics.torso_ground`, the share of ticks the torso volume (plate, electronics, battery) touches the ground; a steer episode keeps `1 - torso_ground` of its credit. Measured on the CPU, the compiled loop and MJX; `--device warp` refuses it (#124).
- `train.py --stand-start N` (off by default): an offset-only CMA-ES pre-search for a random new body, maximising torso height times upright on flat ground before its gait search starts (#122).
- `train.py --plastic-range LO,HI` (off by default, needs `--variants` above 0): each randomised variant draws one friction factor in [LO, HI] for the hard-plastic geoms (#123).
- Terrain `step7`: one 7 cm step, which a robot sliding on its body cannot ride over (#125).
- CI check `changelog`: a pull request that changes `darwinbot/`, `experiments/`, `firmware/` or `tools/` must update this file, unless it carries the `no-changelog` label.
- `experiments/browse.py`: one HTML page per archive to pick robots by eye, with a straight, left and right clip each, filters, a validate summary and the ready `showcase.py` command (#141, #142).

### Changed

- Body contact: a foot or wheel counts as a whole, and passive terminals count as body. BODY_MODEL 27 (#121).
- Duty counts a terminal as touching when any of its geoms touches the ground. BODY_MODEL 28; archives from body model 27 and older are refused, so migrate them with `experiments/migrate_archive.py` (#127).

### Fixed

- `tools/make_site.py` wrote every robot with no geoms, so the gallery replay showed nothing: the geom type is now converted to `int` before the lookup (numpy integers do not match the MuJoCo enum keys) (#146).
- `--stand-start` skips its CMA-ES for a single offset gene, since pycma cannot run in one dimension (#123).
- Kaggle train kernel: it drops the notebook's own session token, so the CLI uses `KAGGLE_API_TOKEN` (#126).

## [showcase-3] - 2026-11-30

showcase-3 is a fixes and tools release. It has no new robots: the showcase stays the robots of showcase-1 and showcase-2, with the showcase-2 elbow packages re-exported.

### Added

- Coupled phase oscillators: each joint's phase is pulled toward its nearest joint ancestor, and limb roots form a ring. Two genes per slot, `COUPLE_K` (0 to 4 rad/s) and `COUPLE_LAG` (#118).
- Coupling starts at 0 in a random controller, so strength 0 is exactly the old controller (#118).
- Elbow fin: a servo on an elbow now has its fin in the simulation and in the printed link; the spawn check refuses a floating elbow (#119).
- `train.py --inner-strategy diagonal+focused --variant-mode first`: about twice the batches in the same time.
- `train.py --deterministic`: batch results are taken in submission order, so the same seed and workers give the same archive.
- `train.py --axes r1` (release-1 descriptors on a 500-cell grid) and `--axes c300` (300 cells). Stored in the archive; new archives only.
- `train.py --mutation-bias remove`, `--tie-parts EPS`, `--novel-class F`: search settings stored in the archive.
- Search options, all off by default and stored in the archive: `--parent-selection novelty-rank`, `--clip-mode headroom`, `--face-fix`, `--mirror-ctrl`, `--reeval N`, `--dns K`, and the body token `live-servos` (rejects joints with under 8 degrees of range).
- Score rules `energy_abs`, `turn_forward`, `fall_zero`, `body_ground` and `basal`, all off by default.
- Rule `basal`: a standing cost per servo and per kg, charged once per evaluation.
- `train.py --basal-scale`, `--basal-mode relative`, `--basal-servo-share`, `--basal-part-share`, `--turn-scale`, `--turn-in-place`, `--turn-cap-deg` and `--turn-tight` tune the score. All are stored in the archive.
- `Behaviour.body_ground` as a seventh field; records without it load with 0.0.
- `firmware/esp32` (PlatformIO): a Wi-Fi web page with a joystick and live telemetry, USB serial commands, and an optional micro-ROS build. Built in CI; not yet tested on hardware.
- `experiments/strip_test.py`: runs a robot across a low-friction strip at several positions and reports how often it stays upright and crosses.
- `experiments/critic.py`: a numeric defect report for chosen robots, to screen them before an eye review. Never a score.
- Stable robot names, `<type>-<uid>`, kept through polish, prune and migrate.
- `snapshot.py` records robots from several archives in one snapshot.

### Changed

- BODY_MODEL goes from 23 to 26. Archives of BODY_MODEL 20 to 25 migrate with `python experiments/migrate_archive.py old.pkl --out new.pkl`, which re-tunes each controller briefly (`--budget`, 60 evaluations by default).
- Robot names change to `<type>-<uid>`; a name from an older archive (`<type>-<cell>`) does not carry over.
- Control file format is 5, with the coupling genes. Older formats still load.
- `--device gpu` and `--device warp` refuse a coupled controller.
- `prune.py` runs its leaf trials in parallel.
- `validate` and `showcase.py` take `--max-body`.
- `showcase.py` validates the polished and the pruned version of each robot and ships the one that passes, and runs polish and prune once per robot, each on a one-robot archive.
- Re-exported packages: `preset-5servos-low-roll`, `nowheels-6servos-low-belly-498`, `flatsteps-10servos-mid-belly` and `flat-10servos-mid-belly` carry the elbow fin. Each keeps the showcase body and passes the assembly check. `flat-3servos-low-roll` has no elbow and is unchanged.

### Fixed

- Elbow fin: a servo on an elbow hung 12 to 20 mm from its link with no part in between, in the simulation and in the printed link (#119). The showcase-2 packages with elbows are re-exported.
- The body on the ground is measured (`body_ground`), so a robot that slides on its body is named `belly`, not `roll`.

## [showcase-2] - 2026-11-17

showcase-2 is the second set of robots published from this project, with the code that trained them. The robots are trained on 8 s episodes with BODY_MODEL 23.

Known issue: the packages of `flat-10servos-mid-belly`, `flatsteps-10servos-mid-belly`, `preset-5servos-low-roll` and `nowheels-6servos-low-belly-498` have a servo on an elbow with no part between it and its link. Use the fixed packages of showcase-3 for those four robots.

### Added

- Driven wheels reach a 100 mm radius, from 60 mm.
- A wheel width gene sets the wheel from 10 to 60 mm.
- The spine holds up to six segments, from two.
- A random body can start a limb as a single wheel on the torso.
- Speed command: two genes per joint, so a robot can be asked to walk slower or faster. The steer task adds a half-speed episode. The firmware core applies it (`set_speed`).
- Five optional score rules behind `--rules`: worse turn, forward turns, tilt, slip and servo on the ground.
- `--body` limits the modules, servos, legs, size and print bed that evolution may build.
- Hardware kits: every hardware number comes from one YAML profile stored in the archive (#55). A kit names one file per component: servo, battery, electronics, material and printer (#58). The electronics board is a kit component (#86).
- `check_kit` checks ranges, units and cross checks of a kit; `train.py --profile` refuses a kit with errors (#62).
- Robots written by hand in YAML, seeded into an archive, with parts locked against mutation (#56).
- Plugins add tasks and terrains from a file named with `--plugin`, stored by name and SHA-256 (#59).
- `export` writes `robot.urdf` with the simulated masses, inertias, joint axes and limits (#64). `export --organic` re-simulates with hollowed links (#65, #66).
- A power estimate from the simulated servo torque is part of the export and validate reports.
- `replay --robot` opens a hand-written robot file with no archive (#61); `replay --watch` reloads it when saved (#84); `replay --list` filters with `--where` (#67).
- `snapshot.py` records archived robots so a later code version can still play them (#53).
- `validate` passes a robot only when it is robust: mean and 5th percentile loss, falls, and every terrain. `--unseen` adds untrained grounds.
- `showcase.py` runs the showcase chain in one command.
- Terrain parameters on the command line, for example `--terrains "steps:rise=0.08:run=0.3,slope:degrees=12"` (#63).
- The progressive stairs example grows risers from 4 to 17 cm on 28 cm treads (#60).
- Golden tests pin MJCF, metrics, behaviour, type name and export hashes for fixed bodies (#82, #85).

### Changed

- BODY_MODEL goes from 20 to 23. An archive from another model is refused with a message that names `migrate_archive.py`.
- `migrate_archive.py` moves an archive across BODY_MODEL versions (#74). Versions 20 to 21 rescale the wheel radius gene; 21 to 22 writes the wheel width gene and the speed genes; 22 to 23 is identity.
- Migration searches each controller again, drops bodies that are no longer buildable, and rebuilds the archive with five axes and 800 cells. A custom kit is kept only with `--profile keep`.
- Servo count is an archive axis again: five CVT axes and 800 cells per archive.
- Episodes default to 8 s in `train.py` and `seed.py`. `--seconds` re-evaluates every elite with a new episode length (#75).
- Progress counts the second half of the episode, so scores change after migration.
- Control file format is 4, with the speed genes and `servo_speed`. Formats 2 and 3 still load.
- Snapshots of showcase-1 robots play unchanged with any later code.
- The per-step episode loop is compiled with Numba and is bit-identical to the Python loop, which stays behind `DARWINBOT_PY_LOOP=1`.
- `make_readme_figures --robot` takes robots from different archives, each on its own terrain (#89).
- Behaviour is a named record of six fields instead of a positional vector (#83).
- `dims.py` is the one home for the printed-part dimensions (#79).

### Fixed

- A run stays alive when one body fails to evaluate (#72).
- A fully blocked joint keeps a 1 mrad limit each way instead of free travel (#73).
- A fall before half-way scores no progress (#77).
- Passive parts use their turned frame for the spawn height, and `mj_setConst` runs after a physics perturbation (#77).
- The speed clip includes the load feedback (#77).
- A blown-up GPU episode reports 0 displacement, yaw and progress (#69).
- Derived archives keep `ablate`, `rules`, `profile`, `locked` and `plugin` (#69).
- A servo is never placed on a torso face by default, and retyping a segment drops its child segment (#69).
- Mutation no longer offers disabled module kinds, and rotation steps wrap around (#78).
- No foot is billed for a free spring tip (#70).
- `polish --workers` starts its worker pool instead of respawning failing workers (#106).

## [showcase-1] - 2026-11-07

The polished and pruned robots of the first showcase: 13 robots, body model 20, the ones in the README figures and the Results page.

### Added

- `showcase.pkl`: the 13 robots as an archive. Replay any of them with `experiments/replay.py --archive showcase.pkl --list`.
- `validate.py`, `export.py` and `tools/render_assembled.py` take the same `--archive`.

[Unreleased]: https://github.com/mpena2099/darwinbot/compare/v0.5.1...HEAD
[0.5.1]: https://github.com/mpena2099/darwinbot/releases/tag/v0.5.1
[0.5.0]: https://github.com/mpena2099/darwinbot/releases/tag/v0.5.0
[0.4.2]: https://github.com/mpena2099/darwinbot/releases/tag/v0.4.2
[0.4.1]: https://github.com/mpena2099/darwinbot/releases/tag/v0.4.1
[0.4.0]: https://github.com/mpena2099/darwinbot/releases/tag/v0.4.0
[showcase-3]: https://github.com/mpena2099/darwinbot/releases/tag/showcase-3
[showcase-2]: https://github.com/mpena2099/darwinbot/releases/tag/showcase-2
[showcase-1]: https://github.com/mpena2099/darwinbot/releases/tag/showcase-1
