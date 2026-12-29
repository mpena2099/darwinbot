# Results

This page says what the project has achieved and how it was measured. The
numbers come from the run behind the v0.4.0 release (STS3215 servos) and from
the MG996R runs behind v0.5.0. Older robots are in the
showcase-1 to showcase-3 releases and still play (see "Playing the robots").

## How it is measured

- Every episode is 8 s of simulated time. A robot is judged on how far it
  progresses in the second half of the episode, and a fall before half-way
  scores no progress.
- The task is `steer`. Each evaluation runs four episodes: straight, left,
  right and half speed. The score is 0.4 for going straight, 0.4 for turning
  (the mean of left and right) and 0.2 for half speed.
- The archive is a CVT archive of 800 cells over five axes: duty, torso
  height, servo count, number of legs and cost of transport.
- A robot passes `experiments/validate.py` when, on every trained terrain and
  for every command, its mean loss under varied physics is below 30%, its 5th
  percentile loss is below 60%, at most 10% of the variants fall, and with
  nominal physics it still goes 0.1 m straight and turns 0.3 rad. It also
  fails when its body touches the ground more than half the time
  (`--max-body`, 0.5 by default). `--unseen` adds terrains the archive was not
  trained on.
- A robot passes `tools/check_assembly.py` when no printed part or servo
  body clashes with another and every horn hole lines up.
- Bodies that break a printing rule or overlap at spawn are not simulated.

## The v0.4.0 run

The goal of this release was robots that cross rough ground and are fun to
watch. Dragging the body is accepted when the robot still crosses.

The run trained 21 islands from 2026-12-05 to 2026-12-10, all on the `steer`
preset (flat, rough, steps and rubble), with wheels allowed and body model
28, each island on its own seed.
`experiments/merge_archives.py` merged them into one archive, keeping the
best elite of each cell:

| Cells filled | Body types | With wheels | Robots that move | Robots that cross |
|---|---|---|---|---|
| 246 of 800 | 92 | 100 | 98 | 64 |

A robot moves when its score under the release rules is above 0.1, and
crosses when it gets over rough ground, steps, rubble and ledges with its
straight command. By gait, 141 elites are `belly`, 42 `roll`, 36 `trot`, 20
`walk` and 7 `crawl`.

![The four v0.4.0 robots](img/robots.png)

![The four v0.4.0 robots moving, one per ground](img/gait.gif)

### The four robots

Picked by eye from the robots that cross and turn both ways, using
`experiments/browse.py`. Each went through `experiments/prune.py`, which cut
the parts it does not need. The longer controller search
(`experiments/polish.py`) and a harder prune were also tried; neither gave a
better robot, so the published versions are pruned only.

| Robot | Servos | Wheels | Feet | Fitness | Validation | Body on the ground |
|---|---|---|---|---|---|---|
| `6servos-low-belly-430` | 6 | 2 | 0 | 0.85 | FAIL (body) | 64% |
| `7servos-low-belly-79` | 7 | 1 | 0 | 0.35 | FAIL (body) | 84% |
| `12servos-low-roll-488` | 12 | 4 | 1 | 0.34 | PASS | 3% |
| `12servos-low-trot-415` | 12 | 0 | 0 | 0.37 | PASS | 7% |

The two crawlers fail validation only because they drag their body; on
every terrain and command they keep their distance under varied physics.
They are in the release because they cross every ground and turn both ways,
which is what this release asked for. None of the four has a printed part
that clashes with another.

![Printable parts of 12servos-low-trot-415](img/parts.png)

### Turning

All four turn both ways on every trained terrain. The 5th percentile turn on
rough ground, in radians over the scored half of the episode:

| Robot | Left | Right | Straight on rough (m) |
|---|---|---|---|
| `6servos-low-belly-430` | 1.12 | 1.31 | 2.07 |
| `7servos-low-belly-79` | 1.27 | 0.91 | 0.70 |
| `12servos-low-roll-488` | 1.38 | 1.13 | 1.06 |
| `12servos-low-trot-415` | 1.27 | 1.23 | 0.80 |

Turning both ways is rarer than it looks: of the legged robots tested while
picking, few turned well to both sides, and earlier showcases had robots that
did not turn right at all.

## The MG996R robots (v0.5.0)

These four were evolved for the [MG996R kit](hardware-profiles.md#the-mg996r-kit):
cheap PWM hobby servos at 6 V, with load feedback off because the servo reports
nothing. They are a separate set, not a replacement: an archive trained on one
kit says nothing about the other.

![The four MG996R robots moving, one per ground](img/gait-mg996r.gif)

They come from two runs on the same terrains: one with every module allowed
(`7servos-low-roll-103`, `12servos-low-trot-104`) and one with `--body
no-wheels` (`8servos-low-walk-209`, `12servos-low-trot-132`), which was added
because the best robots of the first run had wheels. The three legged robots
then went through a longer controller search (`experiments/polish.py`), since
few legged robots turned well to both sides without it. The wheeled one is as
evolved.

| Robot | Servos | Wheels | Legs | Straight on rough (m) | Turn left / right on rough (rad) | Body on the ground |
|---|---|---|---|---|---|---|
| `7servos-low-roll-103` | 7 | 2 | 1 | 0.59 | 1.71 / 2.54 | 1% |
| `8servos-low-walk-209` | 8 | 0 | 4 | 0.74 | 0.53 / 0.65 | 10% |
| `12servos-low-trot-132` | 12 | 0 | 6 | 0.75 | 1.54 / 1.40 | 23% |
| `12servos-low-trot-104` | 12 | 0 | 6 | 0.69 | 0.90 / 0.87 | 3% |

All four pass `validate.py --n 100`, and none has a printed part that clashes
with another. The straight column is the mean over 100 physics variants and the
turns are the 5th percentile. Fitness is left out: the robots were scored under
different rules, so the values do not compare.

That pass says less than it seems to. An episode lasts 8 s and the first obstacle
stands 0.6 m from the start, while these robots cover 0.46 to 0.65 m in that
time: none of them touches the rubble, and most turns end before the bumps or
the steps begin. Runs of 40 s on the straight command show what they do when they
get there (distance forward, one run each with nominal physics):

| Robot | Flat | Rough | Steps | Rubble |
|---|---|---|---|---|
| `7servos-low-roll-103` | 2.8 m | 0.8 m, veers off | 0.5 m, stopped by the first step | 1.0 m |
| `8servos-low-walk-209` | 2.9 m | 2.7 m | 1.3 m | 2.3 m |
| `12servos-low-trot-132` | 3.0 m | 3.4 m | 1.6 m | 2.7 m |
| `12servos-low-trot-104` | 3.0 m | 2.5 m | 2.0 m | 2.4 m |

### What the MG996R costs

- **Torque**: 1.08 N m at stall, about a third of the STS3215. The robots are
  slower.
- **Current**: the simulated gaits draw 8 to 12 A on average, with 1 s peaks of
  10 to 16 A, all through a 6 V regulator. That is 11 to 16 minutes on a
  2200 mAh pack.
- **No feedback**: the servo reports no position, load or speed, so the gait
  runs open loop and the firmware cannot tell a stalled servo.
- **Unconfirmed measures**: case, horn and screw pattern come from the datasheet
  and the servo's size class, and the cradle needs a printed pivot at the back.
  Do not print one of these robots until a real servo has been measured.

| Robot | Mean current | 1 s peak | Printed parts |
|---|---|---|---|
| `7servos-low-roll-103` | 10.7 A | 11.5 A | 17 |
| `8servos-low-walk-209` | 8.3 A | 9.7 A | 23 |
| `12servos-low-trot-132` | 12.5 A | 15.7 A | 38 |
| `12servos-low-trot-104` | 10.8 A | 12.2 A | 38 |

## Playing the robots

The [v0.4.0 release](https://github.com/mpena2099/darwinbot/releases/tag/v0.4.0)
carries a snapshot of the four gaits, which any later version of the code can
play, the merged archive of the run and a print package for each robot.

```bash
curl -LO https://github.com/mpena2099/darwinbot/releases/download/v0.4.0/showcase.snap.pkl
python experiments/replay.py --snapshot showcase.snap.pkl --list
python experiments/replay.py --snapshot showcase.snap.pkl --type 12servos-low-trot-415 --speed 0.5
```

The [v0.5.0 release](https://github.com/mpena2099/darwinbot/releases/tag/v0.5.0)
carries the same for the MG996R robots, with print packages corrected in the
[v0.5.1 release](https://github.com/mpena2099/darwinbot/releases/tag/v0.5.1):

```bash
curl -LO https://github.com/mpena2099/darwinbot/releases/download/v0.5.0/mg996r.snap.pkl
python experiments/replay.py --snapshot mg996r.snap.pkl --type 12servos-low-trot-132
```

Older robots play from their own snapshots, which need no migration. The
showcase-2 robots trained on four separate settings (body model 23); the
printable packages of those with an elbow are in the
[showcase-3 release](https://github.com/mpena2099/darwinbot/releases/tag/showcase-3),
which adds the elbow fin. The showcase-1 robots use body model 20.

```bash
curl -LO https://github.com/mpena2099/darwinbot/releases/download/showcase-2/showcase.snap.pkl
python experiments/replay.py --snapshot showcase.snap.pkl --list
```

To export one of them, or to train on its archive, bring the archive up to
the current body model first. `experiments/migrate_archive.py` simulates
every robot again under the current rules, searches each controller again
and drops bodies that are no longer buildable
([resuming after a code change](long-runs.md#resuming-after-a-code-change)).

## Training it yourself

Run the `steer` preset (the `steer` task on the full terrain set; plain
`train.py` trains on flat ground only) as islands, then take the chosen
robots through
[the showcase steps](long-runs.md#from-an-archive-to-a-showcase):

```bash
python tools/kaggle/islands.py --user <you> --code-dataset <you>/darwinbot-code \
    --islands 5 --rounds 4 --batches-per-round 8 --train-args "--preset steer"
# or on one machine (much slower):
python experiments/train.py --preset steer --batches 200 --workers 8
```

`tools/kaggle/islands.py` takes the terrains and body options of each
island, so islands can also train on different ground or with different
parts; only islands with the same settings merge. A different seed gives
different robots.

## What the archive looks like

![MAP-Elites archive](img/archive_map.png)

![Training progress](img/progress.png)

The map shows the merged archive of the v0.4.0 run, coloured by fitness. The
progress plot follows the best fitness and the number of filled cells over
the batches of one of its islands. `python tools/make_readme_figures.py
--only map,progress` regenerates just those figures from an archive.

## What counts as success

| Level | What it means | Reached? |
|-------|---------------|----------|
| **Minimum** | Diverse robots that walk or roll in simulation, built only from real parts | Yes |
| **Good** | An elite that passes `validate.py` (keeps most of its distance on randomised physics) and exports a coherent kit | Yes |
| **Built** | A printed and assembled robot that walks with its evolved gait | No, it needs the hardware |
| **Moonshot** | A robot that neither an experienced person nor an AI model could have designed by hand, in its shape and in the way it moves ([the design challenge](roadmap.md#next)) | No |

The first three levels are about the pipeline being correct end to end, from
genome to parts list. The last one is what the pipeline is for.

## Designed or evolved?

| | Designed | Evolved |
|---|---|---|
| **For** | Quick to get, predictable, easy to understand and repair, uses what engineering already knows | Can reach shapes and gaits nobody would think of, tunes body and movement together, gives many different robots at once |
| **Against** | Limited by the experience of whoever designs it, tends to repeat known shapes such as the car or the four-legged dog | Costs a lot of computing time, can settle on average solutions, exploits flaws of the simulator, hard to explain |

For now, design wins. In a first small test, limited to 4 servos, a simple
four-wheeled car designed by an AI model scored better than each of the four
evolved robots picked for the comparison. All of them had the same servos,
terrains and controller search time, over five seeds, and were scored again on
ten new terrains. The task, moving forward and turning, is one where a car is
hard to beat.

It is an early result: the run the evolved robots came from has since been
extended. The test will be repeated with the robots picked at its end, and the numbers published
whichever side wins. [The design challenge](roadmap.md#next) says what an evolved
robot must do to win.

## Known limitations

- Most robots drag their body. 141 of the 246 elites are `belly`, and the best robots of the archive have wheels and drag. Score rules that charge for body contact (`walk`, `torso`, `body_ground`) were tried and cost too many robots that move, so they stay off by default.
- The firmware is written but not yet run: `firmware/core/` holds the controller math in portable C++ with a test that matches the Python controller tick by tick (`tests/test_firmware_parity.py`), and `firmware/esp32/` puts it on the robot (servo bus, load reading, web page, micro-ROS). No robot exists yet, so neither has touched hardware.
- Nothing has been built yet. Every number on this page comes from
  simulation, and the servo measures come from a STEP model, not from a
  caliper.
- Slow robots are trained and validated mostly on flat ground: obstacles start
  0.6 m from the spawn, and a robot that covers less than that in 8 s never meets
  them. This affects most of the MG996R robots and some of the v0.4.0 ones.
- The energy in the score is mechanical work. Holding a load without moving costs
  a real servo current but costs the score nothing, so the estimated electrical
  energy of the MG996R robots is 11 to 17 times the scored one.
- The only feedback is the servo load, and the MG996R kit has none. The controller turns when commanded
  but never sees the world, so tasks that need reacting (finding a doorway,
  avoiding a wall) are out of scope.
- A body whose parts overlap at spawn or sink more than 29 mm into the part
  they are mounted on, whose parts exceed the print bed or whose links bend
  beyond 25 MPa under the servo stall torque is not buildable and scores
  `UNSTABLE_SCORE` without being simulated (common among random trees).
- Spring stiffness comes from a TPU modulus that is not verified, and the
  printability stress check is a cantilever estimate, not a finite-element
  analysis.
- Archives trained on different ground or with different parts cannot be
  merged, so a robot is only the best of its own setting.
