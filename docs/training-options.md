# Training options

`python experiments/train.py --help` lists every flag. This page says what each
one does, its default, and, where a short experiment has run, how it went. A
plain run needs no option at all.

Status labels:

- **default**: the setting a plain run uses.
- **recommended**: worth using on a normal run.
- **experimental (no verdict yet)**: tested a little or not at all, not yet
  decided; the evidence says how far it got.

An option that is tested and does not beat the default leaves the code (see
[Removed in v0.5.0](#removed-in-v050)).

Options not listed with a status are ordinary run settings, or were never put
through an experiment.

## What to use

A default run needs no option:

```bash
python experiments/train.py
```

The usual longer run on flat, rough, steps and rubble, with more batches and
workers:

```bash
python experiments/train.py --terrains terrain --batches 60 --workers 8
```

Then pick robots by eye and take them to a printed kit:

```bash
python experiments/browse.py --archive checkpoints/archive.pkl --out browse
python experiments/showcase.py --archive checkpoints/archive.pkl --types <types> --out showcase
```

## Run basics

- **`--out DIR`** (default `checkpoints`): where the archive and plots are
  written.
- **`--init N`** (default 24): how many random bodies start the archive.
- **`--batches N`** (default 30): how many outer-loop batches to run.
- **`--batch-size N`** (default 16): children per batch.
- **`--budget-init N`** (default 400): CMA-ES evaluations for a new body whose
  controller is random.
- **`--budget-child N`** (default 120): CMA-ES evaluations for a child that
  inherits a controller.
- **`--workers N`** (default: every CPU but one, set by the GPU backends):
  processes used to evaluate bodies.
- **`--seed N`** (default: a new seed every run): random seed, printed in the log
  so a run can be repeated.
- **`--seconds S`** (default 8.0, ignored on `--resume`): simulated seconds per
  episode.
- **`--deterministic`** (off): take each batch's results in submission order so
  the same seed and worker count repeat a run exactly; a little slower.
- **`--resume PATH`**: continue an existing archive. The task, payload, terrains
  and stored options come from it.

## Terrains, tasks and presets

- **`--terrains SPEC`** (default `flat`): a preset (`flat`, `terrain`, `near`, `all`) or
  a comma list of environment names, with `key=value` measures after a colon
  (see [Environments and presets](environments.md)).
- **`--task NAME`** (default `steer`, ignored on `--resume`): `steer`, `forward`
  or `turn` (see [Fitness and tasks](fitness-tasks.md)).
- **`--payload KG`** (default 0.0, ignored on `--resume`): extra mass carried on
  the torso.
- **`--preset NAME`** (none): one or more ready tasks (`steer`, `forward`, `turn`,
  `step`, `payload`) run in sequence, each in `checkpoints/<preset>`. Running the
  same command again resumes each preset.

## Score rules

- **`--rules A,B`** (none): switch on optional score rules, stored in the
  archive. A resume must repeat the archive's rules or give none. Each rule is
  off by default and worth a short run of its own before a long run. Combining
  several at once was tested and rejected: it collapsed the robots that move.

| Rule | Effect | Status |
|---|---|---|
| `worse_turn` | steer: the worse of the two turns counts, not their mean. | **experimental (no verdict yet)**. Evidence: cut flat-ground cells by 17%; turning was never measured. |
| `turn_forward` | steer: a turn earns credit only if the torso moved forward. | **experimental (no verdict yet)**. Evidence: passed its flat-ground gate (95 cells against 103); a long run then shipped with no rules. |
| `tilt` | subtract a penalty for the mean torso tilt from every episode. | **experimental (no verdict yet)**. Evidence: never tested alone. |
| `slip` | subtract a penalty for feet sliding while in contact. | **experimental (no verdict yet)**. Evidence: never tested alone. |
| `servo_ground` | subtract a penalty for the share of ticks a servo housing touches the ground. | **experimental (no verdict yet)**. Evidence: never tested alone. |
| `body_ground` | subtract a penalty for the share of ticks the torso touches the ground. | **experimental (no verdict yet)**. Evidence: cut flat-ground cells by 12% and looked bad by eye on terrain; the flat arms were never judged. |
| `energy_abs` | subtract the servo energy against a fixed 1 kg, so dead weight costs. | **experimental (no verdict yet)**. Evidence: passed its flat-ground gate (108 cells against 103); the energy arm was never run. |
| `electric` | charge the electrical energy of the servos in place of their mechanical work, so holding a load costs too. | **experimental (no verdict yet)**. Evidence: on the 60 best robots of an MG996R archive the electrical energy is 6 to 18 times the mechanical work, and ranks them differently. |
| `basal` | keep `1 - f` of a positive score once per evaluation, as a living body's idle cost. | **experimental (no verdict yet).** Evidence: best of six by eye on flat ground; the terrain version was clean but weak; the planned long run never ran. |
| `fall_zero` | an episode that ends in a fall earns no progress credit. | **experimental (no verdict yet)**. Evidence: queued, no result yet. |

## Speed and scoring shape

- **`--turn-scale M/RAD`** (default 0.2): metres of forward travel per radian of
  asked-for turn. **experimental (no verdict yet).** Evidence:
  never tested.
- **`--turn-in-place`** (off): let a pivot earn turn credit, capped by the
  straight walk. **experimental (no verdict yet).** Evidence:
  never tested.
- **`--turn-tight W`** (default 0, off): a tight-turn bonus, growing as a turn's
  radius falls below 0.5 m. **experimental (no verdict yet).**
  Evidence: rescoring gained 60% and 41%, with body types -25% and +10%.
- **`--turn-cap-deg DEG`** (default 90): most turn credited in one episode.
  **experimental (no verdict yet).** Evidence: never tested.
- **`--basal-mode MODE`** (default `relative`): the only mode; with the `basal`
  rule on, a positive score keeps `1 - f` of it. **experimental (no verdict yet).** Evidence: as for `basal`.
- **`--basal-servo-share SHARE`** (default 0.04): score fraction charged per
  servo by the relative mode. **experimental (no verdict yet).**
- **`--basal-part-share SHARE`** (default 0.02): score fraction charged per
  passive part by the relative mode. **experimental (no verdict yet).**

## Search options

- **`--inner-strategy MODE`** (default `default`): `default` is plain CMA-ES;
  `diagonal` uses a diagonal covariance; `focused` takes wider initial steps
  where the body changed; `diagonal+focused` does both.
  **`diagonal+focused` is experimental (no verdict yet).** Evidence: 2.2 to 3
  times faster per batch (137 cells against 134) and used in a long run.
- **`--variant-mode MODE`** (default `all`): `all` scores every candidate on the
  whole variant set; `first` uses one variant in the loop and one full re-score
  at the end. **`first` is experimental (no verdict yet).** Evidence: as for
  `diagonal+focused`.
- **`--protect-new FACTOR`** (default 1.0, off): more inner-loop budget for a
  child whose body changed a lot. **experimental (no verdict yet).** Evidence:
  only failed inside a combined arm.
- **`--plastic-range LO,HI`** (off): randomised variants draw the hard-plastic
  friction factor uniformly in `[LO, HI]` instead of the nominal value; needs
  `--variants` above 0. **experimental (no verdict yet).** Evidence: never
  tested.
- **`--mirror-p P`** (default 0.0, off): share of mutations that copy the limb
  that changed onto its mirror slot. **experimental (no verdict yet).**
  Evidence: never tested.
- **`--mutation-bias MODE`** (default `default`): `remove` weighs add/remove
  towards smaller bodies. **`remove` is experimental (no verdict yet).**
  Evidence: queued, never run.
- **`--tie-parts EPS`** (default 0.0, off): let a child with fewer body parts
  take an occupied cell when its objective is within `EPS` relative of the
  incumbent's. **experimental (no verdict yet).** Evidence:
  queued, never run.
- **`--screen SHARE`** (default 1.0, off): give every changed child one quick
  score and send only the best `SHARE` to the inner loop; CPU only.
  **experimental (no verdict yet).** Evidence: never tested as an arm.
- **`--face-fix`** (off): mutations never leave a joint or wheel on a top or
  bottom face slot. **experimental (no verdict yet).** Evidence: only failed
  inside a combined arm.
- **`--mirror-ctrl`** (off): a copied or mirrored limb starts with the source
  limb's controller genes, half a cycle later, steering sign swapped for a
  mirror. **experimental (no verdict yet).** Evidence: only failed inside a
  combined arm.
- **`--reeval N`** (default 0, off): every N batches, score the best 20 elites
  again on fresh terrain seeds and keep the mean. **experimental (not yet
  tested).** Evidence: only failed inside a combined arm.
- **`--axes SET`** (default `default`, new archives only): archive descriptors.
  `default` has five axes; `r1` has the four release-1 descriptors in 500 cells.
  **`r1` is experimental (no verdict yet)** (evidence: better in 1 of 2 seeds).
- **`--ablate NAME`** (none, repeatable, CPU only): switch off one realism rule
  to see what it costs the robots: `ranges`, `friction`, `assembly`, `forward`,
  `feedback`. **`feedback` is experimental (no verdict yet).** Evidence:
  without load feedback the robots that move and cross kept 94 to 96% of the
  default's count and the body types held, but the summed QD score fell. The others have no status.

## Hardware, body and plugins

- **`--body A,B`** (none): limits on the bodies evolution may build:
  `no-wheels`, `no-passive`, `no-segments`, `live-servos`, `max-servos=N`,
  `legs=A..B`, `max-size=MM`, `bed=MM` (see
  [Constraining the body](your-robot.md)). **`no-segments` is experimental (not
  yet tested).** Evidence: did better than the default in both seeds. The other
  tokens have no status.
- **`--profile PATH`** (default: the built-in STS3215 12 V kit): a hardware
  profile YAML (see [Hardware profiles](hardware-profiles.md)).
- **`--plugin FILE.py`** (none): load external tasks and terrains (see
  [Plugins](plugins.md)); stored in the archive.

## Simulation and device

- **`--device DEVICE`** (default `cpu`): `cpu` for the normal simulator, `gpu`
  for MJX, `warp` for MuJoCo Warp on an NVIDIA GPU, or `auto` to benchmark this
  machine once and pick the fastest.
- **`--popsize N`** (default 64 on the GPU): CMA-ES population.
- **`--variants N`** (default 2 on CPU and Warp, 0 on GPU, ignored on
  `--resume`): randomised models per terrain for every evaluation. Costs about N
  times more per evaluation.

A changed option is stored in the archive (`Archive.search`, `Archive.score`,
`Archive.body` or `Archive.axes`, as the flag says), and `--resume` reads it
back. A resume reports a search option that differs from the stored one. `--plastic-range` and `--variant-mode` change the score, so a resume keeps the archive's value and refuses another one.

## Removed in v0.5.0

These options were tested, did not beat the default and left the code. An
archive trained with one of them stops on load with a message naming it; train a
new archive instead. Published showcases are snapshots and still play.

| Option | Why it left |
|---|---|
| rules `walk` and `torso` | they cut the robots that move and cross |
| absolute `--basal-mode` | it stopped movement on rough terrain |
| `--basal-scale SCALE` | it only scaled the removed absolute mode; the relative mode is unchanged |
| `--dns K` | it cut the number of body types by 13% |
| `--parent-selection novelty-rank` and `uniform` | no consistent gain over novelty |
| `--novel-class FACTOR` | better in 1 of 6 seeds, 8% worse on average |
| `--stand-start N` | no effect |
| `--axes body` and `--axes c300` | unstable, or no consistent gain |
| `--clip-mode headroom` | no consistent gain; a control file that names it is refused, so export the robot again |
