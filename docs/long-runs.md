# Long runs, GPU and Kaggle

## Long runs

A run on the `terrain` preset with 3 workers and the default 2 variants takes
roughly 30 to 40 min for the initial batch and 6 to 8 min for each later batch
(8 s episodes, 0.004 s physics step, 120 CMA-ES evaluations per child; see
`--seconds`, `--variants`, `--budget-init` and `--budget-child`). The archive is saved after
every batch; stopping mid-batch loses only that batch. A body whose evaluation raises an error does not stop the run: it is printed with a
short id, counted as `failed` in the batch line, and the run goes on. Only a batch
in which every body fails stops it.

Keep the machine awake
and the process alive when the terminal closes:

```bash
tmux new -s darwin
systemd-inhibit --what=sleep python experiments/train.py --terrains terrain --batches 40 --workers 3
# detach with Ctrl+b d, reattach with: tmux attach -t darwin
```

## GPU (optional)

The inner CMA-ES loop can run on an NVIDIA GPU through MJX. The CPU remains the
default and works without JAX installed.

```bash
pip install -e ".[gpu]"
python experiments/train.py --device gpu --popsize 128
```

`python experiments/benchmark.py --cache FILE` measures this machine and saves
the pick that `train.py --device auto` then reuses.

On the GPU, bodies are optimised one at a time and `--workers` is ignored (one
device, and forking with CUDA does not work). `--popsize` defaults to 64 on the
GPU. A strong NVIDIA GPU is needed to beat the CPU: the GeForce 940MX on this
machine is about 12x slower.

## Training on Kaggle

A long run keeps a laptop busy for a day. Two notebooks in `tools/kaggle/` run
on Kaggle's free sessions instead:

- `train_cpu.ipynb`: trains on a 4-core CPU session of up to 12 hours with the
  browser closed. The archive lands in the notebook output; adding that output
  as an input to the next session resumes the run.
- `benchmark_gpu.ipynb`: measures episodes per second on the CPU and on a free
  GPU (MJX) for the same body and batch sizes from 16 to 1024. A GPU only helps
  when it simulates hundreds of copies at once and every new body costs it a
  compile, so this tells whether it pays off here. The same comparison runs
  locally with `python tools/kaggle/bench_gpu.py`. On a free Kaggle GPU (2x T4)
  MJX ran 0.6 to 1.5 episodes per second at any batch size from 16 to 1024,
  against 13 to 15 on the session's 4 CPU cores, spent 17 to 47 s compiling
  every body, and cannot collide a wheel (cylinder) with a box, which rules out
  wheeled robots on steps and rubble. Training stays on the CPU.
- MuJoCo Warp, the newer GPU backend, does much better on the same free GPU
  (one T4 of the pair): stepping the same models with sine targets at 50 Hz
  (`tools/kaggle/bench_warp.py`, physics only, no CPG on either side), it ran
  2 to 3 times the session's 4 CPU cores with 64 parallel worlds, 7 to 9 times
  with 256, 18 to 20 times with 1024 and 22 to 27 times with 4096, for
  quadruped, hexapod and wheeled bodies on flat ground and on rubble, wheels on
  rocks included. A new body costs under 3 s; the first one compiles for about
  a minute. With the CPG on the GPU too (`darwinbot/sim_warp.py`,
  `bench_warp.py --cpg`, whole 5 s training episodes), the T4 ran 6 to 7 times
  the 4 CPU cores with 64 controllers at once, 18 to 21 times with 256 and 39 to
  49 times with 1024. Training with it (`--device warp`) trained one of the
  showcase islands 2.3 times faster than a CPU island (see Results). The GPU
  computes in float32, so a GPU-trained robot is still validated on the CPU.

Upload a notebook with *Create > New Notebook > File > Import Notebook*. While
the repository is private, add a Kaggle secret `GITHUB_TOKEN` with read access.

Kaggle hands over a session's output only when it ends. To follow a run while
it trains, push `tools/kaggle/train_kernel.py` as a script kernel instead (with
the code uploaded as a private dataset, see its docstring): every 15 minutes it
publishes `train.log` and `archive.pkl` as a new version of a private dataset,
which `kaggle datasets download <user>/darwinbot-progress -p progress` (then unzip)
fetches. It needs an API token: Kaggle secrets reach only runs started from the
website, so for pushed versions the kernel reads it from a private dataset
(`darwinbot-secret`, a `token.txt` with a token made only for this).

## Islands: several sessions at once

Kaggle runs several CPU sessions at the same time, but one MAP-Elites run is
sequential: every batch picks parents from the archive the previous batch
left. Islands get around it. Each session evolves its own archive for a few
batches, then the archives are merged (every cell keeps the best elite of any
island, which works because the cells are the same in every run) and every
island continues from the merged archive. Four islands give about four times
the batches per day, and evolving apart for a while also tends to help
diversity.

```bash
python tools/kaggle/islands.py --user <you> --code-dataset <you>/darwinbot-code \
    --islands 4 --rounds 3 --batches-per-round 8 --train-args "--preset steer"
```

Each round pushes one copy of `train_kernel.py` per island, waits for all of
them, merges their archives into `checkpoints/islands/round<N>.pkl` (and
`archive.pkl`) and uploads the result as the dataset the next round starts
from; `--start <archive.pkl>` starts the first round from an existing archive.
Keep `--batches-per-round` within one 12-hour session (about one batch per
hour on 4 cores with the `steer` task). The machine running the script has to
be online between rounds, since it merges and restarts the islands.

Archives from any runs of the same setup can also be merged by hand:

```bash
python experiments/merge_archives.py run1/archive.pkl run2/archive.pkl --out merged.pkl
```

## Experimental search options

These `train.py` options change the search or the score. All are experimental
and off by default, so a plain run is unchanged. The search options are stored in
`Archive.search` and the score ones in `Archive.score`; `--resume` reads them back.

Search options (`Archive.search`):

- `--parent-selection novelty|novelty-rank|uniform`: how parents are drawn.
  `novelty` (default) draws by novelty. `novelty-rank` multiplies novelty by the
  objective rank, so good robots are drawn more often. `uniform` ignores both.
- `--protect-new FACTOR`: multiplies the inner-loop budget of a child whose body
  changed a lot (a graft, two changed slots, or an added or removed node). Default
  1.0 (off).
- `--novel-class FACTOR`: multiplies the inner-loop budget of a child whose body
  class (legs, wheels, servo band, segments, passive parts) has no elite with
  objective above 0.3 yet. Default 1.0 (off).
- `--mirror-ctrl`: a mutation that copies or mirrors a limb gives its new slots the
  controller genes of the source limb, half a cycle later, with the steering sign
  swapped for a mirror. Off.
- `--face-fix`: mutations never leave a joint or a wheel on a top or bottom face
  slot of the core. Off.
- `--reeval N`: every N batches, the best 20 elites are scored again on fresh
  terrain seeds. Their objective becomes the mean of the stored value and all
  re-scores. Default 0 (off).
- `--dns K`: hybrid Dominated Novelty Search. Parents come from a separate
  population of at most K robots, kept by dominated novelty above a quality floor
  (objective > 0 and straight progress > 0.05 m). The normal archive still takes
  every robot. Default 0 (off).
- `--stand-start N`: before a new body's gait search, a short CMA-ES over its joint
  offsets (amplitudes at 0) maximises torso height times upright on flat ground.
  The N evaluations count toward the body's budget. Off by default; no effect in
  gate r6a.
- `--clip-mode command|headroom`: where the servo speed clip runs. `command`
  (default) clips after the steering and speed commands. `headroom` scales the base
  amplitudes first, so the stronger steering side keeps its proportion. The mode
  is also written to the control file.
- `--axes default|body|r1|c300`: the archive descriptors, for new archives only.
  `default` has five axes. `body` adds the share of ticks the body (any part but the
  feet and wheels) touches the ground. `r1` has the four release-1 descriptors (no servo count, 500 cells).
  `c300` has the five default descriptors in 300 cells. Stored as `Archive.axes`.

Score options (`Archive.score`):

- `--basal-mode relative`: the only mode. A positive score keeps `1 - f` of it,
  where `f` is the servo share times the servo count plus the part share times
  the passive parts, capped at 0.8. The shares are set with
  `--basal-servo-share` (default 0.04) and `--basal-part-share` (default 0.02). It
  has no effect unless the `basal` rule is on (`--rules basal`).
- `--turn-tight W`: a tight-turn bonus. A turn's credit grows by up to W times as
  its radius falls below 0.5 m, so a pivot in place pays most. Default 0 (off).
- `--plastic-range LO,HI`: randomised variants draw the hard-plastic friction factor
  uniformly in [LO, HI] (absolute, e.g. `0.3,0.7`) instead of the fixed 0.35. Needs
  `--variants` above 0. Off by default; not gated yet.

Results so far, judged at equal machine time against the default (r5 gate, 2026-11):

- `--parent-selection novelty-rank`, `--axes c300`, `--clip-mode headroom`, `--dns`
  and the combined arm (`--mirror-ctrl`, `--face-fix`, `--reeval`, `--protect-new 2`)
  did not beat the default consistently. The combined arm lost 7 to 34% of the body
  types.
- `--novel-class 3` was better in 1 of 6 flat seeds, with a mean of -8%.
- `--turn-tight 1.0` looked better in small tests but has not been run in a long run.

## Resuming after a code change

A change to the genome or the physics bumps `BODY_MODEL`, and `train.py --resume`
refuses an archive of an older one. `evolve.MIGRATIONS` has a translation for body
models 20, 21 and 22 (the current one is 23), so any archive from 20 on can be
brought up to date instead of retrained. Body model 20 is the
[showcase release](results.md#showcase) archive:

```bash
python experiments/migrate_archive.py old/archive.pkl --out migrated.pkl --workers 4
python experiments/train.py --resume migrated.pkl --batches 30
```

Each elite's genes are translated (from 20 the wheel radius genes are rescaled to
the 30 to 100 mm range; from 21 the wheel width gene is written from the width the
old code derived from the radius, and every controller slot gains neutral speed
genes; a change that only touches the physics or the printed parts leaves the genes
as they are), its body is checked again, and its
controller is searched for `--budget` evaluations (default 60) starting from the
old one, which is kept when nothing better is found. A body that is no longer
buildable is dropped. Cells are recomputed, history and lineage are kept, and
the script prints one table: elites in, dropped, cells out, how many changed
cell, and mean and best fitness before and after. It never overwrites `--out`.
`--seconds S` re-evaluates every elite with episodes of S seconds and stores S in
the result, so a later `train.py --resume` keeps using it.

An archive trained on the default hardware takes the current default profile, so
a change to it (the servo mass, say) applies; a custom kit is kept, with a
warning (`--profile default` replaces it, `--profile keep` keeps it silently).
The migrated archive carries the old run's bias: its elites hold the cells, so
an A/B between two rule versions still needs equal seeds from scratch.

## From an archive to a showcase

Training tunes each controller only long enough to judge its body, so the
robots picked for a showcase go through four more steps:

```bash
python experiments/polish.py --archive merged.pkl --types 13servos-mid-trot,6servos-low-trot --out polished.pkl --workers 8
python experiments/prune.py --archive polished.pkl --types 13servos-mid-trot --out pruned.pkl
python experiments/validate.py --archive pruned.pkl --type 13servos-mid-trot
python tools/check_assembly.py --archive pruned.pkl --type 13servos-mid-trot
```

The whole chain runs with one command. Polish is off by default there: it
improved no robot straight from training in releases 3 and 4, and `--polish`
turns it on for a physics change with the body unchanged, such as a measured
servo profile. It refuses an existing `--out` and writes `polished.pkl` (with
`--polish`), `pruned.pkl`, `validate.txt`, `assembly.txt`,
`showcase.snap.pkl` and a `summary.txt` with each robot's score before and after
polish and prune, its validate verdict and its clash count:

```bash
python experiments/showcase.py --archive merged.pkl --types 13servos-mid-trot,6servos-low-trot --out showcase --workers 8
```

`--skip prune` leaves a stage out (the next stage then reads the previous
stage's archive), and `--budget` sets polish's CMA-ES evaluations.
`--max-body SHARE` (default `evolve.BODY_SHARE`, 0.5) warns before the chain about
each robot whose body is on the ground more than that share of the time, and
`validate.py` fails it under the same limit; `--strict-body` drops those robots
from the chain instead.

- `polish.py` runs a longer CMA-ES (1200 evaluations, up to three times more
  for bodies with many joints) from each robot's own controller, on the same
  terrains, variants and task. With as many robots as workers, each worker
  polishes one robot; with fewer robots, they go one at a time and each
  generation is scored on all the workers, which gives the same result
  sooner. A 16-servo robot takes about 3.5 hours on one core.
  `--per-gait crawl,walk,trot` polishes one controller per gait instead of one
  per robot, and `--sigma` sets the initial CMA-ES step (0.12 by default).
- `prune.py` removes, one at a time, each part whose removal does not lower
  the score, with a short controller search after each cut. The cuts of a round
  are tried in parallel (`--workers`, default: all CPUs); the result does not
  depend on the number of workers. A pruned robot can change its name (a
  7-servo trotter became a 6-servo one). `--tol` is the score share a cut may
  lose (0.02 by default).
- `validate.py` passes a robot only when it is robust: mean loss under 30%,
  5th-percentile loss under 60% and fall rate at most 10% on every terrain and
  command, no terrain where it fails to move at all, and no row where the
  nominal model does not do what the command asks (at least 0.1 m forward on a
  straight or half speed row, at least 0.3 rad turned the way asked on a left
  or right row). It also fails a robot whose body touches the ground more than
  `--max-body` of the time on average over the trained terrains (`--max-body 1`
  turns that off). `--unseen` also checks the grounds the archive never trained
  on.
- `check_assembly.py` builds the printed parts and reports clashes.

Pruning reruns the score with fresh terrains and variants, so its number is
the one to report.

A snapshot plays a robot recorded on flat ground, walking straight, with any
later version of the code, while an archive needs the code of its BODY_MODEL.
Record one before the genome or the physics changes:

```bash
python experiments/snapshot.py --archive pruned.pkl --types 13servos-mid-trot --out showcase.snap.pkl
python experiments/replay.py --snapshot showcase.snap.pkl --type 13servos-mid-trot
```

`--fps` sets the recording frame rate (30 by default).
