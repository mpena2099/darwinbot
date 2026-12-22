# From a run to a printed robot

The path from training to a kit you can print, in five steps. Each step links to
the page that explains it in full.

## 1. Train

A small archive is one command:

```bash
python experiments/train.py
```

For robots that cross rough ground, train on the `terrain` preset (flat, rough,
steps and rubble). A long run can be split into several
islands trained at the same time and merged, best elite per cell:

```bash
python experiments/train.py --terrains terrain --batches 200 --workers 8
python experiments/merge_archives.py run1/archive.pkl run2/archive.pkl --out merged.pkl
```

See [Long runs](long-runs.md) for islands and resuming; the terrains and task are
in [Environments and presets](environments.md) and [Fitness and tasks](fitness-tasks.md).

## 2. Pick by eye

Training scores what a robot does, not how it looks, so choose the robots you
want to show yourself. `browse.py` turns the archive into one page with three
short clips per robot, and writes the `showcase.py` command for the robots you
tick:

```bash
python experiments/browse.py --archive merged.pkl --out browse --workers 3
python -m http.server -d browse
```

See [Browsing an archive](browsing.md) for the filters, the badges and the
straight-terrain rule.

## 3. Showcase

`showcase.py` runs the chosen robots through prune, validate, assembly check,
snapshot and export, and writes a summary with each robot's score before and
after:

```bash
python experiments/showcase.py --archive merged.pkl --types <types> --out showcase --workers 8
```

Prune cuts the parts a robot does not need; validate checks it on randomised
physics; the assembly check reports parts that clash; the snapshot records it
so later code can still play it; export writes the kit. Polish, a longer
controller search, is off by default: training already tunes each controller
well. Add `--polish` only after a physics change with the body unchanged, such as
a measured servo profile, when the old gait has to be re-tuned on the new model. The whole chain is described in
[Long runs](long-runs.md#from-an-archive-to-a-showcase).

## 4. Look at the printed parts

Before slicing, draw every part of one export on one image, and the robot built
from those parts standing and walking:

```bash
python tools/parts_sheet.py exports/<type>
python tools/render_assembled.py --archive merged.pkl --type <type>
python tools/check_assembly.py --archive merged.pkl --type <type>
```

The export layout and the assembly check are described in
[Exporting a robot](exporting.md).

## 5. The export package

`exports/<type>/` holds one STL per distinct part, the bill of materials, the
assembly guide in servo order, the control JSON for the firmware and the MuJoCo
and URDF models. Print it and build it from
[Exporting a robot](exporting.md) and [Real parts](real-parts.md); the control
file format is in [Control file format](formato-controle.md).
