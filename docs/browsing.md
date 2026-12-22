# Browsing an archive

`experiments/browse.py` turns an archive into one HTML page where every robot
plays three short clips: straight on the hardest terrain it still crosses, and
turning left and right on rough. You pick the robots you like with a checkbox
instead of replaying them one by one, and a box at the top shows the ready
`showcase.py` command for the picked robots.

## Run it

```bash
python experiments/browse.py --archive checkpoints/archive.pkl --out browse --workers 3
python -m http.server -d browse
```

Then open <http://127.0.0.1:8000/>. The page also works from `file://`: open
`browse/index.html` directly. It has no external files, fonts or CDNs, and
needs no network.

The command lists the archive like `replay.py --list`, keeps the robots with a
positive fitness, and narrows them with `--where` and `--types`. Similar bodies
(wheels, legs, feet, segments, passive parts and servo bucket 1-3, 4-6, 7-10,
11-16) form one group, and only the best-fitness robot of each group is kept,
then the best `--max` groups. Every kept robot is validated on the archive's
trained terrains with `--n` variants and `--workers`, so the page is a quick
screening, not a replacement for `experiments/validate.py`.

Other options: `--seconds` is the length of each clip, `--seed` the validate
seed, `--plugin` the file of external tasks or terrains, and `--min-turn` the
turn a robot must reach to count as turning (0.3 rad by default).

The page writes `index.html`, `robots.json` with every number, the clips in
`clips/` and one poster per clip. Clips are 480 px wide H.264 files of about
100 KB; they load and start only when scrolled into view, and the poster shows
before that. Each card lists the straight mean per terrain, the terrain used
for the straight clip, servos, wheels, legs, segments, turn left and right and
the mean body share.

## Page sections

- **How to use this page**: a panel at the top that explains what the page is,
  what it is for, the four steps (watch, filter, tick, copy the command) and a
  short glossary. Close it and the page remembers that in the browser.
- **Header**: the live count of robots shown, the language select, the filters
  and the box with the `showcase.py` command and a copy button.
- **Cards**: three clips, the badges, a tick box and the facts grid.

## Badges and filters

- **passes validate / fails validate** is the `experiments/validate.py`
  verdict on the trained terrains: mean loss, 5th-percentile loss, falls,
  nominal progress and body share. The (i) next to the filter explains the
  thresholds.
- **turns both ways / does not turn both ways** means both the left and right
  5th-percentile turns reach `--min-turn` radians, on every terrain.
- **no wheels** is a neutral badge for a robot with no wheel.
- The header counts how many cards the filters show, and says how many archive
  robots and body groups the page came from. The controls filter by locomotion
  (all, legs only, wheels only, legs and wheels), turning, the validate verdict
  and the servo count.
- Robots that fail validate or do not turn both ways appear last, with their
  videos greyed out and the text left readable.

## The straight terrain

The straight clip runs on the hardest ground the robot still crosses: in the
order flat, rough, rubble, steps, it is the last terrain whose straight mean is
at least 0.7 of its flat straight mean. If none is harder than flat, it runs on
flat. The left and right clips always run on rough, or the archive's first
non-flat trained terrain, so turns can be compared across robots.

## Languages

The page is in English and has a language select in the header. The choice is
remembered in the browser. Every text of the page lives in one JSON file per
language in `experiments/browse_lang/` (`en.json` is the source, `pt-BR.json`
the Portuguese one), and all of them are embedded in the page, so it still
works from `file://`.

### Adding a language

Copy `experiments/browse_lang/en.json` to `experiments/browse_lang/<code>.json`
(for example `es.json`), set `_name` to the label the select shows, and
translate the values. Keep the keys and the `{n}`, `{m}`, `{a}` and `{g}`
placeholders, and the HTML tags inside a value. The next run of `browse.py`
picks the file up, and `tests/test_browse.py` fails if a file has other keys
than `en.json`.

## Screen the robots before reviewing them

`python experiments/critic.py --archive a.pkl --top 20 --json defects.json`
prints a numeric defect report for the best 20 robots (useless, heavy, one
side, drags, unstable, still), so you look only at robots without serious
defects. `--types` takes named robots instead of `--top`.

## Continue with the chosen robots

Pick the robots and copy the command from the top of the page, or write it by
hand with the names:

```bash
python experiments/showcase.py --archive checkpoints/archive.pkl \
  --types 8servos-mid-trot-17,4servos-low-roll-3 --out showcase/
```

`experiments/showcase.py` prunes, validates, checks the assembly, records a
snapshot and exports each robot. `--polish` adds a longer controller search
first; it rarely helps a robot straight from training, and pays after a change of
physics, such as a servo profile measured on the bench. See
[Exporting a robot](exporting.md) for what an export package contains.
