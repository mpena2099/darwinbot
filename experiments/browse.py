"""
experiments/browse.py
---------------------
Turn an archive into one HTML page where you pick the robots you like: every
kept robot plays three short clips (straight on the hardest terrain it still
crosses, left and right on rough), a checkbox picks it, and a box shows the
ready showcase.py command.

  python experiments/browse.py --archive checkpoints/archive.pkl --out browse
  python experiments/browse.py --archive a.pkl --where "wheels=0,legs>=4" --max 12
  python experiments/browse.py --archive a.pkl --types a-1,b-2 --workers 3
  python -m http.server -d browse       # then open http://127.0.0.1:8000/

Similar bodies are grouped (wheels, legs, feet, segments, passive parts and
servo bucket 1-3, 4-6, 7-10, 11-16) and only the best-fitness robot of each
group is kept, then the best --max groups. Every kept robot is validated on the
archive's trained terrains (validate.run_rows), so the page shows its straight
progress per terrain, its left and right turns, its body share and the validate
verdict. A robot "turns both ways" when both 5th-percentile turns reach
--min-turn. The page is DIR/index.html and the numbers are DIR/robots.json; the
clips and their posters are in DIR/clips/. It works from file:// and from a
local server, with no network.
"""

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from darwinbot import morphology as morpho                       # noqa: E402
from darwinbot.sim import Episode                                # noqa: E402
from darwinbot.terrain import get_terrains                       # noqa: E402

from replay import list_row, matches, open_archive, parse_where, record  # noqa: E402
from validate import mean_body, run_rows, verdict                # noqa: E402

BUCKETS = ((3, "1-3"), (6, "4-6"), (10, "7-10"), (16, "11-16"))
MIN_TURN = 0.3      # rad: both 5th-percentile turns at or above this: turns both ways
TERRAIN_ORDER = ("flat", "rough", "rubble", "steps")   # easiest to hardest
CROSS_SHARE = 0.7   # straight mean a terrain needs, against flat, to count as crossed
CLIPS = ("straight", "left", "right")
LABELS = ("straight", "turning left", "turning right")
CLIP_WIDTH = 480    # px: page clip width
CRF = 30            # x264 quality: about 100 KB for a few seconds
POSTER_AT = 2.0     # s: poster frame


def servo_bucket(servos):
    """Coarse servo count of a grouping signature: 1-3, 4-6, 7-10 or 11-16."""
    for top, name in BUCKETS:
        if servos <= top:
            return name
    return BUCKETS[-1][1]


def signature(row):
    """What makes two bodies similar enough to count as one group."""
    return (row["wheels"], row["legs"], row["feet"], row["segments"],
            row["passive"], servo_bucket(row["servos"]))


def group(rows, limit):
    """Best-fitness row of every body signature, then the best `limit` groups,
    highest fitness first. Pure: nothing is read or changed."""
    best = {}
    for row in rows:
        key = signature(row)
        if key not in best or row["fitness"] > best[key]["fitness"]:
            best[key] = row
    return sorted(best.values(), key=lambda r: -r["fitness"])[:max(0, limit)]


def showcase_terrain(straight):
    """Hardest terrain the robot still crosses, in flat < rough < rubble < steps
    order: the last whose straight mean is at least 0.7 of the flat one. Flat
    when it is missing (or does not move) or when no harder ground qualifies."""
    flat = straight.get("flat")
    if flat is None or flat <= 0.0:
        return "flat" if flat is not None else None
    hardest = "flat"
    for name in TERRAIN_ORDER:
        if name in straight and straight[name] >= CROSS_SHARE * flat:
            hardest = name
    return hardest


def turn_terrain(trained):
    """Terrain for the left and right clips: rough, else the first trained
    terrain that is not flat, else flat. Same ground for every robot, so turns
    compare across the page."""
    if "rough" in trained:
        return "rough"
    others = [t for t in trained if t != "flat"]
    return others[0] if others else "flat"


def summarise(rows, min_turn=MIN_TURN):
    """Per-robot numbers from validate rows: straight mean per terrain, the
    hardest terrain it still crosses, the terrain turns are shown on, the worst
    (minimum over terrains) p5 turns, the validate verdict, whether it turns
    both ways and its mean body share. Pure: rows in, a dict out."""
    straight = {}
    left = {}
    right = {}
    for row in rows:
        if row.command == "straight":
            straight[row.terrain] = row.mean
        elif row.command == "left":
            left[row.terrain] = row.p5
        elif row.command == "right":
            right[row.terrain] = row.p5
    lo = min(left.values()) if left else None
    hi = min(right.values()) if right else None
    ok, reasons = verdict(rows)
    return dict(straight=straight, terrain=showcase_terrain(straight),
                turn_terrain=turn_terrain(list(dict.fromkeys(r.terrain for r in rows))),
                left=lo, right=hi,
                turns=lo is not None and hi is not None
                and lo >= min_turn and hi >= min_turn,
                passes=ok, reasons=reasons, body_share=mean_body(rows))


LANG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "browse_lang")
TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "browse_page.html")


def load_langs(folder=LANG_DIR):
    """Every *.json language file of the folder, by code (the file name without
    .json). en.json is the source and must exist."""
    langs = {}
    for name in sorted(os.listdir(folder)):
        if name.endswith(".json"):
            with open(os.path.join(folder, name), encoding="utf-8") as f:
                langs[name[:-5]] = json.load(f)
    if "en" not in langs:
        raise SystemExit(f"{folder}/en.json is missing")
    return langs


def _fmt(value, spec="{:.2f}"):
    return "-" if value is None else spec.format(value)


def _tr(en, key):
    """A span the page's language select can translate; English is the text."""
    return f'<span data-i18n="{key}">{en[key]}</span>'


def _terrain(en, name):
    key = f"terrain.{name}"
    return _tr(en, key) if key in en else html.escape(name)


def _facts(robot, en):
    """The card's label/value pairs: (label key, value html, wide)."""
    straight = " · ".join(f"{_terrain(en, t)} {_fmt(v)}"
                          for t, v in robot["straight"].items())
    turn = f"{_fmt(robot['left'])} / {_fmt(robot['right'])}"
    return [("fact.servos", str(robot["servos"]), False),
            ("fact.wheels", str(robot["wheels"]), False),
            ("fact.legs", str(robot["legs"]), False),
            ("fact.segments", str(robot["segments"]), False),
            ("fact.terrain", _terrain(en, robot["terrain"]) if robot["terrain"] else "-", False),
            ("fact.straight", f"{straight} {_tr(en, 'unit.m')}", True),
            ("fact.turn", f"{turn} {_tr(en, 'unit.rad')}", False),
            ("fact.body", _fmt(robot["body_share"], "{:.0%}"), False)]


def _card(robot, en):
    """One robot card: three lazy clips, its facts and its pick checkbox. A
    robot that fails validate or does not turn both ways is shown dimmed."""
    name = html.escape(robot["name"])
    dim = "" if robot["passes"] and robot["turns"] else " dim"
    badges = [("g" if robot["turns"] else "r",
               "badge.turns" if robot["turns"] else "badge.noturn"),
              ("g" if robot["passes"] else "r",
               "badge.pass" if robot["passes"] else "badge.fail")]
    if robot["wheels"] == 0:
        badges.append(("n", "badge.nowheels"))
    badges = "".join(f'<span class="b {c}" data-i18n="{k}">{en[k]}</span>'
                     for c, k in badges)
    figures = "".join(
        f'<figure><video aria-label="{name}, {en["clip." + clip]}" data-name="{name}" '
        f'data-clip="{clip}" data-src="clips/{name}-{clip}.mp4" '
        f'poster="clips/poster-{name}-{clip}.jpg" muted loop playsinline '
        f'preload="none"></video><figcaption data-i18n="clip.{clip}">'
        f'{en["clip." + clip]}</figcaption></figure>' for clip in CLIPS)
    facts = "".join(
        f'<div{" class=wide" if wide else ""}><span class="k" data-i18n="{key}">'
        f'{en[key]}</span>{value}</div>' for key, value, wide in _facts(robot, en))
    return f"""
<div class="card{dim}" data-wheels="{robot['wheels']}" data-legs="{robot['legs']}" \
data-turns="{int(robot['turns'])}" data-ok="{int(robot['passes'])}" \
data-servos="{robot['servos']}">
<div class="head"><label><input type="checkbox" class="pick" value="{name}"> \
<b>{name}</b></label><div>{badges}</div></div>
<div class="vids">{figures}</div>
<div class="facts">{facts}</div></div>"""


def page(robots, archive_path, langs=None, archive_total=None, groups=None):
    """The whole DIR/index.html as a string, from browse_page.html. Robots that
    fail or do not turn are shown last, dimmed. Every language is embedded as
    JSON and the page text is filled in English, so the select in the header only
    swaps text; no network, no external file. archive_total and groups feed the
    header's source line."""
    langs = langs or load_langs()
    en = langs["en"]
    ordered = sorted(robots, key=lambda r: not (r["passes"] and r["turns"]))
    total = len(robots)
    with open(TEMPLATE, encoding="utf-8") as f:
        text = f.read()
    for key, value in (("__ARCHIVE__", html.escape(archive_path)),
                       ("__ARCHIVE_JS__", json.dumps(archive_path)),
                       ("__TOTAL__", str(total)),
                       ("__ARCHIVE_TOTAL__", str(total if archive_total is None
                                                 else archive_total)),
                       ("__GROUPS__", str(total if groups is None else groups))):
        text = text.replace(key, value)

    def english(m):    # an empty data-i18n element gets its English text
        found = re.search(r"data-vars='([^']*)'", m.group(1))
        vars_ = json.loads(found.group(1)) if found else {}
        return m.group(1) + en[m.group(3)].format_map(vars_) + "</" + m.group(2) + ">"

    text = re.sub(r'(<(\w+)[^<>]*? data-i18n="([\w.-]+)"[^<>]*>)</\2>', english, text)
    text = text.replace("__CARDS__", "".join(_card(r, en) for r in ordered))
    return text.replace("__LANGS__", json.dumps(langs, ensure_ascii=False)
                        .replace("</", "<\\/"))


def _ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def shrink(path, poster, seconds, width=CLIP_WIDTH, crf=CRF):
    """Re-encode a recorded clip to H.264 at `width` px and write its poster:
    the frame at 2 s (or near the end of a shorter clip). Leaves the clip as
    recorded, with a message, when ffmpeg is missing."""
    exe = _ffmpeg()
    if not exe:
        print(f"ffmpeg not found: {path} stays at its recorded size", flush=True)
        return
    tmp = path + ".tmp.mp4"
    at = min(POSTER_AT, max(0.0, seconds - 0.1))
    try:
        subprocess.run([exe, "-y", "-i", path, "-vf", f"scale={width}:-2",
                        "-c:v", "libx264", "-crf", str(crf), "-preset", "veryfast",
                        "-an", tmp], check=True, capture_output=True)
        os.replace(tmp, path)
        subprocess.run([exe, "-y", "-ss", f"{at:.2f}", "-i", path, "-frames:v", "1",
                        "-vf", f"scale={width}:-2", poster], check=True,
                       capture_output=True)
    except subprocess.CalledProcessError as e:
        print(f"ffmpeg failed on {path}: {e.stderr.decode()[-200:]}", flush=True)


def _print_table(rows, total):
    print("type                       fitness  duty  height  servos  legs    cot"
          "  wheels  feet  segments  passive  nodes   body")
    for r in rows:
        print(f"{r['name']:26s} {r['fitness']:7.2f}  {r['duty']:4.2f}  "
              f"{r['height']:6.2f}  {r['servos']:6d}  {r['legs']:4d}  "
              f"{r['cot']:5.1f}  {r['wheels']:6d}  {r['feet']:4d}  "
              f"{r['segments']:8d}  {r['passive']:7d}  {r['nodes']:5d}  "
              f"{r['body']:4.0f}%")
    print(f"{len(rows)} of {total} robots")


def main(argv=None):
    p = argparse.ArgumentParser(description="darwinbot: browse an archive as one HTML page")
    p.add_argument("--archive", default="checkpoints/archive.pkl")
    p.add_argument("--out", required=True, metavar="DIR", help="new directory for the page")
    p.add_argument("--where", default=None, metavar="EXPR",
                   help="keep the robots that match, e.g. \"wheels=0,legs>=4\"")
    p.add_argument("--types", default=None,
                   help="comma-separated robot names, as replay.py --list prints them")
    p.add_argument("--max", type=int, default=40, dest="max_robots",
                   help="keep at most this many body groups (default: %(default)s)")
    p.add_argument("--n", type=int, default=20, help="validate variants per terrain")
    p.add_argument("--workers", type=int, default=3, help="workers for validate")
    p.add_argument("--seconds", type=float, default=8.0,
                   help="length of each clip in seconds")
    p.add_argument("--min-turn", type=float, default=MIN_TURN, metavar="RAD",
                   help="both p5 turns at or above this: turns both ways "
                        "(default: %(default)s)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--plugin", default=None, metavar="FILE.py",
                   help="external tasks and terrains the archive was trained with")
    a = p.parse_args(argv)

    archive = open_archive(a.archive, a.plugin)
    names = archive.names()
    conds = parse_where(a.where) if a.where else []
    wanted = None
    if a.types:
        try:
            wanted = {names[archive.find(t)] for t in a.types.split(",") if t.strip()}
        except ValueError as e:
            raise SystemExit(f"{e}; see the names with replay.py --list") from None

    rows = []
    for cell, elite in sorted(archive.cells.items(), key=lambda kv: -kv[1].fitness):
        row = list_row(elite)
        row["name"] = names[cell]
        if elite.fitness <= 0 or not matches(row, conds):
            continue
        if wanted is not None and row["name"] not in wanted:
            continue
        rows.append(row)

    if archive.task != "forward" or archive.payload:
        print(f"task: {archive.task}, payload {archive.payload:g} kg")
    _print_table(rows, len(archive.cells))
    all_groups = group(rows, len(rows))
    kept = all_groups[:max(0, a.max_robots)]
    terrains = get_terrains(archive.terrains)
    by_name = {t.name: t for t in terrains}
    os.makedirs(os.path.join(a.out, "clips"), exist_ok=True)

    robots = []
    for row in kept:
        elite = archive.cells[archive.find(row["name"])]
        summary = summarise(run_rows(elite, archive, terrains, a.n, a.seed,
                                     a.workers), a.min_turn)
        morph = morpho.decode(elite.morph)
        straight_terrain = by_name.get(summary["terrain"], terrains[0])
        turn_terrain = by_name.get(summary["turn_terrain"], terrains[0])
        straight_ep = Episode(morph, straight_terrain, archive.seconds, archive.payload)
        turn_ep = (straight_ep if turn_terrain is straight_terrain else
                   Episode(morph, turn_terrain, archive.seconds, archive.payload))
        base = os.path.join(a.out, "clips", row["name"])
        for clip, command, episode in zip(CLIPS, (0.0, -1.0, 1.0),
                                          (straight_ep, turn_ep, turn_ep), strict=True):
            path = f"{base}-{clip}.mp4"
            record(episode, elite.ctrl, path, a.seconds, command=command)
            shrink(path, os.path.join(a.out, "clips",
                                      f"poster-{row['name']}-{clip}.jpg"), a.seconds)
        print(f"{row['name']}: {'PASS' if summary['passes'] else 'FAIL'}, "
              f"straight on {summary['terrain']}, turns on "
              f"{summary['turn_terrain']}, "
              f"turns {'yes' if summary['turns'] else 'no'}", flush=True)
        robots.append({**row, **summary})

    with open(os.path.join(a.out, "robots.json"), "w") as f:
        json.dump(robots, f, indent=1)
    index = os.path.join(a.out, "index.html")
    with open(index, "w") as f:
        f.write(page(robots, a.archive, archive_total=len(rows),
                     groups=len(all_groups)))
    print(f"\nwrote {index}")
    print(f"  python -m http.server -d {a.out}")
    print("  then open http://127.0.0.1:8000/")


if __name__ == "__main__":
    main()
