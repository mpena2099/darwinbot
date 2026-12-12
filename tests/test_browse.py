"""experiments/browse.py: body grouping, the validate summary and the HTML page."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

import browse  # noqa: E402
from validate import Row  # noqa: E402


def body(name="a", fitness=1.0, wheels=0, legs=4, feet=2, segments=0,
         passive=0, servos=4):
    return dict(name=name, fitness=fitness, wheels=wheels, legs=legs, feet=feet,
                segments=segments, passive=passive, servos=servos)


def test_group_servo_buckets():
    rows = [body("one", 1), body("three", 2, servos=3), body("four", 3, servos=4),
            body("six", 4, servos=6), body("seven", 5, servos=7),
            body("ten", 6, servos=10), body("eleven", 7, servos=11),
            body("sixteen", 8, servos=16)]
    assert browse.servo_bucket(1) == browse.servo_bucket(3) == "1-3"
    assert browse.servo_bucket(4) == browse.servo_bucket(6) == "4-6"
    assert browse.servo_bucket(7) == browse.servo_bucket(10) == "7-10"
    assert browse.servo_bucket(11) == browse.servo_bucket(16) == "11-16"
    # one group per bucket, the best fitness of each
    assert [r["name"] for r in browse.group(rows, 10)] == [
        "sixteen", "ten", "six", "three"]


def test_group_keeps_the_best_of_each_signature():
    rows = [body("a", 1.0), body("b", 9.0), body("c", 5.0, legs=6),
            body("d", 4.0, wheels=2), body("e", 3.0, passive=1)]
    assert [r["name"] for r in browse.group(rows, 10)] == ["b", "c", "d", "e"]


def test_group_limit_keeps_the_best_groups():
    rows = [body("a", 1.0), body("b", 3.0, legs=6), body("c", 2.0, wheels=2)]
    assert [r["name"] for r in browse.group(rows, 2)] == ["b", "c"]
    assert browse.group(rows, 0) == []


def test_showcase_terrain_at_the_crossing_boundary():
    assert browse.showcase_terrain({"flat": 1.0, "rough": 0.7}) == "rough"
    assert browse.showcase_terrain({"flat": 1.0, "rough": 0.69}) == "flat"
    assert browse.showcase_terrain({"flat": 1.0, "rough": 0.7,
                                    "rubble": 0.7}) == "rubble"
    assert browse.showcase_terrain({"flat": 1.0, "rough": 0.7,
                                    "rubble": 0.7, "steps": 0.69}) == "rubble"


def test_turn_terrain_prefers_rough_then_another_non_flat():
    assert browse.turn_terrain(["flat", "rough", "steps"]) == "rough"
    assert browse.turn_terrain(["flat", "rubble", "steps"]) == "rubble"
    assert browse.turn_terrain(["flat"]) == "flat"


def row(terrain, command, mean=1.0, p5=1.0, body=0.1):
    return Row(terrain, command, 1.0, mean, p5, p5, 0.0, body)


def test_summarise_showcase_and_turn_terrain():
    rows = [row("flat", "straight", 1.0), row("rough", "straight", 0.8),
            row("rubble", "straight", 0.6), row("flat", "left", p5=0.6),
            row("rubble", "left", p5=0.4), row("flat", "right", p5=0.7),
            row("rubble", "right", p5=0.5)]
    s = browse.summarise(rows)
    assert s["terrain"] == "rough"          # rubble is below 0.7 of flat
    assert s["turn_terrain"] == "rough"
    assert s["straight"] == {"flat": 1.0, "rough": 0.8, "rubble": 0.6}
    assert s["left"] == 0.4 and s["right"] == 0.5
    assert s["turns"] is True


def test_turns_flag_at_the_threshold():
    rows = [row("flat", "straight"), row("flat", "left", p5=0.3),
            row("flat", "right", p5=0.3)]
    assert browse.summarise(rows, min_turn=0.3)["turns"] is True
    rows[1] = row("flat", "left", p5=0.29)
    assert browse.summarise(rows, min_turn=0.3)["turns"] is False


def test_summarise_verdict_and_body_share():
    rows = [row("flat", "straight", body=0.2)]
    s = browse.summarise(rows)
    assert s["passes"] is True and s["body_share"] == 0.2
    assert browse.summarise([row("flat", "straight", mean=0.05, p5=0.05)])["passes"] is False


def robot(name="4servos-low-trot-7", **kw):
    r = dict(name=name, fitness=1.5, duty=0.5, height=0.6, servos=4, legs=4,
             cot=2.0, wheels=0, feet=2, segments=0, passive=0, nodes=8,
             body=20.0, body_share=0.2, straight={"flat": 0.5}, terrain="flat",
             turn_terrain="rough", left=0.4, right=0.5, turns=True, passes=True,
             reasons=[])
    r.update(kw)
    return r


def test_page_has_every_robot_the_command_prefix_and_no_external_urls():
    robots = [robot("a-1"), robot("b-2", wheels=2, turns=False)]
    text = browse.page(robots, "checkpoints/archive.pkl")
    assert "a-1" in text and "b-2" in text
    assert "python experiments/showcase.py --archive" in text
    assert "-straight.mp4" in text and "poster-a-1-straight.jpg" in text
    assert "http://" not in text and "https://" not in text


def test_page_has_locomotion_data_attributes_and_the_live_count():
    text = browse.page([robot("a-1"), robot("b-2", wheels=2, legs=0)], "a.pkl",
                       archive_total=9, groups=3)
    assert 'data-wheels="0"' in text and 'data-legs="4"' in text
    assert 'data-wheels="2"' in text and 'data-legs="0"' in text
    assert 'id="count"' in text and "2 of 2 robots shown" in text
    assert "from 9 archive robots, 3 body groups" in text
    assert 'id="fw"' in text and 'value="both"' in text and 'id="lang"' in text


def test_page_embeds_every_language_and_leaves_no_placeholder():
    langs = browse.load_langs()
    text = browse.page([robot("a-1")], "a.pkl", langs)
    assert {"en", "pt-BR"} <= set(langs)
    assert "Português (Brasil)" in text and "gira p/ os 2 lados" in text
    assert "__" not in text.replace("__init__", "")


def test_page_shows_the_bad_robots_last_and_dimmed():
    text = browse.page([robot("ok-1"), robot("bad-2", passes=False)], "a.pkl")
    assert 'class="card dim"' in text
    assert text.index("ok-1") < text.index("bad-2")


def test_every_language_has_exactly_the_keys_of_english():
    langs = browse.load_langs()
    for code, strings in langs.items():
        assert set(strings) == set(langs["en"]), code
        assert strings["_name"]
