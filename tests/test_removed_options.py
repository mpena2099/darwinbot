"""Search and archive options removed in release 5 (#145, C8): an archive that
stored a non-default value is refused instead of silently trained further.
The default value still loads, and the options are gone from train.py."""

import importlib.util
import os
import pickle
import sys

import pytest

from darwinbot import evolve


def _roundtrip(archive):
    return pickle.loads(pickle.dumps(archive))


def _archive(**kw):
    return evolve.Archive(terrains="flat", **kw)


def test_removed_parent_selection_is_refused():
    archive = _archive(search={"parent_selection": "uniform"})
    with pytest.raises(evolve.ArchiveFormatError, match="--parent-selection"):
        _roundtrip(archive)


def test_removed_novel_class_is_refused():
    archive = _archive(search={"novel_class": 2.0})
    with pytest.raises(evolve.ArchiveFormatError, match="--novel-class"):
        _roundtrip(archive)


def test_removed_stand_start_is_refused():
    archive = _archive(search={"stand_start": 30})
    with pytest.raises(evolve.ArchiveFormatError, match="--stand-start"):
        _roundtrip(archive)


def test_removed_clip_mode_is_refused():
    archive = _archive(search={"clip_mode": "headroom"})
    with pytest.raises(evolve.ArchiveFormatError, match="--clip-mode"):
        _roundtrip(archive)


def test_removed_dns_is_refused():
    archive = _archive(search={"dns": 20})
    with pytest.raises(evolve.ArchiveFormatError, match="--dns"):
        _roundtrip(archive)


def test_removed_basal_scale_is_refused():
    archive = _archive(score={"basal_scale": 2.0})
    with pytest.raises(evolve.ArchiveFormatError, match="--basal-scale"):
        _roundtrip(archive)


def test_default_basal_scale_still_loads():
    archive = _roundtrip(_archive(score={"basal_scale": 1.0}))
    assert archive.score == {"basal_scale": 1.0}


@pytest.mark.parametrize("axes", ["body", "c300"])
def test_removed_axes_are_refused(axes):
    archive = _archive(axes=axes)
    with pytest.raises(evolve.ArchiveFormatError, match="removed archive axes"):
        _roundtrip(archive)


def test_default_values_still_load():
    archive = _roundtrip(_archive(search={
        "parent_selection": "novelty", "novel_class": 1.0, "stand_start": 0,
        "clip_mode": "command", "dns": 0}))
    assert archive.axes == "default"


def _train():
    path = os.path.join(os.path.dirname(__file__), "..", "experiments", "train.py")
    spec = importlib.util.spec_from_file_location("train_removed_options", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("flag", ["--parent-selection", "--novel-class",
                                  "--stand-start", "--clip-mode", "--dns",
                                  "--basal-scale"])
def test_train_no_longer_accepts_the_removed_flags(flag, monkeypatch):
    train = _train()
    monkeypatch.setattr(sys, "argv", ["train.py", flag, "1"])
    with pytest.raises(SystemExit):
        train.main()


def test_train_refuses_a_removed_axes_value(monkeypatch):
    train = _train()
    monkeypatch.setattr(sys, "argv", ["train.py", "--axes", "body"])
    with pytest.raises(SystemExit):
        train.main()



def test_control_file_refuses_headroom(tmp_path):
    import json
    sys.path.insert(0, os.path.dirname(__file__))
    from test_control_file import _make
    from darwinbot.control_file import read_control_file, write_control_file
    write_control_file(_make(), tmp_path / "c.json")
    d = json.loads((tmp_path / "c.json").read_text())
    d["clip_mode"] = "headroom"
    (tmp_path / "c.json").write_text(json.dumps(d))
    with pytest.raises(ValueError, match="no longer supported"):
        read_control_file(tmp_path / "c.json")
