"""The load tools/part_stress.py puts on a part is the one it was asked for."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("build123d")
_spec = importlib.util.spec_from_file_location(
    "part_stress", Path(__file__).resolve().parent.parent / "tools/part_stress.py")
tool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tool)


def test_nodal_forces_add_up_to_the_load():
    p = np.random.default_rng(0).uniform(-10, 30, (40, 3))
    force, torque, at = np.array([1.0, -2, 3]), np.array([50.0, 7, -9]), np.array([70.0, 5, 0])
    f = tool.nodal_forces(p, force, torque, at)
    assert f.sum(axis=0) == pytest.approx(force)
    assert np.cross(p - at, f).sum(axis=0) == pytest.approx(torque)
