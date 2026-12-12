"""tools/kaggle/islands.py set_constant: escapes in a value stay escapes."""

import ast
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("islands", ROOT / "tools/kaggle/islands.py")
islands = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(islands)

VALUE = 'first line\nsecond "quoted" \\ line\tend'


def _line(out, name):
    return next(line for line in out.splitlines() if line.startswith(f"{name} = "))


def test_multiline_value_round_trips():
    src = 'A = "old"\nB = 1\n'
    out = islands.set_constant(src, "A", VALUE)
    assert _line(out, "A") == f"A = {json.dumps(VALUE)}"
    assert out.splitlines()[1] == "B = 1"


def test_replaced_line_parses_as_a_python_literal():
    out = islands.set_constant("A = 1\nB = 2\n", "A", VALUE)
    assert ast.literal_eval(_line(out, "A").split("=", 1)[1].strip()) == VALUE
