"""Guard for the no-values rule: pose error messages format only safe names."""
import ast
from pathlib import Path

import symsorter

ROOT = Path(symsorter.__file__).parent
FILES = ["marks/pose_inputs.py", "marks/pose_table.py", "commands/marks_pose.py",
         "marks/locate.py"]
ERRORS = {"PoseError", "CalibrationError", "CommandError", "RowError"}
# Names a message may format: counts, line numbers, file-name and schema
# constants, option names, calibration modes and keys from code constants.
ALLOWED = {"n", "line", "count", "lost", "unreadable", "missing_columns",
           "option", "what", "mode", "other", "key", "POSE_FILE",
           "POSE_SCHEMA", "CALIBRATION_SCHEMA"}


def _arg_names(node):
    if isinstance(node, ast.Tuple):
        out = []
        for elt in node.elts:
            out.extend(_arg_names(elt))
        return out
    if isinstance(node, ast.Name):
        return [node.id]
    return ["<%s>" % type(node).__name__]


def _problems(path):
    tree = ast.parse(path.read_text())
    bad = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ERRORS):
            continue
        if len(node.args) != 1 or node.keywords:
            bad.append((node.lineno, "not one message argument"))
            continue
        msg = node.args[0]
        if isinstance(msg, ast.Constant) and isinstance(msg.value, str):
            continue
        if isinstance(msg, ast.BinOp) and isinstance(msg.op, ast.Mod) \
                and isinstance(msg.left, ast.Constant) \
                and isinstance(msg.left.value, str):
            names = [x for x in _arg_names(msg.right) if x not in ALLOWED]
            if names:
                bad.append((node.lineno, names))
            continue
        bad.append((node.lineno, "message is not a literal or a %-format"))
    return bad


def test_pose_error_messages_format_only_allowed_names():
    for name in FILES:
        assert _problems(ROOT / name) == [], name


def test_the_guard_catches_a_formatted_value(tmp_path):
    p = tmp_path / "x.py"
    p.write_text('raise PoseError("bad %s" % value)\n'
                 'raise PoseError(f"bad {x}")\n'
                 'raise CommandError("line %d" % n)\n')
    assert [ln for ln, _ in _problems(p)] == [1, 2]


def test_locate_is_guarded_and_raises_no_formatted_message():
    src = (ROOT / "marks/locate.py").read_text()
    assert "print(" not in src and "logging" not in src and "echo(" not in src
    assert _problems(ROOT / "marks/locate.py") == []
