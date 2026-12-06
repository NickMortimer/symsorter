"""Packaging self-test for the full SymSorter GUI."""
import os
import subprocess
import sys


def test_gui_module_selftest():
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    out = subprocess.run(
        [sys.executable, "-m", "symsorter.gui", "--selftest"],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert out.returncode == 0 and "ok" in out.stdout
