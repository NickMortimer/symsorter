"""Write ``symsorter/_build_info.py`` from the package version and git commit."""

from __future__ import annotations

import subprocess
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def commit(root: Path = ROOT) -> str:
    """Short git hash, or ``unknown`` when git cannot answer."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    text = result.stdout.strip()
    return text or "unknown"


def main() -> None:
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]["version"]
    out = ROOT / "symsorter" / "_build_info.py"
    out.write_text(
        f"VERSION = {version!r}\nCOMMIT = {commit()!r}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
