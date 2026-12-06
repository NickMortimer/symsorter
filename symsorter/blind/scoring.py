"""Plan and resume sealed-survey scoring. Prints nothing; the wrapper does."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from symsorter.blind.output import (
    DETS_MANIFEST_SCHEMA,
    load_model_card,
    sha256_file,
)
from symsorter.blind.pipeline import _excluded, _locate, _survey_lines

SCRIPT_REL = "scripts/blind/predict_fast.py"
# How score_sealed runs predict_fast (one weights file, defaults): compiled fp16, batch 26. Recorded in the
# manifest because a compiled fp16 run differs slightly from an uncompiled one (LAKE: median score diff 0.003,
# ~1.7% of detections >= 0.3 moved or swapped), so stage 9 must score with the same settings.
RUN_SETTINGS = {"compile": True, "dtype": "float16", "batch": 26}
_WATCHED_FILE = "symsorter/blind/scoring.py"
_WATCHED_DIR = "scripts/blind/"


def card_weights(card_path: Path) -> tuple[dict, Path, str]:
    """Load the card and `weights.pt` beside it. Raise ValueError if the sha256 differs."""
    path = Path(card_path)
    card = load_model_card(path)
    weights = path.parent / "weights.pt"
    if not weights.is_file():
        raise ValueError("weights file is missing")
    digest = sha256_file(weights)
    if digest != card["weights_sha256"]:
        raise ValueError("weights sha256 does not match the card")
    return card, weights, digest


def plan_flights(surveys_file, roots, exclude) -> tuple[list[tuple[str, Path]], int, int]:
    """Return (flight, folder) pairs to score, plus excluded and missing counts.

    Survey lines and roots are resolved the same way as ``symsorter blind-slices``.
    An empty exclude list means ``*/GRAV/*``. Excluded lines are not opened.
    """
    patterns = tuple(exclude) if exclude else ("*/GRAV/*",)
    excluded = 0
    missing = 0
    planned: list[tuple[str, Path]] = []
    for line, parts in _survey_lines(Path(surveys_file)):
        if _excluded(line, patterns):
            excluded += 1
            continue
        folder = _locate(parts, roots)
        if folder is None:
            missing += 1
            continue
        planned.append((parts[-1], folder))
    return planned, excluded, missing


def count_frames(folder) -> int:
    """Top-level ``*.jpg`` / ``*.JPG`` files, as ``predict_fast.py`` lists them."""
    return sum(1 for path in Path(folder).iterdir() if path.suffix.lower() == ".jpg")


def count_lines(jsonl) -> int:
    """Complete JSON lines only. A torn last line does not count."""
    path = Path(jsonl)
    if not path.is_file():
        return 0
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            try:
                json.loads(text)
            except json.JSONDecodeError:
                continue
            count += 1
    return count


def write_manifest(dets_dir, card_sha, weights_sha, thr, commit, flights: dict) -> Path:
    """Write ``manifest.json`` via a temp file in the same directory, then rename."""
    directory = Path(dets_dir)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": DETS_MANIFEST_SCHEMA,
        "card_sha256": card_sha,
        "weights_sha256": weights_sha,
        "thr": thr,
        "script": SCRIPT_REL,
        "script_commit": commit,
        "settings": dict(RUN_SETTINGS),
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "flights": {
            str(flight): {"frames": int(info["frames"]), "lines": int(info["lines"])}
            for flight, info in flights.items()
        },
    }
    destination = directory / "manifest.json"
    fd, name = tempfile.mkstemp(prefix=".manifest-", suffix=".json", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        os.replace(name, destination)
    except Exception:
        Path(name).unlink(missing_ok=True)
        raise
    return destination


def _complete(frames: int, lines: int, limit) -> bool:
    return limit is None and frames > 0 and lines == frames


def run_all(
    flights, dets_dir, weights, thr, predict, *,
    card_sha, weights_sha, commit, limit=None,
) -> dict:
    """Score each flight, rewriting the manifest after every one.

    ``predict(folder, weights, out_jsonl, thr, log_path)`` returns an exit code.
    A non-zero code stops the loop after that flight's current line count is recorded.
    A flight with no JPEGs is recorded as 0/0 and the predictor is not started.
    ``--limit`` never counts as complete.
    """
    directory = Path(dets_dir)
    directory.mkdir(parents=True, exist_ok=True)
    logs = directory / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    recorded: dict[str, dict[str, int]] = {}
    results = []
    stopped = False
    for index, (flight, folder) in enumerate(flights, start=1):
        out_jsonl = directory / f"{flight}.jsonl"
        log_path = logs / f"{index}.log"
        frames = count_frames(folder)
        lines = count_lines(out_jsonl)
        code = 0
        if frames > 0 and not _complete(frames, lines, limit):
            code = int(predict(Path(folder), Path(weights), out_jsonl, float(thr), log_path))
            lines = count_lines(out_jsonl)
        recorded[flight] = {"frames": int(frames), "lines": int(lines)}
        write_manifest(directory, card_sha, weights_sha, thr, commit, recorded)
        results.append({
            "index": index,
            "frames": int(frames),
            "lines": int(lines),
            "complete": _complete(frames, lines, limit),
            "code": code,
        })
        if code != 0:
            stopped = True
            break
    return {"flights": recorded, "results": results, "stopped": stopped}


def _porcelain_paths(line: str) -> list[str]:
    if len(line) < 4:
        return []
    rest = line[3:].strip()
    if not rest:
        return []
    parts = rest.split(" -> ") if " -> " in rest else [rest]
    paths = []
    for part in parts:
        part = part.strip()
        if len(part) >= 2 and part[0] == '"' and part[-1] == '"':
            part = part[1:-1]
        if part:
            paths.append(part.replace("\\", "/"))
    return paths


def watched_changes(porcelain: str) -> list[str]:
    """Paths from ``git status --porcelain`` that the scoring commit would not describe."""
    found = []
    for line in porcelain.splitlines():
        for path in _porcelain_paths(line):
            if path == _WATCHED_FILE or path.startswith(_WATCHED_DIR):
                found.append(path)
    return found


def refuse_dirty(git_status) -> None:
    """Raise ValueError when scoring code has uncommitted changes."""
    dirty = watched_changes(git_status())
    if dirty:
        raise ValueError("uncommitted changes: " + ", ".join(dirty))


def git_status_porcelain() -> str:
    try:
        return subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=Path(__file__).resolve().parents[2],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("git status failed") from exc


def git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
