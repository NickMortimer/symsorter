"""marks-queue: cut blind review thumbnails for the entries a reviewer has not judged."""
from __future__ import annotations

import random
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer

from symsorter.blind.reviewers import ID_RE
from symsorter.commands.marks import (
    CommandError, _guarded, _in_sealed_folder, _is_inside, _load_seal,
    _require_valid)
from symsorter.marks.queue import NPZ_NAME, CLASSES_NAME, build_queue, entries_to_judge
from symsorter.marks.register import read_open_register, register_path


@_guarded("queue")
def marks_queue_command(survey: Path, sealed: Path, reviewer: str, out: Path,
                        seed: Optional[int] = None) -> None:
    survey, out = Path(survey), Path(out)
    flight = survey.name
    seal = _load_seal(sealed, flight)
    if not ID_RE.fullmatch(reviewer or ""):
        raise CommandError("--reviewer must be a registered reviewer id (R-XXXX)")
    if _in_sealed_folder(seal, out):
        raise CommandError("--out is inside a sealed survey folder; refused")
    if _is_inside(out, survey):
        raise CommandError("--out must not be inside --survey")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise CommandError("--out already holds files; use a new folder")
    if not survey.is_dir():
        raise CommandError("survey folder not found")
    reg = register_path(survey)
    if not reg.exists():
        raise CommandError("register file not found")
    _, rows = read_open_register(reg, flight, seal)
    _require_valid(rows)
    todo, judged = entries_to_judge(rows, reviewer)
    rng = random.Random(seed) if seed is not None \
        else random.Random(secrets.randbits(64))
    if todo:
        from symsorter.review import encode
        encoder = encode.DinoEncoder()
    else:
        encoder = None
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    report = build_queue(survey, flight, rows, reviewer, out, seal, encoder,
                         now, rng)
    for name in ("queued", "already_judged", "no_image", "unreadable_image",
                 "not_this_survey", "wider_than_thumb"):
        typer.echo("%s: %d" % (name, getattr(report, name)))
    if report.queued:
        typer.echo("open %s in the grid and load %s" % (
            out / NPZ_NAME, out / CLASSES_NAME))
