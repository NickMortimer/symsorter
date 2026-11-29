"""Merge SAM draft outlines (from ``outline-sam-drafts``) into thumb folders.

Only thumbs that are still unoutlined at merge time receive drafts; hand-drawn and locked
outlines are never overwritten.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Iterator, List

import typer
from PIL import Image

from symsorter.outline.export_labelme import (
    extract_polygons,
    labelme_path_for_thumb,
    load_labelme_json,
    set_turtle_polygons,
)
from symsorter.outline.sam_drafts import draft_eligibility

COUNT_KEYS = ("merged", "skipped_has_outline", "no_thumb", "bad_entry")


def _iter_drafts(source: Path) -> Iterator[tuple[str, str, dict[str, Any] | None]]:
    """Yield ``(folder, stem, doc)`` for each ``<folder>/<stem>.json``; ``report.json`` ignored.

    ``doc`` is None for an entry that is not valid JSON or not a JSON object.
    """
    def parse(text: str | bytes) -> dict[str, Any] | None:
        try:
            doc = json.loads(text)
        except ValueError:
            return None
        return doc if isinstance(doc, dict) else None

    def parts_of(name: str):
        parts = PurePosixPath(name).parts
        if len(parts) != 2 or not parts[1].endswith(".json"):
            return None
        return parts[0], parts[1][: -len(".json")]

    if source.is_dir():
        for p in sorted(source.glob("*/*.json")):
            yield p.parent.name, p.stem, parse(p.read_bytes())
        return
    with zipfile.ZipFile(source) as zf:
        for name in sorted(zf.namelist()):
            parts = parts_of(name)
            if parts is None:
                continue
            yield parts[0], parts[1], parse(zf.read(name))


def merge_drafts(source: Path, thumbs: List[Path], *, redo: bool = False) -> dict[str, int]:
    """Write drafts from ``source`` (zip or folder) next to thumbs that are still unoutlined."""
    names = [Path(t).name for t in thumbs]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise typer.BadParameter(
            f"--thumbs folders share the folder name {', '.join(dupes)}; names must be unique"
        )
    folders = {n: Path(t) for n, t in zip(names, thumbs)}
    counts = {k: 0 for k in COUNT_KEYS}
    for folder, stem, doc in _iter_drafts(Path(source)):
        if doc is None:
            counts["bad_entry"] += 1
            continue
        thumb = folders[folder] / f"{stem}.jpg" if folder in folders else None
        if thumb is None or not thumb.is_file():
            counts["no_thumb"] += 1
            continue
        json_path = labelme_path_for_thumb(thumb)
        if draft_eligibility(json_path, redo=redo) != "eligible":
            counts["skipped_has_outline"] += 1
            continue
        with Image.open(thumb) as img:
            width, height = img.size
        set_turtle_polygons(
            json_path,
            extract_polygons(doc, label="turtle"),
            image_path=thumb.name,
            image_height=height,
            image_width=width,
        )
        counts["merged"] += 1
    return counts


def outline_merge_drafts_command(*, zip_path: Path, thumbs: List[Path], redo_drafts: bool = False) -> int:
    if not Path(zip_path).exists():
        raise typer.BadParameter(f"not found: {zip_path}")
    counts = merge_drafts(Path(zip_path), thumbs, redo=redo_drafts)
    typer.echo("Counts: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    return 0
