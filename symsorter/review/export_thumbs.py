"""Export a flight's context crops so the grid can open the flight folder."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from symsorter.items import Item, write_items
from symsorter.review.contract import (
    Candidate,
    ContractError,
    combined,
    load_candidates,
    load_embeddings,
)
from symsorter.review.crops import CONTEXT_PX, crop_pair

_NPZ_NAME = "encoding_dinov3_000.npz"


def export_thumbs(
    flight_dir: Path, frame_path: Callable[[Candidate], Path | None]
) -> int:
    """Write thumbs, ``items.json`` and the grid npz. Returns thumbs written.

    An existing ``thumbs/`` loses the previous export's ``*.jpg``,
    ``items.json`` and ``encoding_*.npz`` first. Other files in that folder
    stay. JPEGs are the context crop. Vectors are ``combined(tight, context)``
    from the flight's ``embeddings.npz`` (no re-encode). ``#`` in a candidate
    id becomes ``~`` in the file name; ``items.json`` keeps the real id. A
    missing or unreadable frame is skipped.
    """
    flight_dir = Path(flight_dir)
    candidates = load_candidates(flight_dir / "candidates.json")
    ids, tight, context, _encoder = load_embeddings(flight_dir / "embeddings.npz")
    row = {cid: i for i, cid in enumerate(ids)}
    ready = []
    for cand in candidates.items:
        found = frame_path(cand)
        if found is None or not Path(found).is_file():
            continue
        if cand.id not in row:
            raise ContractError(
                f"{flight_dir / 'embeddings.npz'}: no row for candidate {cand.id!r}"
            )
        ready.append((cand, Path(found)))
    names = [_thumb_name(cand.id) for cand, _path in ready]
    if len(names) != len(set(names)):
        raise ContractError("thumb filenames collide after replacing '#'")

    thumbs = flight_dir / "thumbs"
    _clear_previous_export(thumbs)
    saved: list[tuple[Candidate, str]] = []
    tight_rows = []
    context_rows = []
    for (cand, path), name in zip(ready, names):
        try:
            with Image.open(path) as img:
                _, ctx = crop_pair(img, cand.box)
                ctx.load()
        except OSError:
            continue
        thumbs.mkdir(parents=True, exist_ok=True)
        ctx.save(thumbs / name, quality=92)
        saved.append((cand, name))
        tight_rows.append(tight[row[cand.id]])
        context_rows.append(context[row[cand.id]])

    items = [
        Item(
            file=name,
            id=cand.id,
            survey=candidates.survey_id,
            flight=candidates.flight,
            frame_stem=cand.frame_stem,
            box=tuple(float(v) for v in cand.box),
            score=None if cand.score is None else float(cand.score),
            group=cand.group,
        )
        for cand, name in saved
    ]
    write_items(thumbs, items, candidates.encoder, "detector")
    if saved:
        vectors = combined(np.stack(tight_rows), np.stack(context_rows))
        from symsorter.clip_encode import save_folder_embeddings

        save_folder_embeddings(
            thumbs / _NPZ_NAME,
            {name: vectors[i] for i, (_cand, name) in enumerate(saved)},
            {name: (CONTEXT_PX, CONTEXT_PX) for _cand, name in saved},
            crop_size=0,
            model_type="dinov3",
        )
    return len(saved)


def _clear_previous_export(thumbs: Path) -> None:
    """Drop the files this export writes, and nothing else."""
    if not thumbs.is_dir():
        return
    for path in list(thumbs.iterdir()):
        if not path.is_file():
            continue
        name = path.name
        if name.endswith(".jpg") or name == "items.json" or (
            name.startswith("encoding_") and name.endswith(".npz")
        ):
            path.unlink()


def _thumb_name(candidate_id: str) -> str:
    return candidate_id.replace("#", "~") + ".jpg"
