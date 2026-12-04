"""Shared builders for review tests."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from symsorter.review.contract import GOLDEN_SCHEMA, save_embeddings

ENC = "test-enc"


def unit(a: np.ndarray) -> np.ndarray:
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def make_lib(root: Path, cls: str, version: str, items: list, *, score_range="__unset__",
             score_weight: Optional[float] = None, encoder: str = ENC, seed: int = 0) -> Path:
    """Write <root>/golden/<cls>/<version>/ (manifest, thumbs, embeddings); items are dicts of
    extra per-item manifest keys (label, score_range)."""
    rng = np.random.default_rng(seed)
    vdir = Path(root) / "golden" / cls / version
    (vdir / "thumbs").mkdir(parents=True, exist_ok=True)
    ids = [f"{cls}_{version}_{k}" for k in range(len(items))]
    for g in ids:
        Image.new("RGB", (8, 8)).save(vdir / "thumbs" / f"{g}.jpg")
    m = {"schema": GOLDEN_SCHEMA, "version": version, "class": cls, "encoder": encoder,
         "items": [{"id": g, "thumb": f"thumbs/{g}.jpg", "flight": "G", "frame_stem": g,
                    "box": [0, 0, 8, 8], "view": "surface", **extra}
                   for g, extra in zip(ids, items)]}
    if score_range != "__unset__":
        m["score_range"] = score_range
    if score_weight is not None:
        m["score_weight"] = score_weight
    (vdir / "manifest.json").write_text(json.dumps(m))
    save_embeddings(vdir / "embeddings.npz", ids, unit(rng.normal(size=(len(ids), 8))),
                    unit(rng.normal(size=(len(ids), 8))), encoder)
    return vdir
