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
             score_weight: Optional[float] = None, encoder: str = ENC, seed: int = 0,
             lib_extra: Optional[dict] = None) -> Path:
    """Write <root>/golden/<cls>/<version>/ (manifest, thumbs, embeddings); items are dicts of
    extra per-item manifest keys (label, score_range); ``lib_extra`` adds library-level keys."""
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
    m.update(lib_extra or {})
    (vdir / "manifest.json").write_text(json.dumps(m))
    save_embeddings(vdir / "embeddings.npz", ids, unit(rng.normal(size=(len(ids), 8))),
                    unit(rng.normal(size=(len(ids), 8))), encoder)
    return vdir


def _synthetic_poses_and_looks(photos, objects):
    """photos: [(stem, e, n, yaw, time)]; objects: [(e, n)] fixed ground points seen in every photo.
    Looks are placed via the inverse of a nadir camera, then projected back with `project`."""
    from symsorter.review.grouping import Look
    from symsorter.review.pose import Pose, project
    poses, looks = {}, []
    h, f, cx, cy = 50.0, 1000.0, 500.0, 400.0
    for stem, e, n, yaw, t in photos:
        p = Pose(stem, e, n, h, yaw, 0.0, 0.0, f, f, cx, cy, 0.0, 0.0, 0.0, t)
        poses[stem] = p
        a = np.radians(yaw)
        for k, (oe, on) in enumerate(objects):
            de, dn = oe - e, on - n
            right = de * np.cos(a) - dn * np.sin(a)
            fwd = de * np.sin(a) + dn * np.cos(a)
            ge, gn = project(p, cx + f * right / h, cy - f * fwd / h)
            looks.append(Look(f"{stem}#{k}", stem, ge, gn, 0.9))
    return poses, looks


def synthetic_line(n_photos=4, step=14.0, objects=((0.0, 0.0),)):
    """Photos on a straight northward track, 2 s apart; objects at fixed ground points."""
    photos = [(f"p{i}", 0.0, -1.5 * step + i * step, 0.0, 2.0 * i) for i in range(n_photos)]
    return _synthetic_poses_and_looks(photos, list(objects))


def synthetic_two_lines():
    """One flight: a northward line, a 10 s turn, then a southward line 6 m east over the same object."""
    up = [(f"u{i}", 0.0, i * 14.0, 0.0, 2.0 * i) for i in range(4)]
    down = [(f"d{i}", 6.0, (3 - i) * 14.0, 180.0, 16.0 + 2.0 * i) for i in range(4)]
    return _synthetic_poses_and_looks(up + down, [(3.0, 20.0)])


D = 8  # embedding width for engine tests


def _seeded_unit(n: int, seed: int) -> np.ndarray:
    return unit(np.random.default_rng(seed).normal(size=(n, D))).astype(np.float32)


def ref(rid: str, label: str, score_range=None, weight: float = 0.8, emb=None,
        cls: str = "", sort: str = "high"):
    """A RefSpec with a small random unit embedding fixed by its id."""
    from symsorter.review.engine import RefSpec
    if emb is None:
        emb = _seeded_unit(1, 1000 + sum(map(ord, rid)))[0]
    return RefSpec(rid, label, np.asarray(emb, dtype=np.float32), score_range, weight, cls, sort)


def engine(groups=None, scores=None, refs=None, tiles=2, active=None, emb=None, seed=0):
    """A ReviewEngine over candidates c0..c{n-1}; default one turtle_deep reference, no range."""
    from symsorter.review.engine import ReviewEngine
    n = len(scores if scores is not None else groups)
    if scores is None:
        scores = list(np.random.default_rng(seed).random(n))
    if groups is None:
        groups = [None] * n
    if refs is None:
        refs = [ref("t", "turtle_deep")]
    emb = _seeded_unit(n, seed) if emb is None else np.asarray(emb, dtype=np.float32)
    return ReviewEngine([f"c{k}" for k in range(n)], scores, emb, groups, refs, tiles,
                        (refs[0].id if refs else "t") if active is None else active)
