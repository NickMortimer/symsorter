"""Reference thumbnails across every golden class: labels, score ranges, score weight."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Dict, List, Optional, Tuple, Union

import numpy as np

from symsorter.review.engine import RefSpec
from symsorter.review.golden import load_golden

DEFAULT_SCORE_WEIGHT = 0.8
AUTO_K = 50
TURTLE_CLASS = "turtle"
REJECT_CLASS = "reject"  # reserved golden class: its references rank, a click marks reject


@dataclass(frozen=True)
class Reference:
    id: str
    cls: str
    label: str
    version: str
    emb: np.ndarray
    thumb: Path
    score_range: Union[None, str, Tuple[float, float]]
    score_weight: float
    sort: str = "high"  # the class's sort from its manifest (high | low | look)


def is_turtle(ref: Reference) -> bool:
    """The one definition of "turtle": a reference of the golden class ``turtle`` (any label)."""
    return ref.cls == TURTLE_CLASS


def is_reject(ref: Reference) -> bool:
    """A reference of the reserved golden class ``reject``: sorts like a class, but what it
    stamps is a reject mark, never a label."""
    return ref.cls == REJECT_CLASS


def label_is_turtle(label: Optional[str], turtle_labels: Collection[str],
                    ref_labels: Collection[str]) -> bool:
    """Whether a (truth) label means turtle. A label carried by a reference is turtle iff it is
    the label of a turtle-class reference (``turtle_labels``); a label no reference carries
    falls back to its name starting with "turtle"."""
    if label is None:
        return False
    if label in ref_labels:
        return label in turtle_labels
    return label.startswith(TURTLE_CLASS)


def _vnum(p: Path) -> int:
    return int(p.name[1:])


def _versions(cls_dir: Path) -> List[Path]:
    return sorted((p for p in cls_dir.iterdir()
                   if p.is_dir() and re.fullmatch(r"v\d+", p.name)), key=_vnum)


def load_references(golden_root: Path, versions: Optional[Dict[str, str]] = None,
                    pinned_only: bool = False) -> Tuple[List[Reference], Dict[str, str]]:
    """References of every golden class (newest version unless pinned in ``versions``).
    With ``pinned_only`` only the classes in ``versions`` are read, so a class added later
    (even a malformed one) can't get in the way of resuming. FileNotFoundError names a
    pinned version that is gone."""
    golden_root = Path(golden_root)
    versions = versions or {}
    classes = sorted((p for p in golden_root.iterdir() if p.is_dir() and _versions(p)
                      and (not pinned_only or p.name in versions)),
                     key=lambda p: (p.name != TURTLE_CLASS, p.name)) if golden_root.is_dir() else []
    for cls in versions:
        if not (golden_root / cls / versions[cls]).is_dir():
            raise FileNotFoundError(f"golden version {versions[cls]} not found for class {cls!r} "
                                    f"under {golden_root}")
    refs: List[Reference] = []
    used: Dict[str, str] = {}
    for cls_dir in classes:
        cls = cls_dir.name
        vdir = cls_dir / versions[cls] if cls in versions else _versions(cls_dir)[-1]
        g = load_golden(vdir)
        for label in g.labels:  # "reject" is the reject class's label and no one else's
            if (cls == REJECT_CLASS) != (label == REJECT_CLASS):
                raise ValueError(f"golden class {cls!r} has an item labelled {label!r}: the "
                                 f"label {REJECT_CLASS!r} belongs to class {REJECT_CLASS!r} only")
        used[cls] = vdir.name
        weight = DEFAULT_SCORE_WEIGHT if g.score_weight is None else g.score_weight
        for i, gid in enumerate(g.ids):
            refs.append(Reference(gid, cls, g.labels[i], g.version, g.emb[i], g.thumbs[i],
                                  g.score_ranges[i], weight, g.sort))
    return refs, used


def resolve_range(ref: Reference, emb: np.ndarray, scores: np.ndarray, k: int = AUTO_K
                  ) -> Optional[Tuple[float, float]]:
    """None = no range; a tuple is returned as given; "auto" = 10th-90th percentile of the
    detector scores of the k candidates most similar (cosine) to the reference."""
    r = ref.score_range
    if r is None:
        return None
    if r != "auto":
        return r
    scores = np.asarray(scores, dtype=np.float64)
    ok = np.flatnonzero(~np.isnan(scores))  # human-added candidates have no score
    if ok.size == 0:
        return None
    sim = np.asarray(emb, dtype=np.float32)[ok] @ np.asarray(ref.emb, dtype=np.float32)
    near = ok[np.argsort(-sim)[:k]]
    lo, hi = np.percentile(scores[near], [10, 90])
    return float(lo), float(hi)


def ref_specs(refs: List[Reference], emb: np.ndarray, scores: np.ndarray) -> List[RefSpec]:
    """Engine reference specs for these candidates (score ranges resolved against them)."""
    return [RefSpec(r.id, r.label, r.emb, resolve_range(r, emb, scores), r.score_weight,
                    r.cls, r.sort) for r in refs]


def check_encoders(candidates_encoder: str, emb_encoder: str, golden_root: Path,
                   versions: Dict[str, str]) -> None:
    """ValueError unless embeddings and every used golden class match the candidates' encoder."""
    if emb_encoder != candidates_encoder:
        raise ValueError(f"encoder mismatch: candidates {candidates_encoder!r}, "
                         f"embeddings {emb_encoder!r}")
    for cls, v in versions.items():
        g = load_golden(Path(golden_root) / cls / v)
        if g.encoder != candidates_encoder:
            raise ValueError(f"encoder mismatch: candidates {candidates_encoder!r}, "
                             f"golden {cls}/{v} {g.encoder!r}")
