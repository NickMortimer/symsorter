"""File contract for the review-session feature.

Pure Python (plus numpy): candidates.json, embeddings.npz, decisions.jsonl.
Box coordinates are full-frame pixels.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

CANDIDATES_SCHEMA = "symsorter.review_candidates/1"
DECISIONS_SCHEMA = "symsorter.review_decisions/1"
GOLDEN_SCHEMA = "symsorter.review_golden/1"

Box = Tuple[float, float, float, float]


class ContractError(ValueError):
    """A contract file is malformed or has an unknown schema."""


def make_id(frame_stem: str, k: int, extra: bool = False) -> str:
    return f"{frame_stem}#{'x' if extra else ''}{k}"


@dataclass(frozen=True)
class Candidate:
    id: str
    frame_stem: str
    box: Box
    score: Optional[float]
    source: str = "detector"
    line: Optional[int] = None
    frame_index: Optional[int] = None
    e: Optional[float] = None
    n: Optional[float] = None


@dataclass(frozen=True)
class Candidates:
    flight: str
    survey_id: str
    detector: str
    weights: str
    score_floor: float
    encoder: str
    items: Tuple[Candidate, ...]
    version: str = ""


def _cand_dict(c: Candidate) -> Dict[str, Any]:
    return {
        "id": c.id, "frame_stem": c.frame_stem, "box": [float(v) for v in c.box],
        "score": c.score, "source": c.source, "line": c.line,
        "frame_index": c.frame_index, "e": c.e, "n": c.n,
    }


def _cands_dict(c: Candidates) -> Dict[str, Any]:
    """The file dict without candidates_version."""
    return {
        "schema": CANDIDATES_SCHEMA, "flight": c.flight, "survey_id": c.survey_id,
        "detector": c.detector, "weights": c.weights, "score_floor": c.score_floor,
        "encoder": c.encoder, "items": [_cand_dict(i) for i in c.items],
    }


def candidates_version(c: Candidates) -> str:
    blob = json.dumps(_cands_dict(c), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def write_candidates(path: Path, c: Candidates) -> Candidates:
    path = Path(path)
    filled = dataclasses.replace(c, version=candidates_version(c))
    d = _cands_dict(filled)
    d["candidates_version"] = filled.version
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return filled


def load_candidates(path: Path) -> Candidates:
    path = Path(path)
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ContractError(f"{path}: invalid JSON ({e})") from e
    if not isinstance(d, dict):
        raise ContractError(f"{path}: top level must be an object")
    if d.get("schema") != CANDIDATES_SCHEMA:
        raise ContractError(f"{path}: unknown schema {d.get('schema')!r}, expected {CANDIDATES_SCHEMA!r}")
    try:
        items = tuple(
            Candidate(
                id=i["id"], frame_stem=i["frame_stem"],
                box=tuple(float(v) for v in i["box"]),  # type: ignore[arg-type]
                score=None if i.get("score") is None else float(i["score"]),
                source=i.get("source", "detector"), line=i.get("line"),
                frame_index=i.get("frame_index"), e=i.get("e"), n=i.get("n"),
            )
            for i in d["items"]
        )
        c = Candidates(d["flight"], d["survey_id"], d["detector"], d["weights"],
                       float(d["score_floor"]), d["encoder"], items)
        stored = d["candidates_version"]
    except (KeyError, TypeError, ValueError) as e:
        raise ContractError(f"{path}: malformed candidates ({e!r})") from e
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise ContractError(f"{path}: duplicate candidate ids")
    if stored != candidates_version(c):
        raise ContractError(f"{path}: candidates_version mismatch (file edited after writing?)")
    return dataclasses.replace(c, version=stored)


def save_embeddings(path: Path, ids: List[str], tight: np.ndarray, context: np.ndarray,
                    encoder: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, ids=np.array(ids, dtype=str), tight=np.asarray(tight),
                 context=np.asarray(context), encoder=np.array(encoder))
    os.replace(tmp, path)


def load_embeddings(path: Path) -> Tuple[List[str], np.ndarray, np.ndarray, str]:
    with np.load(Path(path), allow_pickle=False) as z:
        return ([str(s) for s in z["ids"]], z["tight"], z["context"], str(z["encoder"]))


def combined(tight: np.ndarray, context: np.ndarray) -> np.ndarray:
    """Concatenate L2-normalised tight and context vectors, then L2-normalise the row."""
    def unit(a: np.ndarray) -> np.ndarray:
        a = np.asarray(a, dtype=np.float32)
        return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    return unit(np.concatenate([unit(tight), unit(context)], axis=1))


@dataclass(frozen=True)
class DecisionRow:
    flight: str
    cls: str
    candidates_version: str
    golden_version: str
    blend: float
    grid: Tuple[int, int]
    reviewer: str
    time: str
    screen: int
    key: str
    shown: Tuple[str, ...]
    positive: Tuple[str, ...]
    unsure: Tuple[str, ...]
    seed_added: Optional[str]
    zoom: Optional[int] = None
    undo: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": DECISIONS_SCHEMA, "flight": self.flight, "class": self.cls,
            "candidates_version": self.candidates_version, "golden_version": self.golden_version,
            "blend": self.blend, "grid": list(self.grid), "reviewer": self.reviewer,
            "time": self.time, "screen": self.screen, "key": self.key,
            "shown": list(self.shown), "positive": list(self.positive),
            "unsure": list(self.unsure), "seed_added": self.seed_added,
            "zoom": self.zoom, "undo": self.undo,
        }

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "DecisionRow":
        if d.get("schema") != DECISIONS_SCHEMA:
            raise ContractError(f"unknown schema {d.get('schema')!r}, expected {DECISIONS_SCHEMA!r}")
        try:
            return DecisionRow(
                flight=d["flight"], cls=d["class"], candidates_version=d["candidates_version"],
                golden_version=d["golden_version"], blend=float(d["blend"]),
                grid=(int(d["grid"][0]), int(d["grid"][1])), reviewer=d["reviewer"],
                time=d["time"], screen=int(d["screen"]), key=d["key"],
                shown=tuple(d["shown"]), positive=tuple(d["positive"]), unsure=tuple(d["unsure"]),
                seed_added=d.get("seed_added"), zoom=d.get("zoom"), undo=d.get("undo"),
            )
        except (KeyError, TypeError, ValueError, IndexError) as e:
            raise ContractError(f"malformed decision row ({e!r})") from e


def append_decision(path: Path, row: DecisionRow) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        data = path.read_bytes()
        if not data.endswith(b"\n"):
            cut = data.rfind(b"\n") + 1
            try:
                ok = isinstance(json.loads(data[cut:].decode("utf-8")), dict)
            except ValueError:
                ok = False
            if ok:
                with open(path, "ab") as tf:
                    tf.write(b"\n")
            else:
                warnings.warn(f"{path}: dropping torn final line before append", UserWarning)
                with open(path, "r+b") as tf:
                    tf.truncate(cut)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row.to_dict()) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_decisions(path: Path) -> List[DecisionRow]:
    path = Path(path)
    if not path.exists():
        return []
    lines = [(i, ln) for i, ln in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
             if ln.strip()]
    out: List[DecisionRow] = []
    for n, (i, ln) in enumerate(lines):
        where = f"{path}:{i}"
        try:
            d = json.loads(ln)
        except json.JSONDecodeError as e:
            if n == len(lines) - 1:
                warnings.warn(f"{where}: ignoring torn final line", UserWarning)
                continue
            raise ContractError(f"{where}: invalid JSON ({e})") from e
        if not isinstance(d, dict):
            raise ContractError(f"{where}: row must be a JSON object")
        try:
            out.append(DecisionRow.from_dict(d))
        except ContractError as e:
            raise ContractError(f"{where}: {e}") from e
    return out
