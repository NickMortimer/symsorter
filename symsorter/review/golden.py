"""Golden library for the review session: shortlist candidates, finalise Nick's picks, load."""
from __future__ import annotations

import csv
import json
import shutil
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from symsorter.outline.frames import FrameResolver
from symsorter.outline.survey_lists import SurveyLists, flights_from_ids
from symsorter.review.contract import (
    GOLDEN_SCHEMA, SORTS, ContractError, combined, load_embeddings, save_embeddings,
)
from symsorter.review.crops import CONTEXT_PX, crop_pair
from symsorter.review.encode import Encoder

VIEWS = ("surface", "deep")
GOLDEN_CLASS = "golden"
_BATCH = 256


def _site(flight: str) -> str:
    return flight.split("_", 1)[0]


def _stem(original_image: str) -> str:
    return Path(original_image.replace("\\", "/")).stem


def _nearest(emb: np.ndarray, members: List[int], point: np.ndarray, taken: set):
    best, best_d = None, None
    for i in members:
        if i in taken:
            continue
        d = float(np.sum((emb[i] - point) ** 2))
        if best_d is None or d < best_d:
            best, best_d = i, d
    return best


def shortlist(thumb_roi: Path, split_json: Path, sealed: Path, survey_roots: List[Path],
              out_dir: Path, encoder: Encoder, k: int = 12, side: str = "train",
              exclude_sites: Collection[str] = ("GRAV",)) -> dict:
    from sklearn.cluster import KMeans

    out_dir = Path(out_dir)
    split = json.loads(Path(split_json).read_text(encoding="utf-8"))
    side_flights = flights_from_ids(split.get(side, []))
    lists, _ = SurveyLists.from_files(Path(sealed), None, strict=True)
    excluded_sites = set(exclude_sites)
    resolver = FrameResolver([Path(r) for r in survey_roots], strict=True)

    with open(thumb_roi, newline="", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    counts = {"rows": len(all_rows), "used": 0, "frame_missing": 0, "selected": 0}

    by_frame: Dict[tuple, list] = defaultdict(list)
    for idx, r in enumerate(all_rows):
        flight = r["flight"]
        if (r.get("status") != "ok" or r.get("view") not in VIEWS
                or flight not in side_flights or flight in lists.sealed
                or _site(flight) in excluded_sites):
            continue
        by_frame[(flight, _stem(r["original_image"]))].append((idx, r))

    meta: List[dict] = []
    tights: List[np.ndarray] = []
    contexts: List[np.ndarray] = []
    pend_t: List[Image.Image] = []
    pend_c: List[Image.Image] = []

    def flush():
        if pend_t:
            tights.append(np.asarray(encoder(pend_t), np.float32))
            contexts.append(np.asarray(encoder(pend_c), np.float32))
            pend_t.clear()
            pend_c.clear()

    paths: Dict[tuple, Path] = {}
    for (flight, stem), rows in by_frame.items():
        path = resolver.find(flight, stem)
        if path is None:
            counts["frame_missing"] += len(rows)
            continue
        paths[(flight, stem)] = path
        with Image.open(path) as im:
            im.load()
            for idx, r in rows:
                box = tuple(float(r[c]) for c in ("x1", "y1", "x2", "y2"))
                t, c = crop_pair(im, box)
                pend_t.append(t)
                pend_c.append(c)
                meta.append({"id": f"{stem}#g{idx}", "flight": flight, "frame_stem": stem,
                             "box": list(box), "view": r["view"]})
                if len(pend_t) >= _BATCH:
                    flush()
    flush()
    counts["used"] = len(meta)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "thumbs").mkdir(exist_ok=True)
    if not meta:
        (out_dir / "shortlist.json").write_text(
            json.dumps({"encoder": encoder.name, "items": []}), encoding="utf-8")
        return counts

    tight = np.concatenate(tights)
    context = np.concatenate(contexts)
    save_embeddings(out_dir / "embeddings.npz", [m["id"] for m in meta], tight, context, encoder.name)
    emb = combined(tight, context)
    n = len(meta)

    reasons: Dict[int, str] = {}
    taken: set = set()
    kk = min(k, n)
    km = KMeans(n_clusters=kk, n_init=10, random_state=0).fit(emb)
    for c in range(kk):
        members = [i for i in range(n) if km.labels_[i] == c]
        i = _nearest(emb, members, km.cluster_centers_[c], taken)
        if i is not None:
            reasons[i] = f"cluster {c}"
            taken.add(i)

    sides = np.array([max(m["box"][2] - m["box"][0], m["box"][3] - m["box"][1]) for m in meta])
    cutoff = float(np.percentile(sides, 25))
    groups: Dict[str, List[int]] = {}
    for v in VIEWS:
        groups[v] = [i for i in range(n) if meta[i]["view"] == v]
    for site in sorted({_site(m["flight"]) for m in meta}):
        groups[site] = [i for i in range(n) if _site(meta[i]["flight"]) == site]
    groups["small"] = [i for i in range(n) if sides[i] <= cutoff]
    for name, members in groups.items():
        if not members or any(i in taken for i in members):
            continue
        i = _nearest(emb, members, emb[members].mean(axis=0), taken)
        if i is not None:
            reasons[i] = f"coverage {name}"
            taken.add(i)

    items = []
    for i in sorted(reasons):
        m = meta[i]
        with Image.open(paths[(m["flight"], m["frame_stem"])]) as im:
            _, ctx = crop_pair(im, tuple(m["box"]))
        thumb = f"thumbs/{m['id']}.jpg"
        ctx.save(out_dir / thumb, quality=92)
        items.append({**m, "thumb": thumb, "reason": reasons[i]})
    (out_dir / "shortlist.json").write_text(
        json.dumps({"encoder": encoder.name, "items": items}, indent=1), encoding="utf-8")
    from symsorter.clip_encode import save_folder_embeddings
    row_of = {m["id"]: i for i, m in enumerate(meta)}
    save_folder_embeddings(
        out_dir / "grid.npz", {it["thumb"]: emb[row_of[it["id"]]] for it in items},
        {it["thumb"]: (CONTEXT_PX, CONTEXT_PX) for it in items}, model_type="dinov3")
    (out_dir / "classes.yaml").write_text(
        f"classes:\n  - name: {GOLDEN_CLASS}\n    class_id: 1\n    keystroke: \"1\"\n",
        encoding="utf-8")
    counts["selected"] = len(items)
    return counts


def finalise(shortlist_dir: Path, out_root: Path, cls: str = "turtle",
             labels: Optional[Dict[str, str]] = None) -> Path:
    shortlist_dir, out_root = Path(shortlist_dir), Path(out_root)
    sl = json.loads((shortlist_dir / "shortlist.json").read_text(encoding="utf-8"))
    coco = json.loads((shortlist_dir / "classifications.json").read_text(encoding="utf-8"))
    golden_ids = {c["id"] for c in coco.get("categories", []) if c.get("name") == GOLDEN_CLASS}
    name_of = {im["id"]: Path(im["file_name"]).name for im in coco.get("images", [])}
    picked = {name_of[a["image_id"]] for a in coco.get("annotations", [])
              if a.get("category_id") in golden_ids and a.get("image_id") in name_of}
    items = [it for it in sl["items"] if Path(it["thumb"]).name in picked]
    labels = labels or {}
    items = [{**it, "label": labels[Path(it["thumb"]).name]} if Path(it["thumb"]).name in labels
             else it for it in items]
    if not items:
        raise ValueError(f"no thumbs marked '{GOLDEN_CLASS}' in {shortlist_dir}/classifications.json")
    if not 6 <= len(items) <= 10:
        warnings.warn(f"{len(items)} golden picks; 6-10 is the recommended range", UserWarning)

    all_ids, tight, context, encoder = load_embeddings(shortlist_dir / "embeddings.npz")
    row_of = {i: n for n, i in enumerate(all_ids)}
    rows = [row_of[it["id"]] for it in items]

    cls_dir = out_root / cls
    n = 1
    while (cls_dir / f"v{n}").exists():
        n += 1
    vdir = cls_dir / f"v{n}"
    (vdir / "thumbs").mkdir(parents=True)
    for it in items:
        shutil.copy2(shortlist_dir / it["thumb"], vdir / "thumbs" / Path(it["thumb"]).name)
    save_embeddings(vdir / "embeddings.npz", [it["id"] for it in items],
                    tight[rows], context[rows], encoder)
    (vdir / "manifest.json").write_text(json.dumps(
        {"schema": GOLDEN_SCHEMA, "version": f"v{n}", "class": cls, "encoder": encoder,
         "items": items}, indent=1), encoding="utf-8")
    return vdir


ScoreRange = Union[None, str, Tuple[float, float]]


def _parse_range(v, where: str) -> ScoreRange:
    if v is None or v == "auto":
        return v
    if (isinstance(v, (list, tuple)) and len(v) == 2
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
            and v[0] <= v[1]):
        return (float(v[0]), float(v[1]))
    raise ContractError(f"{where}: score_range must be null, \"auto\" or [lo, hi], got {v!r}")


@dataclass(frozen=True)
class Golden:
    version: str
    cls: str
    encoder: str
    ids: tuple
    emb: np.ndarray
    thumbs: tuple
    score_weight: Optional[float] = None  # ranking weight on detector score; None = session default
    labels: tuple = ()  # per item; item "label" else the class
    score_ranges: tuple = ()  # per item: None | "auto" | (lo, hi); item, else library, else None
    sort: str = "high"  # "high" | "low" | "look": manifest "sort", else resolve_sort()


def resolve_sort(cls: str, score_weight: Optional[float]) -> str:
    """Sort of a class whose manifest names none: weight 0 -> look; turtle -> high; else look."""
    if score_weight == 0:
        return "look"
    return "high" if cls == "turtle" else "look"


def load_golden(version_dir: Path) -> Golden:
    version_dir = Path(version_dir)
    try:
        m = json.loads((version_dir / "manifest.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ContractError(f"{version_dir}: invalid manifest ({e})") from e
    if m.get("schema") != GOLDEN_SCHEMA:
        raise ContractError(f"{version_dir}: unknown schema {m.get('schema')!r}, expected {GOLDEN_SCHEMA!r}")
    try:
        ids = [it["id"] for it in m["items"]]
        thumbs = tuple(version_dir / "thumbs" / Path(it["thumb"]).name for it in m["items"])
        version, cls, encoder = m["version"], m["class"], m["encoder"]
    except (KeyError, TypeError) as e:
        raise ContractError(f"{version_dir}: malformed manifest ({e!r})") from e
    eids, tight, context, eenc = load_embeddings(version_dir / "embeddings.npz")
    if eids != ids:
        raise ContractError(f"{version_dir}: manifest ids do not match embeddings ids")
    if eenc != encoder:
        raise ContractError(f"{version_dir}: manifest encoder {encoder!r} != embeddings encoder {eenc!r}")
    sw = m.get("score_weight")
    if sw is not None and not (isinstance(sw, (int, float)) and 0.0 <= sw <= 1.0):
        raise ContractError(f"{version_dir}: score_weight must be a number in [0, 1], got {sw!r}")
    sort = m.get("sort")
    if sort is not None and sort not in SORTS:
        raise ContractError(f"{version_dir}: sort must be one of {SORTS}, got {sort!r}")
    labels = tuple(it.get("label") or cls for it in m["items"])
    lib = _parse_range(m["score_range"], f"{version_dir}") if "score_range" in m else None
    ranges = tuple(_parse_range(it["score_range"], f"{version_dir}: item {it['id']}")
                   if "score_range" in it else lib for it in m["items"])
    return Golden(version, cls, encoder, tuple(ids), combined(tight, context), thumbs,
                  None if sw is None else float(sw), labels, ranges,
                  sort if sort is not None else resolve_sort(cls, sw))
