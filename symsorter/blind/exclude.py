"""Land, beach and boat exclusion by kNN against the golden reject library.

Reject versions v1 and v2 are both read (newer wins on a shared item id). Every other
golden class contributes its newest version, labelled ``animal``. A look is land-like
when at least half-plus-one of its top-k cosine neighbours (3 of 5) are beach or boat.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from symsorter.review.contract import REJECT_CLASS, combined, load_embeddings
from symsorter.review.crops import crop_pair

LAND_KINDS = ("beach", "boat")
PROBE_PX = 96  # detector-sized box at the cell centre, the scale the golden crops were taken at

_VERSION_SUFFIX = re.compile(r"\s*\(v\d+\)\s*$")
_VERSION_DIR = re.compile(r"v\d+")


def kind_from_reason(reason: str) -> str:
    """Kind is the text before the first colon, without a trailing `` (vN)``."""
    head = str(reason).split(":", 1)[0]
    return _VERSION_SUFFIX.sub("", head).strip()


def _version_dirs(cls_dir: Path) -> list[Path]:
    if not cls_dir.is_dir():
        return []
    found = [p for p in cls_dir.iterdir() if p.is_dir() and _VERSION_DIR.fullmatch(p.name)]
    return sorted(found, key=lambda p: int(p.name[1:]))


def load_bank(golden_root: Path) -> tuple[np.ndarray, list[str], str]:
    """Combined embeddings, kind per row, and the encoder name.

    For ``reject``, read v2 and v1 (v2 wins when an item id is in both). For every other
    class, read only the newest version and label each row ``animal``. Item ids are unique
    in the returned bank.
    """
    golden_root = Path(golden_root)
    seen: set[str] = set()
    vectors: list[np.ndarray] = []
    kinds: list[str] = []
    encoder: str | None = None

    def take(vdir: Path, *, animal: bool) -> None:
        nonlocal encoder
        manifest = json.loads((vdir / "manifest.json").read_text(encoding="utf-8"))
        ids, tight, context, enc = load_embeddings(vdir / "embeddings.npz")
        stated = manifest.get("encoder")
        if stated is not None and stated != enc:
            raise ValueError(f"encoder mismatch: manifest {stated!r}, embeddings {enc!r}")
        if encoder is None:
            encoder = enc
        elif enc != encoder:
            raise ValueError(f"encoder mismatch: bank {encoder!r}, embeddings {enc!r}")
        emb = combined(tight, context)
        row_of = {item_id: emb[i] for i, item_id in enumerate(ids)}
        for item in manifest["items"]:
            item_id = item["id"]
            if item_id in seen:
                continue
            if item_id not in row_of:
                raise ValueError(f"no embedding for {item_id} in {vdir}")
            seen.add(item_id)
            vectors.append(row_of[item_id])
            kinds.append("animal" if animal else kind_from_reason(item.get("reason", "")))

    reject_versions = [p for p in _version_dirs(golden_root / REJECT_CLASS) if p.name in {"v1", "v2"}]
    for vdir in sorted(reject_versions, key=lambda p: int(p.name[1:]), reverse=True):
        take(vdir, animal=False)
    if golden_root.is_dir():
        classes = sorted((p for p in golden_root.iterdir() if p.is_dir() and p.name != REJECT_CLASS),
                         key=lambda p: p.name)
    else:
        classes = []
    for cls_dir in classes:
        versions = _version_dirs(cls_dir)
        if versions:
            take(versions[-1], animal=True)
    if not vectors:
        return np.zeros((0, 0), np.float32), [], encoder or ""
    return np.stack(vectors).astype(np.float32), kinds, encoder or ""


def probe_box(look) -> tuple[float, float, float, float]:
    """96 px square centred on the look's centre pixel ``(u, v)``."""
    half = PROBE_PX / 2
    return (look.u - half, look.v - half, look.u + half, look.v + half)


def check_encoder(bank_encoder: str, encoder) -> None:
    """Raise ValueError when the encoder's name is not the bank's."""
    name = getattr(encoder, "name", None)
    if name != bank_encoder:
        raise ValueError(f"encoder mismatch: bank {bank_encoder!r}, encoder {name!r}")


def _frame_path(image_path_of, frame: str) -> Path:
    if callable(image_path_of):
        return Path(image_path_of(frame))
    return Path(image_path_of[frame])


def embed_looks(looks, image_path_of, encoder, *, bank_encoder: str | None = None) -> np.ndarray:
    """Tight+context embeddings of a 96 px probe at each look, combined as the review does.

    Pass ``bank_encoder`` (the name ``load_bank`` returns) to refuse a different encoder
    before any crop is encoded.
    """
    if bank_encoder is not None:
        check_encoder(bank_encoder, encoder)
    looks = list(looks)
    if not looks:
        return np.zeros((0, 0), np.float32)
    # Decode each frame once: a 20 MP frame serves several looks.
    order = sorted(range(len(looks)), key=lambda i: str(looks[i].frame))
    tights: list = [None] * len(looks)
    contexts: list = [None] * len(looks)
    im = None
    current = None
    try:
        for i in order:
            look = looks[i]
            if look.frame != current:
                if im is not None:
                    im.close()
                im = Image.open(_frame_path(image_path_of, look.frame))
                im.load()
                current = look.frame
            tight, context = crop_pair(im, probe_box(look))
            tights[i] = tight.copy()
            contexts[i] = context.copy()
    finally:
        if im is not None:
            im.close()
    return combined(encoder(tights), encoder(contexts))


def land_like(emb: np.ndarray, bank: np.ndarray, kinds: list[str], k: int = 5) -> np.ndarray:
    """True where at least 3 of the top 5 (majority of k) cosine neighbours are beach or boat."""
    emb = np.atleast_2d(np.asarray(emb, dtype=np.float64))
    bank = np.atleast_2d(np.asarray(bank, dtype=np.float64))
    n = emb.shape[0]
    if n == 0 or bank.shape[0] == 0 or k <= 0:
        return np.zeros(n, dtype=bool)
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    bank = bank / np.maximum(np.linalg.norm(bank, axis=1, keepdims=True), 1e-12)
    sim = emb @ bank.T
    kk = min(int(k), bank.shape[0])
    nearest = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
    land = np.array([kind in LAND_KINDS for kind in kinds], dtype=bool)
    votes = land[nearest].sum(axis=1)
    return votes >= (k // 2 + 1)
