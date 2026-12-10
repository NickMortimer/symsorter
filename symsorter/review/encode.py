"""Encoders and chunked, resumable crop encoding for the review session."""
from __future__ import annotations

from pathlib import Path
from typing import List, Protocol, Tuple

import numpy as np
from PIL import Image

from symsorter.review.crops import crop_pair


class Encoder(Protocol):
    name: str

    def __call__(self, images: List[Image.Image]) -> np.ndarray:
        """n x D float32, L2-normalised."""


class DinoEncoder:
    name = "dinov3:dinov2-base"

    def __init__(self, device: str | None = None, batch: int = 256):
        """The model loads on first use, so callers can validate inputs first."""
        self._device = device
        self.batch = batch
        self.model = self.processor = None

    def _load(self) -> None:
        import torch
        from symsorter.clip_encode import load_dinov3_model

        self.device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.processor = load_dinov3_model("dinov2-base", self.device)

    def __call__(self, images: List[Image.Image]) -> np.ndarray:
        import torch

        if self.model is None:
            self._load()
        out = []
        with torch.no_grad():
            for i in range(0, len(images), self.batch):
                x = self.processor(images=images[i:i + self.batch], return_tensors="pt")["pixel_values"]
                x = x.to(self.device)
                if self.device.startswith("cuda"):
                    with torch.autocast("cuda", dtype=torch.float16):
                        f = self.model(pixel_values=x.half()).last_hidden_state[:, 0]
                else:
                    f = self.model(pixel_values=x).last_hidden_state[:, 0]
                out.append(torch.nn.functional.normalize(f.float(), dim=-1).cpu().numpy())
        if not out:
            return np.zeros((0, 0), np.float32)
        return np.concatenate(out).astype(np.float32)


def _encode_chunk(chunk, encoder: Encoder):
    ids: List[str] = []
    tight: List[Image.Image] = []
    context: List[Image.Image] = []
    for path, items in chunk:
        try:
            with Image.open(path) as im:
                im.load()
                rgb = im if im.mode == "RGB" else im.convert("RGB")
                for item_id, box in items:
                    t, c = crop_pair(rgb, box)
                    ids.append(item_id)
                    tight.append(t)
                    context.append(c)
        except (FileNotFoundError, OSError) as e:
            raise FileNotFoundError(f"frame not found or unreadable: {path}") from e
    if not ids:
        return ids, np.zeros((0, 0), np.float32), np.zeros((0, 0), np.float32)
    return ids, encoder(tight), encoder(context)


def encode_frames_chunked(
    groups: List[Tuple[Path, List[Tuple[str, tuple]]]],
    encoder: Encoder,
    work_dir: Path,
    chunk_frames: int = 100,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Encode tight+context crops per frame group; chunk files allow resume."""
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    all_ids: List[str] = []
    all_t: List[np.ndarray] = []
    all_c: List[np.ndarray] = []
    for ci, start in enumerate(range(0, len(groups), chunk_frames)):
        p = work_dir / f"chunk_{ci:04d}.npz"
        if p.exists():
            z = np.load(p, allow_pickle=False)
            ids, t, c = [str(s) for s in z["ids"]], z["tight"], z["context"]
        else:
            ids, t, c = _encode_chunk(groups[start:start + chunk_frames], encoder)
            tmp = p.with_name(p.stem + ".tmp.npz")
            np.savez(tmp, ids=np.array(ids, dtype=str), tight=t, context=c)
            tmp.replace(p)
        all_ids += ids
        if len(ids):
            all_t.append(t)
            all_c.append(c)
    if not all_t:
        return all_ids, np.zeros((0, 0), np.float32), np.zeros((0, 0), np.float32)
    return all_ids, np.concatenate(all_t), np.concatenate(all_c)
