"""Tile whole frames into 624 px windows, run the trial RF-DETR-Seg model, merge across tiles.

    python predict_frames.py WEIGHTS SURVEY_DIR OUT.jsonl [--thr 0.2] [--limit N]

Writes one JSON line per frame: {"frame", "wh", "dets": [[x1, y1, x2, y2, score], ...]}
in full-frame pixels. Low threshold on purpose: the comparison sweeps thresholds afterwards.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

TILE, OVERLAP = 624, 96


def starts(length):
    step = TILE - OVERLAP
    out = list(range(0, max(length - TILE, 0) + 1, step))
    if out[-1] + TILE < length:
        out.append(length - TILE)
    return out


def nms(dets, iou_thr=0.3):
    """Greedy NMS; also drops a box mostly inside a higher-scoring one (tile-edge fragments)."""
    if not dets:
        return []
    d = np.array(sorted(dets, key=lambda r: -r[4]))
    keep = []
    area = (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])
    alive = np.ones(len(d), bool)
    for i in range(len(d)):
        if not alive[i]:
            continue
        keep.append(d[i].tolist())
        xx1 = np.maximum(d[i, 0], d[:, 0]); yy1 = np.maximum(d[i, 1], d[:, 1])
        xx2 = np.minimum(d[i, 2], d[:, 2]); yy2 = np.minimum(d[i, 3], d[:, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (area[i] + area - inter)
        inside = inter / np.maximum(area, 1e-6)
        alive &= ~((iou > iou_thr) | (inside > 0.6))
        alive[i] = False
    return keep


def prefetch(pool, paths, ahead=6):
    """Yield loaded frames in order, keeping at most `ahead` decoded frames in memory."""
    from collections import deque
    queue = deque()
    it = iter(paths)
    for p in it:
        queue.append(pool.submit(load, p))
        if len(queue) >= ahead:
            break
    while queue:
        result = queue.popleft().result()
        nxt = next(it, None)
        if nxt is not None:
            queue.append(pool.submit(load, nxt))
        yield result


def load(path):
    with Image.open(path) as im:
        return path, np.asarray(im.convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights"); ap.add_argument("survey"); ap.add_argument("out")
    ap.add_argument("--thr", type=float, default=0.2); ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=24)
    a = ap.parse_args()
    from rfdetr import RFDETRSegXLarge
    model = RFDETRSegXLarge(pretrain_weights=a.weights)
    frames = sorted(p for p in Path(a.survey).iterdir() if p.suffix.lower() == ".jpg")[: a.limit]
    done = set()
    if Path(a.out).exists():  # resume: keep frames already written (drop a torn last line)
        good = []
        for line in Path(a.out).read_text().splitlines():
            try:
                done.add(json.loads(line)["frame"]); good.append(line)
            except (ValueError, KeyError):
                pass
        Path(a.out).write_text("".join(g + "\n" for g in good))
        print(f"resuming: {len(done)} frames already done", flush=True)
    frames = [f for f in frames if f.name not in done]
    t0 = time.time()
    with open(a.out, "a") as out, ThreadPoolExecutor(4) as pool:
        for n, (path, img) in enumerate(prefetch(pool, frames), 1):
            h, w = img.shape[:2]
            origins = [(x, y) for y in starts(h) for x in starts(w)]
            dets = []
            for b in range(0, len(origins), a.batch):
                chunk = origins[b:b + a.batch]
                res = model.predict([img[y:y + TILE, x:x + TILE] for x, y in chunk], threshold=a.thr,
                                    include_source_image=False)
                for (x, y), r in zip(chunk, res if isinstance(res, list) else [res]):
                    for (x1, y1, x2, y2), s in zip(r.xyxy, r.confidence):
                        dets.append([float(x1 + x), float(y1 + y), float(x2 + x), float(y2 + y), float(s)])
            out.write(json.dumps({"frame": path.name, "wh": [w, h], "dets": nms(dets)}) + "\n")
            if n % 50 == 0:
                rate = n / (time.time() - t0)
                print(f"{n}/{len(frames)} frames, {rate:.2f}/s, eta {(len(frames) - n) / rate / 60:.0f} min", flush=True)
    print(f"done {len(frames)} frames in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
