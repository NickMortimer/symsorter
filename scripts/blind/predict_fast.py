"""Faster multi-model LAKE predictor. Same tiling, NMS and output format as predict_frames.py / predict_multi.py,
but: JPEG decoded on the GPU (nvjpeg), tiles cut on the GPU, each model run as an fp16 compiled snapshot
(model.inference). Each frame is decoded once and every model that still lacks it predicts on the same tiles.

    python predict_fast.py SURVEY_DIR WEIGHTS=OUT.jsonl [WEIGHTS=OUT.jsonl ...] [--thr 0.2] [--limit N]
        [--no-compile] [--fp32] [--batch 26] [--frames a.JPG,b.JPG]

Resumable per output file (torn last line dropped).
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torchvision.io import decode_jpeg, read_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_frames import TILE, starts, nms  # noqa: E402
from predict_multi import read_done  # noqa: E402



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("survey"); ap.add_argument("pairs", nargs="+")
    ap.add_argument("--thr", type=float, default=0.2); ap.add_argument("--limit", type=int)
    ap.add_argument("--no-compile", action="store_true"); ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--frames"); ap.add_argument("--batch", type=int, default=26)  # 77 tiles per 5472x3648 frame = 3 x 26
    a = ap.parse_args()
    BATCH = a.batch
    from rfdetr import RFDETRSegXLarge
    dev = torch.device("cuda")
    dtype = torch.float32 if a.fp32 else torch.float16
    jobs = []
    for pair in a.pairs:
        weights, out = pair.split("=", 1)
        out = Path(out)
        done = read_done(out)
        model = RFDETRSegXLarge(pretrain_weights=weights)
        pred = model.inference(dtype=dtype, compile=not a.no_compile and len(a.pairs) == 1, batch_size=BATCH)  # 2 compiled XL models do not fit in 24 GB
        jobs.append({"pred": pred, "done": done, "fh": open(out, "a")})
        print(f"{weights}: {len(done)} frames already done", flush=True)
    frames = sorted(p for p in Path(a.survey).iterdir() if p.suffix.lower() == ".jpg")
    if a.frames:
        want = set(a.frames.split(","))
        frames = [f for f in frames if f.name in want]
    frames = [f for f in frames if any(f.name not in j["done"] for j in jobs)][: a.limit]
    print(f"{len(frames)} frames to process", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(4) as pool, torch.inference_mode():
        futs = [pool.submit(read_file, str(p)) for p in frames[:8]]
        for n, path in enumerate(frames, 1):
            data = futs[n - 1].result()
            if n + 7 < len(frames):
                futs.append(pool.submit(read_file, str(frames[n + 7])))
            img = decode_jpeg(data, device=dev)  # uint8 CHW on GPU
            _, h, w = img.shape
            origins = [(x, y) for y in starts(h) for x in starts(w)]
            tiles = torch.stack([img[:, y:y + TILE, x:x + TILE] for x, y in origins]).to(dtype).div_(255)
            pad = (-len(origins)) % BATCH
            if pad:
                tiles = torch.cat([tiles, tiles.new_zeros((pad, *tiles.shape[1:]))])
            for j in jobs:
                if path.name in j["done"]:
                    continue
                dets = []
                for b in range(0, len(origins), BATCH):
                    res = j["pred"].predict(tiles[b:b + BATCH], threshold=a.thr, include_source_image=False)
                    res = res if isinstance(res, list) else [res]
                    for (x, y), r in zip(origins[b:b + BATCH], res):  # zip drops the padded tiles
                        for (x1, y1, x2, y2), s in zip(r.xyxy, r.confidence):
                            dets.append([float(x1 + x), float(y1 + y), float(x2 + x), float(y2 + y), float(s)])
                j["fh"].write(json.dumps({"frame": path.name, "wh": [w, h], "dets": nms(dets)}) + "\n")
                j["fh"].flush()
            if n % 25 == 0 or n == len(frames):
                rate = n / (time.time() - t0)
                print(f"{n}/{len(frames)} frames, {rate:.2f}/s, eta {(len(frames) - n) / rate / 60:.0f} min", flush=True)
    for j in jobs:
        j["fh"].close()
    print(f"done {len(frames)} frames in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
