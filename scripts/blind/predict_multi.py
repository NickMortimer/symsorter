"""Run several models over one survey in a single pass: each frame is decoded and tiled once,
then every model that still lacks that frame predicts on the same tiles.

    python predict_multi.py SURVEY_DIR WEIGHTS=OUT.jsonl [WEIGHTS=OUT.jsonl ...] [--thr 0.2]

Output lines match predict_frames.py. Resumable per output file (torn last line dropped).
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_frames import TILE, starts, nms, prefetch  # noqa: E402


def read_done(out):
    done, good = set(), []
    if out.exists():
        for line in out.read_text().splitlines():
            try:
                done.add(json.loads(line)["frame"]); good.append(line)
            except (ValueError, KeyError):
                pass
        out.write_text("".join(g + "\n" for g in good))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("survey"); ap.add_argument("pairs", nargs="+")
    ap.add_argument("--thr", type=float, default=0.2); ap.add_argument("--batch", type=int, default=24)
    a = ap.parse_args()
    from rfdetr import RFDETRSegXLarge
    jobs = []
    for pair in a.pairs:
        weights, out = pair.split("=", 1)
        out = Path(out)
        done = read_done(out)
        jobs.append({"model": RFDETRSegXLarge(pretrain_weights=weights), "done": done, "fh": open(out, "a")})
        print(f"{weights}: {len(done)} frames already done", flush=True)
    frames = sorted(p for p in Path(a.survey).iterdir() if p.suffix.lower() == ".jpg")
    frames = [f for f in frames if any(f.name not in j["done"] for j in jobs)]
    print(f"{len(frames)} frames to process", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(4) as pool:
        for n, (path, img) in enumerate(prefetch(pool, frames), 1):
            h, w = img.shape[:2]
            origins = [(x, y) for y in starts(h) for x in starts(w)]
            tiles = [img[y:y + TILE, x:x + TILE] for x, y in origins]
            for j in jobs:
                if path.name in j["done"]:
                    continue
                dets = []
                for b in range(0, len(origins), a.batch):
                    chunk = origins[b:b + a.batch]
                    res = j["model"].predict(tiles[b:b + a.batch], threshold=a.thr, include_source_image=False)
                    for (x, y), r in zip(chunk, res if isinstance(res, list) else [res]):
                        for (x1, y1, x2, y2), s in zip(r.xyxy, r.confidence):
                            dets.append([float(x1 + x), float(y1 + y), float(x2 + x), float(y2 + y), float(s)])
                j["fh"].write(json.dumps({"frame": path.name, "wh": [w, h], "dets": nms(dets)}) + "\n")
                j["fh"].flush()
            if n % 25 == 0:
                rate = n / (time.time() - t0)
                print(f"{n}/{len(frames)} frames, {rate:.2f}/s, eta {(len(frames) - n) / rate / 60:.0f} min", flush=True)
    for j in jobs:
        j["fh"].close()
    print(f"done {len(frames)} frames in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    sys.exit(main())
