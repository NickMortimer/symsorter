"""Score surveys with the frozen detector and write a dets manifest.

Prints counts only. The predictor's own stdout and stderr go to
``<dets-dir>/logs/<k>.log``.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from symsorter.blind.output import sha256_file  # noqa: E402
from symsorter.blind.scoring import (  # noqa: E402
    card_weights,
    git_head,
    git_status_porcelain,
    plan_flights,
    refuse_dirty,
    run_all,
)

RFDETR_PYTHON = Path("/home/mor582/proj/train/venv-rfdetr/bin/python")
PREDICT_FAST = Path(__file__).resolve().parent / "predict_fast.py"


def subprocess_predict(folder, weights, out_jsonl, thr, log_path, limit=None) -> int:
    cmd = [
        str(RFDETR_PYTHON),
        str(PREDICT_FAST),
        str(folder),
        f"{weights}={out_jsonl}",
        "--thr",
        str(thr),
    ]
    if limit is not None:
        cmd.extend(["--limit", str(int(limit))])
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "wb") as handle:
        proc = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT)
    return proc.returncode


def main(argv=None, *, predict=None, git_status=None) -> int:
    parser = argparse.ArgumentParser(description="Score surveys and write a dets manifest.")
    parser.add_argument("--surveys", type=Path, required=True)
    parser.add_argument("--survey-root", type=Path, action="append", required=True)
    parser.add_argument("--card", type=Path, required=True)
    parser.add_argument("--dets-dir", type=Path, required=True)
    parser.add_argument("--thr", type=float, default=0.2)
    parser.add_argument("--exclude", action="append", default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    surveys = args.surveys.expanduser()
    roots = [path.expanduser() for path in args.survey_root]
    card_path = args.card.expanduser()
    dets_dir = args.dets_dir.expanduser()
    try:
        refuse_dirty(git_status or git_status_porcelain)
        _card, weights, weights_sha = card_weights(card_path)
        patterns = tuple(args.exclude) if args.exclude else ("*/GRAV/*",)
        planned, excluded, missing = plan_flights(surveys, roots, patterns)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if args.limit is not None and args.limit < 0:
        print("limit must be non-negative", file=sys.stderr)
        return 1

    def _predict(folder, weights_path, out_jsonl, thr, log_path):
        if predict is not None:
            return predict(folder, weights_path, out_jsonl, thr, log_path)
        return subprocess_predict(
            folder, weights_path, out_jsonl, thr, log_path, limit=args.limit,
        )

    result = run_all(
        planned, dets_dir, weights, args.thr, _predict,
        card_sha=sha256_file(card_path),
        weights_sha=weights_sha,
        commit=git_head(),
        limit=args.limit,
    )
    total = len(planned)
    for row in result["results"]:
        state = "complete" if row["complete"] else "incomplete"
        print(
            f"survey {row['index']}/{total}: frames {row['frames']}, lines {row['lines']}, {state}",
            flush=True,
        )
    if missing:
        print(f"missing {missing}", flush=True)
    if excluded:
        print(f"excluded {excluded}", flush=True)
    failed = (
        result["stopped"]
        or missing
        or any(not row["complete"] for row in result["results"])
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
