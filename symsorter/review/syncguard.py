"""Push guard: flag decision logs written against a candidates.json that has since changed.

Exit codes: 0 all fine, 2 could not check (unreadable/malformed file),
3 stale logs found (listed). (Python itself exits 1 when symsorter is not importable.)"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List

from symsorter.review.contract import load_candidates, load_decisions


def stale_logs(review_dir: Path) -> List[Path]:
    """<flight>/<class>/decisions.jsonl files with any row whose candidates_version differs
    from the version in that flight's candidates.json."""
    out: List[Path] = []
    for log in sorted(Path(review_dir).glob("*/*/decisions.jsonl")):
        flight_dir = log.parent.parent
        if flight_dir.name == "_work" or flight_dir.name.startswith("old_v"):
            continue  # never synced, so never checked
        cand = flight_dir / "candidates.json"
        if not cand.is_file():
            continue
        version = load_candidates(cand).version
        if any(r.candidates_version != version for r in load_decisions(log)):
            out.append(log)
    return out


def main(argv: List[str]) -> int:
    if len(argv) != 1:
        print("usage: python -m symsorter.review.syncguard REVIEW_DIR", file=sys.stderr)
        return 2
    try:
        bad = stale_logs(Path(argv[0]))
    except Exception as exc:  # noqa: BLE001  unreadable files: refuse to push
        print(f"cannot check decision logs: {exc}", file=sys.stderr)
        return 2
    for p in bad:
        print(p)
    return 3 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
