"""Shared join step for importers: reuse a known entry or join an existing one."""
from __future__ import annotations

from symsorter.marks.matching import join_target
from symsorter.marks.state import current_entries


class JoinIndex:
    """Existing rows indexed by source and by image; grows as rows are added."""

    def __init__(self, existing_rows):
        self.known = {}
        self.by_image = {}
        for r in existing_rows:
            src = r.get("source") or {}
            self.known.setdefault((src.get("kind"), src.get("ref")), r["entry_id"])
            self.by_image.setdefault(r["image"], []).append(r)

    def place(self, row, report, point_merge_px):
        """Set row's entry_id (or note) from what is already known; record the row.

        Updates report.already_present / report.ambiguous_joins.
        """
        src = row["source"]
        prior = self.known.get((src["kind"], src["ref"]))
        if prior is not None:
            row["entry_id"] = prior
            report.already_present += 1
        else:
            entries = current_entries(self.by_image.get(row["image"], []))
            target, ambiguous = join_target(
                row["shape"], row["points"], row["bbox"], row["image"], entries,
                point_merge_px)
            if target is not None:
                row["entry_id"] = target
            elif ambiguous:
                row["note"] = "ambiguous join"
                report.ambiguous_joins += 1
        self.by_image.setdefault(row["image"], []).append(row)
