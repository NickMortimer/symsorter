"""Sealed (held-out) and dropped survey lists, and matching thumbs against them."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from symsorter.outline.frames import RoiIndex


def read_id_list(path: Path) -> frozenset[str]:
    """Read survey ids, one per line; blank and ``#`` lines are ignored.

    Raises FileNotFoundError if ``path`` is missing; returns an empty set if no ids.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    ids = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.add(line)
    return frozenset(ids)


def flights_from_ids(ids: Iterable[str]) -> frozenset[str]:
    """Flight name (last path part) of each survey id; empty names are dropped."""
    flights = {sid.strip().rstrip("/").split("/")[-1] for sid in ids}
    flights.discard("")
    return frozenset(flights)


def blocked(status: str) -> bool:
    """True for statuses that must not be drafted or exported."""
    return status in ("sealed", "dropped")


@dataclass(frozen=True)
class SurveyLists:
    """Sealed and dropped surveys, as flight names."""

    sealed: frozenset[str] = frozenset()
    dropped: frozenset[str] = frozenset()

    def status_for_flight(self, flight: str | None) -> str:
        """``sealed``, ``dropped``, ``open`` or ``unknown`` (no flight); sealed wins."""
        if flight is None:
            return "unknown"
        if flight in self.sealed:
            return "sealed"
        if flight in self.dropped:
            return "dropped"
        return "open"

    @classmethod
    def from_files(
        cls, sealed: Path | None, dropped: Path | None, *, strict: bool
    ) -> tuple[SurveyLists, list[str]]:
        """Load both lists. Strict raises on a missing file; lenient returns notes."""
        notes: list[str] = []

        def load(path: Path | None, label: str) -> frozenset[str]:
            if path is None:
                return frozenset()
            try:
                ids = read_id_list(path)
            except FileNotFoundError:
                if strict:
                    raise
                notes.append(f"{label} list not found, ignoring: {path}")
                return frozenset()
            if not ids:
                notes.append(f"{label} list has no survey ids: {path}")
            return flights_from_ids(ids)

        return cls(load(sealed, "sealed"), load(dropped, "dropped")), notes


def thumb_status(thumb_name: str, roi: RoiIndex | None, lists: SurveyLists) -> str:
    """Survey status of a thumb via its ROI row's flight; ``unknown`` if no ok row."""
    if roi is None:
        return "unknown"
    row = roi.get(thumb_name)
    return lists.status_for_flight(row.flight if row else None)
