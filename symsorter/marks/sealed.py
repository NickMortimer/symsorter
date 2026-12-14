"""Sealed-survey checks. Nothing here reads a survey folder or a sealed row's data."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Set, Tuple

from symsorter.outline.survey_lists import flights_from_ids, read_id_list

_FLIGHT_RE = re.compile(r"^([A-Za-z0-9]+)_(\d{8})T\d{4}$")
_STEM_RE = re.compile(r"_([A-Za-z0-9]+)_(\d{8})T\d{6}_")


class SealedError(RuntimeError):
    """Raised when a sealed survey is asked for."""


def _site_day_of_flight(flight: str) -> Optional[Tuple[str, str]]:
    m = _FLIGHT_RE.match(flight.strip())
    return (m.group(1), m.group(2)) if m else None


def _site_day_of_stem(stem: str) -> Optional[Tuple[str, str]]:
    m = _STEM_RE.search(stem)
    return (m.group(1), m.group(2)) if m else None


class Seal:
    """The set of sealed flights."""

    def __init__(self, flights: Iterable[str]):
        self._flights = frozenset(flights)
        days: Set[Tuple[str, str]] = set()
        for f in self._flights:
            sd = _site_day_of_flight(f)
            if sd:
                days.add(sd)
        self._days = frozenset(days)

    @classmethod
    def load(cls, path: Path) -> "Seal":
        return cls(flights_from_ids(read_id_list(Path(path))))

    def is_sealed_flight(self, flight: str) -> bool:
        return flight in self._flights

    def is_sealed_stem(self, image_stem: str) -> bool:
        """True if a sealed flight shares the stem's site and date.

        A stem that cannot be parsed counts as sealed (when in doubt, drop).
        """
        sd = _site_day_of_stem(image_stem)
        return sd is None or sd in self._days

    def refuse(self, flight: str) -> None:
        if self.is_sealed_flight(flight):
            raise SealedError(
                "survey %s is sealed (held out): its marks may not be read" % flight
            )


def _read(row: Any, key: Optional[str]) -> str:
    if key is None:
        return ""
    try:
        value = row[key]
    except KeyError:
        return ""
    return "" if value is None else str(value).strip()


def open_rows(
    rows: Iterable[Any],
    seal: Seal,
    flight_key: Optional[str],
    stem_key: Optional[str],
) -> Iterator[Any]:
    """Yield rows that are not sealed, reading only the flight (or stem) first.

    The flight is used when non-empty, otherwise the stem. Rows with neither,
    or with a value that cannot be parsed, are dropped.
    """
    for row in rows:
        flight = _read(row, flight_key)
        if flight:
            sd = _site_day_of_flight(flight)
            if sd is None or seal.is_sealed_flight(flight):
                continue
            yield row
            continue
        stem = _read(row, stem_key)
        if stem and not seal.is_sealed_stem(stem):
            yield row
