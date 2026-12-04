"""Perfect-reviewer dry run of the review engine (no files written)."""
from __future__ import annotations

import math
from typing import Dict, Mapping, Optional

from .engine import ReviewEngine

MILESTONES = (50, 80, 95, 100)
TURTLE = "turtle"


def _reach(firsts: Mapping, total: int) -> Dict[int, Optional[int]]:
    """Screen at which p % of ``total`` were found; None if never reached."""
    s = sorted(firsts.values())
    return {p: (int(s[need - 1]) if need <= len(s) else None)
            for p in MILESTONES for need in [max(1, math.ceil(p / 100 * total))]}


def _is_turtle(label: Optional[str]) -> bool:
    return label is not None and label.startswith(TURTLE)


def simulate(engine: ReviewEngine, truth: Mapping[str, str],
             ref_for_label: Mapping[str, str]) -> dict:
    """A perfect reviewer: every shown tile whose truth label has a reference is stamped with
    it; the rest are left unstamped. The active reference follows the most frequent truth
    label on the last screen. Stops when the engine is done or nothing is left on screen for
    any reference.

    Returns ``screens`` (committed), ``groups`` / ``sightings`` (screen at which 50/80/95/100 %
    of turtle groups / turtle-truth sightings were decided with a turtle label, directly or
    carried; None if never) and ``carried_wrong`` (carried sightings, turtle in truth or in
    the carried label, whose carried label differs from the truth label)."""
    turtle_ids = [i for i, lb in truth.items() if _is_turtle(lb)]
    if not turtle_ids:
        raise ValueError("no turtle in truth")
    for i in truth:
        engine.members(i)  # ValueError: unknown id
    turtle_groups = {min(engine.members(i)) for i in turtle_ids}
    found_group: Dict[str, int] = {}
    found_sighting: Dict[str, int] = {}
    wrong = 0

    while not engine.done:
        shown = engine.current_screen()
        if not shown:
            for rid in engine.ref_ids:  # any reference with tiles will do
                engine.set_active(rid)
                shown = engine.current_screen()
                if shown:
                    break
            if not shown:
                break
        labels = {i: truth[i] for i in shown if truth.get(i) in ref_for_label}
        res = engine.commit(labels)
        n = res.screen
        for i, lb in {**res.carried, **res.labels}.items():
            if i in res.carried and (_is_turtle(truth.get(i)) or _is_turtle(lb)) \
                    and lb != truth.get(i):
                wrong += 1
            if _is_turtle(lb):
                g = min(engine.members(i))
                if g in turtle_groups:
                    found_group.setdefault(g, n)
                if _is_turtle(truth.get(i)):
                    found_sighting.setdefault(i, n)
        freq: Dict[str, int] = {}
        for lb in labels.values():
            freq[lb] = freq.get(lb, 0) + 1
        if freq:
            engine.set_active(ref_for_label[max(freq, key=freq.get)])
    return {"screens": len(engine.history),
            "groups": _reach(found_group, len(turtle_groups)),
            "sightings": _reach(found_sighting, len(turtle_ids)),
            "carried_wrong": wrong}
