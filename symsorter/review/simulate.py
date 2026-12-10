"""Perfect-reviewer dry run of the review engine (no files written)."""
from __future__ import annotations

import math
from typing import Collection, Dict, Mapping, Optional

from .engine import ReviewEngine
from .contract import REJECT_CLASS
from .references import TURTLE_CLASS, label_is_turtle

MILESTONES = (50, 80, 95, 100)


def _reach(firsts: Mapping, total: int) -> Dict[int, Optional[int]]:
    """Screen at which p % of ``total`` were found; None if never reached."""
    s = sorted(firsts.values())
    return {p: (int(s[need - 1]) if need <= len(s) else None)
            for p in MILESTONES for need in [max(1, math.ceil(p / 100 * total))]}


def simulate(engine: ReviewEngine, truth: Mapping[str, str],
             ref_for_label: Mapping[str, str],
             turtle_labels: Optional[Collection[str]] = None) -> dict:
    """A perfect reviewer: every shown tile whose truth label has a reference is stamped with
    it; the rest are left unstamped. The active reference follows the most frequent truth
    label on the last screen. Stops when the engine is done or nothing is left on screen for
    any reference.

    ``turtle_labels`` are the labels of the turtle-class references (see
    references.is_turtle). A label counts as turtle if it is one of them, or, when no
    reference carries it, if it starts with "turtle" (references.label_is_turtle). Without
    ``turtle_labels`` (no class information) the reference labels starting with "turtle" are
    taken.

    Returns ``screens`` (committed), ``groups`` / ``sightings`` (screen at which 50/80/95/100 %
    of turtle groups / turtle-truth sightings were decided with a turtle label, directly or
    carried; None if never) and ``carried_wrong`` (carried sightings, turtle in truth or in
    the carried label, whose carried label differs from the truth label)."""
    if turtle_labels is None:
        turtle_labels = {lb for lb in ref_for_label if lb.startswith(TURTLE_CLASS)}
    tl, known = set(turtle_labels), set(ref_for_label)

    def _is_turtle(label: Optional[str]) -> bool:
        return label_is_turtle(label, tl, known)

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
        # a reject reference's label is never a stamp: those tiles stay unstamped (= rejected)
        labels = {i: truth[i] for i in shown
                  if truth.get(i) in ref_for_label and truth[i] != REJECT_CLASS}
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
