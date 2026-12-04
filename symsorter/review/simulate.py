"""Perfect-reviewer dry run of the review engine (no files written)."""
from __future__ import annotations

import math
from typing import Dict, Mapping

from .engine import ReviewEngine

MILESTONES = (50, 80, 95, 100)


def _reach(firsts, total: int) -> Dict[int, int]:
    s = sorted(firsts)
    return {p: int(s[math.ceil(p / 100 * total) - 1]) for p in MILESTONES}


def simulate(engine: ReviewEngine, truth: Mapping[str, str]) -> dict:
    """Every screen ends with T on the truth ids shown (or R with nothing selected).

    Returns the screen at which 50/80/95/100 % of truth looks and of animals were first reached.
    """
    if not truth:
        raise ValueError("truth is empty")
    first: Dict[str, int] = {}
    while not engine.done:
        n = engine.screen_no
        shown = engine.current_screen()
        hit = [i for i in shown if i in truth]
        for i in hit:
            first[i] = n
        if hit:
            engine.end_screen("T", selected=hit)
        else:
            engine.end_screen("R")
    missing = set(truth) - set(first)
    if missing:
        raise ValueError(f"{len(missing)} truth ids are not among the candidates")
    animal_first: Dict[str, int] = {}
    for i, n in first.items():
        a = truth[i]
        animal_first[a] = min(n, animal_first.get(a, n))
    return {"screens": engine.screen_no - 1,
            "looks": _reach(first.values(), len(first)),
            "animals": _reach(animal_first.values(), len(animal_first))}
