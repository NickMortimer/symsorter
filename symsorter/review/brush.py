"""The review window's brush, Qt-free: the animal label a click stamps and the previous one,
like Paint's two colour swatches, each with the reference it came with (X swaps them). Reject
is never a brush: it is held (C) or hunted (a reject reference), and the pair stays. Display
state only, never logged. Also the full-coverage rule: a tile is covered once it is stamped
(any label), marked reject, or unsure."""
from __future__ import annotations

from typing import Collection, List, Mapping, Optional, Sequence

# The reject "colour": a tile marked with it is logged exactly as an unstamped tile (its group
# rejected). Angle brackets keep it apart from any manifest label.
REJECT = "<reject>"


def brush_name(label: Optional[str]) -> Optional[str]:
    """How a brush is shown: its label, or "reject"."""
    return "reject" if label == REJECT else label


class Brush:
    """Two slots, each an animal (label, reference): the one a click stamps with and the
    previous one. The reference is the one active when the slot was set, so X brings both
    back."""

    def __init__(self, label: str, ref: str) -> None:
        if not label or label == REJECT:
            raise ValueError("a brush is an animal label")
        self.current: str = label
        self.current_ref: str = ref
        self.previous: Optional[str] = None
        self.previous_ref: Optional[str] = None

    def pick(self, label: str, ref: str) -> None:
        """A new brush; the old one becomes previous (only if it is a change)."""
        if not label or label == REJECT:
            raise ValueError("a brush is an animal label")
        if (label, ref) != (self.current, self.current_ref):
            self.previous, self.previous_ref = self.current, self.current_ref
            self.current, self.current_ref = label, ref

    def swap(self) -> None:
        """X: brush and previous trade places; nothing happens with no previous yet."""
        if self.previous is not None:
            self.current, self.previous = self.previous, self.current
            self.current_ref, self.previous_ref = self.previous_ref, self.current_ref


def uncovered(shown: Sequence[str], marks: Mapping[str, str],
              unsure: Collection[str]) -> List[int]:
    """Positions of the shown tiles with no stamp, reject mark or unsure mark."""
    return [i for i, cid in enumerate(shown) if cid not in marks and cid not in unsure]
