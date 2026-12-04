"""The review window's brush, Qt-free: the label a click stamps (or REJECT) and the previous
one, like Paint's two colour swatches. Display state only, never logged: a session opens with
the active reference's label and no previous brush. Also the full-coverage rule: a tile is
covered once it is stamped (any label), marked reject, or unsure."""
from __future__ import annotations

from typing import Collection, List, Mapping, Optional, Sequence

# The reject "colour": a tile marked with it is logged exactly as an unstamped tile (its group
# rejected). Angle brackets keep it apart from any manifest label.
REJECT = "<reject>"


def brush_name(label: Optional[str]) -> Optional[str]:
    """How a brush is shown: its label, or "reject"."""
    return "reject" if label == REJECT else label


class Brush:
    def __init__(self, label: str) -> None:
        if not label:
            raise ValueError("a brush needs a label")
        self.current: str = label
        self.previous: Optional[str] = None

    def pick(self, label: str) -> None:
        """A new brush; the old one becomes previous (only if it is a change)."""
        if label != self.current:
            self.previous, self.current = self.current, label

    def reject(self) -> None:
        self.pick(REJECT)

    def swap(self) -> None:
        """X: brush and previous trade places; nothing happens with no previous yet."""
        if self.previous is not None:
            self.current, self.previous = self.previous, self.current


def uncovered(shown: Sequence[str], marks: Mapping[str, str],
              unsure: Collection[str]) -> List[int]:
    """Positions of the shown tiles with no stamp, reject mark or unsure mark."""
    return [i for i, cid in enumerate(shown) if cid not in marks and cid not in unsure]
