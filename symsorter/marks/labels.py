"""Register labels and the map from source label names to them."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import yaml

LABELS = frozenset(
    {
        "turtle",
        "beach",
        "benthic",
        "boat",
        "ocean",
        "waves",
        "ray",
        "shark",
        "dugong",
        "dolphin",
        "human",
        "fish_school",
        "not_of_interest",
    }
)

# Source labels that mark a frame as reviewed; they are not marks.
NOT_MARKS = frozenset({"done"})

_MAP: Optional[Dict[str, Tuple[str, Optional[str], bool]]] = None


def _load() -> Dict[str, Tuple[str, Optional[str], bool]]:
    global _MAP
    if _MAP is None:
        path = Path(__file__).with_name("label_map.yaml")
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        _MAP = {
            str(src): (v["label"], v.get("view"), bool(v["false_positive"]))
            for src, v in raw.items()
        }
    return _MAP


def map_label(source_label: str) -> Optional[Tuple[str, Optional[str], bool]]:
    """``(label, view, false_positive)`` for a source label, or None if unmapped.

    Matching is exact after stripping whitespace; case is not folded.
    """
    return _load().get(source_label.strip())
