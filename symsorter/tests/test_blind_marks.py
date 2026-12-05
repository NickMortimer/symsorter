"""Labelme mark reading."""
from __future__ import annotations

import json

from symsorter.blind.marks import Mark, read_labelme


def test_read_labelme_points_and_circles(tmp_path):
    path = tmp_path / "frame.json"
    path.write_text(json.dumps({
        "shapes": [
            {"label": "turtle_deep", "points": [[12.0, 34.0]], "shape_type": "point"},
            {"label": "human", "points": [[0, 0], [9, 9]], "shape_type": "rectangle"},
            {"label": "ray", "points": [[100.0, 200.0], [110.0, 200.0]], "shape_type": "circle"},
        ]
    }))
    assert read_labelme(path) == [
        Mark("frame", "turtle_deep", 12.0, 34.0, "frame#0"),
        Mark("frame", "ray", 100.0, 200.0, "frame#2"),
    ]


def test_read_labelme_missing_file_empty(tmp_path):
    assert read_labelme(tmp_path / "missing.json") == []
