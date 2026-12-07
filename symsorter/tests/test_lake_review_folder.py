"""Selection and 224 px box math for the LAKE review folder.

The count check reads labelme JSON and the turtle review. It does not decode
survey JPEGs.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from symsorter.outline.export_labelme import is_polygon_locked, load_labelme_json
from symsorter.outline.review_folder import (
    CROP_SIZE,
    bounding_square,
    circle_radius,
    count_review_marks,
    crop_origin,
    select_frame_marks,
    thumb_points,
    write_review_folder,
)

SURVEY = Path("/mnt/raid/fielddata1/Nick/turtle_stuff/surveys/AU/LAKE/LAKE_20230502T1441")
REVIEW = Path("/home/mor582/proj/train/lake_eval/review/LAKE_h_turtles")
EXPECTED = {
    "turtle_deep": 360,
    "turtle_surface": 165,
    "human": 137,
    "ray": 15,
    "dugong": 6,
    "shark": 1,
    "fish_school": 1,
}


def test_circle_square_uses_center_and_radius():
    points = [[10.0, 20.0], [13.0, 24.0]]
    assert circle_radius(points) == pytest.approx(5.0)
    assert bounding_square(10.0, 20.0, 5.0) == [
        [5.0, 15.0],
        [15.0, 15.0],
        [15.0, 25.0],
        [5.0, 25.0],
    ]


def test_crop_origin_is_224_centred_and_clamped():
    assert CROP_SIZE == 224
    assert crop_origin(500.0, 400.0, 5472, 3648) == (388, 288)
    # Half-pixel: round half to even, then clamp inside the frame.
    assert crop_origin(112.5, 200.0, 1000, 800) == (0, 88)
    assert crop_origin(113.5, 200.0, 1000, 800) == (2, 88)
    assert crop_origin(10.0, 10.0, 5472, 3648) == (0, 0)
    assert crop_origin(5422.0, 3600.0, 5472, 3648) == (5248, 3424)


def test_thumb_points_are_full_frame_square_minus_crop_origin():
    points = [[500.0, 400.0], [510.0, 400.0]]
    origin = crop_origin(500.0, 400.0, 5472, 3648)
    assert thumb_points(points, origin) == [
        [102.0, 102.0],
        [122.0, 102.0],
        [122.0, 122.0],
        [102.0, 122.0],
    ]
    # The square is not clipped when it crosses the frame edge.
    edge = [[2.0, 2.0], [7.0, 2.0]]
    assert thumb_points(edge, (0, 0))[0] == [-3.0, -3.0]


def _frame(shapes, *, width=5472, height=3648, image="frame.JPG"):
    return {
        "imagePath": image,
        "imageWidth": width,
        "imageHeight": height,
        "shapes": shapes,
    }


def _circle(label, center, edge):
    return {"label": label, "shape_type": "circle", "points": [list(center), list(edge)]}


def test_select_keeps_reviewed_turtle_name_and_direct_circles():
    data = _frame(
        [
            _circle("turtle_surface", (500, 400), (510, 400)),
            _circle("turtle_deep", (800, 600), (810, 600)),
            _circle("turtle_deep", (900, 700), (910, 700)),
            _circle("done", (100, 100), (110, 100)),
            _circle("human", (300, 300), (308, 300)),
            {"label": "human", "shape_type": "rectangle", "points": [[1, 1], [4, 4]]},
            _circle("ray", (200, 200), (200, 200)),  # point-like still a circle
            {"label": "shark", "shape_type": "point", "points": [[1, 1]]},
            _circle("turtle", (400, 400), (405, 400)),
        ]
    )
    marks = select_frame_marks(
        data,
        source_json_rel="frame.json",
        reviewed={0: "turtle_deep", 1: "not_turtle", 2: "unsure"},
    )
    assert [(m["shape_index"], m["category"]) for m in marks] == [
        (0, "turtle_deep"),
        (4, "human"),
        (6, "ray"),
    ]
    human = marks[1]
    assert human["thumb_file"] == "frame__roi_0004.jpg"
    assert human["source_frame"] == "frame.JPG"
    assert human["crop_left_top"] == [188, 188]
    assert human["points"][0] == [pytest.approx(104.0), pytest.approx(104.0)]


@pytest.mark.parametrize(
    "label",
    ["human", "ray", "dugong", "shark", "fish_school"],
)
def test_unreviewed_outline_circles_are_kept(label):
    data = _frame([_circle(label, (400, 400), (406, 400))])
    marks = select_frame_marks(data, source_json_rel="a.json", reviewed={})
    assert [m["category"] for m in marks] == [label]


def test_count_review_marks_matches_lake_set(monkeypatch):
    def _refuse_decode(*_args, **_kwargs):
        raise AssertionError("count path decoded an image")

    monkeypatch.setattr(Image, "open", _refuse_decode)
    assert count_review_marks(SURVEY, REVIEW) == EXPECTED


def test_survey_circle_crops_match_turtle_review_map(monkeypatch):
    def _refuse_decode(*_args, **_kwargs):
        raise AssertionError("crop check decoded an image")

    monkeypatch.setattr(Image, "open", _refuse_decode)
    review_map = json.loads((REVIEW / "symsorter_prepare_map.json").read_text())
    checked = 0
    for entry in review_map["entries"]:
        data = json.loads((SURVEY / entry["source_json_rel"]).read_text())
        shape = data["shapes"][entry["shape_index"]]
        cx, cy = shape["points"][0]
        assert crop_origin(cx, cy, data["imageWidth"], data["imageHeight"]) == tuple(
            entry["crop_left_top"]
        )
        checked += 1
    assert checked == 532


def test_write_review_folder_crops_and_leaves_polygons_unlocked(tmp_path):
    survey = tmp_path / "survey"
    review = tmp_path / "review"
    out = tmp_path / "out"
    survey.mkdir()
    review.mkdir()
    image = Image.new("RGB", (400, 300), (10, 20, 30))
    # Solid block at the human crop origin. A JPEG thumb keeps that flat color.
    for y in range(38, 70):
        for x in range(88, 120):
            image.putpixel((x, y), (200, 10, 20))
    image.save(survey / "frame.png")
    shapes = [
        _circle("turtle_surface", (200, 150), (210, 150)),
        _circle("turtle_deep", (250, 160), (250, 170)),
        _circle("human", (200, 150), (210, 150)),
        _circle("done", (50, 50), (55, 50)),
    ]
    (survey / "frame.json").write_text(
        json.dumps(_frame(shapes, width=400, height=300, image="frame.png"))
    )
    (review / "symsorter_prepare_map.json").write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "thumb_file": "old_deep.jpg",
                        "source_json_rel": "frame.json",
                        "shape_index": 0,
                        "shape_label": "turtle_surface",
                    },
                    {
                        "thumb_file": "old_drop.jpg",
                        "source_json_rel": "frame.json",
                        "shape_index": 1,
                        "shape_label": "turtle_deep",
                    },
                ]
            }
        )
    )
    (review / "classifications.json").write_text(
        json.dumps(
            {
                "categories": [
                    {"id": 1, "name": "turtle_deep"},
                    {"id": 2, "name": "turtle_surface"},
                    {"id": 3, "name": "not_turtle"},
                ],
                "images": [
                    {"id": 0, "file_name": "old_deep.jpg"},
                    {"id": 1, "file_name": "old_drop.jpg"},
                ],
                "annotations": [
                    {"id": 0, "image_id": 0, "category_id": 2},
                    {"id": 1, "image_id": 1, "category_id": 3, "category_name": "not_turtle"},
                ],
            }
        )
    )

    map_path = write_review_folder(survey, review, out)
    written = json.loads(map_path.read_text())
    by_cat = {entry["category"]: entry for entry in written["entries"]}
    assert set(by_cat) == {"turtle_surface", "human"}
    assert by_cat["turtle_surface"]["source_frame"] == "frame.png"
    assert by_cat["turtle_surface"]["shape_index"] == 0
    assert by_cat["human"]["crop_left_top"] == [88, 38]
    assert not (out / "thumb_roi.csv").exists()

    human_thumb = out / by_cat["human"]["thumb_file"]
    with Image.open(human_thumb) as thumb:
        assert thumb.size == (224, 224)
        assert thumb.getpixel((0, 0)) == (200, 10, 20)
    doc = load_labelme_json(human_thumb.with_suffix(".json"))
    shape = doc["shapes"][0]
    assert shape["label"] == "human"
    assert shape["shape_type"] == "polygon"
    assert len(shape["points"]) == 4
    assert shape["flags"].get("quality") != "good"
    assert is_polygon_locked(shape) is False

    classes = json.loads((out / "classifications.json").read_text())
    assert [cat["name"] for cat in classes["categories"]] == [
        "turtle_deep",
        "turtle_surface",
        "human",
        "ray",
        "dugong",
        "shark",
        "fish_school",
    ]
    assigned = {
        classes["images"][ann["image_id"]]["file_name"]: ann["category_name"]
        for ann in classes["annotations"]
    }
    assert assigned == {
        by_cat["turtle_surface"]["thumb_file"]: "turtle_surface",
        by_cat["human"]["thumb_file"]: "human",
    }
