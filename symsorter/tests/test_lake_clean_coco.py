"""Clean COCO from the review folder. Fixtures only; no survey JPEGs."""

from __future__ import annotations

import json
from pathlib import Path

from symsorter.outline.clean_coco import CATEGORIES, build_clean_coco


def _frame(survey: Path, name: str, *, width: int = 5472, height: int = 3648) -> None:
    """An empty frame file plus sibling labelme size. The JPEG is not decoded."""
    (survey / name).write_bytes(b"")
    (survey / Path(name).with_suffix(".json")).write_text(
        json.dumps({"imagePath": name, "imageWidth": width, "imageHeight": height}),
        encoding="utf-8",
    )


def _polygon(path: Path, points: list, label: str, *, locked: bool) -> None:
    doc = {
        "imagePath": path.with_suffix(".jpg").name,
        "imageWidth": 224,
        "imageHeight": 224,
        "shapes": [
            {
                "label": label,
                "shape_type": "polygon",
                "points": points,
                "flags": {
                    "draft": not locked,
                    "locked": locked,
                    "quality": "good" if locked else None,
                },
            }
        ],
    }
    path.write_text(json.dumps(doc), encoding="utf-8")


def _map(review: Path, entries: list[dict]) -> None:
    (review / "symsorter_prepare_map.json").write_text(
        json.dumps({"entries": entries}),
        encoding="utf-8",
    )


def test_locked_polygon_is_exported_and_unlocked_is_not(tmp_path: Path):
    survey = tmp_path / "survey"
    review = tmp_path / "review"
    survey.mkdir()
    review.mkdir()
    _frame(survey, "DJIP4_RGB_AU_LAKE_20230502T144113_0001.JPG")
    _frame(survey, "DJIP4_RGB_AU_LAKE_20230502T144116_0002.JPG")
    _frame(survey, "DJIP4_RGB_AU_LAKE_20230502T144118_0003.JPG")
    box = [[10.0, 20.0], [40.0, 20.0], [40.0, 50.0], [10.0, 50.0]]
    _polygon(review / "a__roi_0000.json", box, "human", locked=True)
    _polygon(review / "b__roi_0000.json", box, "ray", locked=False)
    _map(
        review,
        [
            {
                "thumb_file": "a__roi_0000.jpg",
                "source_frame": "DJIP4_RGB_AU_LAKE_20230502T144113_0001.JPG",
                "shape_index": 0,
                "category": "human",
                "crop_left_top": [100, 200],
            },
            {
                "thumb_file": "b__roi_0000.jpg",
                "source_frame": "DJIP4_RGB_AU_LAKE_20230502T144116_0002.JPG",
                "shape_index": 1,
                "category": "ray",
                "crop_left_top": [0, 0],
            },
        ],
    )

    coco = build_clean_coco(survey, review)

    assert [cat["name"] for cat in coco["categories"]] == list(CATEGORIES)
    assert [cat["id"] for cat in coco["categories"]] == [1, 2, 3, 4, 5, 6, 7]
    images = {img["file_name"]: img for img in coco["images"]}
    assert set(images) == {
        "DJIP4_RGB_AU_LAKE_20230502T144113_0001.JPG",
        "DJIP4_RGB_AU_LAKE_20230502T144116_0002.JPG",
        "DJIP4_RGB_AU_LAKE_20230502T144118_0003.JPG",
    }
    assert images["DJIP4_RGB_AU_LAKE_20230502T144113_0001.JPG"]["id"] == 1
    assert images["DJIP4_RGB_AU_LAKE_20230502T144116_0002.JPG"]["id"] == 2
    assert images["DJIP4_RGB_AU_LAKE_20230502T144118_0003.JPG"]["id"] == 3
    assert images["DJIP4_RGB_AU_LAKE_20230502T144113_0001.JPG"]["width"] == 5472
    assert images["DJIP4_RGB_AU_LAKE_20230502T144113_0001.JPG"]["height"] == 3648
    assert len(coco["annotations"]) == 1
    ann = coco["annotations"][0]
    assert ann["image_id"] == 1
    assert ann["category_id"] == CATEGORIES.index("human") + 1
    assert ann["iscrowd"] == 0
    annotated = {ann["image_id"] for ann in coco["annotations"]}
    assert 2 not in annotated
    assert 3 not in annotated


def test_thumb_box_plus_crop_origin_is_full_frame_bbox(tmp_path: Path):
    survey = tmp_path / "survey"
    review = tmp_path / "review"
    survey.mkdir()
    review.mkdir()
    _frame(survey, "DJIP4_RGB_AU_LAKE_20230502T144113_0007.JPG", width=800, height=600)
    # Thumb box 20 by 30. Crop origin shifts it onto the full frame.
    points = [[10.0, 20.0], [30.0, 20.0], [30.0, 50.0], [10.0, 50.0]]
    _polygon(review / "box__roi_0000.json", points, "turtle_deep", locked=True)
    _map(
        review,
        [
            {
                "thumb_file": "box__roi_0000.jpg",
                "source_frame": "DJIP4_RGB_AU_LAKE_20230502T144113_0007.JPG",
                "shape_index": 0,
                "category": "turtle_deep",
                "crop_left_top": [100, 200],
            }
        ],
    )

    coco = build_clean_coco(survey, review)

    assert len(coco["annotations"]) == 1
    ann = coco["annotations"][0]
    assert ann["bbox"] == [110.0, 220.0, 20.0, 30.0]
    assert ann["area"] == 600.0
    assert ann["iscrowd"] == 0
    assert ann["image_id"] == 7
    assert ann["segmentation"] == [[110.0, 220.0, 130.0, 220.0, 130.0, 250.0, 110.0, 250.0]]


def test_survey_frames_are_jpg_and_plots_are_not_images(tmp_path: Path):
    survey = tmp_path / "survey"
    review = tmp_path / "review"
    survey.mkdir()
    review.mkdir()
    _frame(survey, "DJIP4_RGB_AU_LAKE_20230502T144113_0001.JPG")
    (survey / "group_plot_0.png").write_bytes(b"")
    (survey / "notes.csv").write_text("x\n", encoding="utf-8")
    _map(review, [])

    coco = build_clean_coco(survey, review)

    assert [img["file_name"] for img in coco["images"]] == [
        "DJIP4_RGB_AU_LAKE_20230502T144113_0001.JPG"
    ]
    assert coco["images"][0]["id"] == 1
    assert coco["annotations"] == []
