from __future__ import annotations

import json

import numpy as np
import pytest
from PIL import Image

from symsorter.outline.frames import RoiIndex, crop_window_for_row
from symsorter.outline.mapping import CropWindow
from symsorter.outline.sam_drafts import (
    draft_eligibility,
    plan_prompts,
    thumb_matches_frame,
)

HEADER = "view,crop_basename,flight,x1,y1,x2,y2,confidence,class_name,original_image,status"
FLIGHT = "TESTA_20240101T0900"
FRAME_WH = (640, 480)


def _line(name, box, stem="DJI_0001"):
    x1, y1, x2, y2 = box
    return f"surface,{name},{FLIGHT},{x1},{y1},{x2},{y2},0.5,turtle_3,/x/AU/T/{FLIGHT}/{stem}.JPG,ok\n"


def _index(tmp_path, *rows):
    path = tmp_path / "thumb_roi.csv"
    path.write_text(HEADER + "\n" + "".join(_line(n, b) for n, b in rows))
    return RoiIndex.load(path)


def test_prompt_box_centre_frame(tmp_path):
    box = (290, 190, 310, 210)
    roi = _index(tmp_path, ("a.jpg", box))
    row = roi.get("a.jpg")
    crop, boxes, cut = plan_prompts(row, roi, FRAME_WH, {"a.jpg"})
    win = crop_window_for_row(row, FRAME_WH)
    assert crop == win
    assert len(boxes) == 1 and cut == 0
    assert boxes[0].own and boxes[0].crop_basename == "a.jpg"
    assert boxes[0].box == (290 - win.left, 190 - win.top, 310 - win.left, 210 - win.top)


def test_prompt_box_near_frame_edge(tmp_path):
    roi = _index(tmp_path, ("a.jpg", (5, 5, 25, 25)))
    crop, boxes, _ = plan_prompts(roi.get("a.jpg"), roi, FRAME_WH, {"a.jpg"})
    assert (crop.left, crop.top, crop.right, crop.bottom) == (0, 0, 224, 224)
    assert boxes[0].box == (5, 5, 25, 25)


def test_neighbour_with_own_thumb_skipped(tmp_path):
    roi = _index(tmp_path, ("a.jpg", (290, 190, 310, 210)), ("b.jpg", (320, 190, 340, 210)))
    _, boxes, cut = plan_prompts(roi.get("a.jpg"), roi, FRAME_WH, {"a.jpg", "b.jpg"})
    assert len(boxes) == 1 and cut == 0


def test_neighbour_without_thumb_drafted(tmp_path):
    roi = _index(tmp_path, ("a.jpg", (290, 190, 310, 210)), ("b.jpg", (320, 190, 340, 210)))
    crop, boxes, cut = plan_prompts(roi.get("a.jpg"), roi, FRAME_WH, {"a.jpg"})
    assert len(boxes) == 2 and cut == 0
    assert boxes[0].own and not boxes[1].own
    assert boxes[1].crop_basename == "b.jpg"
    assert boxes[1].box == (320 - crop.left, 190 - crop.top, 340 - crop.left, 210 - crop.top)


def test_neighbour_partly_inside_counted(tmp_path):
    # window is x 188..412; neighbour straddles the right edge
    roi = _index(tmp_path, ("a.jpg", (290, 190, 310, 210)), ("b.jpg", (400, 190, 430, 210)))
    _, boxes, cut = plan_prompts(roi.get("a.jpg"), roi, FRAME_WH, {"a.jpg"})
    assert len(boxes) == 1 and cut == 1


def test_neighbour_outside_ignored(tmp_path):
    roi = _index(tmp_path, ("a.jpg", (290, 190, 310, 210)), ("b.jpg", (500, 190, 520, 210)))
    _, boxes, cut = plan_prompts(roi.get("a.jpg"), roi, FRAME_WH, {"a.jpg"})
    assert len(boxes) == 1 and cut == 0


def _json(path, locks):
    shapes = [
        {"label": "turtle", "points": [[1, 1], [9, 1], [9, 9]], "group_id": None,
         "shape_type": "polygon", "flags": {"locked": lk}}
        for lk in locks
    ]
    path.write_text(json.dumps({"version": "5.0.1", "flags": {}, "shapes": shapes}))


def test_eligibility(tmp_path):
    missing = tmp_path / "none.json"
    assert draft_eligibility(missing, redo=False) == "eligible"

    boxes = tmp_path / "boxes.json"
    boxes.write_text(json.dumps({"shapes": [
        {"label": "turtle", "points": [[1, 1], [9, 9]], "shape_type": "rectangle", "flags": {}}]}))
    assert draft_eligibility(boxes, redo=False) == "eligible"

    unlocked = tmp_path / "u.json"
    _json(unlocked, [False])
    assert draft_eligibility(unlocked, redo=False) == "already_outlined"
    assert draft_eligibility(unlocked, redo=True) == "already_outlined"  # hand-drawn, no source

    mixed = tmp_path / "m.json"
    _json(mixed, [False, True])
    assert draft_eligibility(mixed, redo=False) == "already_outlined"
    assert draft_eligibility(mixed, redo=True) == "already_outlined"


def test_thumb_matches_frame(tmp_path):
    rng = np.random.default_rng(0)
    frame = Image.fromarray(rng.integers(0, 256, (480, 640, 3), dtype=np.uint8))
    frame_path = tmp_path / "frame.png"
    frame.save(frame_path)
    crop = CropWindow(188, 88, 412, 312)
    thumb = tmp_path / "t.png"
    frame.crop((crop.left, crop.top, crop.right, crop.bottom)).save(thumb)
    assert thumb_matches_frame(thumb, frame_path, crop)
    shifted = CropWindow(228, 88, 452, 312)
    assert not thumb_matches_frame(thumb, frame_path, shifted)


def _poly_json(path, flags_list):
    shapes = [
        {"label": "turtle", "points": [[1, 1], [9, 1], [9, 9]], "group_id": None,
         "shape_type": "polygon", "flags": f}
        for f in flags_list
    ]
    path.write_text(json.dumps({"version": "5.0.1", "flags": {}, "shapes": shapes}))


def test_eligibility_unreadable_json(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert draft_eligibility(bad, redo=False) == "unreadable"
    assert draft_eligibility(bad, redo=True) == "unreadable"
    notdict = tmp_path / "list.json"
    notdict.write_text("[1, 2]")
    assert draft_eligibility(notdict, redo=False) == "unreadable"


def test_eligibility_redo_only_untouched_sam_drafts(tmp_path):
    sam = {"source": "roi_box_sam", "locked": False}
    ok = tmp_path / "ok.json"
    _poly_json(ok, [sam])
    assert draft_eligibility(ok, redo=True) == "eligible"
    assert draft_eligibility(ok, redo=False) == "already_outlined"
    edited = tmp_path / "edited.json"
    _poly_json(edited, [{**sam, "edited": True}])
    assert draft_eligibility(edited, redo=True) == "already_outlined"
    hand = tmp_path / "hand.json"
    _poly_json(hand, [{"locked": False}])
    assert draft_eligibility(hand, redo=True) == "already_outlined"
    mixed = tmp_path / "mixed.json"
    _poly_json(mixed, [sam, {"locked": False}])
    assert draft_eligibility(mixed, redo=True) == "already_outlined"


def test_write_labelme_json_atomic_no_temp_left(tmp_path):
    from symsorter.outline.export_labelme import write_labelme_json

    target = tmp_path / "sub" / "a.json"
    assert write_labelme_json(target, {"shapes": []}) is True
    assert write_labelme_json(target, {"shapes": [1]}) is False  # exists, no overwrite
    assert write_labelme_json(target, {"shapes": [2]}, overwrite=True) is True
    assert json.loads(target.read_text())["shapes"] == [2]
    assert [p.name for p in target.parent.iterdir()] == ["a.json"]


def test_write_labelme_json_failure_keeps_original(tmp_path):
    from symsorter.outline.export_labelme import write_labelme_json

    target = tmp_path / "a.json"
    target.write_text('{"keep": true}')
    with pytest.raises(TypeError):
        write_labelme_json(target, {"bad": object()}, overwrite=True)
    assert target.read_text() == '{"keep": true}'
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]
