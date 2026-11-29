from __future__ import annotations

import json
import zipfile
from pathlib import Path

from PIL import Image
from typer.testing import CliRunner

from symsorter.cli import app
from symsorter.commands.outline_merge_drafts import merge_drafts
from symsorter.outline.export_labelme import extract_polygons, load_labelme_json

DRAFT_FLAGS = {"draft": True, "locked": False, "backend": "sam", "source": "roi_box_sam"}
SQUARE = [[10, 10], [60, 10], [60, 60], [10, 60]]


def _shape(points, flags=None, label="turtle", shape_type="polygon"):
    return {"label": label, "points": points, "group_id": None,
            "shape_type": shape_type, "flags": flags or {}}


def _thumb(folder: Path, stem="a_224px") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"{stem}.jpg"
    Image.new("RGB", (80, 70), (10, 20, 30)).save(p)
    return p


def _draft_doc():
    return {"version": "5.0.0", "flags": {}, "imagePath": "a_224px.jpg", "imageData": None,
            "imageHeight": 70, "imageWidth": 80,
            "shapes": [_shape(SQUARE, dict(DRAFT_FLAGS))]}


def _zip(path: Path, entries: dict[str, dict]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, doc in entries.items():
            zf.writestr(name, json.dumps(doc))
        zf.writestr("report.json", json.dumps({"drafted": len(entries)}))
    return path


def _write_json(thumb: Path, shapes):
    doc = {"version": "5.0.0", "flags": {}, "imagePath": thumb.name, "imageData": None,
           "imageHeight": 70, "imageWidth": 80, "shapes": shapes}
    thumb.with_suffix(".json").write_text(json.dumps(doc))


def _polys(thumb):
    return extract_polygons(load_labelme_json(thumb.with_suffix(".json")), label="turtle")


def test_merge_into_empty_thumb(tmp_path):
    folder = tmp_path / "t1"
    thumb = _thumb(folder)
    z = _zip(tmp_path / "d.zip", {"t1/a_224px.json": _draft_doc()})
    counts = merge_drafts(z, [folder])
    assert counts == {"merged": 1, "skipped_has_outline": 0, "no_thumb": 0, "bad_entry": 0}
    polys = _polys(thumb)
    assert len(polys) == 1
    assert polys[0]["flags"]["draft"] is True
    assert polys[0]["flags"]["locked"] is False


def test_merge_rechecks_at_merge_time(tmp_path):
    folder = tmp_path / "t1"
    thumb = _thumb(folder)
    z = _zip(tmp_path / "d.zip", {"t1/a_224px.json": _draft_doc()})
    hand = [[1, 1], [5, 1], [5, 5]]
    _write_json(thumb, [_shape(hand, {"draft": False})])
    counts = merge_drafts(z, [folder])
    assert counts["skipped_has_outline"] == 1 and counts["merged"] == 0
    polys = _polys(thumb)
    assert len(polys) == 1 and polys[0]["points"] == hand


def test_merge_keeps_other_shapes(tmp_path):
    folder = tmp_path / "t1"
    thumb = _thumb(folder)
    box = _shape([[0, 0], [20, 20]], label="turtle", shape_type="rectangle")
    _write_json(thumb, [box])
    z = _zip(tmp_path / "d.zip", {"t1/a_224px.json": _draft_doc()})
    assert merge_drafts(z, [folder])["merged"] == 1
    shapes = load_labelme_json(thumb.with_suffix(".json"))["shapes"]
    assert any(s["shape_type"] == "rectangle" for s in shapes)
    assert len(_polys(thumb)) == 1


def test_merge_never_touches_locked_even_with_redo(tmp_path):
    folder = tmp_path / "t1"
    thumb = _thumb(folder)
    hand = [[1, 1], [5, 1], [5, 5]]
    _write_json(thumb, [_shape(hand, {"locked": True})])
    z = _zip(tmp_path / "d.zip", {"t1/a_224px.json": _draft_doc()})
    counts = merge_drafts(z, [folder], redo=True)
    assert counts["skipped_has_outline"] == 1
    polys = _polys(thumb)
    assert len(polys) == 1 and polys[0]["points"] == hand


def test_merge_redo_replaces_unlocked(tmp_path):
    folder = tmp_path / "t1"
    thumb = _thumb(folder)
    _write_json(thumb, [_shape([[1, 1], [5, 1], [5, 5]], dict(DRAFT_FLAGS))])
    z = _zip(tmp_path / "d.zip", {"t1/a_224px.json": _draft_doc()})
    assert merge_drafts(z, [folder])["skipped_has_outline"] == 1
    assert merge_drafts(z, [folder], redo=True)["merged"] == 1
    polys = _polys(thumb)
    assert len(polys) == 1 and polys[0]["points"] == SQUARE


def test_merge_no_thumb(tmp_path):
    folder = tmp_path / "t1"
    _thumb(folder)
    z = _zip(tmp_path / "d.zip", {
        "other/a_224px.json": _draft_doc(),      # folder not given
        "t1/missing_224px.json": _draft_doc(),   # file missing
    })
    counts = merge_drafts(z, [folder])
    assert counts == {"merged": 0, "skipped_has_outline": 0, "no_thumb": 2, "bad_entry": 0}


def test_merge_from_folder(tmp_path):
    folder = tmp_path / "t1"
    thumb = _thumb(folder)
    src = tmp_path / "unz"
    (src / "t1").mkdir(parents=True)
    (src / "t1" / "a_224px.json").write_text(json.dumps(_draft_doc()))
    (src / "report.json").write_text("{}")
    assert merge_drafts(src, [folder])["merged"] == 1
    assert len(_polys(thumb)) == 1


def test_merge_duplicate_folder_names_fail(tmp_path):
    a, b = tmp_path / "x" / "t1", tmp_path / "y" / "t1"
    _thumb(a)
    _thumb(b)
    z = _zip(tmp_path / "d.zip", {"t1/a_224px.json": _draft_doc()})
    import pytest
    import typer
    with pytest.raises(typer.BadParameter):
        merge_drafts(z, [a, b])


def test_cli(tmp_path):
    folder = tmp_path / "t1"
    thumb = _thumb(folder)
    z = _zip(tmp_path / "d.zip", {"t1/a_224px.json": _draft_doc()})
    res = CliRunner().invoke(app, ["outline-merge-drafts", "--zip", str(z),
                                   "--thumbs", str(folder)])
    assert res.exit_code == 0, res.output
    assert "merged=1" in res.output
    assert len(_polys(thumb)) == 1


def test_merge_never_overwrites_corrupt_json(tmp_path):
    folder = tmp_path / "t1"
    thumb = _thumb(folder)
    thumb.with_suffix(".json").write_bytes(b"{corrupt")
    z = _zip(tmp_path / "d.zip", {"t1/a_224px.json": _draft_doc()})
    for redo in (False, True):
        counts = merge_drafts(z, [folder], redo=redo)
        assert counts["skipped_has_outline"] == 1 and counts["merged"] == 0
    assert thumb.with_suffix(".json").read_bytes() == b"{corrupt"


def test_merge_redo_skips_edited_draft(tmp_path):
    folder = tmp_path / "t1"
    thumb = _thumb(folder)
    _write_json(thumb, [_shape([[1, 1], [5, 1], [5, 5]], {**DRAFT_FLAGS, "edited": True})])
    z = _zip(tmp_path / "d.zip", {"t1/a_224px.json": _draft_doc()})
    assert merge_drafts(z, [folder], redo=True)["skipped_has_outline"] == 1
    assert _polys(thumb)[0]["points"] == [[1, 1], [5, 1], [5, 5]]


def test_merge_bad_entry_counted_and_continues(tmp_path):
    folder = tmp_path / "t1"
    _thumb(folder)
    _thumb(folder, "b_224px")
    z = tmp_path / "d.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("t1/a_224px.json", "{not json")
        zf.writestr("t1/b_224px.json", json.dumps(_draft_doc()))
        zf.writestr("t1/c_224px.json", json.dumps([1, 2]))
    counts = merge_drafts(z, [folder])
    assert counts["bad_entry"] == 2 and counts["merged"] == 1


def test_merge_bad_entry_in_folder_source(tmp_path):
    folder = tmp_path / "t1"
    _thumb(folder)
    src = tmp_path / "src" / "t1"
    src.mkdir(parents=True)
    (src / "a_224px.json").write_text("oops")
    counts = merge_drafts(tmp_path / "src", [folder])
    assert counts["bad_entry"] == 1 and counts["merged"] == 0


def test_help_redo_text():
    for cmd in ("outline-merge-drafts", "outline-sam-drafts"):
        out = CliRunner().invoke(app, [cmd, "--help"]).output
        assert "untouched" in out and "SAM drafts" in out
