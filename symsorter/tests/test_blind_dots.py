"""Dot project and dot review contract."""
import json

import pytest

from symsorter.blind.dots import (
    DOT_CLASSES,
    KEYS,
    PROJECT_SCHEMA,
    REVIEW_SCHEMA,
    Dot,
    DotProject,
    DotRow,
    DotState,
    append_row,
    first_not_done,
    load_project,
    load_rows,
    save_project,
)


def _touch_images(directory, *slices):
    (directory / "images").mkdir(exist_ok=True)
    for sid in slices:
        (directory / "images" / f"{sid}.jpg").write_bytes(b"jpg")


def test_project_round_trip_exact_keys(tmp_path):
    p = DotProject("set-1", "rev-1", "ada", ("aaa", "bbb"))
    _touch_images(tmp_path, "aaa", "bbb")
    assert p.set_uuid == "set-1"
    assert (p.slice_px, p.margin_px, p.classes) == (624, 64, DOT_CLASSES)
    assert tuple(KEYS[k] for k in ("1", "2", "3", "4", "5", "6", "U")) == DOT_CLASSES
    save_project(tmp_path, p)
    raw = json.loads((tmp_path / "project.json").read_text(encoding="utf-8"))
    assert set(raw) == {
        "schema",
        "set_uuid",
        "review_uuid",
        "reviewer_id",
        "slices",
        "slice_px",
        "margin_px",
        "classes",
        "legend",
    }
    assert raw["legend"] == {name: None for name in DOT_CLASSES}
    assert raw["set_uuid"] == "set-1"
    assert raw["schema"] == PROJECT_SCHEMA
    assert raw["slices"] == [
        {"slice": "aaa", "image": "images/aaa.jpg"},
        {"slice": "bbb", "image": "images/bbb.jpg"},
    ]
    assert set(raw["slices"][0]) == {"slice", "image"}
    assert raw["classes"] == list(DOT_CLASSES)
    assert load_project(tmp_path) == p


def test_missing_legend_key_is_all_null(tmp_path):
    _touch_images(tmp_path, "aaa")
    (tmp_path / "project.json").write_text(
        json.dumps(
            {
                "schema": PROJECT_SCHEMA,
                "set_uuid": "set-1",
                "review_uuid": "rev-1",
                "reviewer_id": "ada",
                "slices": [{"slice": "aaa", "image": "images/aaa.jpg"}],
                "slice_px": 624,
                "margin_px": 64,
                "classes": list(DOT_CLASSES),
            }
        ),
        encoding="utf-8",
    )
    loaded = load_project(tmp_path)
    assert getattr(loaded, "legend", None) == {name: None for name in DOT_CLASSES}


def test_listed_legend_file_must_exist(tmp_path):
    _touch_images(tmp_path, "aaa")
    legend = {name: None for name in DOT_CLASSES}
    legend["ray"] = "legend/ray.jpg"
    (tmp_path / "project.json").write_text(
        json.dumps(
            {
                "schema": PROJECT_SCHEMA,
                "set_uuid": "set-1",
                "review_uuid": "rev-1",
                "reviewer_id": "ada",
                "slices": [{"slice": "aaa", "image": "images/aaa.jpg"}],
                "slice_px": 624,
                "margin_px": 64,
                "classes": list(DOT_CLASSES),
                "legend": legend,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="legend"):
        load_project(tmp_path)


def test_wrong_schema_raises(tmp_path):
    save_project(tmp_path, DotProject("set-1", "rev-1", "ada", ("aaa",)))
    path = tmp_path / "project.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["schema"] = "marine_count.slice_project/1"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        load_project(tmp_path)


def test_missing_image_raises(tmp_path):
    save_project(tmp_path, DotProject("set-1", "rev-1", "ada", ("aaa",)))
    path = tmp_path / "project.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["slices"] = [{"slice": "aaa"}]
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="image"):
        load_project(tmp_path)


def test_missing_image_file_raises(tmp_path):
    save_project(tmp_path, DotProject("set-1", "rev-1", "ada", ("aaa", "bbb")))
    _touch_images(tmp_path, "aaa")
    with pytest.raises(ValueError, match="missing image"):
        load_project(tmp_path)


def test_project_missing_set_uuid_raises(tmp_path):
    (tmp_path / "project.json").write_text(
        json.dumps(
            {
                "schema": PROJECT_SCHEMA,
                "review_uuid": "rev-1",
                "reviewer_id": "ada",
                "slices": [{"slice": "aaa", "image": "images/aaa.jpg"}],
                "slice_px": 624,
                "margin_px": 64,
                "classes": list(DOT_CLASSES),
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="set_uuid"):
        load_project(tmp_path)


def test_append_load_last_wins(tmp_path):
    path = tmp_path / "review.jsonl"
    assert load_rows(path) == {}
    st = DotState("s1")
    st.click(1, 2)
    first = st.row("set-1", "rev", "ada", 3.0)
    append_row(path, first)
    st.click(40, 50)
    second = st.row("set-1", "rev", "ada", 8.0)
    other = DotRow("s2", "set-1", "rev", "ada", "2026-12-05T18:00:00+08:00", (), 1.0)
    append_row(path, other)
    append_row(path, second)
    assert load_rows(path) == {"s1": second, "s2": other}
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    raw = json.loads(lines[-1])
    assert raw["schema"] == REVIEW_SCHEMA
    assert set(raw) == {
        "schema",
        "slice",
        "set_uuid",
        "review_uuid",
        "reviewer_id",
        "time",
        "dots",
        "seconds",
    }
    assert raw["set_uuid"] == "set-1"
    assert second.set_uuid == "set-1"
    assert raw["dots"] == [
        {"x": 1.0, "y": 2.0, "class": "turtle_surface"},
        {"x": 40.0, "y": 50.0, "class": "turtle_surface"},
    ]
    assert raw["seconds"] == 8.0


def test_bad_class_raises(tmp_path):
    path = tmp_path / "review.jsonl"
    path.write_text(
        json.dumps(
            {
                "schema": REVIEW_SCHEMA,
                "slice": "s1",
                "set_uuid": "set-1",
                "review_uuid": "rev",
                "reviewer_id": "ada",
                "time": "2026-12-05T18:00:00+08:00",
                "dots": [{"x": 1.0, "y": 2.0, "class": "boat"}],
                "seconds": 1.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="class"):
        load_rows(path)


def test_row_missing_set_uuid_raises(tmp_path):
    path = tmp_path / "review.jsonl"
    path.write_text(
        json.dumps(
            {
                "schema": REVIEW_SCHEMA,
                "slice": "s1",
                "review_uuid": "rev",
                "reviewer_id": "ada",
                "time": "2026-12-05T18:00:00+08:00",
                "dots": [],
                "seconds": 1.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="set_uuid"):
        load_rows(path)


def test_first_not_done():
    p = DotProject("set-1", "rev", "ada", ("s1", "s2", "s3"))
    assert first_not_done(p, {}) == 0
    done = DotRow("s2", "set-1", "rev", "ada", "t", (), 1.0)
    assert first_not_done(p, {"s2": done}) == 0
    rows = {
        "s1": DotRow("s1", "set-1", "rev", "ada", "t", (), 1.0),
        "s2": done,
    }
    assert first_not_done(p, rows) == 2
    rows["s3"] = DotRow("s3", "set-1", "rev", "ada", "t", (Dot(1, 2, "ray"),), 2.0)
    assert first_not_done(p, rows) is None


def test_click_add_remove_undo():
    st = DotState("s1")
    assert st.cls == "turtle_surface"
    st.click(0, 0)
    st.click(30, 0)
    st.click(60, 0)
    assert st.dots == (
        Dot(0, 0, "turtle_surface"),
        Dot(30, 0, "turtle_surface"),
        Dot(60, 0, "turtle_surface"),
    )
    # 10 px from the first (within 12), 20 from the second: remove the nearest.
    st.click(10, 0)
    assert st.dots == (
        Dot(30, 0, "turtle_surface"),
        Dot(60, 0, "turtle_surface"),
    )
    st.undo()
    assert st.dots == (
        Dot(0, 0, "turtle_surface"),
        Dot(30, 0, "turtle_surface"),
        Dot(60, 0, "turtle_surface"),
    )
    edge = DotState("s2")
    edge.click(0, 0)
    edge.click(12, 0)
    assert edge.dots == ()
    edge.undo()
    assert edge.dots == (Dot(0, 0, "turtle_surface"),)
    edge.click(12.1, 0)
    assert edge.dots == (
        Dot(0, 0, "turtle_surface"),
        Dot(12.1, 0, "turtle_surface"),
    )


def test_set_class_3_sets_dugong():
    st = DotState("s")
    st.set_class("3")
    assert st.cls == "dugong"
    st.click(3, 4)
    assert st.dots == (Dot(3, 4, "dugong"),)
    st.set_class("U")
    assert st.cls == "unsure"


def test_unknown_key_ignored():
    st = DotState("s")
    st.set_class("3")
    st.set_class("nope")
    st.set_class("7")
    assert st.cls == "dugong"


def test_row_without_tiles_seen_loads(tmp_path):
    path = tmp_path / "review.jsonl"
    path.write_text(
        json.dumps(
            {
                "schema": REVIEW_SCHEMA,
                "slice": "s1",
                "set_uuid": "set-1",
                "review_uuid": "rev",
                "reviewer_id": "ada",
                "time": "2026-12-05T18:00:00+08:00",
                "dots": [{"x": 1.0, "y": 2.0, "class": "ray"}],
                "seconds": 1.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    row = load_rows(path)["s1"]
    assert row.tiles_seen is None
    assert row.dots == (Dot(1.0, 2.0, "ray"),)
