import json

from symsorter.marks.importers.survey_mark import survey_mark_rows
from symsorter.marks.register import append_rows, read_register
from symsorter.marks.schema import make_row

NOW = "2026-12-14T00:00:00+00:00"


def labelme(folder, stem, shapes):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / (stem + ".json")).write_text(
        json.dumps({"shapes": shapes, "imagePath": stem + ".JPG"}), encoding="utf-8")


def shp(label, shape_type, points):
    return {"label": label, "shape_type": shape_type, "points": points}


def four_shapes():
    return [
        shp("turtle_deep", "point", [[10, 10]]),
        shp("turtle_deep", "circle", [[100, 100], [110, 100]]),
        shp("turtle_deep", "rectangle", [[300, 300], [200, 200]]),
        shp("turtle_deep", "polygon", [[500, 500], [600, 500], [550, 600]]),
    ]


def test_point_circle_rectangle_polygon_become_rows(tmp_path):
    labelme(tmp_path, "IMG_1", four_shapes())
    rows, report = survey_mark_rows(tmp_path, [], NOW, None)
    assert [r["shape"] for r in rows] == ["point", "point", "box", "polygon"]
    assert all(r["certainty"] == "original" and r["by"] == "observer" for r in rows)
    assert all(r["time"] == NOW and r["time_is_import"] for r in rows)
    assert report.written == 4


def test_ref_is_stem_and_shape_index(tmp_path):
    labelme(tmp_path, "IMG_1", four_shapes())
    rows, _ = survey_mark_rows(tmp_path, [], NOW, None)
    assert [r["source"]["ref"] for r in rows] == [f"IMG_1#{i}" for i in range(4)]
    assert {r["source"]["kind"] for r in rows} == {"survey_mark"}
    assert {r["image"] for r in rows} == {"IMG_1"}


def test_unmapped_label_is_counted_not_written(tmp_path):
    labelme(tmp_path, "IMG_1", [shp("mystery", "point", [[1, 1]])])
    rows, report = survey_mark_rows(tmp_path, [], NOW, None)
    assert rows == []
    assert report.unmapped == {"mystery": 1}


def test_yolo_label_sets_detector(tmp_path):
    labelme(tmp_path, "IMG_1", [shp("turtle_deep_yolo", "point", [[1, 1]])])
    rows, _ = survey_mark_rows(tmp_path, [], NOW, None)
    assert rows[0]["label"] == "turtle"
    assert rows[0]["view"] == "deep"
    assert rows[0]["detector"] == {"model": "yolo", "score": None}


def test_broken_json_is_counted(tmp_path):
    (tmp_path / "bad.json").write_text("{", encoding="utf-8")
    labelme(tmp_path, "IMG_2", [shp("turtle_deep", "point", [[1, 1]])])
    (tmp_path / "other.json").write_text('{"a": 1}', encoding="utf-8")
    rows, report = survey_mark_rows(tmp_path, [], NOW, None)
    assert report.unreadable_files == 1
    assert len(rows) == 1


def test_degenerate_shapes_are_skipped(tmp_path):
    labelme(tmp_path, "IMG_1", [
        shp("turtle_deep", "polygon", [[0, 0], [1, 1]]),
        shp("turtle_deep", "point", []),
        shp("turtle_deep", "line", [[0, 0], [1, 1]]),
    ])
    rows, report = survey_mark_rows(tmp_path, [], NOW, None)
    assert rows == [] and report.skipped_shapes == 3


def test_point_inside_an_existing_box_entry_joins_it(tmp_path):
    existing = make_row(
        survey="s", image="IMG_1", shape="box", points=[[0, 0], [50, 50]],
        label="turtle", certainty="checked", by="sorter",
        source_kind="sorted_thumb", source_ref="t1", time="2026-01-01T00:00:00+00:00")
    labelme(tmp_path, "IMG_1", [shp("turtle_deep", "point", [[20, 20]])])
    rows, report = survey_mark_rows(tmp_path, [existing], NOW, None)
    assert rows[0]["entry_id"] == existing["entry_id"]
    assert report.ambiguous_joins == 0


def test_earlier_mark_in_same_call_is_joinable(tmp_path):
    labelme(tmp_path, "IMG_1", [
        shp("turtle_deep", "rectangle", [[0, 0], [50, 50]]),
        shp("turtle_deep", "point", [[20, 20]]),
    ])
    rows, _ = survey_mark_rows(tmp_path, [], NOW, None)
    assert rows[0]["entry_id"] == rows[1]["entry_id"]


def test_running_twice_gives_identical_state(tmp_path):
    labelme(tmp_path, "IMG_1", four_shapes() + [shp("turtle_deep", "point", [[20, 20]])])
    reg = tmp_path / "marks_register.jsonl"
    rows, _ = survey_mark_rows(tmp_path, [], NOW, None)
    assert append_rows(reg, tmp_path.name, rows) > 0
    _, existing = read_register(reg)
    rows2, report2 = survey_mark_rows(tmp_path, existing, "2027-01-01T00:00:00+00:00", None)
    assert report2.already_present == len(rows2) == len(rows)
    assert append_rows(reg, tmp_path.name, rows2) == 0


def test_source_label_is_the_observer_label(tmp_path):
    labelme(tmp_path, "IMG_1", [shp("turtle_jbs", "circle", [[100, 100], [110, 100]])])
    rows, _ = survey_mark_rows(tmp_path, [], NOW, None)
    (r,) = rows
    assert (r["label"], r["view"], r["source_label"]) == ("turtle", "just_below", "turtle_jbs")
