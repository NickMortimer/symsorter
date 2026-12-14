import csv
import json

import pytest

from symsorter.marks.importers.sorted_thumb import parse_thumb_name, sorted_thumb_rows
from symsorter.marks.importers.survey_mark import survey_mark_rows
from symsorter.marks.sealed import Seal
from symsorter.marks.state import current_entries

NOW = "2026-12-14T00:00:00+00:00"
FLIGHT = "ZZZB_20200101T0900"
SEAL = Seal(["ZZZA_20200101T0900"])
STEM_B = "DJIP4_RGB_AU_ZZZB_20200101T093015_0042"
STEM_A = "DJIP4_RGB_AU_ZZZA_20200101T093015_0042"
COLS = ["view", "crop_basename", "flight", "x1", "y1", "x2", "y2", "confidence",
        "class_name", "original_image", "status"]


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(rows)


def make_csv(tmp_path):
    p = tmp_path / "thumb_roi.csv"
    write_csv(p, [
        ["deep", "t1.jpg", FLIGHT, 100, 100, 200, 200, 0.9, "turtle",
         "C:\\pics\\" + STEM_B + ".JPG", "ok"],
        ["surface", "t2.jpg", FLIGHT, 300, 300, 400, 380, 0.8, "turtle",
         "/pics/" + STEM_B.replace("0042", "0043") + ".JPG", "ok"],
        ["deep", "t3.jpg", "ZZZA_20200101T0900", 1, 1, 50, 50, 0.7, "turtle",
         "/pics/" + STEM_A + ".JPG", "ok"],
        ["deep", "t4.jpg", "ZZZB_20200202T0900", 1, 1, 50, 50, 0.7, "turtle",
         "/pics/DJIP4_RGB_AU_ZZZB_20200202T093015_0001.JPG", "ok"],
    ])
    return p


class Boxes:
    def __init__(self, table):
        self.table = table
        self.asked = []

    def box_for(self, name):
        self.asked.append(name)
        return self.table.get(name)


class Tripwire:
    def box_for(self, name):
        assert "ZZZA" not in name, name
        return None


def thumb(root, cls, name):
    d = root / cls / "shard_0"
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_bytes(b"")


def tname(stem, n=1):
    return f"050_{stem}_det_{n}_waves_3_224px.jpg"


def run(csv_path, root=None, boxes=None, existing=()):
    return sorted_thumb_rows(FLIGHT, csv_path, root, boxes, SEAL, list(existing),
                             NOW, None)


def test_turtle_thumbs_become_checked_box_rows(tmp_path):
    rows, report = run(make_csv(tmp_path))
    assert len(rows) == 2 and report.built == 2
    assert [r["view"] for r in rows] == ["deep", "surface"]
    assert all(r["by"] == "observer" and r["certainty"] == "checked" for r in rows)
    assert all(r["shape"] == "box" and r["label"] == "turtle" for r in rows)
    assert all(isinstance(r["detector"]["score"], float) for r in rows)
    assert rows[0]["detector"]["model"] == "turtle"
    assert rows[0]["image"] == STEM_B
    assert rows[0]["source"] == {"kind": "sorted_thumb", "ref": "t1.jpg"}
    assert all(r["time"] == NOW and r["time_is_import"] for r in rows)


def test_sealed_rows_never_appear(tmp_path):
    rows, _ = run(make_csv(tmp_path))
    assert not any("ZZZA" in r["image"] for r in rows)


def test_other_flights_are_left_out(tmp_path):
    rows, _ = run(make_csv(tmp_path))
    assert not any("20200202" in r["image"] for r in rows)


def test_not_ok_status_is_skipped_and_counted(tmp_path):
    p = tmp_path / "c.csv"
    write_csv(p, [["deep", "t1.jpg", FLIGHT, 1, 1, 50, 50, 0.9, "turtle",
                   "/p/" + STEM_B + ".JPG", "bad"]])
    rows, report = run(p)
    assert rows == [] and report.skipped_shapes == 1


def test_parse_thumb_name():
    n = "050_DJIP4_RGB_AU_ZZZB_20200101T093015_0042_det_13_turtle_3_224px.jpg"
    assert parse_thumb_name(n) == (STEM_B, 13)
    assert parse_thumb_name("notes.txt") is None


def test_waves_thumb_with_a_box_is_a_false_positive(tmp_path):
    root = tmp_path / "sorted"
    name = tname(STEM_B)
    thumb(root, "waves", name)
    boxes = Boxes({name: (STEM_B, [10, 10, 60, 60])})
    rows, _ = run(make_csv(tmp_path), root, boxes)
    w = [r for r in rows if r["label"] == "waves"]
    assert len(w) == 1
    assert w[0]["false_positive"] is True and w[0]["shape"] == "box"
    assert w[0]["source"]["ref"] == name
    assert w[0]["detector"] == {"model": "yolo", "score": None}
    assert w[0]["certainty"] == "checked" and w[0]["by"] == "observer"


def test_thumb_with_no_box_is_counted_not_written(tmp_path):
    root = tmp_path / "sorted"
    thumb(root, "waves", tname(STEM_B))
    rows, report = run(make_csv(tmp_path), root, Boxes({}))
    assert [r for r in rows if r["label"] == "waves"] == []
    assert report.unmapped == {"no_box:waves": 1}


def test_sealed_stem_in_sorted_folder_is_never_looked_up(tmp_path):
    root = tmp_path / "sorted"
    thumb(root, "waves", tname(STEM_A))
    thumb(root, "waves", tname(STEM_B))
    rows, report = run(make_csv(tmp_path), root, Tripwire())
    assert report.unmapped == {"no_box:waves": 1}


def test_turtle_folders_are_not_walked(tmp_path):
    root = tmp_path / "sorted"
    thumb(root, "turtle-deep", tname(STEM_B))
    boxes = Boxes({})
    run(make_csv(tmp_path), root, boxes)
    assert boxes.asked == []


def test_rerun_adds_nothing_new_to_state(tmp_path):
    p = make_csv(tmp_path)
    first, _ = run(p)
    second, report = run(p, existing=first)
    assert report.already_present == 2
    assert [r["entry_id"] for r in second] == [r["entry_id"] for r in first]


def entry_key(e):
    return (e.image, e.label, e.view, e.false_positive, e.certainty, e.shape,
            e.points)


def test_order_of_sources_does_not_change_state(tmp_path):
    survey = tmp_path / FLIGHT
    survey.mkdir()
    (survey / (STEM_B + ".json")).write_text(json.dumps({"shapes": [
        {"label": "turtle_deep", "shape_type": "point", "points": [[150, 150]]}]}))
    p = make_csv(tmp_path)

    s1, _ = survey_mark_rows(survey, [], NOW, None, seal=SEAL)
    t1, _ = run(p, existing=s1)
    t2, _ = run(p)
    s2, _ = survey_mark_rows(survey, t2, NOW, None, seal=SEAL)

    a = sorted((entry_key(e) for e in current_entries(s1 + t1)),
               key=lambda k: (k[0], k[6]))
    b = sorted((entry_key(e) for e in current_entries(t2 + s2)),
               key=lambda k: (k[0], k[6]))
    assert a == b
    assert len(a) == 2


def test_csv_row_with_open_flight_but_sealed_image_writes_nothing(tmp_path):
    p = tmp_path / "c.csv"
    write_csv(p, [["deep", "t1.jpg", FLIGHT, 1, 1, 50, 50, 0.9, "turtle",
                   "/p/" + STEM_A.replace("0042", "0001") + ".JPG", "ok"]])
    rows, report = run(p)
    assert rows == [] and report.skipped_shapes == 0 and report.built == 0


def test_csv_row_whose_image_is_from_another_day_is_skipped(tmp_path):
    p = tmp_path / "c.csv"
    write_csv(p, [["deep", "t1.jpg", FLIGHT, 1, 1, 50, 50, 0.9, "turtle",
                   "/p/DJIP4_RGB_AU_ZZZB_20200202T093015_0001.JPG", "ok"]])
    rows, report = run(p)
    assert rows == [] and report.skipped_shapes == 1


def test_csv_missing_a_column_is_an_error(tmp_path):
    p = tmp_path / "c.csv"
    p.write_text("view,crop_basename,flight\ndeep,t.jpg," + FLIGHT + "\n")
    with pytest.raises(ValueError, match="missing columns.*x1"):
        run(p)


def test_source_label_is_the_sorted_folder_name(tmp_path):
    rows, _ = run(make_csv(tmp_path))
    assert [r["source_label"] for r in rows] == ["turtle-deep", "turtle-surface"]
    root = tmp_path / "sorted"
    thumb(root, "waves", tname(STEM_B))
    boxes = Boxes({tname(STEM_B): (STEM_B, [10, 10, 60, 60])})
    rows, _ = run(make_csv(tmp_path), root, boxes)
    waves = [r for r in rows if r["label"] == "waves"]
    assert [r["source_label"] for r in waves] == ["waves"]


def test_csv_view_just_below_is_kept(tmp_path):
    p = tmp_path / "thumb_roi.csv"
    write_csv(p, [["just_below", "t9.jpg", FLIGHT, 100, 100, 200, 200, 0.9,
                   "turtle", "/pics/" + STEM_B + ".JPG", "ok"]])
    (r,), _ = run(p)
    assert r["view"] == "just_below" and r["source_label"] == "turtle-just_below"
