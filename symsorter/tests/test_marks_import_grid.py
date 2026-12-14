import json

import pytest

from symsorter.marks import schema
from symsorter.marks.importers.grid_label import (
    GridReport, grid_label_rows, read_grid_labels)
from symsorter.marks.queue import QUEUE_CLASSES, QueueError
from symsorter.marks.sealed import Seal
from symsorter.marks.state import current_entries

OPEN = "ZZZB_20200101T0900"
SEALED = "ZZZA_20200101T0900"
STEM = "DJIP4_RGB_AU_ZZZB_20200101T093015_0042"
STEM_A = "DJIP4_RGB_AU_ZZZA_20200101T093015_0042"
NOW = "2026-12-14T00:00:00+00:00"
SEAL = Seal([SEALED])


def _coco(labels, reviewer_id=None, times=None, names=True):
    cats = [{"id": i + 1, "name": c} for i, c in enumerate(QUEUE_CLASSES)]
    ids = {c: i + 1 for i, c in enumerate(QUEUE_CLASSES)}
    images, anns = [], []
    for n, (fname, cls) in enumerate(labels.items(), start=1):
        images.append({"id": n, "file_name": fname})
        if cls is None:
            continue
        a = {"id": n, "image_id": n, "category_id": ids.get(cls, 99)}
        if names:
            a["category_name"] = cls
        if times and fname in times:
            a["time"] = times[fname]
        anns.append(a)
    coco = {"images": images, "annotations": anns, "categories": cats}
    if reviewer_id:
        coco["reviewer"] = {"id": reviewer_id, "name": "x"}
    return coco


def _write(tmp_path, coco):
    p = tmp_path / "classifications.json"
    p.write_text(json.dumps(coco), encoding="utf-8")
    return p


def _entry_row(eid, label="turtle", view="deep", shape="point", points=None,
               image=STEM, **kw):
    if points is None:
        points = [[100, 100]] if shape == "point" else \
            [[100, 100], [150, 100], [150, 150]]
    return schema.make_row(
        survey=OPEN, image=image, shape=shape, points=points, label=label,
        view=view, certainty=kw.pop("certainty", "original"),
        by=kw.pop("by", "observer"), source_kind=kw.pop("kind", "survey_mark"),
        source_ref=kw.pop("ref", eid), entry_id=eid,
        time=kw.pop("time", "2026-06-01T00:00:00+00:00"),
        false_positive=kw.pop("false_positive", False), **kw)


def _table(*pairs, image=STEM, reviewer="R-AAAA", survey=OPEN):
    return {"schema": "symsorter.marks_queue/1", "survey": survey,
            "reviewer": reviewer, "created": NOW,
            "items": [{"file": f, "entry_id": e, "image": image,
                       "crop_left_top": [0, 0]} for f, e in pairs]}


def _run(labels, table, rows, reviewer="R-AAAA", now=NOW, times=None,
         names=True):
    got, _ = read_grid_labels_from(labels, times, names)
    return grid_label_rows(OPEN, got, table, reviewer, rows, now, SEAL)


def read_grid_labels_from(labels, times, names):
    import tempfile
    from pathlib import Path
    d = Path(tempfile.mkdtemp())
    return read_grid_labels(_write(d, _coco(labels, None, times, names)))


def test_checked_row_lands_on_the_same_entry():
    rows, rep = _run({"a.jpg": "turtle_surface"}, _table(("a.jpg", "e-1")),
                     [_entry_row("e-1")])
    assert isinstance(rep, GridReport) and rep.built == 1
    (r,) = rows
    assert r["entry_id"] == "e-1" and r["by"] == "R-AAAA"
    assert r["certainty"] == "checked" and r["label"] == "turtle"
    assert r["view"] == "surface"
    assert r["source"] == {"kind": "grid_label", "ref": "R-AAAA/e-1"}
    assert r["source_label"] == "turtle_surface"
    (e,) = current_entries([_entry_row("e-1")] + rows)
    assert e.certainty == "checked" and e.view == "surface"


def test_false_positive_and_animal_classes():
    t = _table(("a.jpg", "e-1"), ("b.jpg", "e-2"), ("c.jpg", "e-3"))
    base = [_entry_row("e-1"), _entry_row("e-2"), _entry_row("e-3")]
    rows, _ = _run({"a.jpg": "waves", "b.jpg": "dugong",
                    "c.jpg": "not_of_interest"}, t, base)
    by = {r["entry_id"]: r for r in rows}
    assert by["e-1"]["label"] == "waves" and by["e-1"]["false_positive"] is True
    assert by["e-2"]["false_positive"] is False and by["e-2"]["view"] is None
    assert by["e-3"]["false_positive"] is True


def test_unsure_keeps_the_current_call():
    rows, _ = _run({"a.jpg": "unsure"}, _table(("a.jpg", "e-1")),
                   [_entry_row("e-1")])
    (r,) = rows
    assert r["certainty"] == "unsure" and r["label"] == "turtle"
    assert r["view"] == "deep" and r["source_label"] == "unsure"


def test_shape_is_copied_so_the_outline_survives():
    base = _entry_row("e-1", shape="polygon")
    rows, _ = _run({"a.jpg": "turtle_deep"}, _table(("a.jpg", "e-1")), [base])
    assert rows[0]["shape"] == "polygon" and rows[0]["points"] == base["points"]
    (e,) = current_entries([base] + rows)
    assert e.shape == "polygon"


def test_annotation_time_is_used():
    t = _table(("a.jpg", "e-1"))
    when = "2026-12-15T02:03:04Z"
    rows, _ = _run({"a.jpg": "waves"}, t, [_entry_row("e-1")],
                   times={"a.jpg": when})
    assert rows[0]["time"] == when and "time_is_import" not in rows[0]
    rows, _ = _run({"a.jpg": "waves"}, t, [_entry_row("e-1")])
    assert rows[0]["time"] == NOW and rows[0]["time_is_import"] is True
    rows, _ = _run({"a.jpg": "waves"}, t, [_entry_row("e-1")],
                   times={"a.jpg": "yesterday"})
    assert rows[0]["time"] == NOW and rows[0]["time_is_import"] is True


def test_category_id_is_used_when_there_is_no_category_name():
    rows, _ = _run({"a.jpg": "waves"}, _table(("a.jpg", "e-1")),
                   [_entry_row("e-1")], names=False)
    assert rows[0]["label"] == "waves"


def test_removed_category_is_ignored(tmp_path):
    coco = _coco({"a.jpg": "waves"}, names=False)
    for c in coco["categories"]:
        if c["name"] == "waves":
            c["removed"] = True
    labels, _ = read_grid_labels(_write(tmp_path, coco))
    assert labels == {}


def test_hidden_is_ignored_and_reviewer_is_read(tmp_path):
    coco = _coco({"a.jpg": "waves"}, reviewer_id="R-BBBB")
    coco["images"][0]["hidden"] = True
    labels, rid = read_grid_labels(_write(tmp_path, coco))
    assert labels == {"a.jpg": ("waves", None)} and rid == "R-BBBB"
    assert read_grid_labels(_write(tmp_path, _coco({"a.jpg": "waves"})))[1] \
        is None


def test_not_a_classifications_file_is_refused(tmp_path):
    for body in ("[]", "{", '{"images": 1}'):
        p = tmp_path / "x.json"
        p.write_text(body, encoding="utf-8")
        with pytest.raises(QueueError, match="not a SymSorter classifications"):
            read_grid_labels(p)
    with pytest.raises(QueueError):
        read_grid_labels(tmp_path / "missing.json")


def test_unlabelled_unknown_and_foreign_files_are_counted():
    t = _table(("a.jpg", "e-1"), ("b.jpg", "e-2"), ("c.jpg", "e-3"))
    base = [_entry_row("e-1"), _entry_row("e-2"), _entry_row("e-3")]
    rows, rep = _run({"a.jpg": "waves", "b.jpg": None, "c.jpg": "mystery",
                      "zzz.jpg": "waves"}, t, base)
    assert [r["entry_id"] for r in rows] == ["e-1"]
    assert rep.not_judged == 1 and rep.unknown_class == {"mystery": 1}
    assert rep.not_in_queue == 1


def test_sealed_or_foreign_item_is_dropped_without_a_count():
    t = _table(("a.jpg", "e-1"), image=STEM_A)
    rows, rep = _run({"a.jpg": "waves", "b.jpg": "waves"}, t,
                     [_entry_row("e-1")])
    assert rows == [] and rep.built == 0 and rep.not_judged == 0
    assert rep.not_in_queue == 1  # b.jpg is not in the table
    t = _table(("a.jpg", "e-1"), image="DJIP4_RGB_AU_ZZZB_20200102T093015_1")
    rows, rep = _run({"a.jpg": "waves"}, t, [_entry_row("e-1")])
    assert rows == [] and rep.not_in_queue == 0


def test_retracted_entry_is_skipped_and_counted():
    gone = _entry_row("e-1", retracted=True, time="2026-07-01T00:00:00+00:00")
    rows, rep = _run({"a.jpg": "waves"}, _table(("a.jpg", "e-1")),
                     [_entry_row("e-1"), gone])
    assert rows == [] and rep.entry_gone == 1


def test_relabelled_entry_still_gets_the_answer():
    other = _entry_row("e-1", label="waves", view=None, false_positive=True,
                       certainty="checked", by="R-BBBB", kind="grid_label",
                       time="2026-07-01T00:00:00+00:00")
    rows, rep = _run({"a.jpg": "turtle_deep"}, _table(("a.jpg", "e-1")),
                     [_entry_row("e-1"), other])
    assert rep.built == 1 and rows[0]["entry_id"] == "e-1"


def _import_as(reviewer, cls, base):
    rows, _ = _run({"a.jpg": cls}, _table(("a.jpg", "e-1")), base,
                   reviewer=reviewer)
    return base + rows


def test_two_reviewers_agreeing_through_the_importer_is_settled():
    rows = _import_as("R-AAAA", "turtle_deep", [_entry_row("e-1")])
    rows = _import_as("R-BBBB", "turtle_deep", rows)
    (e,) = current_entries(rows)
    assert e.certainty == "settled" and not e.conflict


def test_two_reviewers_disagreeing_is_a_conflict():
    rows = _import_as("R-AAAA", "turtle_deep", [_entry_row("e-1")])
    rows = _import_as("R-BBBB", "waves", rows)
    (e,) = current_entries(rows)
    assert e.conflict is True and e.certainty == "unsure"


def _again(base, rows, cls, reviewer="R-AAAA", time=None):
    labels = {"a.jpg": cls}
    got, _ = read_grid_labels_from(labels, {"a.jpg": time} if time else None,
                                   True)
    return grid_label_rows(OPEN, got, _table(("a.jpg", "e-1")), reviewer,
                           base + rows, NOW, SEAL)


def test_answer_changed_back_to_an_earlier_one_is_appended():
    base, rows = [_entry_row("e-1")], []
    for cls, t in (("turtle_deep", "2026-12-01T00:00:00Z"),
                   ("waves", "2026-12-02T00:00:00Z"),
                   ("turtle_deep", "2026-12-03T00:00:00Z")):
        new, _ = _again(base, rows, cls, time=t)
        assert len(new) == 1
        rows += new
    (e,) = current_entries(base + rows)
    assert e.label == "turtle" and e.view == "deep"
    new, _ = _again(base, rows, "turtle_deep", time="2026-12-03T00:00:00Z")
    assert new == []


def test_same_unsure_answer_is_not_duplicated_when_the_call_changes():
    base = [_entry_row("e-1")]
    new, _ = _again(base, [], "unsure", time="2026-12-01T00:00:00Z")
    other = _entry_row("e-1", label="waves", view=None, false_positive=True,
                       certainty="checked", by="R-BBBB", kind="grid_label",
                       time="2026-12-02T00:00:00+00:00")
    again, _ = _again(base, new + [other], "unsure")
    assert again == []


def test_same_answer_is_not_duplicated_when_the_shape_changes():
    base = [_entry_row("e-1")]
    new, _ = _again(base, [], "turtle_deep", time="2026-12-01T00:00:00Z")
    poly = _entry_row("e-1", shape="polygon", kind="other",
                      time="2026-12-02T00:00:00+00:00")
    again, _ = _again(base, new + [poly], "turtle_deep")
    assert again == []


def test_image_mismatch_is_counted_not_imported():
    t = _table(("a.jpg", "e-1"))
    rows, rep = _run({"a.jpg": "waves"}, t,
                     [_entry_row("e-1", image=STEM.replace("0042", "0043"))])
    assert rows == [] and rep.image_mismatch == 1 and rep.built == 0


def test_stale_labels_file_is_appended_once_only():
    base, rows = [_entry_row("e-1")], []
    new, _ = _again(base, rows, "ray", time="2026-12-01T00:10:00Z")
    rows += new
    new, _ = _again(base, rows, "turtle_deep", time="2026-12-01T00:05:00Z")
    assert len(new) == 1
    rows += new
    new, _ = _again(base, rows, "turtle_deep", time="2026-12-01T00:05:00Z")
    assert new == []
    (e,) = current_entries(base + rows)
    assert e.label == "ray"
