import json
import os
import time

import pytest

from symsorter.dropcam.session import (
    PICKS_FILE,
    DropcamSession,
    DropcamSettings,
    NoClassifications,
    NotPickable,
    PicksFileError,
)

CLASSES = ["clipboard", "bottom", "boat"]


def fname(key, i):
    return f"DJI_20250508093908_{key}_D_{i:03d}.JPG"


# group 0162: 3 clipboard + 3 bottom; group 0163: 4 bottom + 1 boat; group 0164: 2 bottom
LAYOUT = {
    "0162": ["clipboard"] * 3 + ["bottom"] * 3,
    "0163": ["bottom"] * 4 + ["boat"],
    "0164": ["bottom"] * 2,
}


def write_classes(folder, layout, overrides=None, unsorted=()):
    overrides = overrides or {}
    images, anns = [], []
    for key, classes in layout.items():
        for i, cls in enumerate(classes, start=1):
            f = fname(key, i)
            iid = len(images)
            images.append({"id": iid, "file_name": f})
            if f in unsorted:
                continue
            c = overrides.get(f, cls)
            anns.append({"id": iid, "image_id": iid, "category_id": CLASSES.index(c)})
    coco = {"categories": [{"id": i, "name": n} for i, n in enumerate(CLASSES)],
            "images": images, "annotations": anns}
    p = folder / "classifications.json"
    p.write_text(json.dumps(coco))
    return p


def make_files(folder, layout):
    for key, classes in layout.items():
        for i in range(1, len(classes) + 1):
            (folder / fname(key, i)).write_bytes(b"x")


@pytest.fixture
def folder(tmp_path):
    make_files(tmp_path, LAYOUT)
    write_classes(tmp_path, LAYOUT)
    return tmp_path


def opened(folder, classes=None):
    return DropcamSession.open(folder, DropcamSettings(pick_classes=classes or ["clipboard", "bottom"]),
                               user="nick")


def resort(folder, overrides=None, unsorted=()):
    p = write_classes(folder, LAYOUT, overrides, unsorted)
    later = time.time() + 5
    os.utime(p, (later, later))


def test_groups_and_class_rows(folder):
    s = opened(folder)
    assert [g.key for g in s.groups] == ["0162", "0163", "0164"]
    g0 = s.groups[0]
    assert list(g0.rows) == ["clipboard", "bottom"]
    assert g0.rows["clipboard"] == tuple(fname("0162", i) for i in (1, 2, 3))
    assert list(s.groups[1].rows) == ["bottom", "boat"]       # pick classes first, then others
    assert s.pick_classes_in(1) == ["bottom"]
    assert s.problems == [] and s.unsorted == 0


def test_default_settings_pick_every_class(folder):
    s = DropcamSession.open(folder)
    assert s.settings.pick_classes == CLASSES


def test_no_classifications_raises(tmp_path):
    with pytest.raises(NoClassifications, match="save in the main window first"):
        DropcamSession.open(tmp_path, DropcamSettings())
    assert not (tmp_path / PICKS_FILE).exists()


def test_unreadable_picks_file_raises_and_is_kept(folder):
    (folder / PICKS_FILE).write_text("{")
    with pytest.raises(PicksFileError):
        DropcamSession.open(folder)
    assert (folder / PICKS_FILE).read_text() == "{"


def test_version1_file_is_moved_aside(folder):
    (folder / PICKS_FILE).write_text(json.dumps({"version": 1, "picks": [{"file": "x"}]}))
    s = DropcamSession.open(folder)
    assert (folder / "dropcam_picks.v1.json").exists()
    assert s.pick_of(0, "bottom") is None


def test_one_pick_per_class_and_status(folder):
    s = opened(folder)
    assert s.status(0) == "unreviewed"
    s.pick(0, fname("0162", 2))
    assert s.pick_of(0, "clipboard") == fname("0162", 2) and s.status(0) == "partial"
    s.pick(0, fname("0162", 5))
    assert s.pick_of(0, "bottom") == fname("0162", 5) and s.status(0) == "done"
    s.pick(0, fname("0162", 4))                                 # replaces the bottom pick
    assert s.pick_of(0, "bottom") == fname("0162", 4) and s.pick_of(0, "clipboard") == fname("0162", 2)
    again = DropcamSession.open(folder)
    assert again.pick_of(0, "bottom") == fname("0162", 4) and again.done_count() == 1


def test_non_pick_class_and_unsorted_refused(folder):
    s = opened(folder)
    with pytest.raises(NotPickable):
        s.pick(1, fname("0163", 5))                             # boat is not a pick class
    resort(folder, unsorted={fname("0164", 1)})
    s = DropcamSession.open(folder)
    assert s.groups[2].unsorted == (fname("0164", 1),)
    with pytest.raises(NotPickable):
        s.pick(2, fname("0164", 1))


def test_group_done_ignores_classes_not_present(folder):
    s = opened(folder)
    s.pick(2, fname("0164", 1))                                 # 0164 only has bottom
    assert s.status(2) == "done"


def test_knock_out_to_one_auto_picks_that_row(folder):
    s = opened(folder)
    files = s.groups[1].rows["bottom"]
    assert s.knock_out(1, files[0]) is None
    assert s.knock_out(1, files[1]) is None
    assert s.knock_out(1, files[2]) == files[3]
    assert s.pick_of(1, "bottom") == files[3] and s.is_auto(1, "bottom")
    s.unknock(1, files[0])
    assert s.pick_of(1, "bottom") is None


def test_knocking_out_current_pick_clears_it(folder):
    s = opened(folder)
    f = fname("0162", 4)
    s.pick(0, f)
    s.knock_out(0, f)
    assert s.pick_of(0, "bottom") is None


def test_single_frame_row_is_suggestion_not_pick(folder):
    resort(folder, {fname("0164", 2): "boat"})
    s = opened(folder)
    assert s.groups[2].rows["bottom"] == (fname("0164", 1),)
    assert s.pick_of(2, "bottom") is None and s.suggestion(2, "bottom", {}) == fname("0164", 1)


def test_none_usable_per_class(folder):
    s = opened(folder)
    s.mark_none_usable(0, "clipboard")
    assert s.none_usable(0, "clipboard") and s.status(0) == "partial"
    s.pick(0, fname("0162", 4))
    assert s.status(0) == "done"
    s.pick(0, fname("0162", 1))                                 # picking clears none-usable
    assert not s.none_usable(0, "clipboard")
    s.mark_none_usable(0, "clipboard")
    assert s.pick_of(0, "clipboard") is None
    s.clear(0, "clipboard")
    assert not s.none_usable(0, "clipboard") and s.status(0) == "partial"


def test_pick_follows_frame_when_class_changes(folder):
    f = fname("0163", 5)
    resort(folder, {f: "bottom"})
    s = opened(folder)
    s.pick(1, f)
    resort(folder, {f: "bottom", fname("0163", 1): "clipboard"})
    again = DropcamSession.open(folder)
    assert again.pick_of(1, "bottom") == f


def test_two_picks_in_one_row_become_conflict(folder):
    s = opened(folder)
    a, b = fname("0162", 1), fname("0162", 4)
    s.pick(0, a)                                                 # clipboard
    s.pick(0, b)                                                 # bottom
    resort(folder, {a: "bottom"})                                # both now bottom
    again = DropcamSession.open(folder)
    assert again.pick_of(0, "bottom") is None
    assert sorted(again.conflicts(0, "bottom")) == sorted([a, b])
    again.pick(0, a)
    assert again.pick_of(0, "bottom") == a and again.conflicts(0, "bottom") == []


def test_pick_no_longer_pickable_is_flagged(folder):
    s = opened(folder)
    f = fname("0162", 4)
    s.pick(0, f)
    resort(folder, {f: "boat"})
    again = DropcamSession.open(folder)
    assert again.pick_of(0, "bottom") is None and again.flagged(0) == [f]


def test_pick_of_missing_file_is_orphan(folder):
    s = opened(folder)
    f = fname("0164", 1)
    s.pick(2, f)
    for i in (1, 2):
        (folder / fname("0164", i)).unlink()
    again = DropcamSession.open(folder)
    assert [o["file"] for o in again.orphans] == [f]
    assert any(p["file"] == f for p in json.loads((folder / PICKS_FILE).read_text())["picks"])


def test_suggestion_sharpest_unknocked(folder):
    s = opened(folder)
    row = s.groups[1].rows["bottom"]
    scores = {row[0]: 5.0, row[1]: 50.0, row[2]: None}
    assert s.suggestion(1, "bottom", scores) == row[1]
    s.knock_out(1, row[1])
    assert s.suggestion(1, "bottom", scores) == row[0]


def test_next_unresolved_class(folder):
    s = opened(folder)
    assert s.next_unresolved(0) == "clipboard"
    s.pick(0, fname("0162", 1))
    assert s.next_unresolved(0) == "bottom"
    s.pick(0, fname("0162", 4))
    assert s.next_unresolved(0) is None


def test_failed_save_rolls_back(folder):
    s = opened(folder)
    os.chmod(folder, 0o555)
    try:
        with pytest.raises(OSError):
            s.pick(0, fname("0162", 4))
        assert s.pick_of(0, "bottom") is None
    finally:
        os.chmod(folder, 0o755)


def test_reload_if_changed(folder):
    s = opened(folder)
    assert s.reload_if_changed() is False
    resort(folder, {fname("0164", 1): "clipboard"})
    assert s.reload_if_changed() is True
    assert list(s.groups[2].rows) == ["clipboard", "bottom"]


def test_missing_pick_class_reports_problem(folder):
    s = DropcamSession.open(folder, DropcamSettings(pick_classes=["slate", "bottom"]))
    assert s.problems == ["Class 'slate' not found in classifications.json"]


def test_only_unmatched_images_count_as_ignored(folder):
    (folder / "Current.gpx").write_text("")
    (folder / "odd_name.JPG").write_bytes(b"x")
    s = opened(folder)
    assert s.ignored == ["odd_name.JPG"]
