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


# bursts: station 0162 = 0162 clipboard x3, 0163 bottom x3, 0164 bottom x2 + boat;
#         station 0166 = 0166 clipboard x3, 0167 bottom x3
LAYOUT = {
    "0162": ["clipboard"] * 3,
    "0163": ["bottom"] * 3,
    "0164": ["bottom"] * 2 + ["boat"],
    "0166": ["clipboard"] * 3,
    "0167": ["bottom"] * 3,
}
PICK = ["clipboard", "bottom"]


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
            c = overrides.get(f, overrides.get(key, cls))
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


def settings(pick=None, clip="clipboard", regex=None):
    s = DropcamSettings(clipboard_class=clip, pick_classes=list(pick or PICK))
    if regex:
        s.group_regex = regex
    return s


def opened(folder, **kw):
    return DropcamSession.open(folder, settings(**kw), user="nick")


def resort(folder, overrides=None, unsorted=()):
    p = write_classes(folder, LAYOUT, overrides, unsorted)
    later = time.time() + 5
    os.utime(p, (later, later))


def test_stations_are_clipboard_burst_plus_following_bursts(folder):
    s = opened(folder)
    assert [st.key for st in s.stations] == ["0162", "0166"]
    assert [b.key for b in s.stations[0].bursts] == ["0162", "0163", "0164"]
    assert [b.key for b in s.stations[1].bursts] == ["0166", "0167"]
    assert s.burst_label(s.stations[0].bursts[2]) == "0164 mixed"
    assert s.burst_label(s.stations[0].bursts[1]) == "0163 bottom"
    assert s.pick_classes_in(0) == ["clipboard", "bottom"]
    assert s.problems == [] and s.unsorted == 0


def test_default_settings(folder):
    s = DropcamSession.open(folder)
    assert s.settings.clipboard_class == "clipboard" and s.settings.pick_classes == CLASSES


def test_no_classifications_raises(tmp_path):
    with pytest.raises(NoClassifications, match="save in the main window first"):
        DropcamSession.open(tmp_path, DropcamSettings())
    assert not (tmp_path / PICKS_FILE).exists()


def test_unreadable_picks_file_raises_and_is_kept(folder):
    (folder / PICKS_FILE).write_text("{")
    with pytest.raises(PicksFileError):
        DropcamSession.open(folder)
    assert (folder / PICKS_FILE).read_text() == "{"


def test_older_picks_files_are_moved_aside(folder):
    (folder / PICKS_FILE).write_text(json.dumps({"version": 2, "picks": []}))
    DropcamSession.open(folder)
    assert (folder / "dropcam_picks.v2.json").exists()
    (folder / PICKS_FILE).write_text(json.dumps({"version": 1, "picks": []}))
    DropcamSession.open(folder)
    assert (folder / "dropcam_picks.v1.json").exists()


def test_one_pick_per_class_per_station(folder):
    s = opened(folder)
    assert s.status(0) == "unreviewed"
    s.pick(0, fname("0162", 2))
    assert s.pick_of(0, "clipboard") == fname("0162", 2) and s.status(0) == "partial"
    s.pick(0, fname("0163", 1))
    s.pick(0, fname("0164", 2))                                # bottom pick moves to another burst
    assert s.pick_of(0, "bottom") == fname("0164", 2) and s.status(0) == "done"
    again = DropcamSession.open(folder)
    assert again.pick_of(0, "bottom") == fname("0164", 2) and again.done_count() == 1


def test_non_pick_class_and_other_station_refused(folder):
    s = opened(folder)
    with pytest.raises(NotPickable):
        s.pick(0, fname("0164", 3))                            # boat
    with pytest.raises(NotPickable):
        s.pick(0, fname("0167", 1))                            # belongs to station 2


def test_knock_out_to_one_auto_picks_class(folder):
    s = opened(folder)
    bottoms = [fname("0163", i) for i in (1, 2, 3)] + [fname("0164", i) for i in (1, 2)]
    for f in bottoms[:3]:
        assert s.knock_out(0, f) is None
    assert s.knock_out(0, bottoms[3]) == bottoms[4]
    assert s.pick_of(0, "bottom") == bottoms[4] and s.is_auto(0, "bottom")
    s.unknock(0, bottoms[0])
    assert s.pick_of(0, "bottom") is None


def test_knock_out_burst(folder):
    s = opened(folder)
    s.knock_out_burst(0, "0163")
    assert all(s.knocked_out(fname("0163", i)) for i in (1, 2, 3))
    assert not s.knocked_out(fname("0164", 1))


def test_none_usable_per_class(folder):
    s = opened(folder)
    s.mark_none_usable(0, "clipboard")
    assert s.none_usable(0, "clipboard") and s.status(0) == "partial"
    s.pick(0, fname("0163", 1))
    assert s.status(0) == "done"
    s.pick(0, fname("0162", 1))
    assert not s.none_usable(0, "clipboard")
    s.clear(0, "clipboard")
    assert s.status(0) == "partial"


def test_single_frame_class_is_suggestion_not_pick(folder):
    resort(folder, {fname("0167", 2): "boat", fname("0167", 3): "boat"})
    s = opened(folder)
    assert s.pick_of(1, "bottom") is None and s.suggestion(1, "bottom", {}) == fname("0167", 1)


def test_pick_follows_frame_when_station_boundary_moves(folder):
    s = opened(folder)
    f = fname("0164", 1)
    s.pick(0, f)
    # 0164 becomes a clipboard burst; with 0166 right after it they share one station start
    resort(folder, {"0164": "clipboard", fname("0164", 1): "bottom"})
    again = DropcamSession.open(folder)
    assert [st.key for st in again.stations] == ["0162", "0164"]
    assert [b.key for b in again.stations[1].bursts] == ["0164", "0166", "0167"]
    assert again.pick_of(1, "bottom") == f


def test_two_picks_in_one_class_become_conflict(folder):
    s = opened(folder)
    a, b = fname("0163", 1), fname("0167", 1)
    s.pick(0, a)
    s.pick(1, b)
    resort(folder, {"0166": "bottom"})                         # stations merge
    again = DropcamSession.open(folder)
    assert len(again.stations) == 1 and again.pick_of(0, "bottom") is None
    assert sorted(again.conflicts(0, "bottom")) == sorted([a, b])
    again.knock_out(0, b)
    assert again.pick_of(0, "bottom") == a


def test_pick_no_longer_pickable_is_flagged(folder):
    s = opened(folder)
    f = fname("0163", 1)
    s.pick(0, f)
    resort(folder, {f: "boat"})
    again = DropcamSession.open(folder)
    assert again.pick_of(0, "bottom") is None and again.flagged(0) == [f]


def test_pick_of_missing_file_is_orphan(folder):
    s = opened(folder)
    f = fname("0167", 1)
    s.pick(1, f)
    (folder / f).unlink()
    again = DropcamSession.open(folder)
    assert [o["file"] for o in again.orphans] == [f]


def test_suggestion_sharpest_across_bursts(folder):
    s = opened(folder)
    scores = {fname("0163", 1): 5.0, fname("0164", 2): 50.0}
    assert s.suggestion(0, "bottom", scores) == fname("0164", 2)
    s.knock_out(0, fname("0164", 2))
    assert s.suggestion(0, "bottom", scores) == fname("0163", 1)


def test_next_unresolved_class(folder):
    s = opened(folder)
    assert s.next_unresolved(0) == "clipboard"
    s.pick(0, fname("0162", 1))
    assert s.next_unresolved(0) == "bottom"


def test_failed_save_rolls_back(folder):
    s = opened(folder)
    os.chmod(folder, 0o555)
    try:
        with pytest.raises(OSError):
            s.pick(0, fname("0163", 1))
        assert s.pick_of(0, "bottom") is None
    finally:
        os.chmod(folder, 0o755)


def test_reload_if_changed(folder):
    s = opened(folder)
    assert s.reload_if_changed() is False
    resort(folder, {"0166": "bottom"})
    assert s.reload_if_changed() is True and len(s.stations) == 1


def test_missing_classes_report_problems(folder):
    s = DropcamSession.open(folder, settings(pick=["slate", "bottom"], clip="board"))
    assert s.problems == ["Clipboard class 'board' not found in classifications.json",
                          "Class 'slate' not found in classifications.json"]
    assert [st.key for st in s.stations] == ["none"]


def test_unsorted_and_ignored(folder):
    resort(folder, unsorted={fname("0167", 3)})
    (folder / "odd_name.JPG").write_bytes(b"x")
    (folder / "Current.gpx").write_text("")
    s = opened(folder)
    assert s.unsorted == 1 and s.ignored == ["odd_name.JPG"]
    assert s.burst_label(s.stations[1].bursts[1]) == "0167 mixed"
