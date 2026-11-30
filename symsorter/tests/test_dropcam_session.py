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
    guess_settings,
)

LAYOUT = [("0162", "clipboard"), ("0163", "bottom"), ("0164", "bottom"),
          ("0166", "clipboard"), ("0167", "bottom"), ("0168", "boat")]


def fname(key, i):
    return f"DJI_20250508093908_{key}_D_{i:03d}.JPG"


def write_classes(folder, layout, overrides=None):
    overrides = overrides or {}
    cats = ["clipboard", "bottom", "boat"]
    images, anns = [], []
    for key, cls in layout:
        for i in range(1, 4):
            f = fname(key, i)
            c = overrides.get(f, overrides.get(key, cls))
            iid = len(images)
            images.append({"id": iid, "file_name": f})
            anns.append({"id": iid, "image_id": iid, "category_id": cats.index(c)})
    coco = {"categories": [{"id": i, "name": n} for i, n in enumerate(cats)],
            "images": images, "annotations": anns}
    p = folder / "classifications.json"
    p.write_text(json.dumps(coco))
    return p


@pytest.fixture
def folder(tmp_path):
    for key, _ in LAYOUT:
        for i in range(1, 4):
            (tmp_path / fname(key, i)).write_bytes(b"x")
    write_classes(tmp_path, LAYOUT)
    return tmp_path


def opened(folder, **kw):
    return DropcamSession.open(folder, guess_settings(["clipboard", "bottom", "boat"]), user="nick", **kw)


def resort(folder, overrides):
    p = write_classes(folder, LAYOUT, overrides)
    later = time.time() + 5
    os.utime(p, (later, later))


def test_open_builds_two_stations_and_guesses_settings(folder):
    s = guess_settings(["Clipboard", "on bottom", "boat"])
    assert s.clipboard_class == "Clipboard" and s.pickable_classes == ["on bottom"]
    sess = opened(folder)
    assert [st.key for st in sess.stations] == ["0162", "0166"]
    assert len(sess.stations[0].pickable) == 6 and len(sess.stations[1].pickable) == 3
    assert sess.problems == [] and sess.unsorted == 0


def test_no_classifications_raises(tmp_path):
    with pytest.raises(NoClassifications, match="save in the main window first"):
        DropcamSession.open(tmp_path, DropcamSettings())
    assert not (tmp_path / PICKS_FILE).exists()


def test_unreadable_picks_file_raises_and_is_kept(folder):
    (folder / PICKS_FILE).write_text("{")
    with pytest.raises(PicksFileError):
        DropcamSession.open(folder)
    with pytest.raises(PicksFileError):
        opened(folder)
    assert (folder / PICKS_FILE).read_text() == "{"


def test_pick_and_status_persist_across_reopen(folder):
    sess = opened(folder)
    f = fname("0164", 2)
    sess.pick(0, f)
    assert sess.status(0) == "picked" and sess.pick_of(0) == f and not sess.is_auto(0)
    again = DropcamSession.open(folder)
    assert again.settings.clipboard_class == "clipboard"
    assert again.status(0) == "picked" and again.pick_of(0) == f
    assert again.status(1) == "unreviewed" and again.done_count() == 1


def test_pick_non_bottom_refused(folder):
    sess = opened(folder)
    with pytest.raises(NotPickable):
        sess.pick(1, fname("0168", 1))
    with pytest.raises(NotPickable):
        sess.pick(1, fname("0166", 1))


def test_knock_out_to_one_auto_picks(folder):
    sess = opened(folder)
    files = list(sess.stations[0].pickable)
    for f in files[:4]:
        assert sess.knock_out(0, f) is None
    last = sess.knock_out(0, files[4])
    assert last == files[5] and sess.pick_of(0) == files[5] and sess.is_auto(0)
    assert sess.status(0) == "picked"
    sess.unknock(0, files[0])
    assert sess.pick_of(0) is None and sess.status(0) == "unreviewed"
    assert not sess.knocked_out(files[0]) and sess.knocked_out(files[1])


def test_knocking_out_current_pick_clears_it(folder):
    sess = opened(folder)
    f = sess.stations[0].pickable[0]
    sess.pick(0, f)
    sess.knock_out(0, f)
    assert sess.pick_of(0) is None


def test_knock_out_non_pickable_refused(folder):
    sess = opened(folder)
    with pytest.raises(NotPickable):
        sess.knock_out(1, fname("0168", 1))


def test_single_bottom_frame_is_suggestion_not_pick(folder):
    resort(folder, {fname("0167", 2): "boat", fname("0167", 3): "boat"})
    sess = opened(folder)
    assert sess.stations[1].pickable == (fname("0167", 1),)
    assert sess.status(1) == "unreviewed" and sess.pick_of(1) is None
    assert sess.suggestion(1, {}) == fname("0167", 1)


def test_knock_out_group(folder):
    sess = opened(folder)
    auto = sess.knock_out_group(0, "0163")
    assert auto is None
    assert all(sess.knocked_out(fname("0163", i)) for i in range(1, 4))
    assert not sess.knocked_out(fname("0164", 1))


def test_no_usable_and_done_count(folder):
    sess = opened(folder)
    sess.mark_no_usable(1)
    assert sess.status(1) == "no_usable" and sess.done_count() == 1
    sess.pick(1, fname("0167", 1))
    assert sess.status(1) == "picked"
    sess.mark_no_usable(1)
    assert sess.pick_of(1) is None and sess.status(1) == "no_usable"
    sess.clear(1)
    assert sess.status(1) == "unreviewed"


def test_pick_follows_frame_when_station_boundary_moves(folder):
    sess = opened(folder)
    f = fname("0167", 2)
    sess.pick(1, f)
    resort(folder, {"0164": "clipboard"})  # 0164 + 0166 now one clipboard run -> station key 0164
    again = DropcamSession.open(folder)
    assert [st.key for st in again.stations] == ["0162", "0164"]
    assert again.pick_of(1) == f and again.status(1) == "picked"


def test_two_picks_in_one_station_become_conflict(folder):
    sess = opened(folder)
    a, b = fname("0163", 1), fname("0167", 1)
    sess.pick(0, a)
    sess.pick(1, b)
    resort(folder, {"0166": "bottom"})
    again = DropcamSession.open(folder)
    assert len(again.stations) == 1
    assert again.status(0) == "unreviewed" and again.pick_of(0) is None
    assert sorted(again.conflicts(0)) == sorted([a, b])
    again.pick(0, a)
    assert again.status(0) == "picked" and again.conflicts(0) == []


def test_pick_no_longer_pickable_is_flagged(folder):
    sess = opened(folder)
    f = fname("0167", 1)
    sess.pick(1, f)
    resort(folder, {f: "boat"})
    again = DropcamSession.open(folder)
    assert again.status(1) == "unreviewed" and again.flagged(1) == [f]


def test_pick_of_missing_file_is_orphan(folder):
    sess = opened(folder)
    f = fname("0167", 1)
    sess.pick(1, f)
    sess.mark_no_usable(0)
    for key in ("0162", "0167"):
        for i in range(1, 4):
            (folder / fname(key, i)).unlink()
    write_classes(folder, [x for x in LAYOUT if x[0] not in ("0162", "0167")])
    again = DropcamSession.open(folder)
    kinds = sorted(o["kind"] for o in again.orphans)
    assert kinds == ["no_usable", "pick"]
    data = json.loads((folder / PICKS_FILE).read_text())
    assert any(p["file"] == f for p in data["picks"])


def test_photo_defaults_to_sharpest_and_can_be_set(folder):
    sess = opened(folder)
    clip = sess.stations[0].clipboard_files
    scores = {clip[0]: 1.0, clip[1]: 9.0, clip[2]: None}
    assert sess.photo(0, scores) == clip[1]
    assert sess.photo(0, {}) == clip[0]
    sess.set_photo(0, clip[2])
    assert sess.photo(0, scores) == clip[2]
    with pytest.raises(NotPickable):
        sess.set_photo(0, fname("0163", 1))
    assert sess.photo(1, {}) == fname("0166", 1)


def test_suggestion_ignores_knocked_out_and_none_scores(folder):
    sess = opened(folder)
    p = sess.stations[0].pickable
    scores = {p[0]: 5.0, p[1]: 50.0, p[2]: None}
    assert sess.suggestion(0, scores) == p[1]
    sess.knock_out(0, p[1])
    assert sess.suggestion(0, scores) == p[0]
    assert sess.suggestion(0, {}) == p[0]


def test_reload_if_changed(folder):
    sess = opened(folder)
    assert sess.reload_if_changed() is False
    resort(folder, {"0168": "clipboard"})
    assert sess.reload_if_changed() is True
    assert len(sess.stations) == 3


def test_missing_clipboard_class_reports_problem(folder):
    sess = DropcamSession.open(folder, DropcamSettings(clipboard_class="slate", pickable_classes=["bottom"]))
    assert [st.key for st in sess.stations] == ["none"]
    assert sess.problems == ["Clipboard class 'slate' not found in classifications.json"]


def test_unsorted_and_ignored_counts(folder):
    (folder / "DJI_20250508093908_0169_D_001.JPG").write_bytes(b"x")
    (folder / "Current.gpx").write_text("")
    sess = opened(folder)
    assert sess.unsorted == 1 and sess.ignored == []


def test_only_unmatched_images_count_as_ignored(folder):
    (folder / "Current.gpx").write_text("")
    (folder / "clip.MP4").write_bytes(b"x")
    (folder / "odd_name.JPG").write_bytes(b"x")
    sess = opened(folder)
    assert sess.ignored == ["odd_name.JPG"]


def test_knocking_out_one_conflict_keeps_the_other(folder):
    sess = opened(folder)
    a, b = fname("0163", 1), fname("0167", 1)
    sess.pick(0, a)
    sess.pick(1, b)
    resort(folder, {"0166": "bottom"})
    again = DropcamSession.open(folder)
    again.knock_out(0, b)
    assert again.pick_of(0) == a and again.status(0) == "picked"


def test_failed_save_rolls_back(folder):
    sess = opened(folder)
    os.chmod(folder, 0o555)
    try:
        with pytest.raises(OSError):
            sess.pick(0, fname("0163", 1))
        assert sess.pick_of(0) is None and sess.status(0) == "unreviewed"
        with pytest.raises(OSError):
            sess.knock_out(0, fname("0163", 1))
        assert not sess.knocked_out(fname("0163", 1))
    finally:
        os.chmod(folder, 0o755)
