import gc
import json

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QSize, Qt, QThreadPool
from PySide6.QtTest import QTest

from symsorter.review.contract import load_decisions
from symsorter.review.session import ReviewSession
from symsorter.slices.session import LocalSettings
from symsorter.tests.test_review_session import make_flight
from symsorter.ui import review_window as rw
from symsorter.ui.review_window import ReviewWindow, fits, grid_for


_MADE: list = []


def make_window(session, load_async=False):
    """Every window built here is closed and deleted when its test ends."""
    w = ReviewWindow(session, load_async=load_async)
    _MADE.append(w)
    return w


@pytest.fixture(autouse=True)
def _close_windows(qapp):
    yield
    QThreadPool.globalInstance().waitForDone(5000)
    while _MADE:
        w = _MADE.pop()
        w.close()
        w.deleteLater()
    rw._OPEN.clear()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    # then collect at a known point so an unrelated allocation-triggered GC (e.g. during
    # test_review_simulate) cannot destroy Qt objects mid-test
    gc.collect()


def build(tmp_path, n=30, grid=(4, 2), with_frames=True, **kw):
    fd, gd = make_flight(tmp_path, n, frames_root=(tmp_path if with_frames else None), **kw)
    s = ReviewSession(fd, "turtle", gd, LocalSettings([tmp_path], "nick"), tiles_for=lambda: grid)
    w = make_window(s)
    return fd, gd, s, w


def rows(fd):
    return load_decisions(fd / "turtle" / "decisions.jsonl")


def test_grid_for_and_fits():
    assert grid_for(1300, 700) == (8, 4)
    assert fits((8, 4), 1000, 500) is True
    assert fits((8, 4), 900, 400) is False


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_keys_end_screens_and_write_log(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    first = s.current_screen()[0].id
    w.toggle(0)
    assert w.selected_ids() == {first}
    QTest.keyClick(w, Qt.Key_T)
    assert rows(fd)[0].positive == (first,)
    QTest.keyClick(w, Qt.Key_R)
    r = rows(fd)
    assert len(r) == 2 and r[1].positive == ()
    assert "screen 3" in w.header.text() and "found 1" in w.header.text()


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_unsure_and_reverse_reject(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    shown = [c.id for c in s.current_screen()]
    w.toggle(0)
    w.toggle(1)
    QTest.keyClick(w, Qt.Key_U)
    assert w.unsure_ids() == set(shown[:2]) and w.selected_ids() == set()
    w.toggle(2)
    QTest.keyClick(w, Qt.Key_R)
    r = rows(fd)[0]
    assert set(r.positive) == set(shown) - {shown[2]} - set(shown[:2])
    assert set(r.unsure) == set(shown[:2])


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_toggled_unsure_tile_is_never_positive(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    shown = [c.id for c in s.current_screen()]
    w.toggle(0)
    QTest.keyClick(w, Qt.Key_U)
    w.toggle(0)  # clicking an unsure tile clears the mark, never leaves it selected too
    assert w.unsure_ids() == set() and w.selected_ids() == set()
    w.toggle(0)
    QTest.keyClick(w, Qt.Key_U)
    w.toggle(1)
    QTest.keyClick(w, Qt.Key_T)
    r = rows(fd)[0]
    assert r.positive == (shown[1],) and r.unsure == (shown[0],)
    assert not set(r.positive) & set(r.unsure)


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_undo_key(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    before = [c.id for c in s.current_screen()]
    QTest.keyClick(w, Qt.Key_R)
    assert [c.id for c in s.current_screen()] != before
    QTest.keyClick(w, Qt.Key_Z)
    assert [c.id for c in s.current_screen()] == before
    assert rows(fd)[-1].undo == 1


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_zoom_keys_cycle_and_persist(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    for _ in range(3):
        QTest.keyClick(w, Qt.Key_Plus)
    assert s.zoom == 64
    QTest.keyClick(w, Qt.Key_Plus)
    assert s.zoom == 64
    QTest.keyClick(w, Qt.Key_Minus)
    assert s.zoom == 128
    QTest.keyClick(w, Qt.Key_R)
    assert rows(fd)[0].zoom == 128
    QTest.keyClick(w, Qt.Key_Equal, Qt.ControlModifier | Qt.ShiftModifier)
    assert s.zoom == 64


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_missing_frame_tile_is_placeholder_and_decidable(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, with_frames=False)
    w.show_screen()
    assert w._missing == {c.id for c in s.current_screen()}
    assert w._tiles[0].pixmap().toImage().pixelColor(2, 2).red() == 110  # grey placeholder
    w.toggle(0)
    QTest.keyClick(w, Qt.Key_T)
    assert len(rows(fd)) == 1 and len(rows(fd)[0].positive) == 1


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_resume_on_too_small_display_blocks_keys(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    QTest.keyClick(w, Qt.Key_R)
    s2 = ReviewSession(fd, "turtle", gd, LocalSettings([tmp_path], "nick"))
    w2 = make_window(s2)
    w2.grid_area_size = lambda: QSize(300, 200)  # 75 px tiles for a 4x2 grid
    w2.show_screen()
    assert "too small" in w2.message.text() and "4×2" in w2.message.text()
    QTest.keyClick(w2, Qt.Key_R)
    QTest.keyClick(w2, Qt.Key_Z)
    assert len(rows(fd)) == 1


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_resume_when_display_fits_continues(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    QTest.keyClick(w, Qt.Key_R)
    s2 = ReviewSession(fd, "turtle", gd, LocalSettings([tmp_path], "nick"))
    w2 = make_window(s2)
    w2.grid_area_size = lambda: QSize(800, 400)
    w2.show_screen()
    QTest.keyClick(w2, Qt.Key_R)
    assert len(rows(fd)) == 2


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_session_runs_to_end_and_shows_summary(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, n=25)
    w.show_screen()
    for _ in range(10):
        if s.done:
            break
        QTest.keyClick(w, Qt.Key_R)
    assert s.done
    assert json.loads((fd / "turtle" / "summary.json").read_text())["screens"] == 4
    assert "screens" in w.message.text()
    QTest.keyClick(w, Qt.Key_R)  # finished: keys do nothing
    assert len(rows(fd)) == 4


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_blocked_window_unlocks_after_resize(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    QTest.keyClick(w, Qt.Key_R)
    s2 = ReviewSession(fd, "turtle", gd, LocalSettings([tmp_path], "nick"))
    w2 = make_window(s2)
    w2.grid_area_size = lambda: QSize(300, 200)
    w2.show()
    w2.show_screen()
    assert w2._blocked
    w2.grid_area_size = lambda: QSize(800, 400)
    w2.resize(w2.width() + 7, w2.height() + 7)
    assert not w2._blocked and not w2.message.isVisible()
    QTest.keyClick(w2, Qt.Key_R)
    assert len(rows(fd)) == 2


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_new_session_never_locks_when_narrowed(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    w.grid_area_size = lambda: QSize(200, 100)
    QTest.keyClick(w, Qt.Key_R)
    QTest.keyClick(w, Qt.Key_R)
    assert not w._blocked and len(rows(fd)) == 2


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_finished_session_on_small_display_shows_summary(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, n=8)
    w.show_screen()
    QTest.keyClick(w, Qt.Key_R)
    assert s.done
    s2 = ReviewSession(fd, "turtle", gd, LocalSettings([tmp_path], "nick"))
    w2 = make_window(s2)
    w2.grid_area_size = lambda: QSize(100, 100)
    w2.show_screen()
    assert "screens" in w2.message.text() and not w2._blocked


@pytest.mark.skip(reason="v1 engine API, replaced in Task 7")
def test_unreadable_frame_labelled_differently(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    for p in (tmp_path / "F1" / "images").glob("*.JPG"):
        p.write_bytes(b"not a jpeg")
    w.show_screen()
    assert w._unreadable and w._unreadable == w._missing


def test_newest_golden(tmp_path):
    for n in ("v2", "v10", "v1", "notes"):
        (tmp_path / n).mkdir()
    assert rw._newest_golden(tmp_path).name == "v10"
    with pytest.raises(FileNotFoundError):
        rw._newest_golden(tmp_path / "none")


def test_stored_invalid_settings_ask_again(qapp, tmp_path, monkeypatch):
    from pathlib import Path
    from symsorter.review.session import load_review_local, save_review_local
    save_review_local(tmp_path, LocalSettings([tmp_path / "gone"], "nick"))
    asked = []

    def fake_ask(parent, roots, reviewer=None):
        asked.append((roots, reviewer))
        return [tmp_path], "nick"
    from symsorter.ui import slice_review
    monkeypatch.setattr(slice_review, "_ask_settings", fake_ask)
    local, save = rw._settings_for(None, tmp_path)
    assert asked == [([tmp_path / "gone"], "nick")] and save and local.survey_roots == [tmp_path]
    save_review_local(tmp_path, local)
    asked.clear()
    assert rw._settings_for(None, tmp_path)[1] is False and not asked


def _golden_tree(tmp_path):
    """Flight F1 with golden at <root>/golden/turtle/v1 (the layout the dialog expects)."""
    import shutil
    fd, gd = make_flight(tmp_path, 30, frames_root=tmp_path)
    groot = tmp_path / "golden" / "turtle"
    groot.mkdir(parents=True)
    shutil.move(str(gd), groot / "v1")
    return fd, groot


def _add_version(groot, name):
    import shutil
    shutil.copytree(groot / "v1", groot / name)
    m = json.loads((groot / name / "manifest.json").read_text())
    m["version"] = name
    (groot / name / "manifest.json").write_text(json.dumps(m))


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_reopen_uses_the_golden_version_the_log_started_on(qapp, tmp_path, monkeypatch):
    fd, groot = _golden_tree(tmp_path)
    assert rw._golden_for(fd, "turtle") == groot / "v1"
    s = ReviewSession(fd, "turtle", groot / "v1", LocalSettings([tmp_path], "nick"),
                      tiles_for=lambda: (4, 2))
    s.end_screen("R")
    _add_version(groot, "v2")
    assert rw._golden_for(fd, "turtle") == groot / "v1"
    monkeypatch.setattr(rw, "_settings_for", lambda parent, root: (LocalSettings([tmp_path], "nick"), False))
    warned = []
    monkeypatch.setattr(rw.QMessageBox, "warning", lambda *a: warned.append(a[2]))
    w = rw.open_review_session_dialog(None, fd)
    _MADE.append(w)
    assert not warned and w is not None and w.session.golden.version == "v1"
    # a new flight (no log) takes the newest version
    (fd / "turtle" / "decisions.jsonl").unlink()
    assert rw._golden_for(fd, "turtle") == groot / "v2"


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_reopen_with_missing_started_golden_version_says_so(qapp, tmp_path):
    import shutil
    fd, groot = _golden_tree(tmp_path)
    s = ReviewSession(fd, "turtle", groot / "v1", LocalSettings([tmp_path], "nick"),
                      tiles_for=lambda: (4, 2))
    s.end_screen("R")
    _add_version(groot, "v2")
    shutil.rmtree(groot / "v1")
    with pytest.raises(FileNotFoundError, match="v1"):
        rw._golden_for(fd, "turtle")


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_t_and_r_ignored_while_a_tile_is_loading(qapp, tmp_path):
    from PySide6.QtGui import QImage
    fd, gd, s, w = build(tmp_path, with_frames=False)
    w.show_screen()
    cid = s.current_screen()[0].id
    w._missing.discard(cid)
    w._pending.add(cid)  # as if its frame were still being decoded
    assert w.loading()
    QTest.keyClick(w, Qt.Key_T)
    QTest.keyClick(w, Qt.Key_R)
    assert rows(fd) == []
    w._on_loaded(cid, QImage(), "missing")  # resolved as not found: decidable
    assert not w.loading()
    QTest.keyClick(w, Qt.Key_R)
    assert len(rows(fd)) == 1


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_async_load_blocks_keys_until_tiles_arrive(qapp, tmp_path):
    import threading
    import time
    fd, gd = make_flight(tmp_path, 30, frames_root=tmp_path)
    s = ReviewSession(fd, "turtle", gd, LocalSettings([tmp_path], "nick"), tiles_for=lambda: (4, 2))
    gate = threading.Event()
    real = s.frame_path
    s.frame_path = lambda c: (gate.wait(5), real(c))[1]  # decoding held until the gate opens
    w = make_window(s, load_async=True)
    try:
        w.show_screen()
        assert w.loading()
        QTest.keyClick(w, Qt.Key_R)
        assert rows(fd) == []
    finally:
        gate.set()
    deadline = time.monotonic() + 5
    while w.loading() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert not w.loading()
    QTest.keyClick(w, Qt.Key_R)
    assert len(rows(fd)) == 1


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_grid_follows_resize_until_first_screen_is_decided(qapp, tmp_path):
    fd, gd = make_flight(tmp_path, 80, frames_root=tmp_path)
    area = [QSize(640, 320)]
    holder = {}
    s = ReviewSession(fd, "turtle", gd, LocalSettings([tmp_path], "nick"),
                      tiles_for=lambda: grid_for(holder["w"].grid_area_size().width(),
                                                 holder["w"].grid_area_size().height())
                      if "w" in holder else (1, 1))
    w = make_window(s)
    holder["w"] = w
    w.grid_area_size = lambda: area[0]
    w.show()
    w.show_screen()
    assert len(s.current_screen()) == 8 and w._grid_cells == (4, 2)
    area[0] = QSize(1280, 640)  # maximised before the first key
    w.resize(w.width() + 10, w.height() + 10)
    assert w._grid_cells == (8, 4) and len(w._screen) == 32
    QTest.keyClick(w, Qt.Key_R)
    assert rows(fd)[0].grid == (8, 4) and len(rows(fd)[0].shown) == 32
    area[0] = QSize(640, 320)  # after the first decision the grid is fixed
    w.resize(w.width() + 10, w.height() + 10)
    assert w._grid_cells == (8, 4) and len(w._screen) == 32


def _has_box_colour(pm) -> bool:
    img = pm.toImage()
    return any(img.pixelColor(x, y).getRgb()[:3] == (255, 220, 0)
               for y in range(img.height()) for x in range(img.width()))


@pytest.mark.skip(reason="v1 engine API, replaced in Task 7")
def test_box_hidden_unless_space_held(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    assert not _has_box_colour(w._tiles[0].pixmap())
    QTest.keyPress(w, Qt.Key_Space)
    assert _has_box_colour(w._tiles[0].pixmap())
    QTest.keyRelease(w, Qt.Key_Space)
    assert not _has_box_colour(w._tiles[0].pixmap())


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_hover_zooms_tile_and_wheel_sets_hover_zoom(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    assert w.tile_zoom(2) == s.zoom
    w.hover(2)
    assert w.tile_zoom(2) == rw.HOVER_LEVELS[rw.HOVER_DEFAULT]
    assert w.tile_zoom(1) == s.zoom
    z0 = w.tile_zoom(2)
    w.wheel_zoom(2, +1)  # wheel up: closer
    assert w.tile_zoom(2) < z0
    w.wheel_zoom(2, -1)
    w.wheel_zoom(2, -1)
    assert w.tile_zoom(2) > z0
    z1 = w.tile_zoom(2)
    w.hover(None)
    assert w.tile_zoom(2) == s.zoom
    w.hover(3)
    assert w.tile_zoom(3) == z1  # the wheel level is remembered for the next hover
    QTest.keyClick(w, Qt.Key_R)  # hover never reaches the log
    assert rows(fd)[0].zoom is None


@pytest.mark.skip(reason="v1 engine API, replaced in Task 7")
def test_shift_click_selects_range_and_ctrl_click_adds(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    ids = [c.id for c in w._screen]
    QTest.mouseClick(w._tiles[1], Qt.LeftButton)
    QTest.mouseClick(w._tiles[4], Qt.LeftButton, Qt.ShiftModifier)
    assert w.selected_ids() == set(ids[1:5])
    QTest.mouseClick(w._tiles[6], Qt.LeftButton, Qt.ControlModifier)
    assert w.selected_ids() == set(ids[1:5]) | {ids[6]}
    QTest.mouseClick(w._tiles[6], Qt.LeftButton, Qt.ControlModifier)
    assert ids[6] not in w.selected_ids()


def _add_class(tmp_path, groot, cls):
    import shutil
    dst = tmp_path / "golden" / cls / "v1"
    shutil.copytree(groot / "v1", dst)
    m = json.loads((dst / "manifest.json").read_text())
    m["class"] = cls
    (dst / "manifest.json").write_text(json.dumps(m))


def test_golden_classes_lists_classes_with_a_version(tmp_path):
    fd, groot = _golden_tree(tmp_path)
    _add_class(tmp_path, groot, "waves")
    (tmp_path / "golden" / "empty").mkdir()
    assert rw.golden_classes(tmp_path) == ["turtle", "waves"]


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_dialog_asks_for_class_and_opens_it_beside_turtle(qapp, tmp_path, monkeypatch):
    fd, groot = _golden_tree(tmp_path)
    _add_class(tmp_path, groot, "waves")
    monkeypatch.setattr(rw, "_settings_for", lambda parent, root: (LocalSettings([tmp_path], "nick"), False))
    asked = []

    def pick(parent, title, label, items, current, editable):
        asked.append((list(items), current))
        return "waves", True
    monkeypatch.setattr(rw.QInputDialog, "getItem", pick)
    w = rw.open_review_session_dialog(None, fd)
    _MADE.append(w)
    assert asked == [(["turtle", "waves"], 0)]
    assert w.session.cls == "waves" and w.session.golden.version == "v1"
    assert "waves" in w.header.text() and "turtles" not in w.header.text()
    QThreadPool.globalInstance().waitForDone(5000)
    QCoreApplication.processEvents()
    assert not w.loading()
    QTest.keyClick(w, Qt.Key_R)
    assert (fd / "waves" / "decisions.jsonl").is_file()
    assert not (fd / "turtle" / "decisions.jsonl").exists()
    # the turtle session of the same flight opens in its own window
    monkeypatch.setattr(rw.QInputDialog, "getItem", lambda *a: ("turtle", True))
    w2 = rw.open_review_session_dialog(None, fd)
    _MADE.append(w2)
    assert w2 is not w and w2.session.cls == "turtle"


def test_dialog_cancel_at_class_choice_opens_nothing(qapp, tmp_path, monkeypatch):
    fd, groot = _golden_tree(tmp_path)
    _add_class(tmp_path, groot, "waves")
    monkeypatch.setattr(rw, "_settings_for", lambda parent, root: (LocalSettings([tmp_path], "nick"), False))
    monkeypatch.setattr(rw.QInputDialog, "getItem", lambda *a: ("", False))
    assert rw.open_review_session_dialog(None, fd) is None


@pytest.mark.skip(reason="v1 engine API, replaced in Task 7")
def test_single_class_opens_without_asking(qapp, tmp_path, monkeypatch):
    fd, groot = _golden_tree(tmp_path)
    monkeypatch.setattr(rw, "_settings_for", lambda parent, root: (LocalSettings([tmp_path], "nick"), False))
    monkeypatch.setattr(rw.QInputDialog, "getItem", lambda *a: pytest.fail("asked"))
    w = rw.open_review_session_dialog(None, fd)
    _MADE.append(w)
    assert w.session.cls == "turtle"


def _mean_diff(a, b) -> float:
    ia, ib = a.toImage(), b.toImage()
    step = max(1, ia.width() // 20)
    d = [sum(abs(x - y) for x, y in zip(ia.pixelColor(i, j).getRgb()[:3], ib.pixelColor(i, j).getRgb()[:3])) / 3
         for j in range(0, ia.height(), step) for i in range(0, ia.width(), step)]
    return sum(d) / len(d)


def _mean_grey(pm) -> float:
    img = pm.toImage()
    step = max(1, img.width() // 20)
    vals = [img.pixelColor(x, y).lightness() for y in range(0, img.height(), step)
            for x in range(0, img.width(), step)]
    return sum(vals) / len(vals)


@pytest.mark.skip(reason="v1 engine API, replaced in Task 7")
def test_selected_tile_is_dimmed_but_hover_shows_it_plain(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    plain = w._tiles[0].pixmap()
    w.toggle(0)
    assert _mean_diff(w._tiles[0].pixmap(), plain) > 15  # a strong veil (a thin border changes ~1)
    w.hover(0)
    hovered_selected = w._tiles[0].pixmap()
    w.toggle(0)  # unselect while still hovered
    assert _mean_diff(hovered_selected, w._tiles[0].pixmap()) < 2


def _has_colour(pm, rgb) -> bool:
    img = pm.toImage()
    return any(img.pixelColor(x, y).getRgb()[:3] == rgb
               for y in range(img.height()) for x in range(img.width()))


@pytest.mark.skip(reason="v1 engine API, replaced in Task 7")
def test_space_also_shows_other_candidates_in_the_tile(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    c = w._screen[0]
    others = w.neighbour_boxes(c)
    same_frame = [o for o in s.candidates.items if o.frame_stem == c.frame_stem and o.id != c.id]
    assert len(others) == len(same_frame) == 2
    neighbour = rw.NEIGHBOUR_COLOUR.getRgb()[:3]
    assert not _has_colour(w._tiles[0].pixmap(), neighbour)
    QTest.keyPress(w, Qt.Key_Space)
    assert _has_colour(w._tiles[0].pixmap(), neighbour)
    QTest.keyRelease(w, Qt.Key_Space)


def test_neighbour_boxes_only_inside_the_context_crop():
    from symsorter.review.contract import Candidate
    c = Candidate("f#0", "f", (1000.0, 1000.0, 1030.0, 1030.0), 0.9)
    near = Candidate("f#1", "f", (1050.0, 1000.0, 1080.0, 1030.0), 0.5)
    far = Candidate("f#2", "f", (3000.0, 3000.0, 3030.0, 3030.0), 0.5)
    other_frame = Candidate("g#0", "g", (1000.0, 1000.0, 1030.0, 1030.0), 0.5)
    assert rw.neighbours_in_crop(c, [c, near, far, other_frame]) == [near]
