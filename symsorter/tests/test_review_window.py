import gc
import json

import pytest
from PySide6.QtCore import QSize, Qt
from PySide6.QtTest import QTest

from symsorter.review.contract import load_decisions
from symsorter.review.session import ReviewSession
from symsorter.slices.session import LocalSettings
from symsorter.tests.test_review_session import make_flight
from symsorter.ui import review_window as rw
from symsorter.ui.review_window import ReviewWindow, fits, grid_for


@pytest.fixture(autouse=True)
def _collect_widgets():
    # Windows built here are never closed; collect them at a known point so an unrelated
    # allocation-triggered GC (e.g. during test_review_simulate) cannot destroy Qt objects mid-test.
    yield
    gc.collect()


def build(tmp_path, n=30, grid=(4, 2), with_frames=True, **kw):
    fd, gd = make_flight(tmp_path, n, frames_root=(tmp_path if with_frames else None), **kw)
    s = ReviewSession(fd, "turtle", gd, LocalSettings([tmp_path], "nick"), tiles_for=lambda: grid)
    w = ReviewWindow(s, load_async=False)
    return fd, gd, s, w


def rows(fd):
    return load_decisions(fd / "turtle" / "decisions.jsonl")


def test_grid_for_and_fits():
    assert grid_for(1300, 700) == (8, 4)
    assert fits((8, 4), 1000, 500) is True
    assert fits((8, 4), 900, 400) is False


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
    assert "screen 3" in w.header.text() and "turtles 1" in w.header.text()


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


def test_undo_key(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    before = [c.id for c in s.current_screen()]
    QTest.keyClick(w, Qt.Key_R)
    assert [c.id for c in s.current_screen()] != before
    QTest.keyClick(w, Qt.Key_Z)
    assert [c.id for c in s.current_screen()] == before
    assert rows(fd)[-1].undo == 1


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


def test_missing_frame_tile_is_placeholder_and_decidable(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, with_frames=False)
    w.show_screen()
    assert w._missing == {c.id for c in s.current_screen()}
    assert w._tiles[0].pixmap().toImage().pixelColor(2, 2).red() == 110  # grey placeholder
    w.toggle(0)
    QTest.keyClick(w, Qt.Key_T)
    assert len(rows(fd)) == 1 and len(rows(fd)[0].positive) == 1


def test_resume_on_too_small_display_blocks_keys(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    QTest.keyClick(w, Qt.Key_R)
    s2 = ReviewSession(fd, "turtle", gd, LocalSettings([tmp_path], "nick"))
    w2 = ReviewWindow(s2, load_async=False)
    w2.grid_area_size = lambda: QSize(300, 200)  # 75 px tiles for a 4x2 grid
    w2.show_screen()
    assert "too small" in w2.message.text() and "4×2" in w2.message.text()
    QTest.keyClick(w2, Qt.Key_R)
    QTest.keyClick(w2, Qt.Key_Z)
    assert len(rows(fd)) == 1


def test_resume_when_display_fits_continues(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    QTest.keyClick(w, Qt.Key_R)
    s2 = ReviewSession(fd, "turtle", gd, LocalSettings([tmp_path], "nick"))
    w2 = ReviewWindow(s2, load_async=False)
    w2.grid_area_size = lambda: QSize(800, 400)
    w2.show_screen()
    QTest.keyClick(w2, Qt.Key_R)
    assert len(rows(fd)) == 2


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


def test_blocked_window_unlocks_after_resize(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    QTest.keyClick(w, Qt.Key_R)
    s2 = ReviewSession(fd, "turtle", gd, LocalSettings([tmp_path], "nick"))
    w2 = ReviewWindow(s2, load_async=False)
    w2.grid_area_size = lambda: QSize(300, 200)
    w2.show()
    w2.show_screen()
    assert w2._blocked
    w2.grid_area_size = lambda: QSize(800, 400)
    w2.resize(w2.width() + 7, w2.height() + 7)
    assert not w2._blocked and not w2.message.isVisible()
    QTest.keyClick(w2, Qt.Key_R)
    assert len(rows(fd)) == 2


def test_new_session_never_locks_when_narrowed(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    w.grid_area_size = lambda: QSize(200, 100)
    QTest.keyClick(w, Qt.Key_R)
    QTest.keyClick(w, Qt.Key_R)
    assert not w._blocked and len(rows(fd)) == 2


def test_finished_session_on_small_display_shows_summary(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, n=8)
    w.show_screen()
    QTest.keyClick(w, Qt.Key_R)
    assert s.done
    s2 = ReviewSession(fd, "turtle", gd, LocalSettings([tmp_path], "nick"))
    w2 = ReviewWindow(s2, load_async=False)
    w2.grid_area_size = lambda: QSize(100, 100)
    w2.show_screen()
    assert "screens" in w2.message.text() and not w2._blocked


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
