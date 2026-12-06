import sys
import time
from pathlib import Path

import pytest
from PySide6.QtWidgets import QDialog
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QImage, QKeyEvent
from PySide6.QtTest import QTest

import symsorter.ui.slice_review as sr
from symsorter.slices.session import load_local
from symsorter.tests.test_slice_session import make, open_session
from symsorter.ui.slice_review import SliceReviewDialog, open_slice_project_dialog

CROSSING = [[1350.0, 2000.0], [1420.0, 2000.0], [1420.0, 2040.0]]


@pytest.fixture
def session(tmp_path):
    proj, local = make(tmp_path)
    return open_session(proj, local)


def dialog(session, **kw):
    kw.setdefault("grid_required", False)
    dlg = SliceReviewDialog(session, load_async=False, **kw)
    dlg.show_current()
    return dlg


def test_dialog_shows_slice_and_completes_with_key(qapp, session):
    dlg = dialog(session)
    qapp.processEvents()
    assert "example_r00" in dlg.windowTitle() and "1/2" in dlg.windowTitle()
    assert dlg.canvas._crop_rect == (64.0, 64.0, 688.0, 688.0)
    assert len(dlg.canvas._polygons) == 2
    assert dlg.canvas._polygons[0]["points"][0] == [1000.0 - 694, 2000.0 - 1669]
    QTest.keyClick(dlg, Qt.Key_C)
    assert session.status(0) == "complete" and session.index == 1


def test_crossing_polygon_shows_refusal_and_recentre_fixes_it(qapp, session):
    session.set_polygons(session.polygons() + [CROSSING])
    dlg = dialog(session)
    QTest.keyClick(dlg, Qt.Key_C)
    assert "moved" in dlg.status_label.text() and session.status(0) is None
    assert session.position() == (796, 1733)
    QTest.keyClick(dlg, Qt.Key_C)
    assert session.status(0) == "complete"


def test_missing_frame_shows_message_not_crash(qapp, tmp_path):
    proj, local = make(tmp_path, frames=())
    dlg = dialog(open_session(proj, local))
    assert "frame missing" in dlg.canvas._message
    QTest.keyClick(dlg, Qt.Key_C)
    assert "Cannot save" in dlg.status_label.text()
    QTest.keyClick(dlg, Qt.Key_Right)
    QTest.keyClick(dlg, Qt.Key_Left)


def test_reject_asks_for_reason_and_skip_and_next(qapp, session, monkeypatch):
    dlg = dialog(session)
    monkeypatch.setattr(dlg, "_ask_reason", lambda: "blurry")
    QTest.keyClick(dlg, Qt.Key_X)
    assert session.status(0) == "reject" and session.index == 1
    QTest.keyClick(dlg, Qt.Key_Space, Qt.ShiftModifier)
    assert session.status(1) == "skip"


def test_reject_cancelled_saves_nothing(qapp, session, monkeypatch):
    dlg = dialog(session)
    monkeypatch.setattr(dlg, "_ask_reason", lambda: None)
    QTest.keyClick(dlg, Qt.Key_X)
    assert session.status(0) is None


def test_canvas_edit_pushes_frame_pixels_to_session(qapp, session):
    dlg = dialog(session)
    dlg.canvas._polygons[0]["points"][0] = [10.0, 20.0]
    dlg.canvas.polygonsChanged.emit()
    assert session.polygons()[0][0] == [10.0 + 694, 20.0 + 1669] and session.dirty


def test_adopt_neighbours_key(qapp, session):
    dlg = dialog(session)
    QTest.keyClick(dlg, Qt.Key_A, Qt.ShiftModifier)
    assert "dopted 0" in dlg.status_label.text()


@pytest.mark.parametrize("choice,moved", [("discard", True), ("cancel", False)])
def test_moving_with_unsaved_edits_asks(qapp, tmp_path, monkeypatch, choice, moved):
    proj, local = make(tmp_path)
    s = open_session(proj, local)
    s.index = 1
    dlg = dialog(s)
    dlg.canvas._polygons.append({"label": "turtle", "flags": {}, "shape_type": "polygon",
                                 "points": [[10.0, 10.0], [50.0, 10.0], [50.0, 50.0]]})
    dlg.canvas.polygonsChanged.emit()
    monkeypatch.setattr(dlg, "_ask_leave", lambda: choice)
    QTest.keyClick(dlg, Qt.Key_Left)
    assert (s.index == 0) is moved


def test_moving_with_unsaved_edits_save_as_complete(qapp, tmp_path, monkeypatch):
    proj, local = make(tmp_path)
    s = open_session(proj, local)
    s.index = 1
    dlg = dialog(s)
    dlg.canvas._polygons.append({"label": "turtle", "flags": {}, "shape_type": "polygon",
                                 "points": [[200.0, 200.0], [240.0, 200.0], [240.0, 240.0]]})
    dlg.canvas.polygonsChanged.emit()
    monkeypatch.setattr(dlg, "_ask_leave", lambda: "save")
    QTest.keyClick(dlg, Qt.Key_Left)
    assert s.status(1) == "complete" and s.index == 0


def test_async_load_delivers_image(qapp, session):
    dlg = SliceReviewDialog(session)
    dlg.show_current()
    end = time.time() + 20
    while dlg.canvas._src is None or dlg.canvas._src.isNull():
        qapp.processEvents()
        assert time.time() < end
        time.sleep(0.01)
    assert (dlg.canvas._src.width(), dlg.canvas._src.height()) == (752, 752)


def test_sam_click_shifts_points_to_frame_pixels(qapp, session, monkeypatch):
    seen = {}

    class Draft:
        points = [[10.0, 10.0], [50.0, 10.0], [50.0, 50.0]]
        flags = {}

    def stub(path, model=None, **kw):
        seen.update(kw, exists=Path(path).exists())
        return Draft()

    monkeypatch.setattr(sr, "sam_polygon", stub)
    dlg = dialog(session)
    monkeypatch.setattr(dlg, "_ensure_sam", lambda: object())
    # view origin is (694, 1669); click at view (306, 331) -> frame (1000, 2000)
    dlg._on_point_seed(306.0, 331.0)
    left, top = 1000 - 112, 2000 - 112
    assert seen["exists"] and seen["size"] == 224
    assert seen["points"] == [[112.0, 112.0]]
    new = session.polygons()[-1]
    assert new[0] == [10.0 + left, 10.0 + top] and len(session.polygons()) == 3


def test_open_dialog_writes_local_settings(qapp, tmp_path, monkeypatch):
    proj, _ = make(tmp_path)
    monkeypatch.setattr(sr, "_ask_settings",
                        lambda parent, roots: ([tmp_path / "root"], "nick"))
    monkeypatch.setattr(SliceReviewDialog, "show", lambda self: None)
    dlg = open_slice_project_dialog(None, proj)
    assert dlg is not None
    local = load_local(proj)
    assert local.reviewer == "nick" and local.survey_roots == [tmp_path / "root"]


def test_open_dialog_cancelled_settings_returns_none(qapp, tmp_path, monkeypatch):
    proj, _ = make(tmp_path)
    monkeypatch.setattr(sr, "_ask_settings", lambda parent, roots: None)
    assert open_slice_project_dialog(None, proj) is None


def _wait_for_image(qapp, dlg):
    end = time.time() + 20
    while dlg._shown_key is None:
        qapp.processEvents()
        assert time.time() < end
        time.sleep(0.01)


def test_async_cannot_complete_before_image_shown(qapp, session):
    dlg = SliceReviewDialog(session, grid_required=False)
    dlg.show_current()
    QTest.keyClick(dlg, Qt.Key_C)
    QTest.keyClick(dlg, Qt.Key_C)
    QTest.keyClick(dlg, Qt.Key_Space, Qt.ShiftModifier)
    assert session.status(0) is None and session.status(1) is None and session.index == 0
    assert "Image not shown" in dlg.status_label.text()
    _wait_for_image(qapp, dlg)
    QTest.keyClick(dlg, Qt.Key_C)
    assert session.status(0) == "complete"


def test_async_decode_failure_blocks_save(qapp, session, monkeypatch):
    monkeypatch.setattr(sr, "_load_crop", lambda path, rect: QImage())
    dlg = SliceReviewDialog(session)
    dlg.show_current()
    end = time.time() + 20
    while dlg.canvas._message != "frame unreadable":
        qapp.processEvents()
        assert time.time() < end
        time.sleep(0.01)
    QTest.keyClick(dlg, Qt.Key_C)
    monkeypatch.setattr(dlg, "_ask_reason", lambda: "x")
    QTest.keyClick(dlg, Qt.Key_X)
    assert session.status(0) is None and "Image not shown" in dlg.status_label.text()


def test_sync_decode_failure_blocks_save(qapp, session, monkeypatch):
    monkeypatch.setattr(sr, "_load_crop", lambda path, rect: QImage())
    dlg = dialog(session)
    QTest.keyClick(dlg, Qt.Key_C)
    assert session.status(0) is None


def test_auto_repeat_does_not_save(qapp, session):
    dlg = dialog(session)
    for key, mods in ((Qt.Key_C, Qt.NoModifier), (Qt.Key_X, Qt.NoModifier),
                      (Qt.Key_Space, Qt.ShiftModifier)):
        ev = QKeyEvent(QEvent.KeyPress, key, mods, "", True, 1)
        dlg.keyPressEvent(ev)
    assert session.status(0) is None and session.index == 0
    ev = QKeyEvent(QEvent.KeyPress, Qt.Key_C, Qt.NoModifier, "c", False, 1)
    dlg.keyPressEvent(ev)
    assert session.status(0) == "complete"


def _dirty_dialog(session):
    dlg = dialog(session)
    dlg.canvas._polygons.append({"label": "turtle", "flags": {}, "shape_type": "polygon",
                                 "points": [[10.0, 10.0], [50.0, 10.0], [50.0, 50.0]]})
    dlg.canvas.polygonsChanged.emit()
    assert session.dirty
    return dlg


def test_leave_prompt_defaults_to_cancel(qapp, session):
    dlg = _dirty_dialog(session)
    box, save, discard = dlg._make_leave_box()
    cancel = box.defaultButton()
    assert cancel.text() == "Cancel" and box.escapeButton() is cancel
    assert cancel is not save and cancel is not discard


def test_esc_and_close_with_cancel_keep_dialog_open(qapp, session, monkeypatch):
    dlg = _dirty_dialog(session)
    dlg.show()
    monkeypatch.setattr(dlg, "_ask_leave", lambda: "cancel")
    QTest.keyClick(dlg, Qt.Key_Escape)
    assert dlg.isVisible()
    assert dlg.close() is False and dlg.isVisible() and session.dirty
    monkeypatch.setattr(dlg, "_ask_leave", lambda: "discard")
    assert dlg.close() is True and not session.dirty


def test_invalid_project_does_not_write_local_settings(qapp, tmp_path, monkeypatch):
    proj, _ = make(tmp_path)
    (proj / "project.json").write_text("{not json")
    monkeypatch.setattr(sr, "_ask_settings", lambda parent, roots: ([tmp_path / "root"], "nick"))
    warned = []
    monkeypatch.setattr(sr.QMessageBox, "warning", lambda *a, **k: warned.append(a))
    assert open_slice_project_dialog(None, proj) is None
    assert warned and not (proj / "project.local.json").exists()


def test_settings_dialog_refuses_empty_or_bad_input(qapp, tmp_path, monkeypatch):
    warned = []
    monkeypatch.setattr(sr.QMessageBox, "warning", lambda *a, **k: warned.append(a[2]))
    dlg = sr._build_settings_dialog(None, [], "")
    dlg.reviewer_edit.setText("")
    dlg.button_box.accepted.emit()
    assert dlg.settings is None and dlg.result() != QDialog.Accepted and "root" in warned[-1]
    dlg.roots_edit.setPlainText(str(tmp_path / "nope"))
    dlg.reviewer_edit.setText("nick")
    dlg.button_box.accepted.emit()
    assert dlg.settings is None and "existing folder" in warned[-1]
    dlg.roots_edit.setPlainText(str(tmp_path))
    dlg.reviewer_edit.setText("  ")
    dlg.button_box.accepted.emit()
    assert dlg.settings is None and "reviewer" in warned[-1]
    dlg.reviewer_edit.setText("nick")
    dlg.button_box.accepted.emit()
    assert dlg.settings.reviewer == "nick" and dlg.result() == QDialog.Accepted


def test_settings_button_rebuilds_session_keeping_index(qapp, tmp_path, monkeypatch):
    proj, local = make(tmp_path)
    s = open_session(proj, local)
    s.index = 1
    dlg = dialog(s)
    other = tmp_path / "root2"
    other.mkdir()
    monkeypatch.setattr(sr, "_ask_settings", lambda parent, roots, reviewer=None:
                        ([tmp_path / "root", other], "alex"))
    dlg._edit_settings()
    assert dlg.session is not s and dlg.session.index == 1
    assert dlg.session.local.reviewer == "alex"
    saved = load_local(proj)
    assert saved.reviewer == "alex" and saved.survey_roots == [tmp_path / "root", other]
    monkeypatch.setattr(sr, "_ask_settings", lambda parent, roots, reviewer=None: None)
    keep = dlg.session
    dlg._edit_settings()
    assert dlg.session is keep


def test_reopening_same_project_returns_existing_dialog(qapp, tmp_path, monkeypatch):
    proj, local = make(tmp_path)
    from symsorter.slices.session import save_local
    save_local(proj, local)
    sr._OPEN.clear()
    a = open_slice_project_dialog(None, proj)
    try:
        assert a is not None and a.isVisible()
        assert open_slice_project_dialog(None, proj) is a
    finally:
        a.reject()
        sr._OPEN.clear()
    b = open_slice_project_dialog(None, proj)
    assert b is not None and b is not a
    b.reject()
    sr._OPEN.clear()


def test_cli_survey_roots_replace_saved_roots_and_keep_reviewer(qapp, tmp_path, monkeypatch):
    proj, local = make(tmp_path)
    from symsorter.slices.session import save_local
    save_local(proj, local)
    other = tmp_path / "root2"
    other.mkdir()
    monkeypatch.setattr(SliceReviewDialog, "show", lambda self: None)
    monkeypatch.setattr(sr, "_ask_settings", lambda *a, **k: pytest.fail("must not ask"))
    sr._OPEN.clear()
    dlg = open_slice_project_dialog(None, proj, [tmp_path / "root", other])
    try:
        saved = load_local(proj)
        assert saved.survey_roots == [tmp_path / "root", other] and saved.reviewer == local.reviewer
        assert dlg.session.local.survey_roots == [tmp_path / "root", other]
    finally:
        sr._OPEN.clear()


def test_cli_survey_roots_prefill_first_open(qapp, tmp_path, monkeypatch):
    proj, _ = make(tmp_path)
    seen = {}

    def ask(parent, roots):
        seen["roots"] = roots
        return roots, "nick"
    monkeypatch.setattr(sr, "_ask_settings", ask)
    monkeypatch.setattr(SliceReviewDialog, "show", lambda self: None)
    sr._OPEN.clear()
    open_slice_project_dialog(None, proj, [tmp_path / "root"])
    sr._OPEN.clear()
    assert seen["roots"] == [tmp_path / "root"] and load_local(proj).survey_roots == [tmp_path / "root"]


def test_gui_main_passes_survey_roots(monkeypatch):
    import symsorter.gui as gui
    got = {}

    class FakeBrowser:
        def show(self): pass
        def open_slice_project(self, project, roots=None): got.update(project=project, roots=roots)

    class FakeApp:
        @staticmethod
        def instance(): return FakeApp()
        def exec(self): return 0

    monkeypatch.setattr(gui, "ImageBrowser", FakeBrowser)
    monkeypatch.setattr(gui, "QApplication", FakeApp)
    monkeypatch.setattr(sys, "argv", ["symsorter-gui", "--slice-project", "/p", "--survey-root", "/a",
                                      "--survey-root", "~/b"])
    with pytest.raises(SystemExit):
        gui.main()
    assert got["project"] == Path("/p")
    assert got["roots"] == [Path("/a"), Path("~/b").expanduser()]


# -- grid search ---------------------------------------------------------------
def test_grid_opens_on_whole_slice_and_tab_enters_tile_1(qapp, session):
    dlg = dialog(session, grid_required=True)
    g = dlg._grid
    assert g.current is None and g.seen == set() and len(g.tiles) == 9
    assert "whole slice" in dlg.windowTitle() and "seen 0/9" in dlg.windowTitle()
    QTest.keyClick(dlg.canvas, Qt.Key_Tab)
    assert g.current == 0 and g.seen == {0}
    # crop starts at (64, 64) in view pixels; tile 0 is its top-left 224 square
    assert dlg.canvas._grid[0] == (64, 64, 288, 288)
    assert dlg.canvas._grid[8] == (464, 464, 688, 688)
    assert "tile 1/9" in dlg.windowTitle() and "seen 1/9" in dlg.windowTitle()


def test_complete_refused_until_every_tile_seen(qapp, session):
    dlg = dialog(session, grid_required=True)
    QTest.keyClick(dlg, Qt.Key_C)
    assert session.status(0) is None and "Grid search: 0/9" in dlg.status_label.text()
    for _ in range(8):
        QTest.keyClick(dlg.canvas, Qt.Key_Tab)
    assert dlg._grid.current == 7
    QTest.keyClick(dlg, Qt.Key_C)
    assert session.status(0) is None and "8/9" in dlg.status_label.text()
    QTest.keyClick(dlg.canvas, Qt.Key_Tab)
    assert dlg._grid.done
    QTest.keyClick(dlg, Qt.Key_C)
    assert session.status(0) == "complete" and session.index == 1
    assert dlg._grid.current is None and dlg._grid.seen == set()  # next slice starts fresh


def test_shift_tab_goes_back_and_g_toggles_whole_slice(qapp, session):
    dlg = dialog(session, grid_required=True)
    QTest.keyClick(dlg.canvas, Qt.Key_Tab, Qt.ShiftModifier)
    assert dlg._grid.current == 8
    QTest.keyClick(dlg.canvas, Qt.Key_Backtab)
    assert dlg._grid.current == 7
    QTest.keyClick(dlg, Qt.Key_G)
    assert dlg._grid.current is None and "whole slice" in dlg.windowTitle()
    QTest.keyClick(dlg, Qt.Key_G)
    assert dlg._grid.current == 7 and dlg._grid.seen == {7, 8}


def test_reject_and_skip_not_gated(qapp, session, monkeypatch):
    dlg = dialog(session, grid_required=True)
    QTest.keyClick(dlg, Qt.Key_Space, Qt.ShiftModifier)
    assert session.status(0) == "skip"
    monkeypatch.setattr(dlg, "_ask_reason", lambda: "tangled")
    QTest.keyClick(dlg, Qt.Key_X)
    assert session.status(1) == "reject"


def test_recentre_resets_seen_tiles(qapp, session):
    session.set_polygons(session.polygons() + [CROSSING])
    dlg = dialog(session, grid_required=True)
    for _ in range(9):
        QTest.keyClick(dlg.canvas, Qt.Key_Tab)
    assert dlg._grid.done
    QTest.keyClick(dlg, Qt.Key_R, Qt.ShiftModifier)
    assert session.position() == (796, 1733)
    assert dlg._grid.seen == set() and dlg._grid.current is None


def test_leave_prompt_save_as_complete_is_gated(qapp, tmp_path, monkeypatch):
    proj, local = make(tmp_path)
    s = open_session(proj, local)
    s.index = 1
    dlg = dialog(s, grid_required=True)
    dlg.canvas._polygons.append({"label": "turtle", "flags": {}, "shape_type": "polygon",
                                 "points": [[200.0, 200.0], [240.0, 200.0], [240.0, 240.0]]})
    dlg.canvas.polygonsChanged.emit()
    monkeypatch.setattr(dlg, "_ask_leave", lambda: "save")
    QTest.keyClick(dlg, Qt.Key_Left)
    assert s.status(1) is None and s.index == 1 and "Grid search" in dlg.status_label.text()


def test_async_tile_not_seen_until_image_arrives(qapp, session):
    dlg = SliceReviewDialog(session)
    dlg.show_current()
    QTest.keyClick(dlg.canvas, Qt.Key_Tab)  # ignored while loading
    assert dlg._grid.current is None
    _wait_for_image(qapp, dlg)
    QTest.keyClick(dlg.canvas, Qt.Key_Tab)
    assert dlg._grid.current == 0 and dlg._grid.seen == {0}


def test_tab_zooms_canvas_onto_tile(qapp, session):
    dlg = dialog(session, grid_required=True)
    dlg.canvas.resize(700, 700)
    c0 = dlg.canvas
    assert c0._img_to_widget(64, 64).x() >= 0 and c0._img_to_widget(688, 64).x() <= 700
    QTest.keyClick(dlg.canvas, Qt.Key_Tab)
    QTest.keyClick(dlg.canvas, Qt.Key_Tab)  # tile 2: x 264..488 in view pixels
    c = dlg.canvas
    left, right = c._img_to_widget(264, 64).x(), c._img_to_widget(488, 64).x()
    assert 0 <= left < 60 and 640 < right <= 700  # the tile fills the widget, with a little pad
    QTest.keyClick(dlg, Qt.Key_G)
    assert c._img_to_widget(64, 64).x() >= 0 and c._img_to_widget(688, 64).x() <= 700


# -- SAM box and Outline-viewer keys ---------------------------------------------
def test_sam_box_crops_window_around_box_and_shifts_back(qapp, session, monkeypatch):
    seen = {}

    class Draft:
        points = [[10.0, 10.0], [50.0, 10.0], [50.0, 50.0]]
        flags = {}

    def stub(path, model=None, **kw):
        seen.update(kw, size_img=__import__("PIL.Image").Image.open(path).size)
        return Draft()

    monkeypatch.setattr(sr, "sam_polygon", stub)
    dlg = dialog(session)
    monkeypatch.setattr(dlg, "_ensure_sam", lambda: object())
    assert dlg.radios["box"]  # tool exists
    # view origin (694, 1669): view box (306, 331)-(346, 371) -> frame (1000, 2000)-(1040, 2040)
    dlg.canvas.boxSeeded.emit(306.0, 331.0, 346.0, 371.0)
    left, top = 1020 - 112, 2020 - 112
    assert seen["size_img"] == (224, 224) and seen["size"] == 224
    assert seen["bboxes"] == [1000 - left, 2000 - top, 1040 - left, 2040 - top]
    assert "points" not in seen
    assert session.polygons()[-1][0] == [10.0 + left, 10.0 + top]


def test_big_sam_box_gets_a_bigger_window(qapp, session, monkeypatch):
    seen = {}
    monkeypatch.setattr(sr, "sam_polygon", lambda path, model=None, **kw: seen.update(kw) or
                        type("D", (), {"points": [[0, 0], [1, 0], [1, 1]], "flags": {}})())
    dlg = dialog(session)
    monkeypatch.setattr(dlg, "_ensure_sam", lambda: object())
    dlg.canvas.boxSeeded.emit(100.0, 100.0, 300.0, 260.0)  # 200 px wide -> 300 px window
    assert seen["size"] == 300
    x1, y1, x2, y2 = seen["bboxes"]
    assert (x2 - x1, y2 - y1) == (200.0, 160.0) and x1 >= 0 and y1 >= 0


@pytest.mark.parametrize("key,mode", [(Qt.Key_E, "edit"), (Qt.Key_A, "add_point"),
                                      (Qt.Key_L, "lasso"), (Qt.Key_R, "eraser"),
                                      (Qt.Key_P, "point"), (Qt.Key_B, "box"),
                                      (Qt.Key_D, "delete"), (Qt.Key_H, "view")])
def test_tool_keys_match_outline_viewer(qapp, session, key, mode):
    dlg = dialog(session)
    QTest.keyClick(dlg, key)
    assert dlg.canvas.mode == mode and dlg.radios[mode].isChecked()


def test_n_completes_and_arrows_move(qapp, session):
    dlg = dialog(session)
    QTest.keyClick(dlg, Qt.Key_N)
    assert session.status(0) == "complete" and session.index == 1
    QTest.keyClick(dlg, Qt.Key_Left)
    assert session.index == 0
    QTest.keyClick(dlg, Qt.Key_Right)
    assert session.index == 1


def test_held_n_does_not_repeat(qapp, session):
    dlg = dialog(session)
    ev = QKeyEvent(QEvent.KeyPress, Qt.Key_N, Qt.NoModifier, "n", True, 1)
    dlg.keyPressEvent(ev)
    assert session.status(0) is None


# -- last tile / auto-complete ---------------------------------------------------
def _tab(dlg, n=1):
    for _ in range(n):
        QTest.keyClick(dlg.canvas, Qt.Key_Tab)


def test_last_tile_flagged_in_title(qapp, session):
    dlg = dialog(session, grid_required=True)
    _tab(dlg, 9)
    assert dlg._grid.current == 8 and "tile 9/9 (last)" in dlg.windowTitle()


def test_tab_after_last_tile_without_auto_returns_to_whole_slice(qapp, session):
    dlg = dialog(session, grid_required=True)
    _tab(dlg, 10)
    assert dlg._grid.current is None and session.status(0) is None and session.index == 0


def test_tab_after_last_tile_with_auto_completes_and_moves_on(qapp, session):
    dlg = dialog(session, grid_required=True)
    dlg.auto_box.setChecked(True)
    _tab(dlg, 10)
    assert session.status(0) == "complete" and session.index == 1
    assert dlg._grid.current is None and dlg._grid.seen == set()


def test_auto_still_refuses_when_a_tile_was_skipped(qapp, session):
    dlg = dialog(session, grid_required=True)
    dlg.auto_box.setChecked(True)
    QTest.keyClick(dlg.canvas, Qt.Key_Tab, Qt.ShiftModifier)  # straight to the last tile
    _tab(dlg)
    assert session.status(0) is None and "Grid search: 1/9" in dlg.status_label.text()


# -- hold Space to hide outlines -------------------------------------------------
def test_hold_space_hides_outlines_and_never_saves(qapp, session):
    dlg = dialog(session)
    for target in (dlg, dlg.canvas):  # works whether the dialog or the canvas has the key
        QTest.keyPress(target, Qt.Key_Space)
        assert dlg.canvas.overlays_hidden
        target.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_Space, Qt.NoModifier, " ", True, 1))
        target.keyReleaseEvent(QKeyEvent(QEvent.KeyRelease, Qt.Key_Space, Qt.NoModifier, " ", True, 1))
        assert dlg.canvas.overlays_hidden  # auto-repeat while held keeps them hidden
        QTest.keyRelease(target, Qt.Key_Space)
        assert not dlg.canvas.overlays_hidden
    assert session.status(0) is None and session.index == 0


def test_hidden_outlines_paint_only_the_image(qapp, session):
    dlg = dialog(session)
    c = dlg.canvas
    c.resize(400, 400)
    c.set_overlays_hidden(True)
    shown = c.grab().toImage()
    c.set_overlays_hidden(False)
    assert shown != c.grab().toImage()


def test_outline_viewer_canvas_space_hides_too(qapp):
    from symsorter.ui.outline_dialog import OutlineCanvas
    c = OutlineCanvas()
    QTest.keyPress(c, Qt.Key_Space)
    assert c.overlays_hidden
    QTest.keyRelease(c, Qt.Key_Space)
    assert not c.overlays_hidden


def test_old_blind_folder_refused_not_outline(qapp, tmp_path, monkeypatch):
    import json as _json
    from PySide6.QtWidgets import QMessageBox
    from symsorter.ui import slice_review
    (tmp_path / "project.json").write_text(_json.dumps({"schema": "symsorter.dot_project/1"}))
    seen = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: seen.append(a[2]))
    asked = []
    monkeypatch.setattr(slice_review, "_ask_settings", lambda *a, **k: asked.append(1))
    assert slice_review.open_slice_project_dialog(None, tmp_path) is None
    assert not asked
    assert "older version" in seen[0] and "symsorter.dot_project/1" in seen[0]
