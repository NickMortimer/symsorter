import os

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMainWindow, QMessageBox

import symsorter.ui.dropcam as dc
from symsorter.dropcam.session import DropcamSession, DropcamSettings
from symsorter.tests.test_dropcam_export import jpeg
from symsorter.tests.test_dropcam_session import CLASSES, LAYOUT, fname, write_classes
from symsorter.ui.dropcam import DropcamSettingsDialog, DropcamWindow, open_dropcam_dialog

PICK = ["clipboard", "bottom"]


@pytest.fixture
def folder(tmp_path):
    for key, classes in LAYOUT.items():
        for i in range(1, len(classes) + 1):
            jpeg(tmp_path / fname(key, i), int(key) * 10 + i)
    write_classes(tmp_path, LAYOUT)
    return tmp_path


@pytest.fixture
def no_dialogs(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("unexpected message box")
    for name in ("warning", "information", "critical", "question"):
        monkeypatch.setattr(QMessageBox, name, boom)


@pytest.fixture
def win(qapp, folder, no_dialogs):
    sess = DropcamSession.open(folder, DropcamSettings(clipboard_class="clipboard", pick_classes=PICK), user="nick")
    w = DropcamWindow(sess, load_async=False)
    w.show_station(0)
    yield w
    w.close()


def test_window_shows_first_station_with_a_row_per_burst(win):
    assert "Station 1/2" in win.windowTitle() and "0162" in win.windowTitle()
    assert len(win.tiles) == 9
    assert [label for label, _ in win._rows] == ["0162 clipboard", "0163 bottom · sample 1",
                                                 "0164 mixed · sample 2"]
    assert win.current_file in win.session.sample_files(0, 0)


def test_enter_picks_and_moves_to_next_unresolved_row(win, folder):
    win.select(fname("0162", 2))
    QTest.keyClick(win, Qt.Key_Return)
    assert win.session.pick_of(0, 0) == fname("0162", 2)
    assert win.current_file in win.session.sample_files(0, 1)
    assert "✓" in win.row_labels[0].text() and "✓" not in win.row_labels[1].text()
    assert DropcamSession.open(folder).pick_of(0, 0) == fname("0162", 2)
    QTest.keyClick(win, Qt.Key_Return)
    assert win.current_file in win.session.sample_files(0, 2)


def test_click_on_tile_picks(win):
    QTest.mouseClick(win.tiles[fname("0164", 2)], Qt.LeftButton)
    assert win.session.pick_of(0, 2) == fname("0164", 2)


def test_x_knocks_out_and_last_one_autopicks(win):
    win.show_station(1)
    row = win.session.sample_files(1, 1)
    for f in row[:2]:
        win.select(f)
        QTest.keyClick(win, Qt.Key_X)
    assert win.session.pick_of(1, 1) == row[2] and win.session.is_auto(1, 1)
    win.select(row[0])
    QTest.keyClick(win, Qt.Key_U)
    assert win.session.pick_of(1, 1) is None


def test_shift_x_knocks_out_burst(win):
    win.select(fname("0163", 1))
    QTest.keyClick(win, Qt.Key_X, Qt.ShiftModifier)
    assert all(win.session.knocked_out(fname("0163", i)) for i in (1, 2, 3))


def test_pick_on_non_pick_class_shows_status_not_dialog(win):
    win.select(fname("0164", 3))
    QTest.keyClick(win, Qt.Key_Return)
    assert "not a frame picked here" in win.status_label.text()


def test_n_and_p_move_between_stations(win):
    QTest.keyClick(win, Qt.Key_N)
    assert win.station_pos == 1 and "Station 2/2" in win.windowTitle()
    QTest.keyClick(win, Qt.Key_N)
    assert win.station_pos == 1
    QTest.keyClick(win, Qt.Key_P)
    assert win.station_pos == 0


def test_zero_marks_current_row_none_usable_and_confirms_over_a_pick(win):
    win.select(fname("0162", 1))
    QTest.keyClick(win, Qt.Key_0)
    assert win.session.none_usable(0, 0)
    win.select(fname("0163", 1))
    QTest.keyClick(win, Qt.Key_Return)
    win.select(fname("0163", 1))
    QTest.keyClick(win, Qt.Key_0)
    assert win.session.pick_of(0, 1) == fname("0163", 1) and "again" in win.status_label.text()
    QTest.keyClick(win, Qt.Key_0)
    assert win.session.none_usable(0, 1)


def test_arrow_keys_move_current(win):
    win.select(fname("0162", 1))
    QTest.keyClick(win, Qt.Key_Right)
    assert win.current_file == fname("0162", 2)
    QTest.keyClick(win, Qt.Key_Down)
    assert win.current_file == fname("0163", 2)
    QTest.keyClick(win, Qt.Key_Down)
    assert win.current_file == fname("0164", 2)
    QTest.keyClick(win, Qt.Key_Up)
    assert win.current_file == fname("0163", 2)


def test_next_unfinished_skips_done_stations(win):
    win.session.pick(0, fname("0162", 1))
    win.session.pick(0, fname("0163", 1))
    win.session.pick(0, fname("0164", 1))
    win.show_station(0)
    win.next_unfinished()
    assert win.station_pos == 1


def test_current_follows_suggestion_until_user_moves(qapp, folder, no_dialogs):
    sess = DropcamSession.open(folder, DropcamSettings(clipboard_class="clipboard", pick_classes=PICK))
    w = DropcamWindow(sess, load_async=False)
    w.cache.scores.clear()
    w._score_sync = False
    w.show_station(0)
    row = sess.sample_files(0, 0)
    assert w.current_file == row[0]
    w._on_score(row[2], 99.0)
    assert w.current_file == row[2]
    w.select(row[1], by_user=True)
    w._on_score(row[0], 500.0)
    assert w.current_file == row[1]
    w.close()


def test_save_error_shows_message_and_no_pick(qapp, folder, monkeypatch):
    seen = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: seen.append(a[2]))
    sess = DropcamSession.open(folder, DropcamSettings(clipboard_class="clipboard", pick_classes=PICK))
    w = DropcamWindow(sess, load_async=False)
    w.show_station(0)
    w.select(fname("0163", 1))
    os.chmod(folder, 0o555)
    try:
        QTest.keyClick(w, Qt.Key_Return)
    finally:
        os.chmod(folder, 0o755)
    assert seen and "save" in seen[0].lower()
    assert sess.pick_of(0, 1) is None
    w.close()


def test_z_opens_zoom_of_current_frame(win):
    win.select(fname("0162", 1))
    QTest.keyClick(win, Qt.Key_Z)
    assert win.zoom is not None and win.zoom.isVisible() and fname("0162", 1) in win.zoom.windowTitle()
    win.zoom.close()


def test_orphans_are_listed(win, folder):
    win.session.pick(1, fname("0167", 1))
    (folder / fname("0167", 1)).unlink()
    win.reload()
    assert "lost" in win.warn_label.text().lower()
    assert fname("0167", 1) in win.warn_label.toolTip()


def test_regex_matching_nothing_is_safe(win):
    win.session.apply_settings(DropcamSettings(r"_(\d{9})_", "clipboard", PICK))
    win.show_station(0)
    assert win.tiles == {} and "regex" in win.header.text()
    for key in (Qt.Key_Return, Qt.Key_X, Qt.Key_0, Qt.Key_N, Qt.Key_Right, Qt.Key_U):
        QTest.keyClick(win, key)
    win.next_unfinished()


def test_settings_dialog_rejects_bad_regex_and_returns_checked_classes(qapp):
    dlg = DropcamSettingsDialog(CLASSES, DropcamSettings(clipboard_class="clipboard", pick_classes=["bottom"]))
    assert dlg.ok_button.isEnabled()
    dlg.regex_edit.setText("(")
    assert not dlg.ok_button.isEnabled() and dlg.error_label.text()
    dlg.regex_edit.setText(r"_(\d{4})_")
    assert dlg.ok_button.isEnabled() and dlg.error_label.text() == ""
    s = dlg.settings()
    assert s.group_regex == r"_(\d{4})_" and s.pick_classes == ["bottom"] and s.clipboard_class == "clipboard"


def test_open_dropcam_without_classifications_returns_none(qapp, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: seen.append(a[2]))
    assert open_dropcam_dialog(None, tmp_path) is None
    assert seen and "main window first" in seen[0]


def test_open_twice_returns_same_window(qapp, folder, no_dialogs):
    DropcamSession.open(folder, DropcamSettings(clipboard_class="clipboard", pick_classes=PICK))
    a = open_dropcam_dialog(None, folder, load_async=False)
    b = open_dropcam_dialog(None, folder, load_async=False)
    assert a is b
    a.close()


def test_first_open_asks_settings_with_all_classes(qapp, folder, monkeypatch, no_dialogs):
    asked = []

    def fake(parent, class_names, initial):
        asked.append((class_names, initial.clipboard_class, initial.pick_classes))
        return DropcamSettings(initial.group_regex, "clipboard", ["bottom"])
    monkeypatch.setattr(dc, "ask_settings", fake)
    w = open_dropcam_dialog(None, folder, load_async=False)
    assert asked == [(CLASSES, "clipboard", CLASSES)] and w.session.settings.pick_classes == ["bottom"]
    w.close()


def test_escape_closes_window(qapp, folder, no_dialogs):
    DropcamSession.open(folder, DropcamSettings(clipboard_class="clipboard", pick_classes=PICK))
    w = open_dropcam_dialog(None, folder, load_async=False)
    QTest.keyClick(w, Qt.Key_Escape)
    assert dc._OPEN == {}


def test_menu_has_open_dropcam_action(qapp):
    from symsorter.ui.menus import build_menus

    class _Window(QMainWindow):
        icon_sizes = {"Medium": 128}
        current_size_name = "Medium"
        crop_sizes = {"none": None}
        current_crop_name = "none"
        show_classification_labels = False
        show_outline_overlays = False

        def __getattr__(self, name):
            if name.startswith("create_"):
                return lambda *_a: (lambda: None)
            return lambda *_a, **_k: None

    w = _Window()
    build_menus(w)
    texts = [a.text() for m in w.menuBar().actions() for a in m.menu().actions()]
    assert "Open &Dropcam Folder…" in texts


def test_gui_parses_dropcam_flag(tmp_path):
    from symsorter.gui import parse_args
    args, rest = parse_args(["--dropcam", str(tmp_path), "-style", "fusion"])
    assert args.dropcam == tmp_path and rest == ["-style", "fusion"]
