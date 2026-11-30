import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMainWindow, QMessageBox

import symsorter.ui.dropcam as dc
from symsorter.dropcam.session import DropcamSession, DropcamSettings, guess_settings
from symsorter.tests.test_dropcam_export import jpeg
from symsorter.tests.test_dropcam_session import LAYOUT, fname, write_classes
from symsorter.ui.dropcam import DropcamSettingsDialog, DropcamWindow, open_dropcam_dialog

CLASSES = ["clipboard", "bottom", "boat"]


@pytest.fixture
def folder(tmp_path):
    for key, _ in LAYOUT:
        for i in range(1, 4):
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
    sess = DropcamSession.open(folder, guess_settings(CLASSES), user="nick")
    w = DropcamWindow(sess, load_async=False)
    w.show_station(0)
    yield w
    w.close()


def test_window_shows_first_station_title(win):
    assert "Station 1/2" in win.windowTitle() and "0162" in win.windowTitle()
    assert win.current_file in win.session.stations[0].pickable
    assert len(win.tiles) == 9  # 3 clipboard + 6 bottom frames


def test_enter_picks_current_and_saves(win, folder):
    win.select(fname("0163", 2))
    QTest.keyClick(win, Qt.Key_Return)
    assert win.session.pick_of(0) == fname("0163", 2)
    assert DropcamSession.open(folder).pick_of(0) == fname("0163", 2)


def test_click_on_tile_picks(win):
    tile = win.tiles[fname("0164", 1)]
    QTest.mouseClick(tile, Qt.LeftButton)
    assert win.session.pick_of(0) == fname("0164", 1)


def test_x_knocks_out_and_last_one_autopicks(win):
    files = list(win.session.stations[0].pickable)
    for f in files[:5]:
        win.select(f)
        QTest.keyClick(win, Qt.Key_X)
    assert win.session.pick_of(0) == files[5] and win.session.is_auto(0)
    win.select(files[0])
    QTest.keyClick(win, Qt.Key_U)
    assert win.session.pick_of(0) is None


def test_shift_x_knocks_out_group(win):
    win.select(fname("0163", 1))
    QTest.keyClick(win, Qt.Key_X, Qt.ShiftModifier)
    assert all(win.session.knocked_out(fname("0163", i)) for i in range(1, 4))


def test_pick_on_non_bottom_shows_status_not_dialog(win):
    win.show_station(1)
    win.select(fname("0168", 1))
    QTest.keyClick(win, Qt.Key_Return)
    assert win.session.pick_of(1) is None
    assert "not a bottom frame" in win.status_label.text()


def test_enter_on_clipboard_sets_station_photo(win):
    win.select(fname("0162", 3))
    QTest.keyClick(win, Qt.Key_Return)
    assert win.session.photo(0, {}) == fname("0162", 3)


def test_n_and_p_move_between_stations(win):
    QTest.keyClick(win, Qt.Key_N)
    assert win.station_pos == 1 and "Station 2/2" in win.windowTitle()
    QTest.keyClick(win, Qt.Key_N)
    assert win.station_pos == 1
    QTest.keyClick(win, Qt.Key_P)
    assert win.station_pos == 0


def test_zero_marks_no_usable(win):
    QTest.keyClick(win, Qt.Key_0)
    assert win.session.status(0) == "no_usable"


def test_arrow_keys_move_current(win):
    win.select(fname("0163", 1))
    QTest.keyClick(win, Qt.Key_Right)
    assert win.current_file == fname("0163", 2)
    QTest.keyClick(win, Qt.Key_Down)
    assert win.current_file == fname("0164", 2)
    QTest.keyClick(win, Qt.Key_Up)
    QTest.keyClick(win, Qt.Key_Up)
    assert win.current_file == fname("0162", 2)


def test_settings_dialog_rejects_bad_regex(qapp):
    dlg = DropcamSettingsDialog(CLASSES, guess_settings(CLASSES))
    ok = dlg.ok_button
    assert ok.isEnabled()
    dlg.regex_edit.setText("(")
    assert not ok.isEnabled() and dlg.error_label.text()
    dlg.regex_edit.setText(r"_\d{4}_")
    assert not ok.isEnabled()
    dlg.regex_edit.setText(r"_(\d{4})_")
    assert ok.isEnabled() and dlg.error_label.text() == ""
    s = dlg.settings()
    assert s.group_regex == r"_(\d{4})_" and s.clipboard_class == "clipboard"
    assert s.pickable_classes == ["bottom"]


def test_open_dropcam_without_classifications_returns_none(qapp, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: seen.append(a[2]))
    assert open_dropcam_dialog(None, tmp_path) is None
    assert seen and "main window first" in seen[0]


def test_open_twice_returns_same_window(qapp, folder, no_dialogs):
    DropcamSession.open(folder, guess_settings(CLASSES))  # writes settings: no first-open prompt
    a = open_dropcam_dialog(None, folder, load_async=False)
    b = open_dropcam_dialog(None, folder, load_async=False)
    assert a is b
    a.close()


def test_first_open_asks_settings(qapp, folder, monkeypatch, no_dialogs):
    asked = []

    def fake(parent, class_names, initial):
        asked.append(class_names)
        return DropcamSettings(initial.group_regex, "clipboard", ["bottom"])
    monkeypatch.setattr(dc, "ask_settings", fake)
    w = open_dropcam_dialog(None, folder, load_async=False)
    assert asked == [CLASSES] and w is not None and len(w.session.stations) == 2
    w.close()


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
