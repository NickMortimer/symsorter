"""Grid loupe: source-rect and placement maths, plus an offscreen Option+wheel open/close."""

import sys

import pytest
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtWidgets import QApplication

from symsorter.ui.grid_loupe import ZOOM_MAX, ZOOM_MIN, loupe_source_rect, place_loupe

_app = QApplication.instance() or QApplication(sys.argv)


def test_zoom_one_shows_whole_square_image():
    assert loupe_source_rect(256, 256, 0.5, 0.5, 1.0) == (0.0, 0.0, 256.0, 256.0)


def test_zoom_two_centres_on_pointer():
    x, y, w, h = loupe_source_rect(256, 256, 0.5, 0.5, 2.0)
    assert (w, h) == (128.0, 128.0)
    assert (x, y) == (64.0, 64.0)


def test_region_is_clamped_inside_image_at_the_corner():
    x, y, w, h = loupe_source_rect(256, 256, 0.0, 1.0, 4.0)
    assert (x, y) == (0.0, 192.0)
    assert x >= 0 and y + h <= 256


def test_pointer_outside_tile_is_clamped():
    assert loupe_source_rect(256, 256, 3.0, -2.0, 2.0) == loupe_source_rect(256, 256, 1.0, 0.0, 2.0)


def test_zoom_is_limited():
    big = loupe_source_rect(256, 256, 0.5, 0.5, 99)
    assert big[2] == pytest.approx(256 / ZOOM_MAX)
    small = loupe_source_rect(256, 256, 0.5, 0.5, 0.1)
    assert small[2] == pytest.approx(256 / ZOOM_MIN)


def test_non_square_image_uses_short_side():
    x, y, w, h = loupe_source_rect(300, 200, 0.5, 0.5, 2.0)
    assert w == h == 100.0


AVAIL = QRect(0, 0, 1920, 1080)


def test_loupe_never_covers_the_tile():
    for tile in (QRect(100, 100, 120, 120), QRect(1700, 900, 120, 120), QRect(900, 20, 120, 120)):
        p = place_loupe(tile, 500, AVAIL)
        assert not QRect(p, QRect(0, 0, 500, 500).size()).intersects(tile)


def test_loupe_stays_on_screen():
    for tile in (QRect(0, 0, 120, 120), QRect(1800, 960, 120, 120), QRect(900, 500, 120, 120)):
        p = place_loupe(tile, 700, AVAIL)
        assert AVAIL.contains(QRect(p, QRect(0, 0, 700, 700).size()))


def test_prefers_side_with_most_room():
    p = place_loupe(QRect(1700, 400, 120, 120), 500, AVAIL)
    assert p.x() + 500 <= 1700  # tile near the right edge: loupe goes left
    p = place_loupe(QRect(50, 400, 120, 120), 500, AVAIL)
    assert p.x() >= 170


def _grid(tmp_path):
    from PySide6.QtGui import QIcon, QImage, QPixmap, QStandardItem, QStandardItemModel
    from PySide6.QtWidgets import QListView

    from symsorter.ui.grid_loupe import GridLoupe

    img = QImage(256, 256, QImage.Format_RGB32)
    img.fill(0xFF3366CC)
    img.save(str(tmp_path / "a.jpg"))
    model = QStandardItemModel()
    it = QStandardItem("a")
    it.setData("a.jpg", Qt.UserRole)
    pm = QPixmap(128, 128)
    pm.fill(0xFF888888)
    it.setIcon(QIcon(pm))
    model.appendRow(it)

    class Browser:
        folder = str(tmp_path)
        icon_size = 128
        view = QListView()

    Browser.view.setViewMode(QListView.IconMode)
    Browser.view.setModel(model)
    Browser.view.setIconSize(Browser.view.iconSize().__class__(128, 128))
    Browser.view.resize(400, 300)
    Browser.view.show()
    _app.processEvents()
    loupe = GridLoupe(Browser)
    loupe.ensure_installed()
    pos = Browser.view.visualRect(model.index(0, 0)).center()
    loupe._cursor_viewport_pos = lambda: pos  # offscreen has no real pointer
    Browser.view.window().isActiveWindow = lambda: True
    return Browser, loupe, pos


def _key(kind, key):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QKeyEvent

    return QKeyEvent(QEvent.KeyPress if kind == "press" else QEvent.KeyRelease, key, Qt.NoModifier)


def _move(Browser, pos, mods=Qt.NoModifier):
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent

    return QMouseEvent(QEvent.MouseMove, QPointF(pos), QPointF(pos), Qt.NoButton, Qt.NoButton, mods)


def _wheel(Browser, pos, mods, dy=120):
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QWheelEvent

    return QWheelEvent(QPointF(pos), QPointF(Browser.view.viewport().mapToGlobal(pos)), QPoint(0, 0),
                       QPoint(0, dy), Qt.NoButton, mods, Qt.NoScrollPhase, False)


@pytest.mark.parametrize("key", [Qt.Key_Alt, Qt.Key_AltGr])
def test_holding_either_alt_over_a_tile_opens_without_the_wheel(tmp_path, key):
    Browser, loupe, pos = _grid(tmp_path)
    z0 = loupe.zoom
    assert loupe.eventFilter(Browser.view, _key("press", key)) is True  # consumed: menu bar must not grab Alt
    assert loupe.is_open()
    assert loupe.zoom == z0
    assert loupe.eventFilter(Browser.view, _key("release", key)) is True
    assert not loupe.is_open()


def test_alt_press_with_pointer_off_the_grid_does_nothing(tmp_path):
    Browser, loupe, pos = _grid(tmp_path)
    loupe._cursor_viewport_pos = lambda: None
    assert loupe.eventFilter(Browser.view, _key("press", Qt.Key_Alt)) is False
    assert not loupe.is_open()
    assert loupe.eventFilter(Browser.view, _key("release", Qt.Key_Alt)) is False


def test_pointer_move_pans_while_alt_is_held(tmp_path):
    Browser, loupe, pos = _grid(tmp_path)
    loupe.eventFilter(Browser.view, _key("press", Qt.Key_Alt))
    first = loupe._widget.pixmap().toImage()
    # a gradient source would differ; check the loupe is asked to redraw at the new pointer position
    calls = []
    orig = loupe._show_at
    loupe._show_at = lambda p: (calls.append(p), orig(p))[1]
    new = QPoint(pos.x() + 20, pos.y() + 10)
    assert loupe.eventFilter(Browser.view.viewport(), _move(Browser, new)) is False  # moves are never swallowed
    assert calls == [new]
    assert loupe.is_open()


def test_move_without_alt_closes_and_move_with_alt_opens(tmp_path):
    Browser, loupe, pos = _grid(tmp_path)
    assert loupe.eventFilter(Browser.view.viewport(), _move(Browser, pos, Qt.AltModifier)) is False
    assert loupe.is_open()  # Alt held before the pointer arrived
    loupe.eventFilter(Browser.view.viewport(), _move(Browser, pos))
    assert not loupe.is_open()


def test_wheel_only_zooms(tmp_path):
    Browser, loupe, pos = _grid(tmp_path)
    assert loupe.eventFilter(Browser.view.viewport(), _wheel(Browser, pos, Qt.NoModifier)) is False
    assert not loupe.is_open()
    loupe.eventFilter(Browser.view, _key("press", Qt.Key_Alt))
    z0 = loupe.zoom
    assert loupe.eventFilter(Browser.view.viewport(), _wheel(Browser, pos, Qt.AltModifier)) is True
    assert loupe.zoom > z0 and loupe.is_open()
    loupe.eventFilter(Browser.view.viewport(), _wheel(Browser, pos, Qt.AltModifier, dy=-120))
    assert loupe.zoom == pytest.approx(z0)


def test_grid_has_mouse_tracking(tmp_path):
    Browser, loupe, pos = _grid(tmp_path)
    assert Browser.view.hasMouseTracking() and Browser.view.viewport().hasMouseTracking()


def test_losing_the_window_closes_it(tmp_path):
    from PySide6.QtCore import QEvent

    Browser, loupe, pos = _grid(tmp_path)
    loupe.eventFilter(Browser.view, _key("press", Qt.Key_Alt))
    loupe.eventFilter(Browser.view, QEvent(QEvent.WindowDeactivate))
    assert not loupe.is_open() and not loupe._alt_down
