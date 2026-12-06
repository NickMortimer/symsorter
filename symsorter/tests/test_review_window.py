import gc
import json

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QSize, Qt, QThreadPool
from PySide6.QtTest import QTest

from symsorter.review.contract import load_decisions
from symsorter.review.session import ReviewSession
from symsorter.slices.session import LocalSettings
from symsorter.tests.review_fixtures import make_lib
from symsorter.tests.test_review_session import ENC, make_flight
from symsorter.ui import review_window as rw
from symsorter.ui.review_window import ReviewWindow, fits, grid_for


_MADE: list = []
WHITE = (255, 255, 255)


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
    while rw._NOTICES:
        rw._NOTICES.pop().close()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    # then collect at a known point so an unrelated allocation-triggered GC (e.g. during
    # test_review_simulate) cannot destroy Qt objects mid-test
    gc.collect()


def flight(tmp_path, n=30, with_frames=True, groups=None, waves_range=None):
    """Flight F1 with golden/turtle/v1 (turtle_deep, turtle_surface) and golden/waves/v1 (waves)."""
    fd, gd = make_flight(tmp_path, n, frames_root=(tmp_path if with_frames else None),
                         groups=groups)
    make_lib(tmp_path, "turtle", "v1", [{"label": "turtle_deep"}, {"label": "turtle_surface"}],
             score_range=None, encoder=ENC, seed=5)
    make_lib(tmp_path, "waves", "v1", [{}], score_range=waves_range, encoder=ENC, seed=6)
    return fd, gd


def local(tmp_path):
    return LocalSettings([tmp_path], "nick")


def build(tmp_path, n=30, grid=(4, 2), with_frames=True, groups=None, waves_range=None):
    fd, gd = flight(tmp_path, n, with_frames, groups, waves_range)
    s = ReviewSession(fd, gd, local(tmp_path), tiles_for=lambda: grid)
    return fd, gd, s, make_window(s)


def grouped(k=40):
    return [f"L1#{i % 10}" for i in range(k)]  # 10 groups of 4 sightings


def rows(fd):
    return load_decisions(fd / "decisions.jsonl")


def ref_id(s, label):
    return next(r.id for r in s.refs if r.label == label)


def shown_ids(w):
    return [c.id for c in w._screen]


def cover(w):
    """Mark every uncovered tile reject (logged as an unstamped tile was before the coverage
    rule), leaving the brush as it is."""
    for i in w.uncovered():
        w._stamps[w._screen[i].id] = rw.REJECT


def enter(w, key=Qt.Key_Return):
    cover(w)
    QTest.keyClick(w, key)


def commit(w):
    cover(w)
    return w.commit()


def _mean_diff(a, b) -> float:
    ia, ib = a.toImage(), b.toImage()
    step = max(1, ia.width() // 20)
    d = [sum(abs(x - y) for x, y in zip(ia.pixelColor(i, j).getRgb()[:3], ib.pixelColor(i, j).getRgb()[:3])) / 3
         for j in range(0, ia.height(), step) for i in range(0, ia.width(), step)]
    return sum(d) / len(d)


def _has_colour(pm, rgb) -> bool:
    img = pm.toImage()
    return any(img.pixelColor(x, y).getRgb()[:3] == rgb
               for y in range(img.height()) for x in range(img.width()))


# --- keys and clicks --------------------------------------------------------------------------

def test_click_stamps_active_label_and_restamps(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    assert s.active_ref().label == "turtle_deep"
    cid = shown_ids(w)[0]
    QTest.mouseClick(w._tiles[0], Qt.LeftButton)
    assert w.stamps() == {cid: "turtle_deep"}
    w.select_ref(ref_id(s, "waves"))
    assert shown_ids(w)[0] == cid  # the screen on view never changes
    QTest.mouseClick(w._tiles[0], Qt.LeftButton)
    assert w.stamps() == {cid: "waves"}
    QTest.mouseClick(w._tiles[0], Qt.LeftButton)
    assert w.stamps() == {}


def test_shift_click_stamps_range(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    ids = shown_ids(w)
    w.toggle_unsure(3)
    QTest.mouseClick(w._tiles[1], Qt.LeftButton)
    QTest.mouseClick(w._tiles[4], Qt.LeftButton, Qt.ShiftModifier)
    assert w.stamps() == {i: "turtle_deep" for i in ids[1:5]}
    assert w.unsure_ids() == set()  # the range stamp replaced the unsure mark
    w.select_ref(ref_id(s, "waves"))
    w.stamp_range(5)  # from the last clicked tile (1) to 5, with the active label
    assert w.stamps() == {i: "waves" for i in ids[1:6]}
    QTest.mouseClick(w._tiles[6], Qt.LeftButton, Qt.ControlModifier)  # Ctrl/Cmd-click = click
    assert w.stamps()[ids[6]] == "waves"


def test_enter_commits_labels_and_rejects_unstamped(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, n=40, groups=grouped())
    w.show_screen()
    ids = shown_ids(w)
    assert "turtle groups so far 0" in w.header.text() and "groups left 10" in w.header.text()
    w.stamp(0)
    w.select_ref(ref_id(s, "turtle_surface"))
    w.stamp(1)
    w.select_ref(ref_id(s, "waves"))
    w.stamp(2)
    enter(w)
    [row] = rows(fd)
    assert row.labels == {ids[0]: "turtle_deep", ids[1]: "turtle_surface", ids[2]: "waves"}
    assert list(row.shown) == ids and row.unsure == () and row.single_rejects == ()
    for k, fate in ((0, "turtle_deep"), (3, "rejected"), (6, "rejected")):
        rest = [m.id for m in s.members(ids[k]) if m.id != ids[k]]
        assert rest and all(row.carried[m] == fate for m in rest)
    assert w.stamps() == {} and shown_ids(w) == [c.id for c in s.current_screen()]
    assert "screen 2" in w.header.text() and "groups left 3" in w.header.text()
    assert "turtle groups so far 2" in w.header.text()  # turtle_deep + turtle_surface, not waves


def test_enter_ignored_when_screen_empty(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, waves_range=[5.0, 6.0])  # no candidate scores that high
    w.show_screen()
    w.stamp(0)  # a mark: the screen stays and waves ranks the next one
    w.select_ref(ref_id(s, "waves"))
    enter(w, Qt.Key_Enter)  # keypad Enter commits too; this screen was turtle_deep's
    assert len(rows(fd)) == 1 and w._screen == [] and not w.message.isHidden()
    assert w.message.text() == "Nothing left for waves in its score range: click another reference."
    assert commit(w) is None
    enter(w)
    assert len(rows(fd)) == 1
    w.select_ref(ref_id(s, "turtle_surface"))  # an empty screen is replaced at once
    assert len(w._screen) == 7 and w.message.isHidden()
    enter(w)
    assert len(rows(fd)) == 2 and rows(fd)[1].active_ref == ref_id(s, "turtle_surface")


def test_double_click_commits_like_enter(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    ids = shown_ids(w)
    w.stamp(1)
    cover(w)
    # a real double-click: press/release (stamps tile 0), then the double-click event
    QTest.mouseClick(w._tiles[0], Qt.LeftButton)
    assert ids[0] in w.stamps()
    QTest.mouseDClick(w._tiles[0], Qt.LeftButton)
    [row] = rows(fd)
    assert row.labels == {ids[1]: "turtle_deep"}  # the double-click's first click did not stamp
    assert ids[0] in row.shown and ids[0] not in row.unsure


def test_double_click_in_a_gap_commits_and_keeps_earlier_clicks(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    ids = shown_ids(w)
    QTest.mouseClick(w._tiles[3], Qt.LeftButton)
    cover(w)
    QTest.mouseClick(w.grid_host, Qt.LeftButton)  # the double-click's first press, between tiles
    QTest.mouseDClick(w.grid_host, Qt.LeftButton)
    [row] = rows(fd)
    assert row.labels == {ids[3]: "turtle_deep"}
    w.show()
    QTest.keyClick(w, Qt.Key_Escape)  # Esc never closes the review window
    assert w.isVisible()


def test_double_click_on_unsure_tile_keeps_it_unsure(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    ids = shown_ids(w)
    w.toggle_unsure(2)
    cover(w)
    QTest.mouseClick(w._tiles[2], Qt.LeftButton)  # first click of the double-click: stamps
    QTest.mouseDClick(w._tiles[2], Qt.LeftButton)
    [row] = rows(fd)
    assert row.labels == {} and row.unsure == (ids[2],)


def test_stamp_and_unsure_are_exclusive(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    ids = shown_ids(w)
    w.stamp(0)
    w.toggle_unsure(0)  # U on a stamped tile: unsure, stamp cleared
    assert w.unsure_ids() == {ids[0]} and w.stamps() == {}
    w.stamp(0)  # a click on an unsure tile: stamped, unsure cleared
    assert w.unsure_ids() == set() and w.stamps() == {ids[0]: "turtle_deep"}
    w.toggle_unsure(0)
    w.toggle_unsure(0)  # U again: neither
    assert w.unsure_ids() == set() and w.stamps() == {}
    w.hover(2)
    QTest.keyClick(w, Qt.Key_U)  # U marks the tile under the pointer
    assert w.unsure_ids() == {ids[2]}
    w.stamp(1)
    enter(w)
    row = rows(fd)[0]
    assert row.labels == {ids[1]: "turtle_deep"} and row.unsure == (ids[2],)


def test_explode_shows_group_and_reject_one_sighting(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, n=40, groups=grouped())
    w.show_screen()
    ids = shown_ids(w)
    members = [m.id for m in s.members(ids[3])]
    pop = w.explode(3)
    assert pop.isVisible() and pop.member_ids() == members  # photo order
    other = next(m for m in members if m != ids[3])
    before = w._tiles[3].pixmap()
    pop.toggle_reject(other)
    assert w.single_rejects() == {other}
    assert _has_colour(w._tiles[3].pixmap(), rw.X_BADGE.getRgb()[:3])
    assert not _has_colour(before, rw.X_BADGE.getRgb()[:3])
    pop.toggle_reject(other)
    assert w.single_rejects() == set()
    pop.toggle_reject(other)
    QTest.keyClick(pop, Qt.Key_Escape)
    assert not pop.isVisible()
    # a ✕ on a group's shown sighting clears that tile's stamp (and unsure)
    w.stamp(0)
    w.explode(0).toggle_reject(ids[0])
    assert w.stamps() == {} and w.single_rejects() == {other, ids[0]}
    w.toggle_unsure(0)  # ... and marking it unsure clears its ✕
    assert w.single_rejects() == {other} and w.unsure_ids() == {ids[0]}
    w.stamp(0)
    assert w.single_rejects() == {other}
    w._popup.close()
    enter(w)
    row = rows(fd)[0]
    assert row.single_rejects == (other,) and row.labels == {ids[0]: "turtle_deep"}


def test_explode_shows_decided_sightings_but_they_cannot_be_rejected(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, n=12, groups=["L1#0"] * 12, grid=(1, 1))  # one group
    w.show_screen()
    first = shown_ids(w)[0]
    w.explode(0).toggle_reject(first)
    commit(w)  # only that sighting is rejected; its group comes back with the next best
    cid = shown_ids(w)[0]
    assert cid != first and first in [m.id for m in s.members(cid)]
    pop = w.explode(0)
    assert first in pop.member_ids()
    pop.toggle_reject(first)
    assert w.single_rejects() == set()
    commit(w)
    assert len(rows(fd)) == 2


def test_delete_clears_stamps_unsure_and_rejects(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, n=40, groups=grouped())
    w.show_screen()
    ids = shown_ids(w)
    w.stamp(0)
    w.toggle_unsure(1)
    pop = w.explode(2)
    pop.toggle_reject(next(m for m in pop.member_ids() if m != ids[2]))
    pop.close()
    QTest.keyClick(w, Qt.Key_Delete)
    assert w.stamps() == {} and w.unsure_ids() == set() and w.single_rejects() == set()
    w.stamp(0)
    QTest.keyClick(w, Qt.Key_Backspace)  # the Mac "delete" key
    assert w.stamps() == {}
    assert rows(fd) == []


def test_stamp_text_hidden_under_pointer(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    plain = w._tiles[0].pixmap()
    w.stamp(0)
    stamped = w._tiles[0].pixmap()
    assert _mean_diff(stamped, plain) > 15  # a strong veil (a thin border changes ~1)
    assert _has_colour(stamped, WHITE) and not _has_colour(plain, WHITE)  # the white label
    w.hover(0)
    hovered_stamped = w._tiles[0].pixmap()
    assert not _has_colour(hovered_stamped, WHITE)
    w.stamp(0)  # unstamp while still hovered: the hovered render is the plain tile
    assert _mean_diff(hovered_stamped, w._tiles[0].pixmap()) < 2
    assert rw.stamp_text("turtle_deep") == "TURTLE DEEP"


def cell(w):
    """The reference cell as drawn: (class, sort, caption)."""
    return w.ref_cell.lines


def slots(w):
    """Every class as the popup lists it: (class, caption, active, sort)."""
    return [(x.cls, x.caption, x.active, x.sort) for x in w.ref_slots()]


def test_reference_cell_is_top_left_and_tiles_fill_the_rest(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)  # 4x2 grid
    w.show_screen()
    assert w.grid_layout.itemAtPosition(0, 0).widget() is w.ref_cell
    assert len(w._tiles) == len(w._screen) == 7  # rows*cols - 1
    assert w.grid_layout.itemAtPosition(0, 1).widget() is w._tiles[0]
    assert w.grid_layout.itemAtPosition(1, 3).widget() is w._tiles[6]
    assert cell(w) == ("turtle", "high", "turtle_deep")
    assert rw.ACTIVE_OUTLINE in w.ref_cell.styleSheet()  # amber: not a candidate
    assert not w.ref_cell.pixmap().isNull()
    enter(w)
    assert len(rows(fd)[0].shown) == 7 and rows(fd)[0].sort == "high"


def test_reference_cell_is_never_a_candidate(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    ids = shown_ids(w)
    QTest.mouseClick(w.ref_cell, Qt.LeftButton)  # opens the popup, stamps nothing
    assert isinstance(w._popup, rw._RefPopup) and w.stamps() == {}
    w._popup.close()
    QTest.mouseClick(w._tiles[2], Qt.LeftButton, Qt.ShiftModifier)  # no anchor from the cell
    assert w.stamps() == {ids[2]: "turtle_deep"}
    QTest.mouseClick(w.ref_cell, Qt.LeftButton, Qt.ShiftModifier)
    w._popup.close()
    assert w.stamps() == {ids[2]: "turtle_deep"}
    w.hover(None)
    QTest.mouseMove(w.ref_cell)
    assert w._hover is None
    QTest.keyClick(w, Qt.Key_U)  # nothing under the pointer is a tile
    assert w.unsure_ids() == set()
    QTest.mouseDClick(w.ref_cell, Qt.LeftButton)  # never commits
    w._close_popup()
    assert rows(fd) == []
    QTest.keyClick(w, Qt.Key_Delete)
    assert w.stamps() == {} and cell(w) == ("turtle", "high", "turtle_deep")


def test_popup_rows_turtle_first_with_all_references_seed_and_switch(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    assert set(w._ref_pix) == {ref_id(s, "turtle_deep")}  # only the cell's picture so far
    pop = w.open_ref_popup()
    assert pop.isVisible() and pop.testAttribute(Qt.WA_DeleteOnClose)
    assert pop.classes() == ["turtle", "waves"]
    assert pop.ref_ids("turtle") == [ref_id(s, "turtle_deep"), ref_id(s, "turtle_surface")]
    assert pop.ref_ids("waves") == [ref_id(s, "waves")]
    assert pop.seed_ids() == []
    assert pop.checked_sort("turtle") == "high" and pop.checked_sort("waves") == "look"
    assert set(w._ref_pix) == {r.id for r in s.refs}  # loaded when the popup first opened
    QTest.keyClick(pop, Qt.Key_Escape)
    assert not pop.isVisible() and w._popup is None
    loaded = dict(w._ref_pix)
    w.open_ref_popup()
    assert all(w._ref_pix[k] is v for k, v in loaded.items())  # cached, not loaded again
    w.show_screen()  # a new screen closes it
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert w.findChildren(rw._RefPopup) == [] and w._popup is None


def test_popup_golden_thumb_picks_reference_and_reranks_unmarked_screen(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    first = shown_ids(w)
    pop = w.open_ref_popup()
    QTest.mouseClick(pop.thumb(ref_id(s, "turtle_surface")), Qt.LeftButton)
    assert not pop.isVisible() and w._popup is None
    assert s.active_ref().id == ref_id(s, "turtle_surface")
    assert cell(w) == ("turtle", "high", "turtle_surface")
    assert shown_ids(w) != first and shown_ids(w) == [c.id for c in s.current_screen()]
    now = shown_ids(w)
    enter(w)
    [row] = rows(fd)
    assert row.active_ref == ref_id(s, "turtle_surface") and list(row.shown) == now


def test_reference_pick_with_a_mark_keeps_screen_and_ranks_next(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    first = shown_ids(w)
    w.toggle_unsure(2)
    QTest.mouseClick(w.open_ref_popup().thumb(ref_id(s, "turtle_surface")), Qt.LeftButton)
    assert shown_ids(w) == first and w.unsure_ids() == {first[2]}
    assert cell(w) == ("turtle", "high", "turtle_surface")
    w.stamp(0)  # stamps after the pick use the new label
    assert w.stamps() == {first[0]: "turtle_surface"}
    enter(w)
    assert rows(fd)[0].active_ref == ref_id(s, "turtle_deep")  # ranked before the pick
    enter(w)
    assert rows(fd)[1].active_ref == ref_id(s, "turtle_surface")


def test_sort_switch_without_marks_reranks_at_once_and_popup_stays(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    first = shown_ids(w)
    pop = w.open_ref_popup()
    pop.switch("turtle", "low").click()
    assert pop.isVisible() and w._popup is pop and pop.checked_sort("turtle") == "low"
    assert s.active_sort() == "low" and cell(w) == ("turtle", "low", "turtle_deep")
    assert shown_ids(w) != first and shown_ids(w) == [c.id for c in s.current_screen()]
    pop.switch("waves", "high").click()  # another class: its sort only
    assert s.sort_of("waves") == "high" and slots(w)[1][3] == "high"
    pop.close()
    enter(w)
    assert rows(fd)[0].sort == "low"


def test_sort_switch_with_marks_applies_after_enter_and_undo_restores_it(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    first = shown_ids(w)
    w.stamp(0)
    pop = w.open_ref_popup()
    pop.switch("turtle", "low").click()
    assert pop.isVisible() and shown_ids(w) == first and w.stamps() == {first[0]: "turtle_deep"}
    assert cell(w) == ("turtle", "low", "turtle_deep")  # the setting the next screen gets
    pop.close()
    enter(w)
    assert rows(fd)[0].sort == "high" and s.active_sort() == "low" and cell(w)[1] == "low"
    QTest.keyClick(w, Qt.Key_Z)  # screen 1 back, ranked as it was shown: high again
    assert s.active_sort() == "high" and cell(w)[1] == "high" and shown_ids(w) == first
    enter(w)
    second = shown_ids(w)
    w.set_class_sort("turtle", "look")  # no marks on screen 2: re-ranked at once
    assert shown_ids(w) != second and cell(w)[1] == "look"
    enter(w)
    assert [r.sort for r in rows(fd) if r.undo is None] == ["high", "high", "look"]
    QTest.keyClick(w, Qt.Key_Z)  # screen 3 back, ranked as it was shown
    assert s.active_sort() == "look" and cell(w)[1] == "look"


def test_seed_shows_in_the_cell_and_popup_and_undo_restores(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    w.stamp(0)
    w.stamp(1)
    enter(w)
    seed = s.seed_candidates()["turtle_deep"][0].id
    assert [x.seed for x in w.ref_slots()] == [seed, None]
    assert cell(w) == ("turtle", "high", "seed · turtle_deep") and w.ref_cell.seed == seed
    pop = w.open_ref_popup()
    assert pop.seed_ids() == [seed]
    pop.close()
    enter(w)  # no stamps: the seed stays
    assert cell(w) == ("turtle", "high", "seed · turtle_deep")
    QTest.mouseClick(w.open_ref_popup().thumb(ref_id(s, "turtle_surface")), Qt.LeftButton)
    assert cell(w) == ("turtle", "high", "turtle_surface") and w.ref_cell.seed is None
    assert s.active_ref().id == ref_id(s, "turtle_surface")
    QTest.keyClick(w, Qt.Key_Z)  # takes back screen 2: the seed is back, turtle_deep active
    assert rows(fd)[-1].undo == 2 and s.active_ref().id == ref_id(s, "turtle_deep")
    assert cell(w) == ("turtle", "high", "seed · turtle_deep")


def test_popup_seed_thumb_activates_class_keeping_its_seed(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    w.stamp(0)
    w.select_ref(ref_id(s, "turtle_surface"))  # mark on: screen stays
    w.stamp(1)  # turtle_surface
    w.select_ref(ref_id(s, "turtle_deep"))  # back to turtle_deep before Enter
    enter(w)
    seeds = s.seed_candidates()
    assert set(seeds) == {"turtle_deep", "turtle_surface"}
    w.stamp(0)
    w.select_ref(ref_id(s, "waves"))
    assert cell(w) == ("waves", "look", "waves")
    pop = w.open_ref_popup()
    QTest.mouseClick(pop.seed_thumb("turtle"), Qt.LeftButton)
    assert not pop.isVisible()
    assert s.active_ref().id == ref_id(s, "turtle_deep")
    assert w.ref_slots()[0].seed == seeds["turtle_deep"][0].id
    assert cell(w) == ("turtle", "high", "seed · turtle_deep")
    w.stamp(2)
    assert w.stamps()[shown_ids(w)[2]] == "turtle_deep"  # caption and stamp agree


def test_resume_after_reference_change_with_marks_keeps_seed(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    w.stamp(0)
    w.select_ref(ref_id(s, "turtle_surface"))  # screen stays
    w.stamp(1)
    enter(w)
    enter(w)  # ranked by turtle_surface; no stamps
    assert cell(w) == ("turtle", "high", "seed · turtle_surface")
    s2 = ReviewSession(fd, gd, local(tmp_path))
    w2 = make_window(s2)
    w2.grid_area_size = lambda: QSize(800, 400)
    w2.show_screen()
    assert w2.ref_slots() == w.ref_slots()
    QTest.keyClick(w2, Qt.Key_Z)  # resumed window: the state comes from the history
    QTest.keyClick(w, Qt.Key_Z)   # live window: the state saved at that screen
    assert w2.ref_slots() == w.ref_slots()
    assert cell(w2) == ("turtle", "high", "seed · turtle_surface")


def test_resume_restores_sorts_and_matches_live(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    w.set_class_sort("turtle", "low")  # no marks: re-ranked now
    w.stamp(0)
    enter(w)
    w.select_ref(ref_id(s, "waves"))
    w.set_class_sort("waves", "high")
    w.stamp(0)
    enter(w)
    assert [r.sort for r in rows(fd)] == ["low", "high"]
    s2 = ReviewSession(fd, gd, local(tmp_path))
    w2 = make_window(s2)
    w2.grid_area_size = lambda: QSize(800, 400)
    w2.show_screen()
    assert shown_ids(w2) == shown_ids(w) and slots(w2) == slots(w)
    assert {x.cls: x.sort for x in w2.ref_slots()} == {"turtle": "low", "waves": "high"}
    QTest.keyClick(w2, Qt.Key_Z)
    QTest.keyClick(w, Qt.Key_Z)
    assert shown_ids(w2) == shown_ids(w) and slots(w2) == slots(w) and cell(w2) == cell(w)


def test_undo_of_seeding_screen_clears_the_seed(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    w.stamp(0)
    enter(w)
    assert w.ref_slots()[0].seed is not None
    QTest.keyClick(w, Qt.Key_Z)
    assert slots(w) == [("turtle", "turtle_deep", True, "high"), ("waves", "waves", False, "look")]


def test_resume_after_pre_commit_rerank_matches_live(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    w.select_ref(ref_id(s, "waves"))  # no marks: re-ranked now
    w.stamp(0)
    enter(w)
    s2 = ReviewSession(fd, gd, local(tmp_path))
    w2 = make_window(s2)
    w2.grid_area_size = lambda: QSize(800, 400)
    w2.show_screen()
    assert shown_ids(w2) == shown_ids(w)
    assert w2.ref_slots() == w.ref_slots() and cell(w2) == cell(w)
    assert cell(w2) == ("waves", "look", "seed · waves")


def test_zoom_and_grid_change_keep_the_cell(qapp, tmp_path):
    fd, gd = flight(tmp_path, 80)
    area = [QSize(640, 320)]
    holder = {}
    s = ReviewSession(fd, gd, local(tmp_path),
                      tiles_for=lambda: grid_for(holder["w"].grid_area_size().width(),
                                                 holder["w"].grid_area_size().height())
                      if "w" in holder else (1, 1))
    w = make_window(s)
    holder["w"] = w
    w.grid_area_size = lambda: area[0]
    w.show()
    w.show_screen()
    area[0] = QSize(1280, 640)
    w.resize(w.width() + 10, w.height() + 10)
    assert w.grid_layout.itemAtPosition(0, 0).widget() is w.ref_cell and len(w._tiles) == 31
    QTest.keyClick(w, Qt.Key_Plus)
    assert w.grid_layout.itemAtPosition(0, 0).widget() is w.ref_cell
    assert cell(w) == ("turtle", "high", "turtle_deep")


def test_undo_key(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    before = shown_ids(w)
    w.stamp(0)
    enter(w)
    assert shown_ids(w) != before
    QTest.keyClick(w, Qt.Key_Z)
    assert shown_ids(w) == before and w.stamps() == {}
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
    enter(w)
    assert rows(fd)[0].zoom == 128
    QTest.keyClick(w, Qt.Key_Equal, Qt.ControlModifier | Qt.ShiftModifier)
    assert s.zoom == 64


# --- loading, resume and the end ---------------------------------------------------------------

def test_missing_frame_tile_is_placeholder_and_decidable(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, with_frames=False)
    w.show_screen()
    assert w._missing == {c.id for c in s.current_screen()}
    assert w._tiles[0].pixmap().toImage().pixelColor(2, 2).red() == 110  # grey placeholder
    w.stamp(0)
    enter(w)
    assert len(rows(fd)) == 1 and len(rows(fd)[0].labels) == 1


def test_unreadable_frame_labelled_differently(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    for p in (tmp_path / "F1" / "images").glob("*.JPG"):
        p.write_bytes(b"not a jpeg")
    w.show_screen()
    assert w._unreadable and w._unreadable == w._missing


def test_enter_ignored_while_a_tile_is_loading(qapp, tmp_path):
    from PySide6.QtGui import QImage
    fd, gd, s, w = build(tmp_path, with_frames=False)
    w.show_screen()
    cid = s.current_screen()[0].id
    w._missing.discard(cid)
    w._pending.add(cid)  # as if its frame were still being decoded
    assert w.loading()
    enter(w)
    QTest.mouseDClick(w._tiles[1], Qt.LeftButton)
    assert rows(fd) == []
    w._on_loaded(cid, QImage(), "missing")  # resolved as not found: decidable
    assert not w.loading()
    enter(w)
    assert len(rows(fd)) == 1


def test_async_load_blocks_keys_until_tiles_arrive(qapp, tmp_path):
    import threading
    import time
    fd, gd = flight(tmp_path)
    s = ReviewSession(fd, gd, local(tmp_path), tiles_for=lambda: (4, 2))
    gate = threading.Event()
    real = s.frame_path
    s.frame_path = lambda c: (gate.wait(5), real(c))[1]  # decoding held until the gate opens
    w = make_window(s, load_async=True)
    try:
        w.show_screen()
        assert w.loading()
        enter(w)
        assert rows(fd) == []
    finally:
        gate.set()
    deadline = time.monotonic() + 5
    while w.loading() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert not w.loading()
    enter(w)
    assert len(rows(fd)) == 1


def test_grid_follows_resize_until_first_screen_is_decided(qapp, tmp_path):
    fd, gd = flight(tmp_path, 80)
    area = [QSize(640, 320)]
    holder = {}
    s = ReviewSession(fd, gd, local(tmp_path),
                      tiles_for=lambda: grid_for(holder["w"].grid_area_size().width(),
                                                 holder["w"].grid_area_size().height())
                      if "w" in holder else (1, 1))
    w = make_window(s)
    holder["w"] = w
    w.grid_area_size = lambda: area[0]
    w.show()
    w.show_screen()
    assert len(s.current_screen()) == 7 and w._grid_cells == (4, 2)
    area[0] = QSize(1280, 640)  # maximised before the first key
    w.resize(w.width() + 10, w.height() + 10)
    assert w._grid_cells == (8, 4) and len(w._screen) == 31
    enter(w)
    assert rows(fd)[0].grid == (8, 4) and len(rows(fd)[0].shown) == 31
    area[0] = QSize(640, 320)  # after the first decision the grid is fixed
    w.resize(w.width() + 10, w.height() + 10)
    assert w._grid_cells == (8, 4) and len(w._screen) == 31


def test_resume_on_too_small_display_blocks_keys(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    enter(w)
    w2 = make_window(ReviewSession(fd, gd, local(tmp_path)))
    w2.grid_area_size = lambda: QSize(300, 200)  # 75 px tiles for a 4x2 grid
    w2.show_screen()
    assert "too small" in w2.message.text() and "4×2" in w2.message.text()
    enter(w2)
    QTest.keyClick(w2, Qt.Key_Z)
    assert len(rows(fd)) == 1


def test_resume_when_display_fits_continues(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    w.stamp(0)  # a mark: the screen stays (ranked by turtle_deep)
    w.select_ref(ref_id(s, "waves"))
    enter(w)
    s2 = ReviewSession(fd, gd, local(tmp_path))
    w2 = make_window(s2)
    w2.grid_area_size = lambda: QSize(800, 400)
    w2.show_screen()
    # resume restores the active reference of the last logged screen
    assert s2.active_ref().id == ref_id(s, "turtle_deep")
    assert cell(w2) == ("turtle", "high", "seed · turtle_deep")
    enter(w2)
    assert len(rows(fd)) == 2


def test_blocked_window_unlocks_after_resize(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    enter(w)
    w2 = make_window(ReviewSession(fd, gd, local(tmp_path)))
    w2.grid_area_size = lambda: QSize(300, 200)
    w2.show()
    w2.show_screen()
    assert w2._blocked
    w2.stamp(0)
    assert w2.stamps() == {}
    w2.grid_area_size = lambda: QSize(800, 400)
    w2.resize(w2.width() + 7, w2.height() + 7)
    assert not w2._blocked and not w2.message.isVisible()
    enter(w2)
    assert len(rows(fd)) == 2


def test_new_session_never_locks_when_narrowed(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    w.grid_area_size = lambda: QSize(200, 100)
    enter(w)
    enter(w)
    assert not w._blocked and len(rows(fd)) == 2


def test_session_runs_to_end_and_shows_summary(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, n=25)
    w.show_screen()
    w.stamp(0)
    for _ in range(10):
        if s.done:
            break
        enter(w)
    assert s.done
    summary = json.loads((fd / "summary.json").read_text())
    assert summary["screens"] == 4 and summary["turtle_groups"] == 1
    assert "4 screens" in w.message.text() and "1 turtle groups" in w.message.text()
    enter(w)  # finished: keys do nothing
    w.stamp(0)
    assert len(rows(fd)) == 4 and w.stamps() == {}


def test_finished_session_on_small_display_shows_summary(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, n=7)
    w.show_screen()
    enter(w)
    assert s.done
    w2 = make_window(ReviewSession(fd, gd, local(tmp_path)))
    w2.grid_area_size = lambda: QSize(100, 100)
    w2.show_screen()
    assert "screens" in w2.message.text() and not w2._blocked


def test_failed_commit_keeps_the_screen_and_says_why(qapp, tmp_path, monkeypatch):
    import symsorter.review.session as sess
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    ids = shown_ids(w)
    w.stamp(0)

    def boom(path, row):
        raise OSError("disk full")
    monkeypatch.setattr(sess, "append_decision", boom)
    assert commit(w) is None
    assert "disk full" in w.message.text() and not w.message.isHidden()
    assert shown_ids(w) == ids and w.stamps() == {ids[0]: "turtle_deep"}


# --- display: hover zoom, box, neighbours ------------------------------------------------------

def test_box_hidden_unless_space_held(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    box = rw.BOX_COLOUR.getRgb()[:3]
    assert not _has_colour(w._tiles[0].pixmap(), box)
    QTest.keyPress(w, Qt.Key_Space)
    assert _has_colour(w._tiles[0].pixmap(), box)
    QTest.keyRelease(w, Qt.Key_Space)
    assert not _has_colour(w._tiles[0].pixmap(), box)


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
    enter(w)  # hover never reaches the log
    assert rows(fd)[0].zoom is None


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


def test_grid_for_and_fits():
    assert grid_for(1300, 700) == (8, 4)
    assert fits((8, 4), 1000, 500) is True
    assert fits((8, 4), 900, 400) is False


# --- opening -----------------------------------------------------------------------------------

def test_stored_invalid_settings_ask_again(qapp, tmp_path, monkeypatch):
    from symsorter.review.session import save_review_local
    save_review_local(tmp_path, LocalSettings([tmp_path / "gone"], "nick"))
    asked = []

    def fake_ask(parent, roots, reviewer=None):
        asked.append((roots, reviewer))
        return [tmp_path], "nick"
    from symsorter.ui import slice_review
    monkeypatch.setattr(slice_review, "_ask_settings", fake_ask)
    local_s, save = rw._settings_for(None, tmp_path)
    assert asked == [([tmp_path / "gone"], "nick")] and save and local_s.survey_roots == [tmp_path]
    save_review_local(tmp_path, local_s)
    asked.clear()
    assert rw._settings_for(None, tmp_path)[1] is False and not asked


def test_dialog_opens_flight_without_class_question(qapp, tmp_path, monkeypatch):
    fd, gd = flight(tmp_path)
    monkeypatch.setattr(rw, "_settings_for", lambda parent, root: (local(tmp_path), False))
    from PySide6.QtWidgets import QInputDialog
    monkeypatch.setattr(QInputDialog, "getItem", lambda *a: pytest.fail("asked for a class"))
    w = rw.open_review_session_dialog(None, fd)
    _MADE.append(w)
    assert w is not None and w.session.golden_root == tmp_path / "golden"
    assert {r.cls for r in w.session.refs} == {"turtle", "waves"}
    assert "turtle groups so far 0" in w.header.text()
    assert rw.open_review_session_dialog(None, fd) is w  # one window per flight
    QThreadPool.globalInstance().waitForDone(5000)
    QCoreApplication.processEvents()
    assert not w.loading()
    enter(w)
    assert (fd / "decisions.jsonl").is_file()


def test_dialog_error_is_not_modal(qapp, tmp_path, monkeypatch):
    fd, gd = flight(tmp_path)
    (fd / "candidates.json").unlink()
    monkeypatch.setattr(rw, "_settings_for", lambda parent, root: (local(tmp_path), False))
    assert rw.open_review_session_dialog(None, fd) is None  # returns: nothing waits on a click
    box = rw._NOTICES[-1]
    assert box.isVisible() and "candidates.json" in box.text()


def test_closed_group_popups_are_freed(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, n=40, groups=grouped())
    w.show_screen()
    for i in range(5):
        pop = w.explode(i % 3)
        assert not pop.isHidden()
        if i % 2:
            QTest.keyClick(pop, Qt.Key_Escape)
        # even rounds: the next explode() closes the open one
    w.explode(1)
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert len(w.findChildren(rw._GroupPopup)) == 1
    w.show_screen()  # a new screen closes the popup too
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert w.findChildren(rw._GroupPopup) == []


# --- group-size badge ---------------------------------------------------------------------------
def _badge_pixels(pm) -> int:
    img = pm.toImage()
    rgb = rw.GROUP_BADGE.getRgb()[:3]
    return sum(img.pixelColor(x, y).getRgb()[:3] == rgb
               for y in range(img.height() // 2, img.height()) for x in range(img.width() // 2))


def test_group_badge_shown_for_multi_member_group(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, n=40, groups=grouped())
    w.show_screen()
    assert all(_badge_pixels(t.pixmap()) > 20 for t in w._tiles[:len(w._screen)])
    # bottom-left only: nothing in the top-right quarter (the X badge corner)
    img = w._tiles[0].pixmap().toImage()
    assert not any(img.pixelColor(x, y).getRgb()[:3] == rw.GROUP_BADGE.getRgb()[:3]
                   for y in range(img.height() // 2) for x in range(img.width() // 2, img.width()))


def test_group_badge_absent_for_singletons(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, n=30, groups=[f"L1#{i}" for i in range(30)])
    w.show_screen()
    assert all(_badge_pixels(t.pixmap()) == 0 for t in w._tiles[:len(w._screen)])


def test_group_badge_stays_while_hovered_and_stamped(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, n=40, groups=grouped())
    w.show_screen()
    w.stamp(0)
    w._hover = 0
    w._render_tile(0)
    assert _badge_pixels(w._tiles[0].pixmap()) > 20


def test_dialog_refuses_a_log_from_before_the_reference_cell(qapp, tmp_path, monkeypatch):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    enter(w)
    old = json.loads((fd / "decisions.jsonl").read_text().splitlines()[0])
    del old["sort"]
    (fd / "decisions.jsonl").write_text(json.dumps(old) + "\n")
    monkeypatch.setattr(rw, "_settings_for", lambda parent, root: (local(tmp_path), False))
    assert rw.open_review_session_dialog(None, fd) is None
    box = rw._NOTICES[-1]
    assert box.isVisible() and "before the reference cell" in box.text()
    assert "move decisions.jsonl aside" in box.text()


def test_one_cell_grid_keeps_its_tile_inside_the_grid(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, grid=(1, 1))
    w.show_screen()
    assert w._grid_cells == (2, 1) and len(w._tiles) == 1
    assert w.grid_layout.itemAtPosition(0, 0).widget() is w.ref_cell
    assert w.grid_layout.itemAtPosition(0, 1).widget() is w._tiles[0]
    assert w.grid_layout.rowCount() == 1


# --- brush (two colours), reject, full coverage, auto-advance -----------------------------------

def _wait_until(qapp, cond, ms=3000):
    import time
    deadline = time.monotonic() + ms / 1000
    while not cond() and time.monotonic() < deadline:
        QTest.qWait(10)
    return cond()


def test_auto_commit_delay_is_one_second():
    assert rw.AUTO_COMMIT_MS == 1000


def test_brush_follows_picks(qapp, tmp_path):
    """A reference pick sets the brush. A later pick does not relabel tiles already stamped."""
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    deep, surface = ref_id(s, "turtle_deep"), ref_id(s, "turtle_surface")
    assert w.brush() == ("turtle_deep", None)
    QTest.keyClick(w, Qt.Key_X)  # no previous yet: a tap changes nothing
    assert w.brush() == ("turtle_deep", None) and s.active_ref().id == deep
    w.select_ref(surface)  # no marks: re-ranked at once
    first = shown_ids(w)
    assert w.brush() == ("turtle_surface", "turtle_deep")
    assert w.ref_cell.brush == ("turtle_surface", "turtle_deep")
    QTest.mouseClick(w._tiles[0], Qt.LeftButton)
    w.select_ref(deep)  # a mark: the screen stays; the reference follows the pick
    assert w.brush() == ("turtle_deep", "turtle_surface")
    assert s.active_ref().id == deep and w._strip().active == deep
    assert shown_ids(w) == first
    assert cell(w) == ("turtle", "high", "turtle_deep") and "stamping turtle_deep" in w.header.text()
    QTest.mouseClick(w._tiles[1], Qt.LeftButton)
    w.select_ref(surface)  # a brush change never relabels stamped tiles
    assert s.active_ref().id == surface
    assert w.stamps() == {first[0]: "turtle_surface", first[1]: "turtle_deep"}
    QTest.mouseClick(w._tiles[1], Qt.LeftButton)  # another label: restamped with the brush
    assert w.stamps()[first[1]] == "turtle_surface"
    QTest.mouseClick(w._tiles[1], Qt.LeftButton)  # the brush's own label: cleared
    assert first[1] not in w.stamps()
    assert shown_ids(w) == first and rows(fd) == []


def test_hold_x_swaps_brush_only(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    surface = ref_id(s, "turtle_surface")
    by_deep = shown_ids(w)
    w.select_ref(surface)  # two animal brushes: current surface, previous deep
    by_surface = shown_ids(w)
    assert by_surface != by_deep
    assert w.brush()[0] == "turtle_surface" and w._brushes().current == "turtle_surface"
    assert w._brushes().previous == "turtle_deep"
    QTest.keyPress(w, Qt.Key_X)
    assert w.brush()[0] == "turtle_deep"
    assert cell(w)[2] == "turtle_deep" and "stamping turtle_deep" in w.header.text()
    assert w._brushes().current == "turtle_surface" and w._brushes().previous == "turtle_deep"
    assert s.active_ref().id == surface and w._strip().active == surface
    assert shown_ids(w) == by_surface
    QTest.keyRelease(w, Qt.Key_X)
    assert w.brush()[0] == "turtle_surface"
    assert cell(w) == ("turtle", "high", "turtle_surface")
    assert s.active_ref().id == surface and shown_ids(w) == by_surface


def test_hold_x_tap_no_change(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    surface = ref_id(s, "turtle_surface")
    w.select_ref(surface)
    order = shown_ids(w)
    QTest.keyClick(w, Qt.Key_X)
    assert w.brush() == ("turtle_surface", "turtle_deep")
    assert s.active_ref().id == surface and shown_ids(w) == order


def test_hold_x_click_stamps_swapped(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    surface = ref_id(s, "turtle_surface")
    w.select_ref(surface)
    ids = shown_ids(w)
    QTest.keyPress(w, Qt.Key_X)
    QTest.mouseClick(w._tiles[0], Qt.LeftButton)
    QTest.keyRelease(w, Qt.Key_X)
    assert w.stamps() == {ids[0]: "turtle_deep"}
    assert w.brush()[0] == "turtle_surface" and s.active_ref().id == surface


def test_hold_x_focus_out_reverts(qapp, tmp_path):
    from PySide6.QtGui import QFocusEvent
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    surface = ref_id(s, "turtle_surface")
    w.select_ref(surface)
    QTest.keyPress(w, Qt.Key_X)
    assert w.brush()[0] == "turtle_deep"
    w.focusOutEvent(QFocusEvent(QEvent.FocusOut))
    assert w.brush()[0] == "turtle_surface"
    QTest.keyRelease(w, Qt.Key_X)  # released elsewhere: nothing further
    assert w.brush()[0] == "turtle_surface" and s.active_ref().id == surface
    QTest.keyPress(w, Qt.Key_X)  # the next press works
    assert w.brush()[0] == "turtle_deep"
    QTest.keyRelease(w, Qt.Key_X)
    assert w.brush()[0] == "turtle_surface"


def test_hold_x_autorepeat_ignored(qapp, tmp_path):
    from PySide6.QtGui import QKeyEvent
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    w.select_ref(ref_id(s, "turtle_surface"))
    QTest.keyPress(w, Qt.Key_X)
    assert w.brush()[0] == "turtle_deep"
    w.keyPressEvent(QKeyEvent(QEvent.KeyPress, Qt.Key_X, Qt.NoModifier, "x", True, 1))
    w.keyReleaseEvent(QKeyEvent(QEvent.KeyRelease, Qt.Key_X, Qt.NoModifier, "x", True, 1))
    assert w.brush()[0] == "turtle_deep"  # auto-repeat does not swap back or let go
    QTest.keyRelease(w, Qt.Key_X)
    assert w.brush()[0] == "turtle_surface"


def test_hold_x_and_c_reject_wins(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    surface = ref_id(s, "turtle_surface")
    w.select_ref(surface)
    ids = shown_ids(w)
    order = list(ids)
    QTest.keyPress(w, Qt.Key_C)
    QTest.keyPress(w, Qt.Key_X)
    assert w.brush()[0] == rw.REJECT
    assert s.active_ref().id == surface and shown_ids(w) == order
    QTest.mouseClick(w._tiles[0], Qt.LeftButton)
    assert w.rejects() == {ids[0]} and w.stamps() == {}
    QTest.keyRelease(w, Qt.Key_C)  # X still down: the other animal
    assert w.brush()[0] == "turtle_deep" and s.active_ref().id == surface
    QTest.keyRelease(w, Qt.Key_X)
    assert w.brush()[0] == "turtle_surface" and shown_ids(w) == order


def test_hold_c_marks_reject_and_never_moves_the_sort(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    ids = shown_ids(w)
    QTest.keyPress(w, Qt.Key_C)
    assert w.brush() == (rw.REJECT, "turtle_deep")
    assert w.ref_cell.brush == ("reject", "turtle_deep") and cell(w)[2] == "reject"
    QTest.mouseClick(w._tiles[0], Qt.LeftButton)
    QTest.keyRelease(w, Qt.Key_C)
    assert w.brush() == ("turtle_deep", None) and cell(w)[2] == "turtle_deep"
    QTest.mouseClick(w._tiles[1], Qt.LeftButton)
    assert w.rejects() == {ids[0]} and w.stamps() == {ids[1]: "turtle_deep"}
    assert s.active_ref().id == ref_id(s, "turtle_deep") and shown_ids(w) == ids


def test_c_is_let_go_when_the_window_loses_focus(qapp, tmp_path):
    from PySide6.QtCore import QEvent
    from PySide6.QtGui import QFocusEvent
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    QTest.keyPress(w, Qt.Key_C)
    w._click(0, False)  # a drag in progress ends too
    w.focusOutEvent(QFocusEvent(QEvent.FocusOut))
    assert w.brush()[0] == "turtle_deep" and not w._dragging


def test_r_does_nothing_now(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    QTest.keyClick(w, Qt.Key_R)
    assert w.brush() == ("turtle_deep", None)


def test_c_click_marks_reject_and_reject_marks_are_distinct(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    ids = shown_ids(w)
    plain = w._tiles[0].pixmap()
    QTest.keyPress(w, Qt.Key_C)
    QTest.mouseClick(w._tiles[0], Qt.LeftButton)
    assert w.rejects() == {ids[0]} and w.stamps() == {}
    red = rw.X_BADGE.getRgb()[:3]
    assert _has_colour(w._tiles[0].pixmap(), red) and not _has_colour(plain, red)
    assert "#dc1e1e" in w._tiles[0].styleSheet()  # red frame
    QTest.keyRelease(w, Qt.Key_C)
    QTest.mouseClick(w._tiles[0], Qt.LeftButton)  # reject -> stamp
    assert w.rejects() == set() and w.stamps() == {ids[0]: "turtle_deep"}
    QTest.keyPress(w, Qt.Key_C)
    QTest.mouseClick(w._tiles[0], Qt.LeftButton)  # stamp -> reject
    QTest.mouseClick(w._tiles[1], Qt.LeftButton, Qt.ShiftModifier)  # range in reject
    assert w.rejects() == {ids[0], ids[1]}
    QTest.mouseClick(w._tiles[1], Qt.LeftButton)  # reject again on a rejected tile: cleared
    assert w.rejects() == {ids[0]}
    QTest.keyRelease(w, Qt.Key_C)
    w.toggle_unsure(0)  # U and reject never sit on one tile
    assert w.rejects() == set() and w.unsure_ids() == {ids[0]}
    QTest.keyPress(w, Qt.Key_C)
    QTest.mouseClick(w._tiles[0], Qt.LeftButton)
    QTest.keyRelease(w, Qt.Key_C)
    assert w.rejects() == {ids[0]} and w.unsure_ids() == set()
    QTest.keyClick(w, Qt.Key_Delete)
    assert w.rejects() == set() and w.stamps() == {}


def test_mixed_labels_on_one_screen_commit_with_seeds_and_carried(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, n=40, groups=grouped())
    w.show_screen()
    ids = shown_ids(w)
    w.stamp(0)  # turtle_deep
    w.select_ref(ref_id(s, "turtle_surface"))  # a mark: the screen stays
    w.stamp(1)
    w.select_ref(ref_id(s, "turtle_deep"))  # back to turtle_deep
    w.stamp(2)
    QTest.keyPress(w, Qt.Key_C)
    QTest.keyClick(w, Qt.Key_A)  # the rest reject: covered, auto-commit armed
    QTest.keyRelease(w, Qt.Key_C)
    assert w.rejects() == set(ids[3:]) and w._auto_timer.isActive()
    QTest.keyClick(w, Qt.Key_Return)  # Enter before the delay commits at once
    assert not w._auto_timer.isActive()
    [row] = rows(fd)
    assert row.labels == {ids[0]: "turtle_deep", ids[1]: "turtle_surface",
                          ids[2]: "turtle_deep"}
    assert set(row.seeds_added) == {"turtle_deep", "turtle_surface"}
    assert row.seeds_added["turtle_surface"] == ids[1]
    assert row.seeds_added["turtle_deep"] in (ids[0], ids[2])
    for k, fate in ((0, "turtle_deep"), (1, "turtle_surface"), (2, "turtle_deep"),
                    (3, "rejected"), (6, "rejected")):
        rest = [m.id for m in s.members(ids[k]) if m.id != ids[k]]
        assert rest and all(row.carried[m] == fate for m in rest)
    assert row.active_ref == ref_id(s, "turtle_deep")  # ranked before the pick


def test_reject_mark_is_logged_as_an_unstamped_tile(qapp, tmp_path):
    rowsets = []
    for sub, use_reject in (("a", False), ("b", True)):
        root = tmp_path / sub
        root.mkdir()
        fd, gd, s, w = build(root, n=40, groups=grouped())
        w.show_screen()
        ids = shown_ids(w)
        w.stamp(0)
        w.explode(4).toggle_reject(next(m for m in s.members(ids[4]) if m != ids[4]))
        w._close_popup()
        if use_reject:
            QTest.keyPress(w, Qt.Key_C)
            QTest.keyClick(w, Qt.Key_A)
            QTest.keyRelease(w, Qt.Key_C)
            QTest.keyClick(w, Qt.Key_Return)
        else:
            w.session.commit(w.stamps(), [], sorted(w.single_rejects()))  # unstamped, no rule
            w.show_screen()
        [row] = rows(fd)
        rowsets.append((row.labels, row.unsure, row.single_rejects, row.carried, row.seeds_added,
                        row.shown))
    assert rowsets[0] == rowsets[1]


def test_enter_blocked_until_every_tile_is_covered(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    w.stamp(0)
    w.toggle_unsure(1)
    QTest.keyClick(w, Qt.Key_Return)
    assert rows(fd) == [] and w.commit() is None
    assert w.message.text() == "5 tiles not marked" and not w.message.isHidden()
    assert w._flash == {2, 3, 4, 5, 6} and w._flash_timer.isActive()
    assert w._flash_timer.interval() == rw.FLASH_MS == 600
    assert "#ff3030" in w._tiles[2].styleSheet() and "#ff3030" not in w._tiles[0].styleSheet()
    w._end_flash()
    assert w._flash == set() and "#ff3030" not in w._tiles[2].styleSheet()
    # double-click obeys the rule too
    QTest.mouseClick(w._tiles[3], Qt.LeftButton)
    QTest.mouseDClick(w._tiles[3], Qt.LeftButton)
    assert rows(fd) == [] and w.message.text() == "5 tiles not marked"
    # a ✕ on a group popup does not cover a tile by itself
    w.explode(2).toggle_reject(shown_ids(w)[2])
    w._close_popup()
    assert 2 in w.uncovered()


def test_auto_commit_waits_restarts_and_cancels(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    ids = shown_ids(w)
    for i in range(len(ids) - 1):
        w.stamp(i)
    assert not w._auto_timer.isActive()
    w.stamp(len(ids) - 1)  # the last tile covered: armed
    assert w._auto_timer.isActive() and w._auto_timer.interval() == rw.AUTO_COMMIT_MS
    assert w._auto_timer.isSingleShot()
    QTest.keyPress(w, Qt.Key_C)
    w.stamp(0)  # still covered (now reject): restarted
    assert w._auto_timer.isActive() and w._auto_timer.remainingTime() > rw.AUTO_COMMIT_MS - 200
    w.stamp(0)  # cleared: not covered, cancelled
    assert not w._auto_timer.isActive()
    QTest.qWait(50)
    assert rows(fd) == []
    w.stamp(0)
    assert w._auto_timer.isActive()
    QTest.keyClick(w, Qt.Key_Delete)
    assert not w._auto_timer.isActive()
    w.show_screen()
    assert not w._auto_timer.isActive()


def test_auto_commit_fires_and_z_undoes_it(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(rw, "AUTO_COMMIT_MS", 30)
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    first = shown_ids(w)
    w.stamp(0)
    QTest.keyPress(w, Qt.Key_C)
    QTest.keyClick(w, Qt.Key_A)  # fills with reject and commits after the delay
    QTest.keyRelease(w, Qt.Key_C)
    assert _wait_until(qapp, lambda: len(rows(fd)) == 1)
    assert rows(fd)[0].labels == {first[0]: "turtle_deep"}
    assert shown_ids(w) != first and w.stamps() == {} and w.rejects() == set()
    assert w.brush() == ("turtle_deep", None)  # C let go: back to the animal
    QTest.keyClick(w, Qt.Key_Z)
    assert shown_ids(w) == first and rows(fd)[-1].undo == 1
    assert w.brush() == ("turtle_deep", None)  # Z: the screen's reference
    QTest.qWait(100)
    assert len(rows(fd)) == 2  # nothing committed again after the undo
    QTest.keyClick(w, Qt.Key_A)  # fill with turtle_deep
    assert _wait_until(qapp, lambda: len(rows(fd)) == 3)
    assert rows(fd)[-1].labels == {c: "turtle_deep" for c in first}


def test_auto_commit_waits_for_loading_tiles(qapp, tmp_path, monkeypatch):
    from PySide6.QtGui import QImage
    monkeypatch.setattr(rw, "AUTO_COMMIT_MS", 20)
    fd, gd, s, w = build(tmp_path, with_frames=False)
    w.show_screen()
    cid = shown_ids(w)[0]
    w._missing.discard(cid)
    w._pending.add(cid)
    QTest.keyClick(w, Qt.Key_A)
    QTest.qWait(100)
    assert rows(fd) == [] and w._auto_timer.isActive()  # tried, waits for the tile
    w._on_loaded(cid, QImage(), "missing")
    assert _wait_until(qapp, lambda: len(rows(fd)) == 1)


def test_resume_after_mixed_and_reject_screens_matches_live(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path, n=40, groups=grouped())
    w.show_screen()
    w.stamp(0)
    w.select_ref(ref_id(s, "turtle_surface"))
    w.stamp(1)
    QTest.keyPress(w, Qt.Key_C)
    QTest.keyClick(w, Qt.Key_A)
    QTest.keyRelease(w, Qt.Key_C)
    QTest.keyClick(w, Qt.Key_Return)
    w.stamp(0)  # turtle_surface (X here would clear a seed live but not on resume: known)
    QTest.keyPress(w, Qt.Key_C)
    QTest.keyClick(w, Qt.Key_A)
    QTest.keyRelease(w, Qt.Key_C)
    QTest.keyClick(w, Qt.Key_Return)
    s2 = ReviewSession(fd, gd, local(tmp_path))
    w2 = make_window(s2)
    w2.grid_area_size = lambda: QSize(800, 400)
    w2.show_screen()
    assert shown_ids(w2) == shown_ids(w) and w2.ref_slots() == w.ref_slots()
    assert w2.brush() == (s2.active_ref().label, None)  # brush is not logged
    QTest.keyClick(w2, Qt.Key_Z)
    QTest.keyClick(w, Qt.Key_Z)
    assert shown_ids(w2) == shown_ids(w) and w2.ref_slots() == w.ref_slots()


def test_auto_commit_waits_while_a_popup_is_open(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(rw, "AUTO_COMMIT_MS", 20)
    fd, gd, s, w = build(tmp_path, n=40, groups=grouped())
    w.show_screen()
    QTest.keyClick(w, Qt.Key_A)
    pop = w.explode(0)  # looking at a group: the screen waits
    QTest.qWait(100)
    assert rows(fd) == [] and w._auto_timer.isActive()
    pop.close()
    assert _wait_until(qapp, lambda: len(rows(fd)) == 1)


# --- the reject class: hunting rejects ----------------------------------------------------------

def build_rej(tmp_path, n=30, grid=(4, 2)):
    """build() plus golden/reject/v1 (two reject references)."""
    fd, gd = flight(tmp_path, n)
    make_lib(tmp_path, "reject", "v1", [{}, {}], score_range=None, encoder=ENC, seed=7,
             lib_extra={"sort": "look"})
    s = ReviewSession(fd, gd, local(tmp_path), tiles_for=lambda: grid)
    return fd, gd, s, make_window(s)


def rej_ref(s):
    return next(r.id for r in s.refs if r.cls == "reject")


def test_reject_reference_gives_reject_brush_and_reranks(qapp, tmp_path):
    fd, gd, s, w = build_rej(tmp_path)
    w.show_screen()
    by_turtle = shown_ids(w)
    w.select_ref(rej_ref(s))  # unmarked screen: re-ranked at once by the reject reference
    assert s.active_ref().id == rej_ref(s) and shown_ids(w) != by_turtle
    assert w.brush() == (rw.REJECT, "turtle_deep")
    assert cell(w)[0] == "reject" and cell(w)[2] == "reject"
    ids = shown_ids(w)
    QTest.mouseClick(w._tiles[0], Qt.LeftButton)
    assert w.rejects() == {ids[0]} and w.stamps() == {}


def test_c_a_keeps_sort_and_next_screen_stays_on_turtle(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(rw, "AUTO_COMMIT_MS", 30)
    fd, gd, s, w = build_rej(tmp_path)
    w.show_screen()
    turtle = s.active_ref().id
    w.stamp(0)
    QTest.keyPress(w, Qt.Key_C)
    assert s.active_ref().id == turtle
    QTest.keyClick(w, Qt.Key_A)
    QTest.keyRelease(w, Qt.Key_C)
    assert _wait_until(qapp, lambda: len(rows(fd)) == 1)
    assert rows(fd)[0].active_ref == turtle and s.active_ref().id == turtle
    assert "reject" in rows(fd)[0].seeds_added and "reject" not in rows(fd)[0].labels.values()


def test_hold_x_while_hunting(qapp, tmp_path):
    fd, gd, s, w = build_rej(tmp_path)
    w.show_screen()
    w.select_ref(ref_id(s, "turtle_surface"))
    w.select_ref(rej_ref(s))  # hunting rejects: the animal pair is kept
    assert w.brush() == (rw.REJECT, "turtle_surface")
    assert w._brushes().previous == "turtle_deep"
    hunt = shown_ids(w)
    active = s.active_ref().id
    QTest.keyPress(w, Qt.Key_X)
    QTest.mouseClick(w._tiles[0], Qt.LeftButton)
    assert w.stamps() == {hunt[0]: w._brushes().previous}
    assert w.rejects() == set()
    assert s.active_ref().id == active and shown_ids(w) == hunt
    QTest.keyRelease(w, Qt.Key_X)
    assert w.brush()[0] == rw.REJECT and s.active_ref().id == active
    QTest.mouseClick(w._tiles[1], Qt.LeftButton)
    assert w.rejects() == {hunt[1]} and w.stamps() == {hunt[0]: "turtle_deep"}


def test_resume_with_reject_reference_active_opens_reject_brush(qapp, tmp_path):
    fd, gd, s, w = build_rej(tmp_path)
    w.show_screen()
    w.select_ref(rej_ref(s))
    QTest.keyClick(w, Qt.Key_A)
    enter(w)
    assert "reject" in rows(fd)[-1].seeds_added
    s2 = ReviewSession(fd, gd, local(tmp_path), tiles_for=lambda: (4, 2))
    w2 = make_window(s2)
    w2.show_screen()
    assert s2.active_ref().id == rej_ref(s2) and w2.brush()[0] == rw.REJECT
    assert shown_ids(w2) == shown_ids(w)


def test_reject_seed_is_captioned_as_a_seed(qapp, tmp_path):
    fd, gd, s, w = build_rej(tmp_path)
    w.show_screen()
    w.select_ref(rej_ref(s))
    QTest.keyClick(w, Qt.Key_A)
    enter(w)
    assert "reject" in rows(fd)[-1].seeds_added
    assert cell(w) == ("reject", "look", "seed · reject")


# --- drag to paint; how each tile was decided ---------------------------------------------------

def test_drag_with_c_paints_unmarked_tiles_reject_and_skips_marked(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    ids = shown_ids(w)
    w.stamp(1)  # a turtle the sweep must not touch
    w.toggle_unsure(3)
    QTest.keyPress(w, Qt.Key_C)
    w._click(0, False)
    for i in (1, 2, 2, 3, 4):  # crossing tile 2 twice changes nothing more
        w.drag_over(i)
    w.end_drag()
    QTest.keyRelease(w, Qt.Key_C)
    assert w.rejects() == {ids[0], ids[2], ids[4]}
    assert w.stamps() == {ids[1]: "turtle_deep"} and w.unsure_ids() == {ids[3]}


def test_plain_drag_paints_the_animal(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    ids = shown_ids(w)
    w._click(2, False)
    w.drag_over(3)
    w.drag_over(4)
    w.end_drag()
    assert w.stamps() == {ids[k]: "turtle_deep" for k in (2, 3, 4)}


def test_drag_from_a_tile_that_was_cleared_paints_nothing(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    w.stamp(0)
    w._click(0, False)  # clears tile 0: the press was an unmark, so the drag is too
    w.drag_over(1)
    w.end_drag()
    assert w.stamps() == {} and w.rejects() == set()


def test_tile_at_maps_a_screen_point_to_its_tile(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show()
    w.show_screen()
    qapp.processEvents()
    t = w._tiles[2]
    assert w._tile_at(t.mapToGlobal(t.rect().center())) == 2
    assert w._tile_at(w.ref_cell.mapToGlobal(w.ref_cell.rect().center())) is None


def test_auto_commit_waits_until_the_drag_ends(qapp, tmp_path, monkeypatch):
    monkeypatch.setattr(rw, "AUTO_COMMIT_MS", 20)
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    n = len(shown_ids(w))
    QTest.keyPress(w, Qt.Key_C)
    w._click(0, False)
    for i in range(1, n):
        w.drag_over(i)
    QTest.qWait(80)
    assert rows(fd) == []  # every tile marked, but the mouse is still down
    w.end_drag()
    QTest.keyRelease(w, Qt.Key_C)
    assert _wait_until(qapp, lambda: len(rows(fd)) == 1)


def test_how_each_tile_was_decided_is_logged(qapp, tmp_path):
    fd, gd, s, w = build(tmp_path)
    w.show_screen()
    ids = shown_ids(w)
    w._click(0, False)
    w._click(2, True)  # Shift: range 0..2, tiles 1 and 2 by range
    w._click(3, False)
    w.drag_over(4)
    w.end_drag()
    w._hover = 5
    QTest.keyClick(w, Qt.Key_U)
    QTest.keyPress(w, Qt.Key_C)
    QTest.keyClick(w, Qt.Key_A)
    QTest.keyRelease(w, Qt.Key_C)
    enter(w)
    how = rows(fd)[-1].how
    assert how[ids[0]] == "click" and how[ids[1]] == how[ids[2]] == "range"
    assert how[ids[3]] == "click" and how[ids[4]] == "drag" and how[ids[5]] == "key"
    assert all(how[i] == "fill" for i in ids[6:]) and set(how) == set(ids)


def test_real_mouse_drag_events_paint_across_tiles(qapp, tmp_path):
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QMouseEvent
    fd, gd, s, w = build(tmp_path)
    w.show()
    w.show_screen()
    qapp.processEvents()
    ids = shown_ids(w)
    t0, t1 = w._tiles[0], w._tiles[1]

    def ev(kind, tile_from, target, buttons):
        g = QPointF(target.mapToGlobal(target.rect().center()))
        loc = QPointF(tile_from.mapFromGlobal(g.toPoint()))
        return QMouseEvent(kind, loc, g, Qt.LeftButton, buttons, Qt.NoModifier)

    qapp.sendEvent(t0, ev(QEvent.MouseButtonPress, t0, t0, Qt.LeftButton))
    qapp.sendEvent(t0, ev(QEvent.MouseMove, t0, t1, Qt.LeftButton))
    qapp.sendEvent(t0, ev(QEvent.MouseButtonRelease, t0, t1, Qt.NoButton))
    assert w.stamps() == {ids[0]: "turtle_deep", ids[1]: "turtle_deep"}
    assert not w._dragging
