from collections import namedtuple

import pytest

from symsorter.review.strip import Slot, StripState

R = namedtuple("R", "id cls label sort", defaults=("high",))
H = namedtuple("H", "active_ref seeds_added sort", defaults=(None,))

REFS = [R("t:a1", "turtle", "turtle_deep"), R("t:b1", "turtle", "turtle_surface"),
        R("t:a2", "turtle", "turtle_deep"), R("w:1", "waves", "waves", "look"),
        R("w:2", "waves", "waves", "look")]


def test_one_row_per_class_turtle_first_with_current_reference_and_sort():
    s = StripState(REFS)
    assert s.slots() == [Slot("turtle", "t:a1", None, "turtle_deep", True, "high"),
                         Slot("waves", "w:1", None, "waves", False, "look")]
    assert s.active == "t:a1" and s.cell() == s.slots()[0]
    assert s.refs_of("turtle") == ["t:a1", "t:b1", "t:a2"] and s.refs_of("waves") == ["w:1", "w:2"]


def test_select_picks_any_reference_directly():
    s = StripState(REFS)
    s.select("t:a2")
    assert s.cell() == Slot("turtle", "t:a2", None, "turtle_deep", True, "high")
    s.select("w:2")
    assert [(x.ref_id, x.active) for x in s.slots()] == [("t:a2", False), ("w:2", True)]
    with pytest.raises(ValueError):
        s.select("nope")


def test_seed_stays_when_class_is_activated_at_its_reference_and_goes_on_change():
    s = StripState(REFS)
    s.select("w:1")
    s.seeded({"turtle_deep": "c7", "waves": "c9"})
    assert s.slots() == [Slot("turtle", "t:a1", "c7", "seed · turtle_deep", False, "high"),
                         Slot("waves", "w:1", "c9", "seed · waves", True, "look")]
    s.select(s.current("turtle"))  # the popup's seed thumb: activate, seed kept
    assert s.cell() == Slot("turtle", "t:a1", "c7", "seed · turtle_deep", True, "high")
    s.select("t:b1")  # another golden reference of the class: its seed goes
    assert s.cell() == Slot("turtle", "t:b1", None, "turtle_surface", True, "high")
    assert s.slots()[1].seed == "c9"  # another class keeps its seed


def test_seed_caption_names_the_label_that_will_be_stamped():
    s = StripState(REFS)
    s.seeded({"turtle_surface": "c1"})  # active reference is turtle_deep
    assert s.cell() == Slot("turtle", "t:a1", "c1", "seed · turtle_deep", True, "high")


def test_two_labels_of_one_class_seed_the_current_reference_label():
    s = StripState(REFS)
    s.seeded({"turtle_surface": "c1", "turtle_deep": "c2"})
    assert s.slots()[0].seed == "c2"


def test_set_sort_is_per_class_and_keeps_reference_and_seed():
    s = StripState(REFS)
    s.seeded({"turtle_deep": "c7"})
    s.set_sort("turtle", "low")
    assert s.cell() == Slot("turtle", "t:a1", "c7", "seed · turtle_deep", True, "low")
    assert s.sort("waves") == "look" and s.sorts() == {"turtle": "low", "waves": "look"}
    s.select("t:b1")
    assert s.cell().sort == "low"  # every reference of the class
    with pytest.raises(ValueError):
        s.set_sort("turtle", "sideways")
    with pytest.raises(ValueError):
        s.set_sort("nope", "high")


def test_snapshot_restore():
    s = StripState(REFS)
    snap = s.snapshot()
    s.select("t:b1")
    s.set_sort("waves", "high")
    s.seeded({"turtle_surface": "c1"})
    s.restore(snap)
    assert s.slots() == StripState(REFS).slots()


def test_from_history_matches_live():
    live = StripState(REFS)
    live.select("w:1")
    live.seeded({"waves": "c1", "turtle_deep": "c2"})  # screen 1, ranked by w:1
    live.seeded({})                                    # screen 2, w:1 again
    live.select("t:a1")                                # at its reference: seed kept
    live.select("w:1")
    live.select("w:2")                                 # another reference: waves seed goes
    live.set_sort("waves", "high")
    live.seeded({"waves": "c3"})                       # screen 3, ranked by w:2, high
    hist = [H("w:1", {"waves": "c1", "turtle_deep": "c2"}, "look"), H("w:1", {}, "look"),
            H("w:2", {"waves": "c3"}, "high")]
    assert StripState.from_history(REFS, hist, "w:2").slots() == live.slots()


def test_from_history_seeds_land_after_a_reference_change_made_with_marks():
    live = StripState(REFS)          # screen 1 ranked by t:a1; a tile is stamped
    live.select("t:b1")              # with marks on: screen 1 stays
    live.seeded({"turtle_surface": "y"})  # Enter: screen 1 seeds y
    live.seeded({})                  # screen 2, ranked by t:b1: Enter
    assert live.cell() == Slot("turtle", "t:b1", "y", "seed · turtle_surface", True, "high")
    hist = [H("t:a1", {"turtle_surface": "y"}), H("t:b1", {})]
    assert StripState.from_history(REFS, hist, "t:b1").slots() == live.slots()
    # the last row's seeds land after the final active reference too
    assert StripState.from_history(REFS, hist[:1], "t:b1").slots() == live.slots()


def test_from_history_sort_of_rows_and_of_the_screen_on_view():
    hist = [H("t:a1", {}, "low"), H("w:1", {}, "high"), H("t:a1", {})]  # an old row: no sort
    s = StripState.from_history(REFS, hist, "t:a1")
    assert s.sorts() == {"turtle": "low", "waves": "high"}
    # after an undo the screen on view is ranked by the sort it was shown with
    s = StripState.from_history(REFS, hist[:1], "w:1", active_sort="low")
    assert s.sorts() == {"turtle": "low", "waves": "low"}
