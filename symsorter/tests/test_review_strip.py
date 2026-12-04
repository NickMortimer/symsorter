from collections import namedtuple

from symsorter.review.strip import Slot, StripState

R = namedtuple("R", "id cls label")
H = namedtuple("H", "active_ref seeds_added")

REFS = [R("t:a1", "turtle", "turtle_deep"), R("t:b1", "turtle", "turtle_surface"),
        R("t:a2", "turtle", "turtle_deep"), R("w:1", "waves", "waves"), R("w:2", "waves", "waves")]


def test_one_slot_per_class_turtle_first_with_current_reference():
    s = StripState(REFS)
    assert s.slots() == [Slot("turtle", "t:a1", None, "turtle_deep", True),
                         Slot("waves", "w:1", None, "waves", False)]
    assert s.active == "t:a1"


def test_click_inactive_slot_activates_without_cycling():
    s = StripState(REFS)
    assert s.click("waves") == "w:1"
    assert [(x.ref_id, x.active) for x in s.slots()] == [("t:a1", False), ("w:1", True)]
    assert s.click("turtle") == "t:a1"


def test_click_active_slot_cycles_in_manifest_order_and_wraps():
    s = StripState(REFS)
    assert [s.click("turtle") for _ in range(3)] == ["t:b1", "t:a2", "t:a1"]
    assert s.slots()[0] == Slot("turtle", "t:a1", None, "turtle_deep", True)


def test_seed_sits_in_its_class_slot_until_its_active_slot_is_clicked():
    s = StripState(REFS)
    s.click("waves")
    s.seeded({"turtle_deep": "c7", "waves": "c9"})
    assert s.slots() == [Slot("turtle", "t:a1", "c7", "seed · turtle_deep", False),
                         Slot("waves", "w:1", "c9", "seed · waves", True)]
    assert s.click("turtle") == "t:a1"  # inactive: becomes active, no cycling, seed stays
    assert s.slots()[0] == Slot("turtle", "t:a1", "c7", "seed · turtle_deep", True)
    assert s.click("turtle") == "t:b1"  # active: next reference, the seed goes
    assert s.slots()[0] == Slot("turtle", "t:b1", None, "turtle_surface", True)
    assert s.slots()[1].seed == "c9"  # another class keeps its seed


def test_seed_caption_names_the_label_that_will_be_stamped():
    s = StripState(REFS)
    s.seeded({"turtle_surface": "c1"})  # active reference is turtle_deep
    assert s.slots()[0] == Slot("turtle", "t:a1", "c1", "seed · turtle_deep", True)


def test_two_labels_of_one_class_seed_the_current_reference_label():
    s = StripState(REFS)
    s.seeded({"turtle_surface": "c1", "turtle_deep": "c2"})
    assert s.slots()[0].seed == "c2"


def test_select_keeps_seed_unless_class_reference_changes():
    s = StripState(REFS)
    s.seeded({"turtle_deep": "c7"})
    s.select("w:1")
    s.select("t:a1")  # back to the class's current reference: the seed stays
    assert s.slots()[0].seed == "c7"
    s.select("t:a2")
    assert s.slots()[0] == Slot("turtle", "t:a2", None, "turtle_deep", True)


def test_snapshot_restore():
    s = StripState(REFS)
    snap = s.snapshot()
    s.click("turtle")
    s.seeded({"turtle_surface": "c1"})
    s.restore(snap)
    assert s.slots() == StripState(REFS).slots()


def test_from_history_matches_live():
    live = StripState(REFS)
    live.click("waves")
    live.seeded({"waves": "c1", "turtle_deep": "c2"})  # screen 1, ranked by w:1
    live.seeded({})                                    # screen 2, w:1 again
    live.click("turtle")                               # inactive: seed kept
    live.click("waves")                                # inactive: seed kept
    live.click("waves")                                # active: clears the waves seed, w:2
    live.seeded({"waves": "c3"})                       # screen 3, ranked by w:2
    hist = [H("w:1", {"waves": "c1", "turtle_deep": "c2"}), H("w:1", {}), H("w:2", {"waves": "c3"})]
    assert StripState.from_history(REFS, hist, "w:2").slots() == live.slots()


def test_from_history_seeds_land_after_a_reference_change_made_with_marks():
    live = StripState(REFS)          # screen 1 ranked by t:a1; a tile is stamped
    live.click("turtle")             # -> t:b1 with marks on: screen 1 stays
    live.seeded({"turtle_surface": "y"})  # Enter: screen 1 seeds y
    live.seeded({})                  # screen 2, ranked by t:b1: Enter
    assert live.slots()[0] == Slot("turtle", "t:b1", "y", "seed · turtle_surface", True)
    hist = [H("t:a1", {"turtle_surface": "y"}), H("t:b1", {})]
    assert StripState.from_history(REFS, hist, "t:b1").slots() == live.slots()
    # the last row's seeds land after the final active reference too
    assert StripState.from_history(REFS, hist[:1], "t:b1").slots() == live.slots()
