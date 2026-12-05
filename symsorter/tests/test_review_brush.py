import pytest

from symsorter.review.brush import REJECT, Brush, brush_name, uncovered


def test_brush_starts_at_label_without_previous():
    b = Brush("turtle_deep", "d")
    assert (b.current, b.previous) == ("turtle_deep", None)
    assert (b.current_ref, b.previous_ref) == ("d", None)


def test_pick_moves_old_brush_to_previous_only_when_different():
    b = Brush("turtle_deep", "d")
    b.pick("turtle_deep", "d")
    assert (b.current, b.previous) == ("turtle_deep", None)
    b.pick("turtle_surface", "s")
    assert (b.current, b.previous) == ("turtle_surface", "turtle_deep")
    b.pick("waves", "w")
    assert (b.current, b.previous) == ("waves", "turtle_surface")
    assert (b.current_ref, b.previous_ref) == ("w", "s")


def test_pick_same_label_other_ref_moves_to_previous():
    b = Brush("turtle_deep", "d1")
    b.pick("turtle_deep", "d2")
    assert (b.current, b.previous) == ("turtle_deep", "turtle_deep")
    assert (b.current_ref, b.previous_ref) == ("d2", "d1")


def test_swap_without_previous_does_nothing_then_toggles():
    b = Brush("turtle_deep", "d")
    b.swap()
    assert (b.current, b.previous) == ("turtle_deep", None)
    b.pick("waves", "w")
    b.swap()
    assert (b.current, b.previous) == ("turtle_deep", "waves")
    b.swap()
    assert (b.current, b.previous) == ("waves", "turtle_deep")


def test_swap_swaps_refs_too():
    b = Brush("turtle_deep", "d")
    b.pick(REJECT, "r")
    b.swap()
    assert (b.current_ref, b.previous_ref) == ("d", "r")
    b.swap()
    assert (b.current, b.current_ref) == (REJECT, "r")


def test_reject_is_a_colour_x_toggles_against():
    b = Brush("turtle_surface", "s")
    b.reject("s")  # R keeps the active reference: no re-rank
    assert (b.current, b.previous) == (REJECT, "turtle_surface")
    assert (b.current_ref, b.previous_ref) == ("s", "s")
    b.swap()
    assert (b.current, b.previous) == ("turtle_surface", REJECT)
    b.reject("s")
    b.reject("s")  # already reject with that reference: previous kept
    assert (b.current, b.previous) == (REJECT, "turtle_surface")


def test_brush_names():
    assert brush_name(REJECT) == "reject"
    assert brush_name("turtle_deep") == "turtle_deep"
    assert brush_name(None) is None


def test_uncovered_counts_stamps_rejects_and_unsure_as_covered():
    shown = ["a", "b", "c", "d"]
    assert uncovered(shown, {}, set()) == [0, 1, 2, 3]
    assert uncovered(shown, {"a": "turtle_deep", "c": REJECT}, {"d"}) == [1]
    assert uncovered(shown, {"a": "x", "b": REJECT, "c": "y"}, {"d"}) == []
    assert uncovered([], {}, set()) == []


def test_brush_needs_a_label():
    with pytest.raises(ValueError):
        Brush(None, "d")
