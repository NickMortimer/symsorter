import pytest

from symsorter.review.brush import REJECT, Brush, brush_name, uncovered


def test_brush_starts_at_label_without_previous():
    b = Brush("turtle_deep")
    assert (b.current, b.previous) == ("turtle_deep", None)


def test_pick_moves_old_brush_to_previous_only_when_different():
    b = Brush("turtle_deep")
    b.pick("turtle_deep")
    assert (b.current, b.previous) == ("turtle_deep", None)
    b.pick("turtle_surface")
    assert (b.current, b.previous) == ("turtle_surface", "turtle_deep")
    b.pick("waves")
    assert (b.current, b.previous) == ("waves", "turtle_surface")


def test_swap_without_previous_does_nothing_then_toggles():
    b = Brush("turtle_deep")
    b.swap()
    assert (b.current, b.previous) == ("turtle_deep", None)
    b.pick("waves")
    b.swap()
    assert (b.current, b.previous) == ("turtle_deep", "waves")
    b.swap()
    assert (b.current, b.previous) == ("waves", "turtle_deep")


def test_reject_is_a_colour_x_toggles_against():
    b = Brush("turtle_surface")
    b.reject()
    assert (b.current, b.previous) == (REJECT, "turtle_surface")
    b.swap()
    assert (b.current, b.previous) == ("turtle_surface", REJECT)
    b.reject()
    b.reject()  # already reject: previous kept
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
        Brush(None)
