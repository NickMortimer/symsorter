from symsorter.marks import schema
from symsorter.marks.matching import join_target, same_spot
from symsorter.marks.state import current_entries


def _entry(entry_id, shape, points, image="img1"):
    row = schema.make_row(
        survey="s", image=image, shape=shape, points=points, label="turtle",
        certainty="original", by="t", source_kind="k", source_ref=entry_id,
        time="2026-01-01T00:00:00Z", entry_id=entry_id)
    return current_entries([row])[0]


def _box(entry_id, x1, y1, x2, y2, image="img1"):
    return _entry(entry_id, "box", [[x1, y1], [x2, y2]], image)


def _pt(entry_id, x, y, image="img1"):
    return _entry(entry_id, "point", [[x, y]], image)


def _mark_box(x1, y1, x2, y2):
    pts = [[x1, y1], [x2, y2]]
    return "box", pts, schema.bbox_of("box", pts)


def test_box_centres_inside_each_other_match():
    e = _box("a", 0, 0, 100, 100)
    shape, pts, bb = _mark_box(40, 40, 160, 160)  # centre (100,100) on edge
    assert same_spot(shape, pts, bb, e, None)
    shape, pts, bb = _mark_box(60, 60, 90, 90)  # inside entry
    assert same_spot(shape, pts, bb, e, None)


def test_touching_boxes_with_centres_outside_do_not_match():
    e = _box("a", 0, 0, 100, 100)
    shape, pts, bb = _mark_box(100, 0, 200, 100)
    assert not same_spot(shape, pts, bb, e, None)


def test_point_inside_box_matches():
    e = _box("a", 0, 0, 100, 100)
    assert same_spot("point", [[50, 50]], None, e, None)
    assert not same_spot("point", [[150, 50]], None, e, None)


def test_point_on_box_edge_matches():
    e = _box("a", 0, 0, 100, 100)
    assert same_spot("point", [[100, 50]], None, e, None)


def test_two_points_need_a_merge_distance():
    e = _pt("a", 0, 0)
    p = [[10, 0]]
    assert not same_spot("point", p, None, e, None)
    assert same_spot("point", p, None, e, 15)
    assert not same_spot("point", p, None, e, 5)


def test_other_image_never_matches():
    e = _box("a", 0, 0, 100, 100, image="img2")
    shape, pts, bb = _mark_box(10, 10, 90, 90)
    assert join_target(shape, pts, bb, "img1", [e], None) == (None, False)


def test_nearest_of_two_candidates_is_chosen():
    a = _box("a", 0, 0, 100, 100)
    b = _box("b", 40, 0, 140, 100)
    shape, pts, bb = _mark_box(30, 30, 70, 70)  # centre (50,50)
    # a and b are the same spot as each other; a centre (50,50) is nearer
    assert join_target(shape, pts, bb, "img1", [b, a], None) == ("a", False)
    shape, pts, bb = _mark_box(70, 30, 110, 70)  # centre (90,50)
    assert join_target(shape, pts, bb, "img1", [a, b], None) == ("b", False)


def test_mark_linking_two_separate_entries_is_ambiguous():
    p1 = _pt("p1", 10, 50)
    p2 = _pt("p2", 90, 50)
    shape, pts, bb = _mark_box(0, 0, 100, 100)
    assert join_target(shape, pts, bb, "img1", [p1, p2], None) == (None, True)


def test_single_candidate_and_none():
    e = _box("a", 0, 0, 100, 100)
    assert join_target("point", [[50, 50]], None, "img1", [e], None) == ("a", False)
    assert join_target("point", [[500, 500]], None, "img1", [e], None) == (None, False)


# ---- sort_detections ----

from symsorter.marks.matching import sort_detections


def _labelled(entry_id, x1, y1, x2, y2, image="img1", label="turtle",
              false_positive=False, view=None):
    pts = [[x1, y1], [x2, y2]]
    row = schema.make_row(
        survey="s", image=image, shape="box", points=pts, label=label,
        view=view, false_positive=false_positive, certainty="original", by="t",
        source_kind="k", source_ref=entry_id, time="2026-01-01T00:00:00Z",
        entry_id=entry_id)
    return current_entries([row])[0]


def test_detection_on_a_rejected_entry_is_known_as_false_positive():
    e = _labelled("a", 0, 0, 100, 100, label="waves", false_positive=True)
    out = sort_detections([("img1", [10, 10, 90, 90], 0.9)], [e], None)
    assert len(out["known"]) == 1 and not out["new"]
    k = out["known"][0]
    assert k["entry_id"] == "a" and k["false_positive"] is True
    assert k["score"] == 0.9 and k["box"] == [10, 10, 90, 90]


def test_detection_on_nothing_is_new():
    e = _labelled("a", 0, 0, 100, 100)
    out = sort_detections([("img1", [500, 500, 600, 600], 0.5)], [e], None)
    assert out["known"] == []
    assert out["new"] == [{"image": "img1", "box": [500, 500, 600, 600], "score": 0.5}]
    assert [m["entry_id"] for m in out["missed"]] == ["a"]


def test_unmatched_turtle_entry_is_missed_but_unmatched_waves_entry_is_not():
    t = _labelled("t", 0, 0, 100, 100)
    w = _labelled("w", 300, 300, 400, 400, label="waves")
    fp = _labelled("f", 600, 600, 700, 700, false_positive=True)
    out = sort_detections([], [t, w, fp], None)
    assert [m["entry_id"] for m in out["missed"]] == ["t"]


def test_stem_match_ignores_extension_and_case():
    e = _labelled("a", 0, 0, 100, 100, image="IMG_0001")
    out = sort_detections([("img_0001.jpg", [10, 10, 90, 90], 0.9)], [e], None)
    assert len(out["known"]) == 1 and out["missed"] == []


def test_several_matches_pick_nearest_and_all_count_as_found():
    a = _labelled("a", 0, 0, 100, 100)
    b = _labelled("b", 40, 40, 160, 160)
    out = sort_detections([("img1", [30, 30, 90, 90], 0.8)], [a, b], None)
    assert len(out["known"]) == 1 and out["known"][0]["entry_id"] == "a"
    assert out["missed"] == []
