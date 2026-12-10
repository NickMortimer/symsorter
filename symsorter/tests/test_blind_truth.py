"""Truth table for blind analysis. Synthetic records only."""
import pytest

from symsorter.blind.analysis.truth import SliceInfo, build_truth
from symsorter.blind.dots import Dot, DotRow

FRAME = "frame01.jpg"
SURVEY = "XX/YY/FLIGHT"


def _row(slice_id, review_uuid, dots, set_uuid="set-1"):
    return DotRow(
        slice=slice_id,
        set_uuid=set_uuid,
        review_uuid=review_uuid,
        reviewer_id="ada",
        time="t",
        dots=tuple(dots),
        seconds=1.0,
    )


def _slice(
    slice_id,
    review_uuids,
    marks=None,
    stratum="R",
    pi=0.5,
    survey_index=0,
    window=(0, 0),
):
    return {
        "kind": "slice",
        "slice": slice_id,
        "survey": SURVEY,
        "survey_index": survey_index,
        "frame": FRAME,
        "window": [window[0], window[1]],
        "marks": [] if marks is None else marks,
        "review_uuids": list(review_uuids),
        "stratum": stratum,
        "pi": pi,
    }


def _mark(mark_id, x, y, on_look=True):
    return {
        "mark_id": mark_id,
        "label": "turtle_surface",
        "x": x,
        "y": y,
        "on_look": on_look,
    }


def _dot_member(ref, x, y):
    return {
        "kind": "dot",
        "ref": ref,
        "x": float(x),
        "y": float(y),
        "score": None,
        "box": None,
    }


def _det_member(x1, y1, x2, y2, score, window=(0, 0)):
    x0, y0 = window
    return {
        "kind": "det",
        "ref": "det",
        "x": (x1 + x2) / 2.0 - x0,
        "y": (y1 + y2) / 2.0 - y0,
        "score": float(score),
        "box": [x1 - x0, y1 - y0, x2 - x0, y2 - y0],
    }


def _point(point_id, slice_id, members, status="disputed"):
    return {
        "schema": "symsorter.adjudication_points/1",
        "point": point_id,
        "slice": slice_id,
        "status": status,
        "members": members,
        "image": "img",
    }


def test_adjudicated_turtle_is_true():
    """Nick's answer wins, including on a control whose dots say something else."""
    sl = _slice("s", ["ra", "rb"], stratum="M", pi=0.5, survey_index=3)
    reviews = {
        "ra": {"s": _row("s", "ra", [Dot(200, 210, "dugong")])},
        "rb": {"s": _row("s", "rb", [Dot(208, 214, "dugong")])},
    }
    members = [
        _dot_member("ra", 200, 210),
        _dot_member("rb", 208, 214),
    ]
    points = [_point("p-nick", "s", members, status="control")]

    info, animals, dets, counts = build_truth(
        [sl], reviews, {"p-nick": "turtle_surface"}, points, {}
    )

    assert len(animals) == 1
    animal = animals[0]
    assert animal.slice == "s"
    assert animal.stratum == "M"
    assert animal.pi == 0.5
    assert animal.survey_index == 3
    assert animal.cls == "turtle_surface"
    assert animal.cant_tell is False
    assert animal.found_by_reviewers == frozenset({"ra", "rb"})
    assert animal.reviewers == ("ra", "rb")
    assert animal.model_score == 0
    assert animal.oceane is False
    assert dets == []
    assert info == [
        SliceInfo("s", "M", 0.5, 3, ("ra", "rb"), ("ra", "rb")),
    ]
    assert counts["slices_sampled"] == 1
    assert counts["slices_reviewed"] == 1
    assert counts["slices_not_reviewed"] == 0
    assert counts["points_answered"] == 1
    assert counts["points_unanswered"] == 0
    assert counts["cant_tell"] == 0


def test_not_animal_false():
    sl = _slice("s", ["ra"])
    reviews = {"ra": {"s": _row("s", "ra", [Dot(180, 180, "turtle_surface")])}}
    points = [_point("p-no", "s", [_dot_member("ra", 180, 180)])]

    _info, animals, dets, counts = build_truth(
        [sl], reviews, {"p-no": "not_animal"}, points, {}
    )

    assert animals == []
    assert dets == []
    assert counts["points_answered"] == 1
    assert counts["points_unanswered"] == 0


def test_agreed_unadjudicated_true_with_majority_class():
    """Majority of the dots' classes; a tie takes the first reviewer's class."""
    maj = _slice("maj", ["ra", "rb", "rc"], stratum="M", pi=0.5, survey_index=1)
    tie = _slice("tie", ["ra", "rb"], stratum="R", pi=0.25, survey_index=2)
    reviews = {
        "ra": {
            "maj": _row("maj", "ra", [Dot(200, 200, "turtle_deep")]),
            "tie": _row("tie", "ra", [Dot(300, 300, "shark")]),
        },
        "rb": {
            "maj": _row("maj", "rb", [Dot(210, 200, "turtle_surface")]),
            "tie": _row("tie", "rb", [Dot(310, 300, "dugong")]),
        },
        "rc": {
            "maj": _row("maj", "rc", [Dot(200, 210, "turtle_surface")]),
        },
    }

    info, animals, _dets, counts = build_truth(
        [maj, tie], reviews, {}, [], {}
    )

    by_slice = {animal.slice: animal for animal in animals}
    assert set(by_slice) == {"maj", "tie"}
    assert by_slice["maj"].cls == "turtle_surface"
    assert by_slice["maj"].cant_tell is False
    assert by_slice["maj"].reviewers == ("ra", "rb", "rc")
    assert by_slice["maj"].pi == 0.5
    assert by_slice["maj"].survey_index == 1
    assert by_slice["tie"].cls == "shark"
    assert by_slice["tie"].reviewers == ("ra", "rb")
    assert by_slice["tie"].stratum == "R"
    assert by_slice["tie"].pi == 0.25
    assert counts["points_answered"] == 0
    assert counts["points_unanswered"] == 0
    assert [item.slice for item in info] == ["maj", "tie"]


def test_margin_point_ignored():
    """Slice px outside [64, 688) belong to the neighbour. 64 is in; 688 is not."""
    edge = _slice("edge", ["ra", "rb"], stratum="R", pi=0.4, survey_index=0)
    reviews = {
        "ra": {
            "edge": _row(
                "edge",
                "ra",
                [
                    Dot(10, 10, "turtle_surface"),
                    Dot(64, 200, "turtle_surface"),
                    Dot(688, 400, "turtle_surface"),
                ],
            )
        },
        "rb": {
            "edge": _row(
                "edge",
                "rb",
                [
                    Dot(20, 10, "turtle_surface"),
                    Dot(64, 210, "turtle_surface"),
                    Dot(688, 410, "turtle_surface"),
                ],
            )
        },
    }
    # A detection whose centre is in the margin (y=30), far from the kept point.
    dets = {"frame01": [[390, 20, 410, 40, 0.55]]}
    points = [
        _point(
            "p-margin-det",
            "edge",
            [_det_member(390, 20, 410, 40, 0.55)],
        )
    ]

    _info, animals, model_dets, _counts = build_truth(
        [edge], reviews, {"p-margin-det": "not_animal"}, points, dets
    )

    assert len(animals) == 1
    assert animals[0].slice == "edge"
    assert animals[0].cls == "turtle_surface"
    assert model_dets == []


def test_found_by_flags():
    sl = _slice(
        "s", ["ra", "rb", "rc"], stratum="R", pi=0.4, survey_index=4
    )
    sl["marks"] = [_mark("m1", 198, 204)]
    reviews = {
        "ra": {
            "s": _row(
                "s",
                "ra",
                [Dot(200, 200, "turtle_surface"), Dot(400, 400, "turtle_deep")],
            )
        },
        "rb": {"s": _row("s", "rb", [Dot(205, 202, "turtle_surface")])},
    }
    dets = {"frame01": [[190, 190, 210, 210, 0.8]]}
    points = [_point("p-one", "s", [_dot_member("ra", 400, 400)])]

    info, animals, _dets, _counts = build_truth(
        [sl], reviews, {"p-one": "turtle_deep"}, points, dets
    )

    assert len(animals) == 2
    both = next(animal for animal in animals if animal.oceane)
    one = next(animal for animal in animals if not animal.oceane)
    assert both.found_by_reviewers == frozenset({"ra", "rb"})
    assert both.model_score == pytest.approx(0.8)
    assert both.oceane is True
    assert both.reviewers == ("ra", "rb")
    assert both.cls == "turtle_surface"
    assert one.found_by_reviewers == frozenset({"ra"})
    assert one.model_score == 0
    assert one.oceane is False
    assert one.cls == "turtle_deep"
    assert one.reviewers == ("ra", "rb")
    assert info[0].assigned == ("ra", "rb", "rc")
    assert info[0].reviewers == ("ra", "rb")


def test_model_det_true_false():
    sl = _slice("s", ["ra"], stratum="N", pi=0.3, survey_index=7)
    reviews = {"ra": {"s": _row("s", "ra", [])}}
    dets = {
        "frame01": [
            [90, 90, 110, 110, 0.9],
            [390, 390, 410, 410, 0.4],
            [200, 200, 220, 220, 0.2],
        ]
    }
    points = [
        _point("p-yes", "s", [_det_member(90, 90, 110, 110, 0.9)]),
        _point("p-no", "s", [_det_member(390, 390, 410, 410, 0.4)]),
    ]
    answers = {"p-yes": "turtle_surface", "p-no": "not_animal"}

    _info, animals, model_dets, counts = build_truth(
        [sl], reviews, answers, points, dets
    )

    assert len(animals) == 1
    assert animals[0].cls == "turtle_surface"
    assert animals[0].model_score == pytest.approx(0.9)
    assert len(model_dets) == 2
    true_det = next(det for det in model_dets if det.true is True)
    false_det = next(det for det in model_dets if det.true is False)
    assert true_det.score == pytest.approx(0.9)
    assert true_det.slice == "s"
    assert true_det.stratum == "N"
    assert true_det.pi == 0.3
    assert true_det.survey_index == 7
    assert false_det.score == pytest.approx(0.4)
    assert false_det.true is False
    assert counts["points_answered"] == 2


def test_unreviewed_slice_excluded():
    """A row from someone who was not assigned does not put the slice in the sample."""
    missed = _slice("missed", ["ra"], stratum="N", pi=0.2, survey_index=1)
    kept = _slice("kept", ["ra", "rb"], stratum="M", pi=0.5, survey_index=2)
    reviews = {
        "ra": {"kept": _row("kept", "ra", [Dot(100, 120, "turtle_surface")])},
        "rb": {
            "kept": _row("kept", "rb", [Dot(108, 124, "turtle_surface")]),
            "missed": _row("missed", "rb", [Dot(100, 120, "turtle_surface")]),
        },
    }
    dets = {"frame01": [[90, 110, 110, 130, 0.95]]}

    info, animals, model_dets, counts = build_truth(
        [missed, kept], reviews, {}, [], dets
    )

    assert [item.slice for item in info] == ["kept"]
    assert [animal.slice for animal in animals] == ["kept"]
    assert [det.slice for det in model_dets] == ["kept"]
    assert counts["slices_sampled"] == 2
    assert counts["slices_reviewed"] == 1
    assert counts["slices_not_reviewed"] == 1


def test_cant_tell_flagged():
    sl = _slice("s", ["ra"])
    reviews = {
        "ra": {
            "s": _row(
                "s",
                "ra",
                [Dot(100, 100, "turtle_surface"), Dot(400, 400, "turtle_deep")],
            )
        }
    }
    dets = {"frame01": [[90, 90, 110, 110, 0.6]]}
    points = [
        _point(
            "p-cant",
            "s",
            [
                _dot_member("ra", 100, 100),
                _det_member(90, 90, 110, 110, 0.6),
            ],
        ),
        _point("p-yes", "s", [_dot_member("ra", 400, 400)]),
    ]
    answers = {"p-cant": "cant_tell", "p-yes": "turtle_surface"}

    _info, animals, model_dets, counts = build_truth(
        [sl], reviews, answers, points, dets
    )

    assert len(animals) == 2
    cant = next(animal for animal in animals if animal.cant_tell)
    other = next(animal for animal in animals if not animal.cant_tell)
    assert cant.cls == "cant_tell"
    assert cant.model_score == pytest.approx(0.6)
    assert other.cls == "turtle_surface"
    assert other.cant_tell is False
    assert len(model_dets) == 1
    assert model_dets[0].true is None
    assert model_dets[0].score == pytest.approx(0.6)
    assert counts["cant_tell"] == 1
    assert counts["points_answered"] == 2
    assert counts["points_unanswered"] == 0
