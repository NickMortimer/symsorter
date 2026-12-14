from symsorter.marks import schema
from symsorter.marks.state import current_entries


def _row(entry="e1", image="a.jpg", shape="point", points=None, label="turtle",
         certainty="original", by="observer", time="2026-01-01T00:00:00+00:00",
         **kw):
    if points is None:
        points = {"point": [[5, 5]], "box": [[1, 1], [9, 9]],
                  "polygon": [[0, 0], [10, 0], [10, 10]]}[shape]
    return schema.make_row(
        survey="s", image=image, shape=shape, points=points, label=label,
        certainty=certainty, by=by, source_kind="t", source_ref="r",
        time=time, entry_id=entry, **kw)


def test_checked_beats_later_original():
    rows = [_row(certainty="original", time="2026-06-01T00:00:00+00:00"),
            _row(certainty="checked", time="2020-06-01T00:00:00+00:00")]
    (e,) = current_entries(rows)
    assert e.certainty == "checked"


def test_latest_wins_within_a_rank():
    rows = [_row(certainty="checked", label="turtle", time="2026-01-01T00:00:00+00:00"),
            _row(certainty="checked", label="waves", time="2026-02-01T00:00:00+00:00")]
    (e,) = current_entries(rows)
    assert e.label == "waves"


def test_shape_is_resolved_apart_from_the_call():
    rows = [_row(shape="point", certainty="original", time="2026-01-01T00:00:00+00:00"),
            _row(shape="polygon", certainty="checked", time="2026-02-01T00:00:00+00:00"),
            _row(shape="point", certainty="settled", time="2026-03-01T00:00:00+00:00")]
    (e,) = current_entries(rows)
    assert e.certainty == "settled"
    assert e.shape == "polygon"
    assert e.bbox == [0, 0, 10, 10]


def test_result_does_not_depend_on_row_order():
    rows = [
        _row(entry="e1", certainty="original", time="2026-01-01T00:00:00+00:00"),
        _row(entry="e1", shape="box", certainty="checked", time="2026-01-02T00:00:00+00:00"),
        _row(entry="e1", certainty="checked", by="R-AAAA", label="waves",
             time="2026-01-03T00:00:00+00:00"),
        _row(entry="e2", image="b.jpg", certainty="original", time="2026-01-01T00:00:00+00:00"),
        _row(entry="e2", image="b.jpg", certainty="settled", time="2026-01-01T00:00:00+00:00"),
    ]
    assert current_entries(rows) == current_entries(list(reversed(rows)))


def _disagree():
    return [_row(certainty="checked", by="observer", label="turtle",
                 time="2026-01-01T00:00:00+00:00"),
            _row(certainty="checked", by="R-AAAA", label="waves",
                 time="2026-01-02T00:00:00+00:00")]


def test_two_reviewers_disagreeing_is_a_conflict():
    (e,) = current_entries(_disagree())
    assert e.conflict is True
    assert e.certainty == "unsure"
    assert e.label == "waves"


def test_settled_row_clears_the_conflict():
    rows = _disagree() + [_row(certainty="settled", by="nick", label="rock",
                               time="2026-01-03T00:00:00+00:00")]
    (e,) = current_entries(rows)
    assert e.conflict is False
    assert e.label == "rock"
    assert e.certainty == "settled"


def test_same_reviewer_changing_mind_is_not_a_conflict():
    rows = [_row(certainty="checked", label="turtle", time="2026-01-01T00:00:00+00:00"),
            _row(certainty="checked", label="waves", time="2026-01-02T00:00:00+00:00")]
    (e,) = current_entries(rows)
    assert e.conflict is False


def test_retracted_entry_is_absent():
    rows = [_row(time="2026-01-01T00:00:00+00:00"),
            _row(time="2026-01-02T00:00:00+00:00", retracted=True)]
    assert current_entries(rows) == []


def test_row_after_a_retraction_brings_it_back():
    rows = [_row(label="turtle", certainty="settled", time="2026-01-01T00:00:00+00:00"),
            _row(time="2026-01-02T00:00:00+00:00", retracted=True),
            _row(label="waves", certainty="original", time="2026-01-03T00:00:00+00:00")]
    (e,) = current_entries(rows)
    assert e.label == "waves"
    assert e.certainty == "original"
    assert e.n_rows == 3


def test_times_with_different_offsets_are_compared_as_instants():
    # 10:00+10:00 is 00:00Z, earlier than 05:00+00:00 although the string sorts later
    rows = [_row(certainty="checked", label="turtle", time="2026-01-01T10:00:00+10:00"),
            _row(certainty="checked", label="waves", time="2026-01-01T05:00:00+00:00")]
    (e,) = current_entries(rows)
    assert e.label == "waves"


def test_group_id_is_first_non_null_and_output_is_sorted():
    rows = [_row(entry="e2", image="a.jpg", time="2026-01-01T00:00:00+00:00"),
            _row(entry="e1", image="b.jpg", group_id="g1", time="2026-01-01T00:00:00+00:00"),
            _row(entry="e1", image="b.jpg", group_id="g2", time="2026-01-02T00:00:00+00:00")]
    out = current_entries(rows)
    assert [e.entry_id for e in out] == ["e2", "e1"]
    assert out[0].group_id is None
    assert out[1].group_id == "g1"


def test_entry_carries_the_source_label_of_its_call_row():
    rows = [_row(certainty="original", source_label="turtle_jbs",
                 time="2026-01-01T00:00:00+00:00"),
            _row(certainty="checked", time="2026-01-02T00:00:00+00:00")]
    (e,) = current_entries(rows)
    assert e.source_label is None
    rows[1]["source_label"] = "turtle-surface"
    (e,) = current_entries(rows)
    assert e.source_label == "turtle-surface"
    legacy = _row()
    del legacy["source_label"]
    (e,) = current_entries([legacy])
    assert e.source_label is None


def _rev(by, day, label="turtle", view="deep", certainty="checked", **kw):
    return _row(certainty=certainty, by=by, label=label, view=view,
                time="2026-01-%02dT00:00:00+00:00" % day, **kw)


def _two_agree():
    return [_rev("R-AAAA", 1), _rev("R-BBBB", 2)]


def test_two_registered_reviewers_agreeing_is_settled():
    (e,) = current_entries(_two_agree())
    assert e.certainty == "settled"
    assert e.conflict is False
    assert e.by == "R-BBBB"
    assert e.label == "turtle"
    assert e.view == "deep"


def test_observer_plus_one_reviewer_is_checked():
    rows = [_rev("observer", 1), _rev("R-AAAA", 2)]
    (e,) = current_entries(rows)
    assert e.certainty == "checked"


def test_same_reviewer_twice_is_not_settled():
    rows = [_rev("R-AAAA", 1), _rev("R-AAAA", 2)]
    (e,) = current_entries(rows)
    assert e.certainty == "checked"


def test_same_label_different_view_is_checked_not_settled():
    rows = [_rev("R-AAAA", 1, view="surface"), _rev("R-BBBB", 2, view="deep")]
    (e,) = current_entries(rows)
    assert e.certainty == "checked"
    assert e.conflict is False


def test_a_third_reviewer_disagreeing_is_a_conflict():
    rows = _two_agree() + [_rev("R-CCCC", 3, label="waves", view=None,
                                false_positive=True)]
    (e,) = current_entries(rows)
    assert e.conflict is True
    assert e.certainty == "unsure"


def test_unsure_row_does_not_count_towards_settled():
    rows = [_rev("R-AAAA", 1), _rev("R-BBBB", 2, certainty="unsure")]
    (e,) = current_entries(rows)
    assert e.certainty != "settled"


def test_derived_settled_does_not_depend_on_row_order():
    rows = _two_agree()
    assert current_entries(rows) == current_entries(list(reversed(rows)))
