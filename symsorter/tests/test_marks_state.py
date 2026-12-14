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


# ---- positions (derived rows, not judgments) ----

def _pos(version=1, time="2026-03-01T00:00:00+00:00", withdrawn=False, **kw):
    position = ({"withdrawn": True, "pose_version": version} if withdrawn else
                {"easting": 100.0 + version, "northing": 200.0, "crs": "EPSG:32750",
                 "pose_version": version, "method": "flat_plane/1"})
    base = dict(certainty="original", by="marks-locate", time=time)
    base.update(kw)
    entry = base.pop("entry", "e1")
    row = _row(entry=entry, position=position, **base)
    row["source"] = {"kind": "position", "ref": "pose-%d" % version}
    schema.validate_row(row)
    return row


def test_latest_position_is_exposed():
    rows = [_row(), _pos(2, time="2026-02-01T00:00:00+00:00"),
            _pos(1, time="2026-03-01T00:00:00+00:00")]
    (e,) = current_entries(rows)
    assert e.position["pose_version"] == 2
    (e,) = current_entries([_row()])
    assert e.position is None


def test_withdrawn_position_reads_as_none():
    rows = [_row(), _pos(1), _pos(2, withdrawn=True,
                                  time="2026-04-01T00:00:00+00:00")]
    (e,) = current_entries(rows)
    assert e.position is None
    rows.append(_pos(3, time="2026-05-01T00:00:00+00:00"))
    (e,) = current_entries(rows)
    assert e.position["pose_version"] == 3


def test_position_row_does_not_change_the_call_or_the_shape():
    checked = _row(shape="box", certainty="checked", by="R-AAAA",
                   view="deep", time="2026-01-01T00:00:00+00:00")
    pos = _pos(1, shape="box", view="deep", time="2026-02-01T00:00:00+00:00")
    (e,) = current_entries([checked, pos])
    assert e.certainty == "checked" and e.by == "R-AAAA" and e.shape == "box"
    (plain,) = current_entries([checked])
    import dataclasses
    assert dataclasses.replace(e, position=None, n_rows=1) == plain


def test_position_row_with_a_bigger_shape_does_not_change_the_shape():
    rows = [_row(shape="point"), _pos(1, shape="polygon")]
    (e,) = current_entries(rows)
    assert e.shape == "point"


def test_position_row_does_not_bring_back_a_retracted_entry():
    rows = [_row(time="2026-01-01T00:00:00+00:00"),
            _row(retracted=True, time="2026-02-01T00:00:00+00:00"),
            _pos(1, time="2026-03-01T00:00:00+00:00")]
    assert current_entries(rows) == []


def test_position_from_before_a_retraction_is_dropped():
    rows = [_row(time="2026-01-01T00:00:00+00:00"),
            _pos(1, time="2026-01-15T00:00:00+00:00"),
            _row(retracted=True, time="2026-02-01T00:00:00+00:00"),
            _row(time="2026-03-01T00:00:00+00:00")]
    (e,) = current_entries(rows)
    assert e.position is None


def test_position_rows_do_not_make_a_conflict_or_settle_anything():
    rows = [_row(certainty="checked", by="R-AAAA", label="waves",
                 time="2026-01-01T00:00:00+00:00"),
            _pos(1, label="turtle", time="2026-02-01T00:00:00+00:00"),
            _pos(2, label="turtle", time="2026-03-01T00:00:00+00:00")]
    (e,) = current_entries(rows)
    assert e.certainty == "checked" and e.conflict is False
    assert e.label == "waves"


def test_current_position_tells_stale_from_current():
    from symsorter.marks.state import current_position, latest_position_rows
    rows = [_row(image="IMG_A"), _pos(1, image="IMG_A")]
    (e,) = current_entries(rows)
    src = latest_position_rows(rows)
    assert current_position(e, {"img_a": {"pose_version": 1}}, src) == e.position
    assert current_position(e, {"img_a": {"pose_version": 2}}, src) is None
    assert current_position(e, {}, src) is None


def test_current_position_is_none_after_the_mark_moves():
    from symsorter.marks.state import current_position, latest_position_rows
    rows = [_row(image="IMG_A"), _pos(1, image="IMG_A")]
    moved = _row(shape="box", points=[[40, 40], [60, 60]], image="IMG_A",
                 time="2026-04-01T00:00:00+00:00")
    rows.append(moved)
    (e,) = current_entries(rows)
    assert e.position is not None
    poses = {"img_a": {"pose_version": 1}}
    assert current_position(e, poses, latest_position_rows(rows)) is None
    # a position computed from the new centre is current again
    rows.append(_pos(1, image="IMG_A", time="2026-05-01T00:00:00+00:00",
                     shape="box", points=[[40, 40], [60, 60]]))
    (e,) = current_entries(rows)
    assert current_position(e, poses, latest_position_rows(rows)) is not None


def test_reviewer_id_with_a_trailing_newline_does_not_settle():
    rows = [_row(certainty="checked", by="R-AAAA\n", label="turtle",
                 time="2026-01-01T00:00:00+00:00"),
            _row(certainty="checked", by="R-BBBB\n", label="turtle",
                 time="2026-01-02T00:00:00+00:00")]
    (e,) = current_entries(rows)
    assert e.certainty == "checked"


def test_position_rows_are_not_a_review_for_the_queue():
    from symsorter.marks.queue import entries_to_judge
    rows = [_row(), _pos(1, by="R-AAAA")]
    todo, judged = entries_to_judge(rows, "R-AAAA")
    assert [e.entry_id for e in todo] == ["e1"] and judged == 0


def test_position_tie_goes_to_the_later_row_in_the_file():
    a = _pos(1, time="2026-03-01T00:00:00+00:00")
    b = _pos(1, time="2026-03-01T00:00:00+00:00")
    b["position"] = dict(b["position"], easting=999.0)
    for _ in range(20):  # row_ids are random; the file order must decide
        a["row_id"], b["row_id"] = __import__("uuid").uuid4().hex, \
            __import__("uuid").uuid4().hex
        (e,) = current_entries([_row(), a, b])
        assert e.position is b["position"]
        (e,) = current_entries([_row(), b, a])
        assert e.position is a["position"]
        from symsorter.marks.state import latest_position_rows
        assert latest_position_rows([_row(), a, b])["e1"] is b
        assert latest_position_rows([_row(), b, a])["e1"] is a


def test_position_at_the_same_time_as_a_retraction_follows_file_order():
    t = "2026-02-01T00:00:00+00:00"
    mark = _row(time="2026-01-01T00:00:00+00:00")
    retract = _row(retracted=True, time=t)
    again = _row(time="2026-03-01T00:00:00+00:00")
    pos = _pos(1, time=t)
    (e,) = current_entries([mark, retract, pos, again])
    assert e.position == pos["position"]
    (e,) = current_entries([mark, pos, retract, again])
    assert e.position is None
