import pytest
from symsorter.marks import schema as S

BASE = dict(survey="SITE_20200101T0900", image="IMG_0001", label="turtle",
            certainty="checked", by="observer", source_kind="sorted_thumb",
            source_ref="t1.jpg", time="2026-12-14T10:00:00+00:00")

def test_box_row_has_bbox_and_areas():
    r = S.make_row(shape="box", points=[[30, 40], [10, 20]], **BASE)
    assert r["points"] == [[10, 20], [30, 40]]
    assert r["bbox"] == [10, 20, 30, 40]
    assert r["area_px"] == 400 and r["bbox_area_px"] == 400

def test_polygon_area_is_shoelace_and_bbox_area_is_larger():
    r = S.make_row(shape="polygon", points=[[0, 0], [10, 0], [0, 10]], **BASE)
    assert r["area_px"] == 50 and r["bbox_area_px"] == 100

def test_point_has_no_bbox_or_area():
    r = S.make_row(shape="point", points=[[5, 6]], **BASE)
    assert r["bbox"] is None and r["area_px"] is None and r["bbox_area_px"] is None

def test_entry_id_is_stable_for_one_source_mark():
    a = S.make_row(shape="point", points=[[5, 6]], **BASE)
    b = S.make_row(shape="point", points=[[5, 6]], **BASE)
    assert a["entry_id"] == b["entry_id"] and a["row_id"] != b["row_id"]

@pytest.mark.parametrize("change", [
    dict(shape="box", points=[[10, 20], [10, 40]]),          # zero width
    dict(shape="polygon", points=[[0, 0], [1, 1]]),          # too few points
    dict(shape="point", points=[[5, 6]], certainty="sure"),  # unknown certainty
    dict(shape="point", points=[[5, 6]], label="waves", view="deep"),
    dict(shape="point", points=[[float("nan"), 6]]),
])
def test_bad_rows_are_rejected(change):
    with pytest.raises(S.RowError):
        S.validate_row(S.make_row(**{**BASE, **change}))

def test_position_outside_the_picture_is_rejected():
    r = S.make_row(shape="point", points=[[5000, 6]], **BASE)
    S.validate_row(r)                      # fine without a frame size
    with pytest.raises(S.RowError, match="outside"):
        S.validate_row(r, frame_wh=(4000, 3000))

POSITION = {"easting": 656931.667, "northing": 7787816.036,
            "crs": "EPSG:32750", "pose_version": 1, "method": "flat_plane/1"}
POS_BASE = dict(BASE, source_kind="position", source_ref="pose-1",
                certainty="original", by="marks-locate")


def test_position_is_absent_unless_given():
    r = S.make_row(shape="point", points=[[5, 6]], **BASE)
    assert "position" not in r
    assert not {"easting", "northing", "lat", "lon"} & set(r)
    r = S.make_row(shape="point", points=[[5, 6]], position=dict(POSITION),
                   **POS_BASE)
    assert not {"easting", "northing", "lat", "lon"} & set(r)


def test_row_with_a_position_validates():
    r = S.make_row(shape="point", points=[[5, 6]], position=dict(POSITION),
                   **POS_BASE)
    assert r["position"] == POSITION
    S.validate_row(r)


def test_withdrawn_position_validates():
    r = S.make_row(shape="point", points=[[5, 6]],
                   position={"withdrawn": True, "pose_version": 2}, **POS_BASE)
    S.validate_row(r)


def _bad(change):
    pos = dict(POSITION)
    change(pos)
    return pos


@pytest.mark.parametrize("pos", [
    _bad(lambda p: p.pop("crs")),
    _bad(lambda p: p.update(lat=-20.0)),
    _bad(lambda p: p.update(easting=float("nan"))),
    _bad(lambda p: p.update(easting="656931.667")),
    _bad(lambda p: p.update(pose_version=0)),
    _bad(lambda p: p.update(pose_version=1.5)),
    _bad(lambda p: p.update(pose_version=True)),
    _bad(lambda p: p.update(crs="")),
    _bad(lambda p: p.update(method="")),
    _bad(lambda p: p.update(northing=float("inf"))),
    None,
    [1, 2],
    {"withdrawn": True},
    {"withdrawn": False, "pose_version": 1},
    {"withdrawn": True, "pose_version": 0},
    {"withdrawn": True, "pose_version": 1, "easting": 656931.667},
])
def test_bad_positions_are_rejected_without_echoing_values(pos):
    r = S.make_row(shape="point", points=[[5, 6]], **POS_BASE)
    r["position"] = pos
    with pytest.raises(S.RowError) as e:
        S.validate_row(r)
    assert "656931" not in str(e.value)
    assert "position" in str(e.value)


def test_position_kind_and_position_key_go_together():
    r = S.make_row(shape="point", points=[[5, 6]], **POS_BASE)
    with pytest.raises(S.RowError, match="position"):
        S.validate_row(r)   # kind position, no position
    r = S.make_row(shape="point", points=[[5, 6]], position=dict(POSITION),
                   **BASE)
    with pytest.raises(S.RowError, match="position"):
        S.validate_row(r)   # a position on a judgment row
    r = S.make_row(shape="point", points=[[5, 6]], position=dict(POSITION),
                   retracted=True, **POS_BASE)
    with pytest.raises(S.RowError, match="retract"):
        S.validate_row(r)


def test_source_label_is_stored():
    r = S.make_row(shape="point", points=[[5, 6]], source_label="turtle_jbs", **BASE)
    assert r["source_label"] == "turtle_jbs"
    S.validate_row(r)
    r2 = S.make_row(shape="point", points=[[5, 6]], **BASE)
    assert "source_label" in r2 and r2["source_label"] is None
    S.validate_row(r2)


@pytest.mark.parametrize("bad", ["", 5, ["x"]])
def test_source_label_must_be_a_string_or_none(bad):
    r = S.make_row(shape="point", points=[[5, 6]], **BASE)
    r["source_label"] = bad
    with pytest.raises(S.RowError):
        S.validate_row(r)


def test_just_below_is_a_valid_view():
    assert S.VIEWS == ("surface", "just_below", "deep")
    for v in S.VIEWS:
        S.validate_row(S.make_row(shape="point", points=[[5, 6]], view=v, **BASE))


def test_unknown_view_is_rejected():
    r = S.make_row(shape="point", points=[[5, 6]], view="midwater", **BASE)
    with pytest.raises(S.RowError):
        S.validate_row(r)


def test_validate_row_raises_only_row_error_on_garbage():
    good = S.make_row(shape="box", points=[[1, 1], [5, 5]], **BASE)
    variants = [None, [], "row", 3, {}]
    for key in list(good):
        for bad in (None, [], {}, "x", 1.5, True, [[1]], {"kind": 1}):
            variants.append({**good, key: bad})
        missing = dict(good)
        del missing[key]
        variants.append(missing)
    for v in variants:
        try:
            S.validate_row(v)
        except S.RowError:
            pass


def test_validate_row_checks_time_label_source_bbox():
    good = S.make_row(shape="box", points=[[1, 1], [5, 5]], **BASE)
    S.validate_row({**good, "time": "2026-01-01T00:00:00Z"})
    for change in ({"time": "yesterday"}, {"label": "unicorn"},
                   {"source": "survey_mark"}, {"source": {"kind": "k"}},
                   {"bbox": [0, 0, 9, 9]}, {"by": ""}, {"false_positive": "no"}):
        with pytest.raises(S.RowError):
            S.validate_row({**good, **change})


def test_parse_time_handles_trailing_z():
    assert S.parse_time("2026-01-01T00:00:00Z") == S.parse_time("2026-01-01T00:00:00+00:00")
