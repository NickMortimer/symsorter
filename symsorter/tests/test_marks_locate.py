import math

import pytest

from symsorter.marks import schema
from symsorter.marks.locate import (
    LOCATE_BY, LOCATE_METHOD, LocateReport, latest_retirements, pose_for,
    position_rows)
from symsorter.marks.state import current_entries

FLIGHT = "ZZZB_20200101T0900"
NOW = "2026-12-14T10:00:00+00:00"
E0, N0 = 656921.667, 7787816.036  # invented


def _pose(**over):
    row = {"image": "S", "pose_version": 1, "easting": E0, "northing": N0,
           "lat": -20.0, "lon": 117.0, "crs": "EPSG:32750", "height_m": 100.0, "heading_deg": 0.0,
           "gimbal": {"yaw": 0.0, "pitch": -90.0, "roll": 0.0},
           "camera": {"fx": 1000.0, "fy": 1000.0, "cx": 2000.0, "cy": 1500.0,
                      "k1": 0.0, "k2": 0.0, "k3": 0.0,
                      "calibration_source": "dewarp_data",
                      "tangential": "dropped"},
           "image_mode": "uncorrected"}
    row.update(over)
    return row


def _mark(image="S", shape="point", points=None, entry="e1", label="turtle",
          time="2026-01-01T00:00:00+00:00", **kw):
    if points is None:
        points = [[2100, 1500]]
    return schema.make_row(
        survey=FLIGHT, image=image, shape=shape, points=points, label=label,
        certainty="original", by="observer", source_kind="survey_mark",
        source_ref="m-" + entry, time=time, entry_id=entry, **kw)


def _poses(*rows):
    return {r["image"].casefold(): r for r in rows}


def _locate(marks, *poses, retired=None):
    return position_rows(FLIGHT, marks, _poses(*poses), NOW, retired=retired)


def _only(rows):
    assert len(rows) == 1
    return rows[0]["position"]


def test_pixel_right_of_centre_is_east():
    rows, report = _locate([_mark()], _pose())
    pos = _only(rows)
    assert pos == {"easting": 656931.667, "northing": 7787816.036,
                   "crs": "EPSG:32750", "pose_version": 1,
                   "method": "flat_plane_gc/1"}
    assert report.located == 1


def test_pixel_above_centre_is_north_when_heading_is_zero():
    pos = _only(_locate([_mark(points=[[2000, 1400]])], _pose())[0])
    assert pos["northing"] == 7787826.036 and pos["easting"] == 656921.667


def test_heading_90_turns_image_top_to_east():
    pos = _only(_locate([_mark(points=[[2000, 1400]])],
                        _pose(heading_deg=90.0))[0])
    assert pos["easting"] == 656931.667
    assert pos["northing"] == pytest.approx(N0, abs=1e-3)


# Written from first principles, not from project(): a nadir photo of a flat
# plane h metres below; a pixel d px from the centre is d*h/f metres away.
# Image top is north at heading 0 and points along the heading otherwise;
# image right is 90 degrees clockwise from image top.
@pytest.mark.parametrize("heading", [0.0, 90.0, 180.0, 270.0, 30.0])
@pytest.mark.parametrize("du,dv", [(250, 0), (0, -250), (-125, 375)])
def test_nadir_geometry_from_first_principles(heading, du, dv):
    f, h = 1500.0, 60.0
    pose = _pose(height_m=h, heading_deg=heading,
                 camera={"fx": f, "fy": f, "cx": 2000.0, "cy": 1500.0,
                         "k1": 0.0, "k2": 0.0, "k3": 0.0})
    centre = _only(_locate([_mark(points=[[2000, 1500]])], pose)[0])
    assert (centre["easting"], centre["northing"]) == (E0, N0)
    pos = _only(_locate([_mark(points=[[2000 + du, 1500 + dv]])], pose)[0])
    right_m, up_m = du * h / f, -dv * h / f
    a = math.radians(heading)
    top = (math.sin(a), math.cos(a))           # (east, north) of image top
    right = (math.cos(a), -math.sin(a))        # (east, north) of image right
    want_e = E0 + up_m * top[0] + right_m * right[0]
    want_n = N0 + up_m * top[1] + right_m * right[1]
    assert pos["easting"] == pytest.approx(want_e, abs=1.5e-3)
    assert pos["northing"] == pytest.approx(want_n, abs=1.5e-3)


def test_box_is_located_at_its_centre():
    pos = _only(_locate([_mark(shape="box",
                               points=[[2090, 1490], [2110, 1510]])],
                        _pose())[0])
    assert (pos["easting"], pos["northing"]) == (656931.667, 7787816.036)


def test_position_row_shape():
    mark = _mark(view="deep", source_label="turtle_deep")
    rows, _ = _locate([mark], _pose())
    (row,) = rows
    assert row["source"] == {"kind": "position", "ref": "pose-1"}
    assert row["by"] == LOCATE_BY == "marks-locate"
    assert row["certainty"] == "original"
    assert row["entry_id"] == "e1" and row["image"] == "S"
    assert row["points"] == [[2100, 1500]] and row["label"] == "turtle"
    assert row["view"] == "deep" and row["source_label"] == "turtle_deep"
    assert row["time"] == NOW and row["time_is_import"] is True
    assert row["position"]["method"] == LOCATE_METHOD == "flat_plane_gc/1"
    schema.validate_row(row)


def test_pose_for_uses_the_seven_camera_numbers_and_the_gimbal_pitch():
    p = pose_for(_pose(gimbal={"yaw": 0.0, "pitch": -80.0, "roll": 3.0},
                       heading_deg=12.0))
    assert p.tilt == pytest.approx(10.0) and p.roll == 0.0 and p.yaw == 12.0
    assert (p.fx, p.fy, p.cx, p.cy, p.k1, p.k2, p.k3) == (
        1000.0, 1000.0, 2000.0, 1500.0, 0.0, 0.0, 0.0)
    assert p.h == 100.0 and p.stem == "S"


def test_entry_without_a_pose_is_counted():
    rows, report = _locate([_mark(image="T")], _pose())
    assert rows == [] and report.no_pose == 1 and report.located == 0


def test_located_entry_is_not_located_again():
    marks = [_mark()]
    first, _ = _locate(marks, _pose())
    rows, report = _locate(marks + first, _pose())
    assert rows == [] and report.up_to_date == 1


def test_new_pose_version_gives_a_new_position_row():
    marks = [_mark()]
    first, _ = _locate(marks, _pose())
    later = _pose(pose_version=2, height_m=200.0)
    rows, report = position_rows(FLIGHT, marks + first, _poses(later),
                                 "2026-12-15T10:00:00+00:00")
    pos = _only(rows)
    assert pos["pose_version"] == 2 and pos["easting"] == 656941.667
    assert report.located == 1
    (e,) = current_entries(marks + first + rows)
    assert e.position["pose_version"] == 2


def test_shape_change_with_the_same_centre_does_not_relocate():
    marks = [_mark()]
    first, _ = _locate(marks, _pose())
    box = _reviewer_box([[2090, 1490], [2110, 1510]])  # centre (2100, 1500)
    rows, report = _locate(marks + first + [box], _pose())
    assert rows == [] and report.up_to_date == 1 and report.moved == 0


def test_ray_at_the_horizon_is_counted_not_raised():
    pose = _pose(gimbal={"yaw": 0.0, "pitch": 0.0, "roll": 0.0})
    rows, report = _locate([_mark(points=[[2000, 1400]])], pose)
    assert rows == [] and report.not_projectable == 1 and report.located == 0


_CAM = {"fx": 1000.0, "fy": 1000.0, "cx": 2000.0, "cy": 1500.0,
        "k1": 0.0, "k2": 0.0, "k3": 0.0}


@pytest.mark.parametrize("bad", [
    {"height_m": 0.0}, {"height_m": -5.0}, {"easting": float("nan")},
    {"camera": dict(_CAM, fx=0.0)},
])
def test_unusable_pose_values_are_not_projectable(bad):
    rows, report = _locate([_mark()], _pose(**bad))
    assert rows == [] and report.not_projectable == 1


@pytest.mark.parametrize("bad, error", [
    ({"camera": {"fx": 1000.0}}, KeyError), ({"height_m": None}, TypeError),
])
def test_coding_or_data_bugs_are_not_turned_into_counts(bad, error):
    with pytest.raises(error):
        _locate([_mark()], _pose(**bad))


def test_project_errors_other_than_the_horizon_propagate(monkeypatch):
    def broken(*a, **k):
        raise KeyError("x")
    monkeypatch.setattr("symsorter.marks.locate.project", broken)
    with pytest.raises(KeyError):
        _locate([_mark()], _pose())


def test_crs_that_is_not_utm_is_a_plain_error():
    from symsorter.marks.pose_inputs import PoseError
    with pytest.raises(PoseError) as e:
        _locate([_mark()], _pose(crs="EPSG:4326"))
    assert "4326" not in str(e.value)


def test_heading_is_true_north_and_turned_to_grid_north():
    # zone 49, east of its central meridian (111), southern hemisphere.
    from symsorter.marks.utm import to_utm
    lat, lon = -22.0, 113.9
    e, n, crs = to_utm(lat, lon, zone=49)
    pose = _pose(lat=lat, lon=lon, easting=e, northing=n, crs=crs)
    pos = _only(_locate([_mark(points=[[2000, 1000]])], pose)[0])
    bearing = math.degrees(math.atan2(pos["easting"] - e, pos["northing"] - n))
    # true north drawn on the grid: two points on the camera's meridian
    e1, n1, _ = to_utm(lat - 0.0005, lon, zone=49)
    e2, n2, _ = to_utm(lat + 0.0005, lon, zone=49)
    true_north = math.degrees(math.atan2(e2 - e1, n2 - n1))
    assert abs(true_north) > 0.5          # the test means something here
    assert bearing == pytest.approx(true_north, abs=0.01)
    assert math.hypot(pos["easting"] - e, pos["northing"] - n) == \
        pytest.approx(50.0, abs=2e-3)


def _reviewer_box(points, time="2026-06-01T00:00:00+00:00"):
    return schema.make_row(
        survey=FLIGHT, image="S", shape="box", points=points, label="turtle",
        certainty="checked", by="R-AAAA", source_kind="grid_label",
        source_ref="q1", time=time, entry_id="e1")


def test_position_follows_a_changed_shape():
    marks = [_mark(points=[[3000, 500]])]
    first, _ = _locate(marks, _pose())
    box = _reviewer_box([[3150, 650], [3250, 750]])  # centre (3200, 700)
    rows, report = _locate(marks + first + [box], _pose())
    assert report.moved == 1 and report.up_to_date == 0
    assert report.located == 0
    pos = _only(rows)
    assert pos["pose_version"] == 1
    assert pos["easting"] == pytest.approx(E0 + 120.0, abs=1e-3)
    assert pos["northing"] == pytest.approx(N0 + 80.0, abs=1e-3)
    everything = marks + first + [box] + rows
    assert first[0] in everything
    (e,) = current_entries(everything)
    assert e.position == pos
    again, report = _locate(everything, _pose())
    assert again == [] and report.up_to_date == 1 and report.moved == 0


def test_image_stem_case_does_not_matter():
    rows, report = _locate([_mark(image="dji_0001")], _pose(image="DJI_0001"))
    assert report.located == 1 and rows[0]["image"] == "dji_0001"


def test_retracted_entries_are_not_located():
    marks = [_mark(), _mark(retracted=True, time="2026-02-01T00:00:00+00:00")]
    rows, report = _locate(marks, _pose())
    assert rows == [] and report == LocateReport()


def test_relocated_after_retraction_and_new_mark():
    marks = [_mark()]
    first, _ = _locate(marks, _pose())
    later = [_mark(retracted=True, time="2027-01-01T00:00:00+00:00"),
             _mark(time="2027-01-02T00:00:00+00:00")]
    rows, report = position_rows(FLIGHT, marks + first + later, _poses(_pose()),
                                 "2027-01-03T00:00:00+00:00")
    assert report.located == 1 and _only(rows)["pose_version"] == 1


def _retire(image="S", version=2):
    return {"image": image, "pose_version": version, "retired": True,
            "reason": "incomplete"}


def test_latest_retirements():
    table = [_pose(), _retire(), _pose(image="T"), _retire("U", 2),
             _pose(image="U", pose_version=3)]
    assert latest_retirements(table) == {"s": 2}


def test_retired_pose_withdraws_the_position():
    marks = [_mark()]
    first, _ = _locate(marks, _pose())
    rows, report = position_rows(FLIGHT, marks + first, {},
                                 "2026-12-15T10:00:00+00:00",
                                 retired={"s": 2})
    (row,) = rows
    assert row["position"] == {"withdrawn": True, "pose_version": 2}
    assert row["source"] == {"kind": "position", "ref": "pose-2"}
    schema.validate_row(row)
    assert report.withdrawn == 1 and report.no_pose == 0
    (e,) = current_entries(marks + first + rows)
    assert e.position is None
    again, report = position_rows(FLIGHT, marks + first + rows, {},
                                  "2026-12-16T10:00:00+00:00",
                                  retired={"s": 2})
    assert again == [] and report.no_pose == 1 and report.withdrawn == 0


def test_retired_photo_without_a_position_is_no_pose():
    rows, report = _locate([_mark()], retired={"s": 2})
    assert rows == [] and report.no_pose == 1


def test_new_pose_after_retirement_locates_again():
    marks = [_mark()]
    first, _ = _locate(marks, _pose())
    gone, _ = position_rows(FLIGHT, marks + first, {}, "2026-12-15T10:00:00+00:00",
                            retired={"s": 2})
    rows, report = position_rows(FLIGHT, marks + first + gone,
                                 _poses(_pose(pose_version=3)),
                                 "2026-12-16T10:00:00+00:00")
    assert report.located == 1 and _only(rows)["pose_version"] == 3


def test_stale_position_is_withdrawn_when_the_new_pose_cannot_project():
    marks = [_mark()]
    first, _ = _locate(marks, _pose())
    flat = _pose(pose_version=2, gimbal={"yaw": 0.0, "pitch": 0.0, "roll": 0.0},
                 heading_deg=0.0)
    rows, report = position_rows(FLIGHT, marks + first, _poses(flat),
                                 "2026-12-15T10:00:00+00:00")
    assert report.not_projectable == 1 and report.withdrawn == 1
    assert rows[0]["position"] == {"withdrawn": True, "pose_version": 2}
    (e,) = current_entries(marks + first + rows)
    assert e.position is None
    again, report = position_rows(FLIGHT, marks + first + rows, _poses(flat),
                                  "2026-12-16T10:00:00+00:00")
    assert again == [] and report.not_projectable == 1 and report.withdrawn == 0


def test_ray_nearly_at_the_horizon_is_not_projectable():
    # pitch 0 and a pixel on the centre row: the ray is level to rounding,
    # so the flat plane is met absurdly far away.
    pose = _pose(gimbal={"yaw": 0.0, "pitch": 0.0, "roll": 0.0})
    rows, report = _locate([_mark(points=[[2100, 1500]])], pose)
    assert rows == [] and report.not_projectable == 1


def test_steep_but_reasonable_oblique_is_located():
    pose = _pose(gimbal={"yaw": 0.0, "pitch": -45.0, "roll": 0.0})
    rows, report = _locate([_mark(points=[[2000, 1500]])], pose)
    pos = _only(rows)
    assert pos["northing"] == pytest.approx(N0 + 100.0, abs=1e-3)


def test_current_position_is_none_after_the_mark_moves():
    from symsorter.marks.state import current_position, latest_position_rows
    poses = _poses(_pose())
    marks = [_mark(points=[[3000, 500]])]
    first, _ = _locate(marks, _pose())
    rows = marks + first
    (e,) = current_entries(rows)
    assert current_position(e, poses, latest_position_rows(rows)) == e.position
    old = e.position
    rows = rows + [_reviewer_box([[3150, 650], [3250, 750]])]
    (e,) = current_entries(rows)
    assert e.position == old
    assert current_position(e, poses, latest_position_rows(rows)) is None
    new, _ = _locate(rows, _pose())
    rows = rows + new
    (e,) = current_entries(rows)
    got = current_position(e, poses, latest_position_rows(rows))
    assert got is not None and got != old
