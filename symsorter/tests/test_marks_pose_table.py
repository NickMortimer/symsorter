import json

import pytest

from symsorter.marks.pose_inputs import Calibration, CalibrationError, PoseError
from symsorter.marks.pose_table import (
    POSE_SCHEMA, append_pose_rows, build_pose_rows, image_mode, latest_poses,
    position_source, read_pose_table)

S = "djip4_rgb_au_zzzb_20200101t093015_0042"
OPEN = "ZZZB_20200101T0900"
NOW = "2026-12-14T00:00:00+00:00"
LATER = "2026-12-15T00:00:00+00:00"


def _rec(**over):
    rec = {
        "GPSLatitude": "-20.0", "GPSLongitude": "118.5",
        "RelativeAltitude": "93.0", "AbsoluteAltitude": "101.2",
        "GimbalYawDegree": "30.0", "GimbalPitchDegree": "-90.0",
        "GimbalRollDegree": "0.0", "FlightYawDegree": "28.0",
        "RtkFlag": "16", "DewarpFlag": "0",
        "DewarpData": "2020-01-01;3600.0,3610.0,10.0,-5.0,-0.25,0.1,0.0,0.0,-0.02",
        "ImageWidth": "5472", "ImageHeight": "3648",
        "DateTimeOriginal": "2020:01:01 09:30:15",
    }
    for k, v in over.items():
        if v is None:
            rec.pop(k, None)
        else:
            rec[k] = v
    return rec


def _cal(mode="uncorrected", width=5472, height=3648):
    return Calibration(
        path="/x/calibration_%s.json" % mode, sha256="a" * 64, image_mode=mode,
        width=width, height=height, fx=3650.0, fy=3651.0, cx=2740.0,
        cy=1820.0, k1=-0.2, k2=0.05, k3=0.0)


def _build(rec=None, offset=7.0, cals=None, existing=None, now=NOW, records=None):
    if records is None:
        records = {S: rec if rec is not None else _rec()}
    sources = {k: "survey_table" for k in records}
    return build_pose_rows(records, sources, offset, "test fix", cals or {},
                           existing or [], now)


def test_row_from_photo_metadata():
    rows, report = _build()
    assert len(rows) == 1
    r = rows[0]
    assert r["image"] == S
    assert r["pose_version"] == 1
    assert r["written"] == NOW
    assert r["source"] == "survey_table"
    assert r["height_raw_m"] == 93.0
    assert r["height_offset_m"] == 7.0
    assert r["height_m"] == 100.0
    assert r["height_method"] == "test fix"
    assert r["heading_deg"] == 30.0
    assert r["gimbal"] == {"yaw": 30.0, "pitch": -90.0, "roll": 0.0}
    assert r["flight_yaw_deg"] == 28.0
    assert r["absolute_altitude_m"] == 101.2
    assert r["position_source"] == "gnss"
    assert r["rtk_flag"] == 16
    assert r["image_mode"] == "uncorrected"
    assert r["image_wh"] == [5472, 3648]
    assert r["calibration"] == "photo_metadata"
    cam = r["camera"]
    assert {k: cam[k] for k in ("fx", "fy", "cx", "cy", "k1", "k2", "k3")} == {
        "fx": 3600.0, "fy": 3610.0, "cx": 2746.0, "cy": 1819.0,
        "k1": -0.25, "k2": 0.1, "k3": -0.02}
    assert cam["calibration_source"] == "dewarp_data"
    assert cam["tangential"] == "dropped"
    assert r["crs"] == "EPSG:32750"
    assert abs(r["easting"] - 656921.667) < 0.005
    assert abs(r["northing"] - 7787816.036) < 0.005
    assert r["lat"] == -20.0 and r["lon"] == 118.5
    assert len(r["calibration_sha256"]) == 64
    assert r["photo_time"] == "2020:01:01 09:30:15"
    assert report.photos == 1 and report.written == 1
    assert report.gnss == 1 and report.uncorrected == 1
    assert report.from_table == 1


def test_photo_metadata_hash_is_of_the_camera():
    import hashlib
    rows, _ = _build()
    cam = rows[0]["camera"]
    want = hashlib.sha256(json.dumps(cam, sort_keys=True).encode("utf-8")).hexdigest()
    assert rows[0]["calibration_sha256"] == want


def test_uncorrected_photo_never_uses_the_calibrated_tags():
    rows, _ = _build(_rec(CalibratedFocalLength="3666.6",
                          CalibratedOpticalCenterX="2736.0",
                          CalibratedOpticalCenterY="1824.0"))
    assert rows[0]["camera"]["fx"] == 3600.0
    assert rows[0]["camera"]["calibration_source"] == "dewarp_data"


def test_position_source_from_rtk_flag():
    assert position_source(50) == "rtk_fixed"
    assert position_source("34") == "rtk_float"
    assert position_source("50.0") == "rtk_fixed"
    assert position_source(16) == "gnss"
    assert position_source(None) == "gnss"
    assert position_source("junk") == "gnss"


def test_image_mode_from_dewarp_flag():
    assert image_mode("0") == "uncorrected"
    assert image_mode(1.0) == "corrected"
    assert image_mode(None) is None
    assert image_mode("2") is None
    assert image_mode("x") is None


def test_rtk_counts():
    rows, report = _build(_rec(RtkFlag="50"))
    assert rows[0]["position_source"] == "rtk_fixed" and report.rtk_fixed == 1
    rows, report = _build(_rec(RtkFlag=None))
    assert rows[0]["rtk_flag"] is None and report.gnss == 1


def test_corrected_photo_has_no_distortion_terms():
    rows, report = _build(_rec(DewarpFlag="1"))
    cam = rows[0]["camera"]
    assert cam["k1"] == cam["k2"] == cam["k3"] == 0.0
    assert cam["fx"] == 3600.0
    assert cam["calibration_source"] == "dewarp_data"
    assert "tangential" not in cam
    assert rows[0]["image_mode"] == "corrected" and report.corrected == 1


def test_corrected_photo_without_dewarp_data_uses_the_calibrated_values():
    rows, _ = _build(_rec(DewarpFlag="1", DewarpData="",
                          CalibratedFocalLength="3666.6",
                          CalibratedOpticalCenterX="2736.0",
                          CalibratedOpticalCenterY="1824.0"))
    cam = rows[0]["camera"]
    assert cam["fx"] == cam["fy"] == 3666.6
    assert cam["cx"] == 2736.0 and cam["cy"] == 1824.0
    assert cam["k1"] == cam["k2"] == cam["k3"] == 0.0
    assert cam["calibration_source"] == "calibrated_tags"
    assert "tangential" not in cam


def test_uncorrected_photo_without_dewarp_data_gets_no_row():
    rows, report = _build(_rec(DewarpData=""))
    assert rows == []
    assert report.no_calibration == 1


def test_unknown_image_mode_and_incomplete_get_no_row():
    rows, report = _build(_rec(DewarpFlag=None))
    assert rows == [] and report.unknown_image_mode == 1
    rows, report = _build(_rec(DewarpFlag="2"))
    assert rows == [] and report.unknown_image_mode == 1
    rows, report = _build(_rec(RelativeAltitude=None))
    assert rows == [] and report.incomplete == 1
    rows, report = _build(_rec(GPSLatitude="nan"))
    assert rows == [] and report.incomplete == 1
    rows, report = _build({})
    assert rows == [] and report.incomplete == 1


def test_supplied_calibration_is_named_with_its_hash():
    cal = _cal()
    rows, _ = _build(cals={"uncorrected": cal})
    r = rows[0]
    assert r["calibration"] == cal.path
    assert r["calibration_sha256"] == cal.sha256
    assert r["camera"]["fx"] == cal.fx and r["camera"]["k1"] == cal.k1
    assert r["camera"]["calibration_source"] == "file"


def test_uncorrected_calibration_is_refused_for_a_corrected_photo():
    with pytest.raises(CalibrationError):
        _build(_rec(DewarpFlag="1"), cals={"uncorrected": _cal()})
    with pytest.raises(CalibrationError):
        _build(_rec(DewarpFlag="0"), cals={"corrected": _cal("corrected")})


def test_calibration_for_another_picture_size_gets_no_row():
    rows, report = _build(cals={"uncorrected": _cal(width=4000, height=3000)})
    assert rows == [] and report.calibration_size_mismatch == 1


def test_rerun_with_nothing_changed_writes_nothing():
    first, _ = _build()
    rows, report = _build(existing=first, now=LATER)
    assert rows == [] and report.unchanged == 1 and report.written == 0


def test_rerun_after_a_json_round_trip_writes_nothing(tmp_path):
    first, _ = _build()
    path = tmp_path / "marks_pose.jsonl"
    append_pose_rows(path, OPEN, first)
    rows, report = _build(existing=read_pose_table(path, OPEN), now=LATER)
    assert rows == [] and report.unchanged == 1


def test_new_offset_is_a_new_row_at_a_new_version():
    first, _ = _build()
    second, report = _build(offset=8.0, existing=first, now=LATER)
    assert len(second) == 1
    assert second[0]["pose_version"] == 2
    assert second[0]["height_m"] == 101.0
    assert latest_poses(first + second)[S]["pose_version"] == 2


def test_only_changed_photos_get_a_new_row_all_at_one_version():
    other = S.replace("_0042", "_0043")
    first, _ = _build(records={S: _rec(), other: _rec()})
    second, report = _build(
        records={S: _rec(), other: _rec(RelativeAltitude="94.0")},
        existing=first, now=LATER)
    assert [r["image"] for r in second] == [other]
    assert second[0]["pose_version"] == 2
    assert report.unchanged == 1 and report.written == 1


def test_latest_poses_is_keyed_by_case_folded_stem():
    rows = [{"image": "ABC", "pose_version": 1}, {"image": "abc", "pose_version": 3},
            {"image": "Abc", "pose_version": 2}]
    assert latest_poses(rows)["abc"]["pose_version"] == 3


def test_one_zone_for_the_whole_survey():
    a = S
    b = S.replace("_0042", "_0043")
    rows, _ = _build(records={a: _rec(GPSLongitude="119.99"),
                              b: _rec(GPSLongitude="120.01")})
    assert [r["crs"] for r in rows] == ["EPSG:32750", "EPSG:32750"]


def test_append_writes_header_then_rows_and_never_changes_earlier_lines(tmp_path):
    path = tmp_path / "marks_pose.jsonl"
    first, _ = _build()
    assert append_pose_rows(path, OPEN, first) == 1
    before = path.read_bytes()
    lines = before.decode().splitlines()
    assert json.loads(lines[0]) == {"schema": POSE_SCHEMA, "survey": OPEN}
    assert len(lines) == 2
    second, _ = _build(offset=8.0, existing=first, now=LATER)
    assert append_pose_rows(path, OPEN, second) == 1
    after = path.read_bytes()
    assert after.startswith(before)
    assert len(after.decode().splitlines()) == 3
    assert append_pose_rows(path, OPEN, []) == 0
    assert path.read_bytes() == after


def test_append_nothing_creates_no_file(tmp_path):
    path = tmp_path / "marks_pose.jsonl"
    assert append_pose_rows(path, OPEN, []) == 0
    assert not path.exists()


def test_cut_off_last_line_is_refused_naming_the_line(tmp_path):
    path = tmp_path / "marks_pose.jsonl"
    first, _ = _build()
    append_pose_rows(path, OPEN, first)
    path.write_bytes(path.read_bytes() + b'{"image": "x"')
    before = path.read_bytes()
    with pytest.raises(PoseError) as e:
        append_pose_rows(path, OPEN, first)
    assert "line 3" in str(e.value)
    assert path.read_bytes() == before
    with pytest.raises(PoseError) as e:
        read_pose_table(path, OPEN)
    assert "line 3" in str(e.value)


def test_table_for_another_survey_is_refused(tmp_path):
    path = tmp_path / "marks_pose.jsonl"
    first, _ = _build()
    append_pose_rows(path, "ZZZC_20200101T0900", first)
    with pytest.raises(PoseError):
        append_pose_rows(path, OPEN, first)
    with pytest.raises(PoseError):
        read_pose_table(path, OPEN)


def test_read_pose_table_missing_is_empty_and_bad_rows_name_the_line(tmp_path):
    path = tmp_path / "marks_pose.jsonl"
    assert read_pose_table(path, OPEN) == []
    path.write_text(json.dumps({"schema": POSE_SCHEMA, "survey": OPEN}) + "\n"
                    + json.dumps({"image": S}) + "\n")
    with pytest.raises(PoseError) as e:
        read_pose_table(path, OPEN)
    assert "line 2" in str(e.value)
    path.write_text(json.dumps({"schema": "other", "survey": OPEN}) + "\n")
    with pytest.raises(PoseError) as e:
        read_pose_table(path, OPEN)
    assert "line 1" in str(e.value)


def test_pose_error_messages_hold_no_values(tmp_path):
    path = tmp_path / "marks_pose.jsonl"
    path.write_text(json.dumps({"schema": POSE_SCHEMA, "survey": OPEN}) + "\n"
                    + '{"image": "x", "pose_version": "656921.5"}\n')
    with pytest.raises(PoseError) as e:
        read_pose_table(path, OPEN)
    assert "656921" not in str(e.value)


S2 = S.replace("_0042", "_0043")


def test_retire_rows_for_photos_that_lose_their_pose():
    first, _ = _build(records={S: _rec(), S2: _rec()})
    rows, report = _build(records={S: _rec(), S2: _rec()}, offset=8.0,
                          cals={"uncorrected": _cal(width=4000, height=3000)},
                          existing=first, now=LATER)
    assert report.calibration_size_mismatch == 2
    assert report.retired == 2 and report.written == 2
    assert rows == [
        {"image": S, "pose_version": 2, "retired": True,
         "reason": "calibration_size_mismatch"},
        {"image": S2, "pose_version": 2, "retired": True,
         "reason": "calibration_size_mismatch"}]
    assert latest_poses(first + rows) == {}


def test_one_photo_losing_its_inputs_is_retired_while_its_neighbour_moves_on():
    first, _ = _build(records={S: _rec(), S2: _rec()})
    rows, report = _build(records={S: _rec(), S2: _rec(RelativeAltitude=None)},
                          offset=8.0, existing=first, now=LATER)
    by = {r["image"]: r for r in rows}
    assert by[S]["height_offset_m"] == 8.0 and by[S]["pose_version"] == 2
    assert by[S2] == {"image": S2, "pose_version": 2, "retired": True,
                      "reason": "incomplete"}
    assert report.retired == 1 and report.incomplete == 1
    assert list(latest_poses(first + rows)) == [S.casefold()]


def test_photo_no_longer_in_the_run_is_retired():
    first, _ = _build(records={S: _rec(), S2: _rec()})
    rows, report = _build(records={S: _rec()}, existing=first, now=LATER)
    assert rows == [{"image": S2, "pose_version": 2, "retired": True,
                     "reason": "incomplete"}]
    assert report.unchanged == 1


def test_after_an_offset_change_every_live_pose_has_the_new_offset():
    recs = {S: _rec(), S2: _rec(), S.replace("_0042", "_0044"): _rec()}
    first, _ = _build(records=recs)
    recs[S2] = _rec(DewarpFlag="2")
    second, _ = _build(records=recs, offset=8.0, existing=first, now=LATER)
    live = latest_poses(first + second)
    assert len(live) == 2
    assert all(r["height_offset_m"] == 8.0 for r in live.values())


def test_retired_photo_can_be_posed_again():
    first, _ = _build()
    retired, _ = _build(_rec(RelativeAltitude=None), existing=first, now=LATER)
    assert retired[0]["retired"] is True
    again, report = _build(existing=first + retired, now=LATER)
    assert len(again) == 1 and report.retired == 0
    assert again[0]["pose_version"] == 3 and "retired" not in again[0]
    assert latest_poses(first + retired + again)[S]["pose_version"] == 3


def test_unchanged_rerun_after_retire_writes_nothing():
    first, _ = _build()
    retired, _ = _build(_rec(RelativeAltitude=None), existing=first, now=LATER)
    rows, report = _build(_rec(RelativeAltitude=None),
                          existing=first + retired, now=LATER)
    assert rows == [] and report.retired == 0 and report.incomplete == 1


def test_same_calibration_by_another_path_is_unchanged():
    import dataclasses
    cal = _cal()
    first, _ = _build(cals={"uncorrected": cal})
    other = dataclasses.replace(cal, path="../x/./calibration_uncorrected.json")
    rows, report = _build(cals={"uncorrected": other}, existing=first, now=LATER)
    assert rows == [] and report.unchanged == 1
    changed = dataclasses.replace(cal, sha256="b" * 64)
    rows, _ = _build(cals={"uncorrected": changed}, existing=first, now=LATER)
    assert len(rows) == 1 and rows[0]["calibration"] == cal.path


def test_read_pose_table_accepts_retire_rows_and_refuses_partial_rows(tmp_path):
    path = tmp_path / "marks_pose.jsonl"
    first, _ = _build()
    retired, _ = _build(_rec(RelativeAltitude=None), existing=first, now=LATER)
    append_pose_rows(path, OPEN, first)
    append_pose_rows(path, OPEN, retired)
    assert len(read_pose_table(path, OPEN)) == 2
    for broken in ({k: v for k, v in first[0].items() if k != "camera"},
                   {"image": S, "pose_version": 3, "retired": True},
                   {"image": S, "pose_version": 3, "retired": "yes",
                    "reason": "incomplete"}):
        path.write_text(json.dumps({"schema": POSE_SCHEMA, "survey": OPEN}) + "\n"
                        + json.dumps(broken) + "\n")
        with pytest.raises(PoseError) as e:
            read_pose_table(path, OPEN)
        assert str(e.value) == "marks_pose.jsonl line 2 is not a pose row"
