import csv
import json

from PIL import Image
from typer.testing import CliRunner

from symsorter.cli import app

runner = CliRunner()
OPEN = "ZZZB_20200101T0900"
SEALED = "ZZZA_20200101T0900"
STEMS = ["DJIP4_RGB_AU_ZZZB_20200101T093015_0042",
         "DJIP4_RGB_AU_ZZZB_20200101T093017_0043"]
SEALED_STEM = "DJIP4_RGB_AU_ZZZA_20200101T093015_0042"
COLUMNS = ["NewName", "Latitude", "Longitude", "LatitudeMrk", "LongitudeMrk",
           "Easting", "Northing", "RelativeAltitude", "AbsoluteAltitude",
           "GimbalYawDegree", "GimbalPitchDegree", "GimbalRollDegree",
           "FlightYawDegree", "RtkFlag", "DewarpFlag", "DewarpData",
           "CalibratedFocalLength", "CalibratedOpticalCenterX",
           "CalibratedOpticalCenterY", "ImageWidth", "ImageHeight",
           "DateTimeOriginal"]


def _table_row(stem, dewarp_flag="0"):
    return [stem + ".JPG", "-20.0", "118.5", "-20.0", "118.5", "1", "2",
            "93.0", "101.2", "30.0", "-90.0", "0.0", "28.0", "16", dewarp_flag,
            "2020-01-01;3600.0,3610.0,10.0,-5.0,-0.25,0.1,0.0,0.0,-0.02",
            "3666.6", "2736.0", "1824.0", "5472", "3648", "2020:01:01 09:30:15"]


def _no_exif(*a, **k):
    raise AssertionError("exiftool must not run")


def _setup(tmp_path, monkeypatch, table_stems=STEMS, dewarp_flag="0",
           offsets=((OPEN, "7", "board fix"),)):
    survey = tmp_path / OPEN
    survey.mkdir()
    for stem in STEMS:
        Image.new("RGB", (8, 8)).save(survey / (stem + ".JPG"))
    (survey / "._junk.JPG").write_bytes(b"x")
    with (survey / ("AU_%s_survey_area_data.csv" % OPEN)).open(
            "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for stem in table_stems:
            w.writerow(_table_row(stem, dewarp_flag))
    off = tmp_path / "offsets.csv"
    with off.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["flight", "offset_m", "method"])
        w.writerow([SEALED, "5", "sealed fix"])
        for row in offsets:
            w.writerow(row)
    sealed = tmp_path / "sealed.txt"
    sealed.write_text(SEALED + "\n")
    monkeypatch.setattr("symsorter.marks.pose_inputs.read_exif", _no_exif)
    return survey, sealed, off


def _cli(survey, sealed, off, *extra):
    return runner.invoke(app, [
        "marks-pose", "--survey", str(survey), "--sealed", str(sealed),
        "--height-offsets", str(off), *extra])


def _cal(path, mode="uncorrected"):
    path.write_text(json.dumps({
        "schema": "symsorter.camera_calibration/1", "image_mode": mode,
        "camera": "test", "width": 5472, "height": 3648, "fx": 3650.0,
        "fy": 3651.0, "cx": 2740.0, "cy": 1820.0, "k1": -0.2, "k2": 0.05,
        "k3": 0.0}))
    return path


def test_pose_writes_one_row_per_photo(tmp_path, monkeypatch):
    survey, sealed, off = _setup(tmp_path, monkeypatch)
    r = _cli(survey, sealed, off)
    assert r.exit_code == 0, r.output
    assert "written: 2" in r.output and "from_table: 2" in r.output
    assert "photos: 2" in r.output
    lines = (survey / "marks_pose.jsonl").read_text().splitlines()
    assert len(lines) == 3
    rows = [json.loads(x) for x in lines[1:]]
    assert sorted(r["image"] for r in rows) == STEMS
    assert all(r["height_m"] == 100.0 for r in rows)


def test_pose_output_has_no_positions_or_heights(tmp_path, monkeypatch):
    survey, sealed, off = _setup(tmp_path, monkeypatch)
    r = _cli(survey, sealed, off)
    assert r.exit_code == 0, r.output
    for value in ("118.5", "-20.0", "656921", "7787816", "93.0", "100.0",
                  "101.2", str(survey)):
        assert value not in r.output


def test_pose_without_an_offset_for_the_flight_writes_nothing_and_says_so(tmp_path, monkeypatch):
    survey, sealed, off = _setup(tmp_path, monkeypatch, offsets=())
    r = _cli(survey, sealed, off)
    assert r.exit_code == 2
    assert "no height offset for this flight: no pose rows written" in r.output
    assert "written: 0" in r.output
    assert not (survey / "marks_pose.jsonl").exists()


def test_pose_rerun_writes_nothing(tmp_path, monkeypatch):
    survey, sealed, off = _setup(tmp_path, monkeypatch)
    assert _cli(survey, sealed, off).exit_code == 0
    before = (survey / "marks_pose.jsonl").read_bytes()
    r = _cli(survey, sealed, off)
    assert r.exit_code == 0, r.output
    assert "written: 0" in r.output and "unchanged: 2" in r.output
    assert (survey / "marks_pose.jsonl").read_bytes() == before


def test_pose_dry_run_writes_nothing(tmp_path, monkeypatch):
    survey, sealed, off = _setup(tmp_path, monkeypatch)
    r = _cli(survey, sealed, off, "--dry-run")
    assert r.exit_code == 0, r.output
    assert "dry run" in r.output
    assert not (survey / "marks_pose.jsonl").exists()


def test_pose_falls_back_to_exif_for_photos_the_table_lacks(tmp_path, monkeypatch):
    survey, sealed, off = _setup(tmp_path, monkeypatch, table_stems=STEMS[:1])
    asked = []

    def fake_exif(paths, tags=None):
        asked.extend(paths)
        row = dict(zip(COLUMNS, _table_row(STEMS[1])))
        rec = {"SourceFile": str(paths[0])}
        for tag in ("RelativeAltitude", "GimbalYawDegree", "GimbalPitchDegree",
                    "DewarpFlag", "DewarpData", "ImageWidth", "ImageHeight"):
            rec[tag] = row[tag]
        rec["GPSLatitude"] = -20.0
        rec["GPSLongitude"] = 118.5
        return [rec]

    monkeypatch.setattr("symsorter.marks.pose_inputs.read_exif", fake_exif)
    r = _cli(survey, sealed, off)
    assert r.exit_code == 0, r.output
    assert "from_table: 1" in r.output and "from_exif: 1" in r.output
    assert [p.stem for p in asked] == [STEMS[1]]
    rows = [json.loads(x) for x in
            (survey / "marks_pose.jsonl").read_text().splitlines()[1:]]
    assert {r["image"]: r["source"] for r in rows} == {
        STEMS[0]: "survey_table", STEMS[1]: "exif"}


def test_pose_refuses_the_uncorrected_calibration_on_corrected_photos(tmp_path, monkeypatch):
    survey, sealed, off = _setup(tmp_path, monkeypatch, dewarp_flag="1")
    cal = _cal(tmp_path / "cal.json")
    r = _cli(survey, sealed, off, "--calibration-uncorrected", str(cal))
    assert r.exit_code == 1
    assert len(r.output.strip().splitlines()) == 1
    assert "corrected" in r.output
    assert not (survey / "marks_pose.jsonl").exists()


def test_pose_picks_up_calibration_files_beside_the_table(tmp_path, monkeypatch):
    survey, sealed, off = _setup(tmp_path, monkeypatch)
    _cal(survey / "calibration_uncorrected.json")
    r = _cli(survey, sealed, off)
    assert r.exit_code == 0, r.output
    rows = [json.loads(x) for x in
            (survey / "marks_pose.jsonl").read_text().splitlines()[1:]]
    assert all(r["calibration"].endswith("calibration_uncorrected.json")
               for r in rows)
    assert all(r["camera"]["calibration_source"] == "file" for r in rows)


def test_pose_refuses_a_sealed_survey_before_opening_it(tmp_path, monkeypatch):
    sealed = tmp_path / "sealed.txt"
    sealed.write_text(SEALED + "\n")
    off = tmp_path / "offsets.csv"
    off.write_text("flight,offset_m,method\n")
    r = _cli(tmp_path / SEALED, sealed, off)
    assert r.exit_code == 1
    assert "sealed" in r.output and "not found" not in r.output


def test_pose_refuses_inputs_inside_a_sealed_folder(tmp_path, monkeypatch):
    survey, sealed, off = _setup(tmp_path, monkeypatch)
    inside = tmp_path / SEALED / "offsets.csv"
    r = _cli(survey, sealed, inside)
    assert r.exit_code == 1 and "sealed" in r.output
    r = _cli(survey, sealed, off, "--calibration-corrected",
             str(tmp_path / SEALED / "cal.json"))
    assert r.exit_code == 1 and "sealed" in r.output
    assert not (survey / "marks_pose.jsonl").exists()


def test_pose_skips_photos_of_another_survey(tmp_path, monkeypatch):
    survey, sealed, off = _setup(tmp_path, monkeypatch)
    Image.new("RGB", (8, 8)).save(survey / (SEALED_STEM + ".JPG"))
    r = _cli(survey, sealed, off)
    assert r.exit_code == 0, r.output
    assert "not_this_survey: 1" in r.output and "photos: 2" in r.output


def test_pose_bad_offsets_file_is_one_line(tmp_path, monkeypatch):
    survey, sealed, off = _setup(
        tmp_path, monkeypatch,
        offsets=((OPEN, "7", "a"), (OPEN, "8", "b")))
    r = _cli(survey, sealed, off)
    assert r.exit_code == 1
    assert len(r.output.strip().splitlines()) == 1
    assert "more than one row" in r.output
    assert not (survey / "marks_pose.jsonl").exists()


def _rows(survey):
    return [json.loads(x) for x in
            (survey / "marks_pose.jsonl").read_text().splitlines()[1:]]


def _second_run_loses_every_pose(tmp_path, monkeypatch):
    survey, sealed, off = _setup(tmp_path, monkeypatch)
    assert _cli(survey, sealed, off).exit_code == 0
    off.write_text("flight,offset_m,method\n%s,8,new fix\n" % OPEN)
    cal = _cal(survey / "calibration_uncorrected.json")
    data = json.loads(cal.read_text())
    data["width"] = 4000
    cal.write_text(json.dumps(data))
    return survey, sealed, off


def test_run_that_would_drop_posed_photos_is_refused(tmp_path, monkeypatch):
    survey, sealed, off = _second_run_loses_every_pose(tmp_path, monkeypatch)
    before = (survey / "marks_pose.jsonl").read_bytes()
    r = _cli(survey, sealed, off)
    assert r.exit_code == 1
    assert ("2 photos that have a pose would lose it; fix the inputs or pass "
            "--retire") in r.output
    assert len(r.output.strip().splitlines()) == 1
    assert (survey / "marks_pose.jsonl").read_bytes() == before
    r = _cli(survey, sealed, off, "--dry-run")
    assert r.exit_code == 1
    assert "dry run" in r.output and "retired: 2" in r.output
    assert "calibration_size_mismatch: 2" in r.output
    assert "would lose it" in r.output
    assert (survey / "marks_pose.jsonl").read_bytes() == before


def test_retire_writes_marker_rows_and_latest_has_no_pose(tmp_path, monkeypatch):
    from symsorter.marks.pose_table import latest_poses, read_pose_table
    survey, sealed, off = _second_run_loses_every_pose(tmp_path, monkeypatch)
    r = _cli(survey, sealed, off, "--retire")
    assert r.exit_code == 0, r.output
    assert "retired: 2" in r.output and "written: 2" in r.output
    new = _rows(survey)[2:]
    assert sorted(r["image"] for r in new) == STEMS
    assert all(set(r) == {"image", "pose_version", "retired", "reason"}
               and r["pose_version"] == 2
               and r["reason"] == "calibration_size_mismatch" for r in new)
    assert latest_poses(read_pose_table(survey / "marks_pose.jsonl", OPEN)) == {}
    r = _cli(survey, sealed, off)
    assert r.exit_code == 0, r.output
    assert "written: 0" in r.output and "retired: 0" in r.output


def test_pose_names_unreadable_offset_rows_when_the_flight_has_none(tmp_path, monkeypatch):
    survey, sealed, off = _setup(tmp_path, monkeypatch,
                                 offsets=(("garbage", "7", "x"),))
    r = _cli(survey, sealed, off)
    assert r.exit_code == 2
    assert ("no height offset for this flight (1 rows in the offsets file "
            "have a flight name that could not be read)") in r.output
    assert not (survey / "marks_pose.jsonl").exists()


# ---- marks-locate ----

import re  # noqa: E402

from symsorter.marks import schema as _schema  # noqa: E402
from symsorter.marks.register import append_rows, register_path  # noqa: E402


def _register(survey, stems=STEMS[:1], points=((2836, 1824),)):
    rows = []
    for i, (stem, pt) in enumerate(zip(stems, points)):
        rows.append(_schema.make_row(
            survey=OPEN, image=stem, shape="point", points=[list(pt)],
            label="turtle", certainty="original", by="observer",
            source_kind="survey_mark", source_ref="m%d" % i,
            time="2026-01-01T00:00:00+00:00"))
    append_rows(register_path(survey), OPEN, rows)
    return rows


def _locate_cli(survey, sealed, *extra):
    return runner.invoke(app, ["marks-locate", "--survey", str(survey),
                               "--sealed", str(sealed), *extra])


def _posed(tmp_path, monkeypatch, **kw):
    survey, sealed, off = _setup(tmp_path, monkeypatch, **kw)
    assert _cli(survey, sealed, off).exit_code == 0
    _register(survey)
    return survey, sealed, off


def test_locate_appends_positions_and_prints_counts_only(tmp_path, monkeypatch):
    survey, sealed, _ = _posed(tmp_path, monkeypatch)
    r = _locate_cli(survey, sealed)
    assert r.exit_code == 0, r.output
    assert "located: 1" in r.output and "appended: 1" in r.output
    assert r.output.splitlines() == [
        "located: 1", "moved: 0", "appended: 1", "up_to_date: 0",
        "no_pose: 0", "not_projectable: 0", "withdrawn: 0"]
    assert re.search(r"\d{5,}", r.output) is None
    rows = [json.loads(x) for x in
            register_path(survey).read_text().splitlines()[1:]]
    assert rows[-1]["source"]["kind"] == "position"
    assert rows[-1]["position"]["pose_version"] == 1
    c = runner.invoke(app, ["marks-check", str(register_path(survey)),
                            "--sealed", str(sealed)])
    assert c.exit_code == 0 and "ok" in c.output


def test_locate_twice_appends_nothing(tmp_path, monkeypatch):
    survey, sealed, _ = _posed(tmp_path, monkeypatch)
    assert _locate_cli(survey, sealed).exit_code == 0
    before = register_path(survey).read_bytes()
    r = _locate_cli(survey, sealed)
    assert r.exit_code == 0, r.output
    assert "appended: 0" in r.output and "up_to_date: 1" in r.output
    assert register_path(survey).read_bytes() == before


def test_locate_dry_run_writes_nothing(tmp_path, monkeypatch):
    survey, sealed, _ = _posed(tmp_path, monkeypatch)
    before = register_path(survey).read_bytes()
    r = _locate_cli(survey, sealed, "--dry-run")
    assert r.exit_code == 0, r.output
    assert "located: 1" in r.output and "appended: 0" in r.output
    assert register_path(survey).read_bytes() == before


def test_locate_without_a_pose_table_says_to_run_marks_pose(tmp_path, monkeypatch):
    survey, sealed, _ = _setup(tmp_path, monkeypatch)
    _register(survey)
    r = _locate_cli(survey, sealed)
    assert r.exit_code == 1
    assert len(r.output.strip().splitlines()) == 1
    assert "no pose table for this survey; run marks-pose first" in r.output


def test_locate_not_projectable_prints_no_coordinate(tmp_path, monkeypatch):
    survey, sealed, off = _setup(tmp_path, monkeypatch)
    table = survey / ("AU_%s_survey_area_data.csv" % OPEN)
    table.write_text(table.read_text().replace(",-90.0,", ",0.0,"))
    assert _cli(survey, sealed, off).exit_code == 0
    _register(survey)
    r = _locate_cli(survey, sealed)
    assert r.exit_code == 0, r.output
    assert "not_projectable: 1" in r.output and "appended: 0" in r.output
    assert re.search(r"\d{5,}", r.output) is None


def test_locate_withdraws_positions_of_retired_photos(tmp_path, monkeypatch):
    survey, sealed, off = _posed(tmp_path, monkeypatch)
    assert _locate_cli(survey, sealed).exit_code == 0
    off.write_text("flight,offset_m,method\n%s,8,new fix\n" % OPEN)
    cal = _cal(survey / "calibration_uncorrected.json")
    data = json.loads(cal.read_text())
    data["width"] = 4000
    cal.write_text(json.dumps(data))
    assert _cli(survey, sealed, off, "--retire").exit_code == 0
    r = _locate_cli(survey, sealed)
    assert r.exit_code == 0, r.output
    assert "withdrawn: 1" in r.output and "appended: 1" in r.output
    from symsorter.marks.register import read_register
    from symsorter.marks.state import current_entries
    (e,) = current_entries(read_register(register_path(survey))[1])
    assert e.position is None


def test_locate_refuses_a_sealed_survey_before_opening_it(tmp_path, monkeypatch):
    sealed = tmp_path / "sealed.txt"
    sealed.write_text(SEALED + "\n")
    folder = tmp_path / SEALED
    folder.mkdir()
    # Garbage the command would trip over if it read anything first.
    (folder / "marks_register.jsonl").write_text("not json\n")
    (folder / "marks_pose.jsonl").write_text("not json\n")
    r = _locate_cli(folder, sealed)
    assert r.exit_code == 1
    assert "sealed" in r.output and "JSON" not in r.output
    assert len(r.output.strip().splitlines()) == 1
    assert (folder / "marks_register.jsonl").read_text() == "not json\n"


def _match_files(tmp_path, survey, sealed, name):
    dets = tmp_path / "dets.jsonl"
    dets.write_text(json.dumps({"frame": STEMS[0] + ".JPG", "dets": [
        [2826, 1814, 2846, 1834, 0.9], [10, 10, 30, 30, 0.5]]}) + "\n")
    out = tmp_path / name
    r = runner.invoke(app, ["marks-match", "--detections", str(dets),
                            "--survey", str(survey), "--sealed", str(sealed),
                            "--out", str(out)])
    assert r.exit_code == 0, r.output
    return {f: (out / f).read_bytes()
            for f in ("known.csv", "new.csv", "missed.csv")}


def test_match_is_unchanged_by_position_rows(tmp_path, monkeypatch):
    survey, sealed, _ = _setup(tmp_path, monkeypatch)
    off = tmp_path / "offsets.csv"
    assert _cli(survey, sealed, off).exit_code == 0
    _register(survey, stems=STEMS, points=((2836, 1824), (100, 100)))
    before = _match_files(tmp_path, survey, sealed, "before")
    assert _locate_cli(survey, sealed).exit_code == 0
    after = _match_files(tmp_path, survey, sealed, "after")
    assert before == after
    assert b"e-" in before["known.csv"] and b"e-" in before["missed.csv"]


def test_locate_bug_in_projection_is_one_line_and_appends_nothing(tmp_path, monkeypatch):
    survey, sealed, _ = _posed(tmp_path, monkeypatch)
    before = register_path(survey).read_bytes()

    def broken(*a, **k):
        raise KeyError("656921.667")
    monkeypatch.setattr("symsorter.marks.locate.project", broken)
    r = _locate_cli(survey, sealed)
    assert r.exit_code == 1
    assert r.output.strip() == "marks-locate failed: KeyError"
    assert register_path(survey).read_bytes() == before
