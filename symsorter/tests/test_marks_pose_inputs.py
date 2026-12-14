import csv
import hashlib
import json

import pytest

from symsorter.marks import pose_inputs
from symsorter.marks.pose_inputs import (
    PHOTO_TAGS, REQUIRED_TAGS, TABLE_COLUMNS, Calibration, CalibrationError,
    PoseError, exif_records, load_calibration, read_height_offset,
    table_records)
from symsorter.marks.sealed import Seal

OPEN = "ZZZB_20200101T0900"
SEALED = "ZZZA_20200101T0900"
STEM = "DJIP4_RGB_AU_ZZZB_20200101T093015_0042"
SEALED_STEM = "DJIP4_RGB_AU_ZZZA_20200101T093015_0042"
OTHER_DAY = "DJIP4_RGB_AU_ZZZB_20200102T093015_0042"


@pytest.fixture
def seal():
    return Seal([SEALED])


def _write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return path


def test_table_columns_cover_every_photo_tag():
    assert set(TABLE_COLUMNS) == set(PHOTO_TAGS)
    assert TABLE_COLUMNS["GPSLatitude"] == ("LatitudeMrk", "Latitude")
    assert TABLE_COLUMNS["GPSLongitude"] == ("LongitudeMrk", "Longitude")
    assert TABLE_COLUMNS["RelativeAltitude"] == ("RelativeAltitude",)
    assert set(REQUIRED_TAGS) <= set(PHOTO_TAGS)


def test_table_records_use_newname_then_filedest_and_prefer_the_mrk_columns(tmp_path, seal):
    p = _write_csv(tmp_path / "a.csv",
                   ["NewName", "Latitude", "LatitudeMrk", "Easting"],
                   [[STEM + ".JPG", "-20.0", "-20.000001", "999"]])
    recs, dropped = table_records(p, OPEN, seal)
    assert dropped == 0
    assert recs == {STEM.casefold(): {"GPSLatitude": "-20.000001"}}
    p = _write_csv(tmp_path / "b.csv", ["FileDest", "Latitude"],
                   [["some\\dir\\" + STEM + ".JPG", "-20.0"]])
    recs, _ = table_records(p, OPEN, seal)
    assert recs == {STEM.casefold(): {"GPSLatitude": "-20.0"}}


def test_table_records_fall_back_to_the_plain_column_when_mrk_is_empty(tmp_path, seal):
    p = _write_csv(tmp_path / "a.csv", ["NewName", "Latitude", "LatitudeMrk"],
                   [[STEM + ".JPG", "-20.0", ""]])
    recs, _ = table_records(p, OPEN, seal)
    assert recs[STEM.casefold()]["GPSLatitude"] == "-20.0"


def test_table_row_of_a_sealed_stem_is_dropped_reading_only_its_name(tmp_path, seal, monkeypatch):
    class Row(dict):
        def __getitem__(self, k):
            name = dict.get(self, "NewName") or ""
            if SEALED_STEM in name and k not in ("NewName", "FileDest"):
                raise AssertionError("read a sealed field")
            return dict.__getitem__(self, k)

        get = None

    rows = [Row(NewName=SEALED_STEM + ".JPG", LatitudeMrk="-20.1"),
            Row(NewName=OTHER_DAY + ".JPG", LatitudeMrk="-20.2"),
            Row(NewName=STEM + ".JPG", LatitudeMrk="-20.3")]

    class Reader:
        def __init__(self, *a, **k):
            self.fieldnames = ["NewName", "LatitudeMrk"]

        def __iter__(self):
            return iter(rows)

    monkeypatch.setattr(pose_inputs.csv, "DictReader", Reader)
    p = tmp_path / "t.csv"
    p.write_text("NewName,LatitudeMrk\n")
    recs, dropped = table_records(p, OPEN, seal)
    assert dropped == 2
    assert list(recs) == [STEM.casefold()]


def test_table_listing_a_picture_twice_is_refused(tmp_path, seal):
    p = _write_csv(tmp_path / "a.csv", ["NewName", "Latitude"],
                   [[STEM + ".JPG", "-20.0"], [STEM + ".JPG", "-20.1"]])
    with pytest.raises(PoseError) as e:
        table_records(p, OPEN, seal)
    assert "-20" not in str(e.value)


def test_exif_records_ask_for_photo_tags(tmp_path):
    asked = {}

    def fake(paths, tags=None):
        asked["tags"] = tags
        return [{"SourceFile": str(paths[0]), "GPSLatitude": -20.0,
                 "DewarpFlag": 0.0, "DewarpData": "d;1", "RtkFlag": None}]

    recs = exif_records([tmp_path / (STEM + ".JPG")], exif=fake)
    assert asked["tags"] == PHOTO_TAGS
    assert recs == {STEM.casefold(): {"GPSLatitude": "-20.0", "DewarpFlag": "0.0",
                                      "DewarpData": "d;1"}}


def test_read_exif_takes_a_tag_tuple_and_keeps_its_default(monkeypatch, tmp_path):
    from symsorter.blind import exifpose
    seen = []

    class Proc:
        stdout = json.dumps([{"SourceFile": "x", "DewarpFlag": "1"}])
        stderr = ""

    def fake_run(cmd, **kw):
        seen.append(cmd)
        return Proc()

    monkeypatch.setattr(exifpose.subprocess, "run", fake_run)
    exifpose.read_exif([tmp_path / "a.jpg"])
    exifpose.read_exif([tmp_path / "a.jpg"], tags=("RtkFlag",))
    assert seen[0][3:-1] == ["-" + t for t in exifpose._EXIF_TAGS]
    assert seen[1][3:-1] == ["-RtkFlag"]


def test_height_offset_for_the_flight(tmp_path, seal):
    p = _write_csv(tmp_path / "o.csv", ["flight", "offset_m", "method"],
                   [["zzzb_20200101T0900", "7", "board fix"],
                    ["ZZZC_20200101T0900", "3", "other"]])
    assert read_height_offset(p, OPEN, seal) == (7.0, "board fix")
    assert read_height_offset(p, "ZZZD_20200101T0900", seal) is None


def test_offsets_row_of_a_sealed_flight_is_never_read(tmp_path, seal, monkeypatch):
    class Row(dict):
        def __getitem__(self, k):
            if dict.__getitem__(self, "flight").startswith("ZZZA") and k != "flight":
                raise AssertionError("read a sealed field")
            return dict.__getitem__(self, k)

        get = None

    rows = [Row(flight=SEALED, offset_m="5", method="m"),
            Row(flight=OPEN, offset_m="7", method="board fix")]

    class Reader:
        def __init__(self, *a, **k):
            self.fieldnames = ["flight", "offset_m", "method"]

        def __iter__(self):
            return iter(rows)

    monkeypatch.setattr(pose_inputs.csv, "DictReader", Reader)
    p = tmp_path / "o.csv"
    p.write_text("flight,offset_m,method\n")
    assert read_height_offset(p, OPEN, seal) == (7.0, "board fix")


def test_flight_listed_twice_or_with_a_bad_offset_is_refused(tmp_path, seal):
    head = ["flight", "offset_m", "method"]
    p = _write_csv(tmp_path / "o.csv", head,
                   [[OPEN, "7", "a"], [OPEN, "8", "b"]])
    with pytest.raises(PoseError) as e:
        read_height_offset(p, OPEN, seal)
    assert "more than one row" in str(e.value)
    for bad in ("seven", "nan", "", "inf"):
        p = _write_csv(tmp_path / "o.csv", head, [[OPEN, bad, "a"]])
        with pytest.raises(PoseError) as e:
            read_height_offset(p, OPEN, seal)
        if bad:
            assert bad not in str(e.value)
    p = _write_csv(tmp_path / "o.csv", head, [[OPEN, "7", "  "]])
    with pytest.raises(PoseError):
        read_height_offset(p, OPEN, seal)
    p = _write_csv(tmp_path / "o.csv", ["flight", "offset_m"], [[OPEN, "7"]])
    with pytest.raises(PoseError) as e:
        read_height_offset(p, OPEN, seal)
    assert "method" in str(e.value)


def _cal_file(tmp_path, **over):
    d = {"schema": "symsorter.camera_calibration/1", "image_mode": "uncorrected",
         "camera": "test cam", "width": 5472, "height": 3648, "fx": 3650.0,
         "fy": 3651.0, "cx": 2740.5, "cy": 1820.0, "k1": -0.2, "k2": 0.05,
         "k3": 0.0}
    for k, v in over.items():
        if v is None:
            d.pop(k, None)
        else:
            d[k] = v
    p = tmp_path / "cal.json"
    p.write_text(json.dumps(d))
    return p


def test_load_calibration(tmp_path):
    p = _cal_file(tmp_path, p1=0, p2=0.0)
    cal = load_calibration(p, "uncorrected")
    assert isinstance(cal, Calibration)
    assert cal.sha256 == hashlib.sha256(p.read_bytes()).hexdigest()
    assert cal.path == str(p)
    assert (cal.width, cal.height, cal.fx, cal.cx, cal.k1) == (5472, 3648, 3650.0, 2740.5, -0.2)
    assert cal.image_mode == "uncorrected"
    for over, mode in (({}, "corrected"), ({"p1": 0.001}, "uncorrected"),
                       ({"fx": None}, "uncorrected"),
                       ({"schema": "other"}, "uncorrected"),
                       ({"width": 5472.5}, "uncorrected")):
        p = _cal_file(tmp_path, **over)
        with pytest.raises(CalibrationError):
            load_calibration(p, mode)
    p = tmp_path / "cal.json"
    p.write_text('{"fx": NaN}')
    with pytest.raises(CalibrationError):
        load_calibration(p, "uncorrected")
    p.write_text("not json")
    with pytest.raises(CalibrationError):
        load_calibration(p, "uncorrected")


def test_offsets_rows_with_an_unreadable_flight_are_counted_but_sealed_rows_are_not(tmp_path, seal):
    from symsorter.marks.pose_inputs import read_offsets
    p = _write_csv(tmp_path / "o.csv", ["flight", "offset_m", "method"],
                   [["garbage", "1", "x"], ["", "2", "y"], [SEALED, "5", "s"],
                    ["ZZZC_20200101T0900", "3", "other"]])
    assert read_offsets(p, OPEN, seal) == (None, 2)
    p = _write_csv(tmp_path / "o.csv", ["flight", "offset_m", "method"],
                   [["garbage", "1", "x"], [OPEN, "7", "fix"]])
    assert read_offsets(p, OPEN, seal) == ((7.0, "fix"), 1)
    assert read_height_offset(p, OPEN, seal) == (7.0, "fix")
