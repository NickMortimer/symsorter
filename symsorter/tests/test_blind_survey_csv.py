"""CSV-first pose rows: the survey CSV supplies poses, exiftool fills gaps."""
import csv
from pathlib import Path

from symsorter.blind.exifpose import (
    ROW_SOURCE, LocalFrame, poses_from_exif, read_poses_csv_first, survey_csv,
)

DEWARP = " 2019-06-27;3662.86,3656.26,-20.92,-6.99,-0.26,0.11,0.0004,0.0001,-0.04"
COLUMNS = ["NewName", "Latitude", "Longitude", "LatitudeMrk", "LongitudeMrk", "RelativeAltitude",
           "GimbalYawDegree", "GimbalPitchDegree", "ImageWidth", "ImageHeight", "DateTimeOriginal",
           "DewarpData", "DewarpFlag"]


def _csv_row(name, i, **over):
    row = {"NewName": name, "Latitude": "-22.0318", "Longitude": "113.9127",
           "LatitudeMrk": f"-22.0317{i:04d}", "LongitudeMrk": f"113.9126{i:04d}",
           "RelativeAltitude": "74.9", "GimbalYawDegree": "-83.8", "GimbalPitchDegree": "-88.0",
           "ImageWidth": "5472", "ImageHeight": "3648", "DateTimeOriginal": f"2023:05:02 14:41:{10 + i:02d}",
           "DewarpData": DEWARP, "DewarpFlag": "0"}
    row.update(over)
    return row


def _survey(tmp_path, names, rows, csv_name="AU_X_20230502T1441_survey_area_data.csv"):
    folder = tmp_path / "X_20230502T1441"
    folder.mkdir()
    for name in names:
        (folder / name).write_bytes(b"")
    if rows is not None:
        with open(folder / csv_name, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
    return folder, [folder / name for name in names]


class FakeExif:
    def __init__(self):
        self.calls = []

    def __call__(self, paths):
        self.calls.append([Path(p).name for p in paths])
        return [{"SourceFile": str(p), "GPSLatitude": -22.5, "GPSLongitude": 113.5,
                 "RelativeAltitude": 70.0, "GimbalYawDegree": 0.0, "GimbalPitchDegree": -90.0,
                 "Model": "FC6310R", "FocalLength": 8.8, "ImageWidth": 5472.0, "ImageHeight": 3648.0,
                 "DateTimeOriginal": "2023:05:02 14:40:00"} for p in paths]


def test_csv_rows_use_mark_position_and_one_camera_read(tmp_path):
    names = ["A_0001.JPG", "A_0002.JPG", "A_0003.JPG"]
    _folder, paths = _survey(tmp_path, names, [_csv_row(n, i) for i, n in enumerate(names)])
    exif = FakeExif()
    rows = read_poses_csv_first(paths, exif=exif)
    assert exif.calls == [["A_0001.JPG"]]  # Model/FocalLength only, from one frame
    assert [Path(r["SourceFile"]).name for r in rows] == names
    assert all(r[ROW_SOURCE] == "csv" for r in rows)
    assert rows[1]["GPSLatitude"] == -22.03170001  # LatitudeMrk, not the rounded Latitude
    assert rows[1]["GPSLongitude"] == 113.91260001
    assert rows[0]["Model"] == "FC6310R" and rows[0]["FocalLength"] == 8.8
    assert rows[0]["ImageWidth"] == 5472.0 and rows[0]["RelativeAltitude"] == 74.9
    poses, dropped, sources = poses_from_exif(rows, LocalFrame(-22.03, 113.91), 0.0)
    assert dropped == [] and set(sources.values()) == {"dewarp"}
    assert poses["A_0001"].fx == 3662.86


def test_frame_missing_from_csv_falls_back_to_exif_in_order(tmp_path):
    names = ["A_0001.JPG", "A_0002.JPG", "A_0003.JPG"]
    rows_in = [_csv_row(names[0], 0), _csv_row(names[2], 2, LatitudeMrk="")]
    _folder, paths = _survey(tmp_path, names, rows_in)
    exif = FakeExif()
    rows = read_poses_csv_first(paths, exif=exif)
    assert [Path(r["SourceFile"]).name for r in rows] == names
    assert [r[ROW_SOURCE] for r in rows] == ["csv", "exif", "exif"]
    assert exif.calls == [["A_0001.JPG"], ["A_0002.JPG", "A_0003.JPG"]]


def test_no_csv_reads_everything_with_exif(tmp_path):
    names = ["A_0001.JPG", "A_0002.JPG"]
    folder, paths = _survey(tmp_path, names, None)
    assert survey_csv(folder) is None
    exif = FakeExif()
    rows = read_poses_csv_first(paths, exif=exif)
    assert exif.calls == [names]
    assert [r[ROW_SOURCE] for r in rows] == ["exif", "exif"]


def test_labelmerge_and_summary_csvs_are_ignored(tmp_path):
    names = ["A_0001.JPG"]
    folder, paths = _survey(tmp_path, names, [_csv_row(names[0], 0)])
    for extra in ("AU_X_20230502T1441_survey_area_data_labelmerge.csv", "AU_X_summary.csv"):
        (folder / extra).write_text("NewName\nA_0001.JPG\n")
    assert survey_csv(folder).name == "AU_X_20230502T1441_survey_area_data.csv"
    rows = read_poses_csv_first(paths, exif=FakeExif())
    assert rows[0][ROW_SOURCE] == "csv"


def test_two_survey_csvs_fall_back_to_exif(tmp_path):
    names = ["A_0001.JPG"]
    folder, paths = _survey(tmp_path, names, [_csv_row(names[0], 0)])
    (folder / "OTHER_survey_area_data.csv").write_text("NewName\n")
    assert survey_csv(folder) is None
    rows = read_poses_csv_first(paths, exif=FakeExif())
    assert rows[0][ROW_SOURCE] == "exif"
