import csv

import numpy as np
from PIL import Image
from typer.testing import CliRunner

from symsorter.cli import app
from symsorter.dropcam.export import capture_time, csv_columns, export_picks
from symsorter.dropcam.session import DropcamSession, DropcamSettings
from symsorter.dropcam.sharpness import SharpnessCache
from symsorter.tests.test_dropcam_session import LAYOUT, fname, write_classes


def jpeg(path, seed, exif_time=None):
    rng = np.random.default_rng(seed)
    im = Image.fromarray(rng.integers(0, 255, (60, 80, 3), dtype=np.uint8))
    kw = {}
    if exif_time:
        ex = Image.Exif()
        ex.get_ifd(0x8769)[36867] = exif_time
        kw["exif"] = ex
    im.save(path, **kw)


def make(tmp_path):
    for key, classes in LAYOUT.items():
        for i in range(1, len(classes) + 1):
            jpeg(tmp_path / fname(key, i), int(key) * 10 + i,
                 "2025:05:08 09:39:10" if (key, i) == ("0163", 1) else None)
    write_classes(tmp_path, LAYOUT)
    s = DropcamSession.open(tmp_path, DropcamSettings(pick_classes=["clipboard", "bottom"]))
    s.pick(0, fname("0162", 2))
    s.pick(0, fname("0163", 1))
    s.mark_none_usable(1, "bottom")
    return s


def test_csv_columns_follow_pick_classes():
    assert csv_columns(["clipboard", "bottom"]) == [
        "station_index", "clipboard_burst", "status",
        "clipboard_status", "clipboard_file", "clipboard_sharpness", "clipboard_capture_time",
        "bottom_status", "bottom_file", "bottom_sharpness", "bottom_capture_time"]


def test_csv_one_row_per_station(tmp_path):
    s = make(tmp_path)
    path, copied = export_picks(s, SharpnessCache.load(tmp_path))
    assert path == tmp_path / "dropcam_picks.csv" and copied == 0
    rows = list(csv.DictReader(path.open()))
    assert [r["clipboard_burst"] for r in rows] == ["0162", "0166"]
    r0, r1 = rows
    assert r0["station_index"] == "1" and r0["status"] == "done"
    assert r0["clipboard_status"] == "picked" and r0["clipboard_file"] == fname("0162", 2)
    assert r0["bottom_file"] == fname("0163", 1) and r0["bottom_capture_time"] == "2025:05:08 09:39:10"
    assert float(r0["bottom_sharpness"]) > 0
    assert r1["bottom_status"] == "none_usable" and r1["bottom_file"] == ""
    assert r1["clipboard_status"] == "missing" and r1["status"] == "partial"
    assert not (tmp_path / "best_frames").exists()


def test_absent_class_status(tmp_path):
    s = make(tmp_path)
    s.apply_settings(DropcamSettings(pick_classes=["clipboard", "bottom", "boat"]))
    path, _ = export_picks(s, SharpnessCache.load(tmp_path))
    rows = list(csv.DictReader(path.open()))
    assert rows[0]["boat_status"] == "missing" and rows[1]["boat_status"] == "absent"


def test_copy_writes_picks_with_group_and_class(tmp_path):
    s = make(tmp_path)
    _, copied = export_picks(s, SharpnessCache.load(tmp_path), copy_frames=True)
    out = sorted(p.name for p in (tmp_path / "best_frames").iterdir())
    assert out == [f"S01_g0162__bottom__{fname('0163', 1)}", f"S01_g0162__clipboard__{fname('0162', 2)}"]
    assert copied == 2


def test_capture_time_reads_exif(tmp_path):
    jpeg(tmp_path / "a.jpg", 1, "2025:05:08 10:00:00")
    jpeg(tmp_path / "b.jpg", 1)
    assert capture_time(tmp_path / "a.jpg") == "2025:05:08 10:00:00"
    assert capture_time(tmp_path / "b.jpg") == ""
    assert capture_time(tmp_path / "missing.jpg") == ""


def test_cli_dropcam_export(tmp_path):
    make(tmp_path)
    res = CliRunner().invoke(app, ["dropcam-export", str(tmp_path), "--copy"])
    assert res.exit_code == 0, res.output
    assert "dropcam_picks.csv" in res.output and "done 1" in res.output
    assert "partial 1" in res.output and "unreviewed 0" in res.output
    assert (tmp_path / "best_frames").is_dir()


def test_cli_dropcam_export_without_classifications(tmp_path):
    res = CliRunner().invoke(app, ["dropcam-export", str(tmp_path)])
    assert res.exit_code == 1 and "main window first" in res.output
