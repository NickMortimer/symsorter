import csv

import numpy as np
from PIL import Image
from typer.testing import CliRunner

from symsorter.cli import app
from symsorter.dropcam.export import CSV_COLUMNS, capture_time, export_picks
from symsorter.dropcam.session import DropcamSession, guess_settings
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
    for key, _ in LAYOUT:
        for i in range(1, 4):
            jpeg(tmp_path / fname(key, i), hash((key, i)) % 1000,
                 "2025:05:08 09:39:10" if key == "0164" else None)
    write_classes(tmp_path, LAYOUT)
    sess = DropcamSession.open(tmp_path, guess_settings(["clipboard", "bottom", "boat"]))
    sess.pick(0, fname("0164", 2))
    sess.mark_no_usable(1)
    return sess


def test_csv_has_row_per_station_with_columns(tmp_path):
    sess = make(tmp_path)
    path, copied = export_picks(sess, SharpnessCache.load(tmp_path))
    assert path == tmp_path / "dropcam_picks.csv" and copied == 0
    rows = list(csv.DictReader(path.open()))
    assert list(rows[0].keys()) == CSV_COLUMNS
    assert [r["station_index"] for r in rows] == ["1", "2"]
    r0, r1 = rows
    assert r0["clipboard_group"] == "0162" and r0["status"] == "picked"
    assert r0["best_file"] == fname("0164", 2) and r0["best_group"] == "0164"
    assert r0["capture_time"] == "2025:05:08 09:39:10" and float(r0["sharpness"]) > 0
    assert r0["clipboard_file"] == r0["station_photo"] and r0["clipboard_file"].startswith("DJI_")
    assert "_0162_" in r0["clipboard_file"]
    assert r1["status"] == "no_usable" and r1["best_file"] == "" and r1["capture_time"] == ""
    assert not (tmp_path / "best_frames").exists()


def test_copy_writes_best_and_clipboard_with_prefix(tmp_path):
    sess = make(tmp_path)
    _, copied = export_picks(sess, SharpnessCache.load(tmp_path), copy_frames=True)
    out = sorted(p.name for p in (tmp_path / "best_frames").iterdir())
    assert out == [f"S01_g0162__{fname('0164', 2)}", "S01_g0162__clipboard.JPG"]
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
    assert "dropcam_picks.csv" in res.output and "picked 1" in res.output
    assert "no usable 1" in res.output and "unreviewed 0" in res.output
    assert (tmp_path / "best_frames").is_dir()


def test_cli_dropcam_export_without_classifications(tmp_path):
    res = CliRunner().invoke(app, ["dropcam-export", str(tmp_path)])
    assert res.exit_code == 1 and "main window first" in res.output
