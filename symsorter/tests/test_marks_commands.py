import csv
import json

from typer.testing import CliRunner

from symsorter.cli import app
from symsorter.marks import schema
from symsorter.marks.register import append_rows, register_path

runner = CliRunner()
OPEN = "ZZZB_20200101T0900"
SEALED = "ZZZA_20200101T0900"
STEM_B = "DJIP4_RGB_AU_ZZZB_20200101T093015_0042"
STEM_A = "DJIP4_RGB_AU_ZZZA_20200101T093015_0042"


def _sealed_file(tmp_path):
    p = tmp_path / "sealed.txt"
    p.write_text(SEALED + "\n", encoding="utf-8")
    return p


def _survey(tmp_path, shapes):
    d = tmp_path / OPEN
    d.mkdir()
    (d / (STEM_B + ".json")).write_text(json.dumps({"shapes": shapes}), encoding="utf-8")
    return d


def _shp(label, st, pts):
    return {"label": label, "shape_type": st, "points": pts}


def _import(tmp_path, survey, *extra):
    return runner.invoke(app, [
        "marks-import", "--source", "survey_mark", "--survey", str(survey),
        "--sealed", str(_sealed_file(tmp_path)), *extra])


def test_import_then_check(tmp_path):
    s = _survey(tmp_path, [_shp("turtle_deep", "point", [[10, 10]]),
                           _shp("turtle_deep", "rectangle", [[300, 300], [400, 400]])])
    r = _import(tmp_path, s)
    assert r.exit_code == 0, r.output
    assert "built: 2" in r.output
    c = runner.invoke(app, ["marks-check", str(register_path(s)),
                            "--sealed", str(_sealed_file(tmp_path))])
    assert c.exit_code == 0, c.output
    assert "ok: 2 rows, 2 entries" in c.output


def test_dry_run_writes_nothing(tmp_path):
    s = _survey(tmp_path, [_shp("turtle_deep", "point", [[10, 10]])])
    r = _import(tmp_path, s, "--dry-run")
    assert r.exit_code == 0, r.output
    assert not register_path(s).exists()


def test_unmapped_labels_exit_2_and_are_listed(tmp_path):
    s = _survey(tmp_path, [_shp("turtle_deep", "point", [[10, 10]]),
                           _shp("mystery", "point", [[5, 5]])])
    r = _import(tmp_path, s)
    assert r.exit_code == 2
    assert "unmapped mystery: 1" in r.output
    assert register_path(s).exists()


def test_sealed_survey_is_refused_before_it_is_opened(tmp_path):
    missing = tmp_path / SEALED
    r = _import(tmp_path, missing)
    assert r.exit_code != 0
    assert "sealed" in r.output.lower()
    assert "no such" not in r.output.lower() and "does not exist" not in r.output.lower()


def test_check_refuses_sealed_register(tmp_path):
    reg = tmp_path / SEALED / "marks_register.jsonl"
    r = runner.invoke(app, ["marks-check", str(reg), "--sealed",
                            str(_sealed_file(tmp_path))])
    assert r.exit_code != 0 and "sealed" in r.output.lower()


def _row(image, pts, entry_id, label="turtle", view=None):
    return schema.make_row(
        survey=OPEN, image=image, shape="box", points=pts, label=label,
        certainty="original", by="t", source_kind="k", source_ref=entry_id,
        time="2026-01-01T00:00:00Z", entry_id=entry_id, view=view)


def _csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_match_writes_five_files_and_counts(tmp_path):
    s = tmp_path / OPEN
    s.mkdir()
    append_rows(register_path(s), OPEN, [
        _row(STEM_B, [[0, 0], [100, 100]], "k1"),
        _row(STEM_B + "_2", [[0, 0], [100, 100]], "m1"),
    ])
    dets = tmp_path / "dets.jsonl"
    dets.write_text(json.dumps({"frame": "x/" + STEM_B + ".JPG", "dets": [
        [10, 10, 90, 90, 0.9], [500, 500, 600, 600, 0.7]]}) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    r = runner.invoke(app, ["marks-match", "--detections", str(dets), "--survey",
                            str(s), "--sealed", str(_sealed_file(tmp_path)),
                            "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert len(_csv(out / "known.csv")) == 1
    assert len(_csv(out / "new.csv")) == 1
    missed = _csv(out / "missed.csv")
    assert len(missed) == 1 and missed[0]["entry_id"] == "m1"
    lines = (out / "new.jsonl").read_text().splitlines()
    assert len(lines) == 1
    obj = json.loads(lines[0])
    assert obj["frame"] == "x/" + STEM_B + ".JPG" and len(obj["dets"]) == 1
    m = json.loads((out / "match.json").read_text())
    assert m["counts"] == {"known": 1, "new": 1, "missed": 1}
    assert m["register_rows"] == 2


def test_match_refuses_out_inside_survey(tmp_path):
    s = tmp_path / OPEN
    s.mkdir()
    dets = tmp_path / "d.jsonl"
    dets.write_text("", encoding="utf-8")
    r = runner.invoke(app, ["marks-match", "--detections", str(dets), "--survey",
                            str(s), "--sealed", str(_sealed_file(tmp_path)),
                            "--out", str(s / "out")])
    assert r.exit_code != 0 and not (s / "out").exists()


# ---- fix round 1 ----

def _sealed_header_register(folder, header_survey):
    folder.mkdir(exist_ok=True)
    p = folder / "marks_register.jsonl"
    row = _row("IMG_1", [[0, 0], [100, 100]], "s1")
    p.write_text(json.dumps({"schema": schema.SCHEMA, "survey": header_survey})
                 + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    return p


def test_check_refuses_register_whose_header_is_sealed(tmp_path):
    p = _sealed_header_register(tmp_path / OPEN, SEALED)
    r = runner.invoke(app, ["marks-check", str(p), "--sealed",
                            str(_sealed_file(tmp_path))])
    assert r.exit_code != 0 and "sealed" in r.output.lower()
    assert "ok:" not in r.output


def test_match_refuses_register_whose_header_is_sealed(tmp_path):
    _sealed_header_register(tmp_path / OPEN, SEALED)
    dets = tmp_path / "d.jsonl"
    dets.write_text("", encoding="utf-8")
    out = tmp_path / "out"
    r = runner.invoke(app, ["marks-match", "--detections", str(dets), "--survey",
                            str(tmp_path / OPEN), "--sealed",
                            str(_sealed_file(tmp_path)), "--out", str(out)])
    assert r.exit_code != 0
    assert not out.exists()
    assert "missed:" not in r.output and "known:" not in r.output


def test_import_refuses_register_whose_header_differs_from_folder(tmp_path):
    s = _survey(tmp_path, [_shp("turtle_deep", "point", [[10, 10]])])
    p = _sealed_header_register(s, "ZZZC_20200101T0900")
    before = p.read_bytes()
    r = _import(tmp_path, s)
    assert r.exit_code != 0
    assert "different survey" in r.output
    assert p.read_bytes() == before


def test_check_fails_on_a_missing_register(tmp_path):
    p = tmp_path / OPEN / "marks_register.jsonl"
    r = runner.invoke(app, ["marks-check", str(p), "--sealed",
                            str(_sealed_file(tmp_path))])
    assert r.exit_code == 1 and "ok:" not in r.output


def test_image_column_keeps_original_case_in_all_three_csvs(tmp_path):
    s = tmp_path / OPEN
    s.mkdir()
    append_rows(register_path(s), OPEN, [
        _row(STEM_B + "_Known", [[0, 0], [100, 100]], "k1", view="just_below"),
        _row(STEM_B + "_Missed", [[0, 0], [100, 100]], "m1", view="just_below"),
    ])
    dets = tmp_path / "dets.jsonl"
    dets.write_text(
        json.dumps({"frame": "a\\b/" + STEM_B + "_known.JPG",
                    "dets": [[10, 10, 90, 90, 0.9]]})
        + "\n" + json.dumps({"frame": STEM_B + "_Other.jpg",
                             "dets": [[1, 1, 5, 5, 0.5]]}) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    r = runner.invoke(app, ["marks-match", "--detections", str(dets), "--survey",
                            str(s), "--sealed", str(_sealed_file(tmp_path)),
                            "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert _csv(out / "known.csv")[0]["image"] == STEM_B + "_Known"
    assert _csv(out / "new.csv")[0]["image"] == STEM_B + "_Other"
    assert _csv(out / "missed.csv")[0]["image"] == STEM_B + "_Missed"
    assert _csv(out / "known.csv")[0]["view"] == "just_below"
    assert _csv(out / "missed.csv")[0]["view"] == "just_below"


def test_survey_with_invalid_name_is_refused_with_a_clear_message(tmp_path):
    d = tmp_path / "not_a_flight"
    d.mkdir()
    r = _import(tmp_path, d)
    assert r.exit_code != 0
    assert "not a valid flight name" in r.output
    assert "is sealed" not in r.output


def test_match_bad_detections_line_exits_1_and_writes_nothing(tmp_path):
    s = tmp_path / OPEN
    s.mkdir()
    bad_lines = [
        "{not json",
        json.dumps({"frame": STEM_B, "dets": [[1, 2, 3, 4]]}),
        '{"frame": "%s", "dets": [[1, 2, 3, 4, NaN]]}' % STEM_B,
        '{"frame": "%s", "dets": [[1, 2, 3, Infinity, 0.5]]}' % STEM_B,
    ]
    for i, bad in enumerate(bad_lines):
        dets = tmp_path / ("d%d.jsonl" % i)
        dets.write_text("\n" + bad + "\n", encoding="utf-8")
        out = tmp_path / ("out%d" % i)
        r = runner.invoke(app, ["marks-match", "--detections", str(dets),
                                "--survey", str(s), "--sealed",
                                str(_sealed_file(tmp_path)), "--out", str(out)])
        assert r.exit_code == 1, (bad, r.output)
        assert "line 2" in r.output
        assert not out.exists()


def test_match_refuses_a_sealed_survey(tmp_path):
    dets = tmp_path / "d.jsonl"
    dets.write_text("", encoding="utf-8")
    out = tmp_path / "out"
    r = runner.invoke(app, ["marks-match", "--detections", str(dets), "--survey",
                            str(tmp_path / SEALED), "--sealed",
                            str(_sealed_file(tmp_path)), "--out", str(out)])
    assert r.exit_code != 0 and "sealed" in r.output.lower()
    assert not out.exists()


def test_sealed_survey_folder_that_exists_is_not_opened(tmp_path, monkeypatch):
    import builtins
    import pathlib
    d = tmp_path / SEALED
    d.mkdir()
    reg = _sealed_header_register(d, SEALED)
    (d / "IMG_1.json").write_text(json.dumps({"shapes": []}), encoding="utf-8")
    dets = tmp_path / "d.jsonl"
    dets.write_text("", encoding="utf-8")
    sealed = _sealed_file(tmp_path)
    inside = str(d)
    calls = []

    def note(p):
        try:
            s = str(p)
        except Exception:
            return
        if s.startswith(inside):
            calls.append(s)

    real_open = builtins.open
    real_popen = pathlib.Path.open
    real_read_text = pathlib.Path.read_text
    real_iterdir = pathlib.Path.iterdir
    real_glob = pathlib.Path.glob
    real_exists = pathlib.Path.exists

    def fake_open(f, *a, **k):
        note(f)
        return real_open(f, *a, **k)

    def fake_popen(self, *a, **k):
        note(self)
        return real_popen(self, *a, **k)

    def fake_read_text(self, *a, **k):
        note(self)
        return real_read_text(self, *a, **k)

    def fake_iterdir(self):
        note(self)
        return real_iterdir(self)

    def fake_glob(self, *a, **k):
        note(self)
        return real_glob(self, *a, **k)

    def fake_exists(self):
        note(self)
        return real_exists(self)

    monkeypatch.setattr(builtins, "open", fake_open)
    monkeypatch.setattr(pathlib.Path, "open", fake_popen)
    monkeypatch.setattr(pathlib.Path, "read_text", fake_read_text)
    monkeypatch.setattr(pathlib.Path, "iterdir", fake_iterdir)
    monkeypatch.setattr(pathlib.Path, "glob", fake_glob)
    monkeypatch.setattr(pathlib.Path, "exists", fake_exists)
    cmds = [
        ["marks-check", str(reg), "--sealed", str(sealed)],
        ["marks-import", "--source", "survey_mark", "--survey", inside,
         "--sealed", str(sealed)],
        ["marks-match", "--detections", str(dets), "--survey", inside,
         "--sealed", str(sealed), "--out", str(tmp_path / "out")],
    ]
    for args in cmds:
        r = runner.invoke(app, args)
        assert r.exit_code != 0, args
    assert calls == []


def test_sorted_thumb_source_requires_roi_csv(tmp_path):
    s = tmp_path / OPEN
    s.mkdir()
    r = runner.invoke(app, ["marks-import", "--source", "sorted_thumb",
                            "--survey", str(s), "--sealed",
                            str(_sealed_file(tmp_path))])
    assert r.exit_code != 0 and "--roi-csv" in r.output
    assert not register_path(s).exists()


# ---- final review fixes ----

import os
import subprocess
import sys

ROI_COLS = ["view", "crop_basename", "flight", "x1", "y1", "x2", "y2",
            "confidence", "class_name", "original_image", "status"]
SEALED_CROP = "sealedcrop_0001.jpg"


def _sealed_roi_row():
    return ["deep", SEALED_CROP, SEALED, 1, 1, 50, 50, 0.7, "turtle",
            "/p/" + STEM_A + ".JPG", "ok"]


def _roi_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(ROI_COLS)
        w.writerows(rows)
    return path


def _open_survey_with_marks(tmp_path):
    """Open survey whose register already holds one survey_mark row."""
    s = tmp_path / OPEN
    s.mkdir()
    append_rows(register_path(s), OPEN, [schema.make_row(
        survey=OPEN, image=STEM_B, shape="point", points=[[5000, 5000]],
        label="turtle", certainty="original", by="observer",
        source_kind="survey_mark", source_ref=STEM_B + "#0",
        time="2026-01-01T00:00:00Z")])
    return s


def _run_cli(*args):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    return subprocess.run(
        [sys.executable, "-m", "symsorter.cli"] + [str(a) for a in args],
        capture_output=True, env=env, timeout=300,
        cwd=str(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))))))


def _assert_no_sealed_leak(proc):
    for stream in (proc.stdout, proc.stderr):
        text = stream.decode("utf-8", "replace")
        assert "ZZZA" not in text, text[-3000:]
        assert SEALED_CROP not in text, text[-3000:]
        assert "Traceback" not in text, text[-3000:]


def test_crash_in_mixed_table_does_not_print_sealed_rows(tmp_path):
    s = _open_survey_with_marks(tmp_path)
    p = _roi_csv(tmp_path / "thumb_roi.csv", [_sealed_roi_row()])
    with open(p, "a", encoding="utf-8") as f:
        f.write("deep," + "x" * 140000 + "," + OPEN + ",1,1,5,5,0.5,t,/p/a.JPG,ok\n")
    proc = _run_cli("marks-import", "--source", "sorted_thumb", "--survey", s,
                    "--sealed", _sealed_file(tmp_path), "--roi-csv", p)
    _assert_no_sealed_leak(proc)
    assert proc.returncode == 1
    assert b"marks-import failed: Error" in proc.stderr


def test_non_utf8_byte_after_a_sealed_row_does_not_print_it(tmp_path):
    s = _open_survey_with_marks(tmp_path)
    p = _roi_csv(tmp_path / "thumb_roi.csv", [_sealed_roi_row()])
    with open(p, "ab") as f:  # long field so the bad byte lands in a later chunk
        f.write(b"deep," + b"y" * 20000 + b"\xff\xfe," + OPEN.encode()
                + b",1,1,5,5,0.5,t,/p/a.JPG,ok\n")
    proc = _run_cli("marks-import", "--source", "sorted_thumb", "--survey", s,
                    "--sealed", _sealed_file(tmp_path), "--roi-csv", p)
    _assert_no_sealed_leak(proc)
    assert proc.returncode == 1
    assert b"marks-import failed: UnicodeDecodeError" in proc.stderr
    assert b"0xff" not in proc.stderr  # str(e) of other exceptions is never shown


def _match(tmp_path, survey, dets, out, sealed=None):
    return runner.invoke(app, [
        "marks-match", "--detections", str(dets), "--survey", str(survey),
        "--sealed", str(sealed or _sealed_file(tmp_path)), "--out", str(out)])


def test_match_drops_sealed_detections_without_counting(tmp_path):
    s = tmp_path / OPEN
    s.mkdir()
    dets = tmp_path / "dets.jsonl"
    dets.write_text(
        json.dumps({"frame": "/data/" + SEALED + "/" + STEM_A + ".JPG",
                    "dets": [[1, 1, 9, 9, 0.9]]}) + "\n"
        + json.dumps({"frame": "/data/" + SEALED + "/" + STEM_A + "x.JPG",
                      "dets": [[1, 1, 9]]}) + "\n"  # bad boxes, never read
        + json.dumps({"frame": STEM_B + ".JPG", "dets": [[1, 1, 9, 9, 0.5]]})
        + "\n", encoding="utf-8")
    out = tmp_path / "out"
    r = _match(tmp_path, s, dets, out)
    assert r.exit_code == 0, r.output
    assert "new: 1" in r.output
    assert "unrecognised_names: 0" in r.output and "other_flight: 0" in r.output
    for f in out.iterdir():
        assert "ZZZA" not in f.read_text(encoding="utf-8"), f
    assert "ZZZA" not in r.output


def test_match_counts_other_flight_and_unrecognised(tmp_path):
    s = tmp_path / OPEN
    s.mkdir()
    dets = tmp_path / "dets.jsonl"
    dets.write_text(
        json.dumps({"frame": "IMG_0001.JPG", "dets": [[1, 1, 9, 9, 0.9]]}) + "\n"
        + json.dumps({"frame": "DJIP4_RGB_AU_ZZZB_20200202T093015_0001.JPG",
                      "dets": [[1, 1, 9, 9, 0.9]]}) + "\n"
        + json.dumps({"frame": "DJIP4_RGB_AU_ZZZC_20200101T093015_0001.JPG",
                      "dets": [[1, 1, 9, 9, 0.9]]}) + "\n"
        + json.dumps({"frame": STEM_B + ".JPG", "dets": [[1, 1, 9, 9, 0.5]]})
        + "\n", encoding="utf-8")
    out = tmp_path / "out"
    r = _match(tmp_path, s, dets, out)
    assert r.exit_code == 0, r.output
    assert "new: 1" in r.output
    assert "unrecognised_names: 1" in r.output
    assert "other_flight: 2" in r.output
    lines = (out / "new.jsonl").read_text().splitlines()
    assert [json.loads(x)["frame"] for x in lines] == [STEM_B + ".JPG"]


def test_match_refuses_detections_or_out_inside_a_sealed_folder(tmp_path):
    s = tmp_path / OPEN
    s.mkdir()
    sealed_dir = tmp_path / SEALED
    sealed_dir.mkdir()
    inside = sealed_dir / "dets.jsonl"
    inside.write_text(json.dumps({"frame": STEM_B + ".JPG",
                                  "dets": [[1, 1, 9, 9, 0.5]]}) + "\n")
    outside = tmp_path / "dets.jsonl"
    outside.write_text(inside.read_text())
    r = _match(tmp_path, s, inside, tmp_path / "out1")
    assert r.exit_code == 1 and not (tmp_path / "out1").exists()
    assert "sealed" in r.output.lower()
    r = _match(tmp_path, s, outside, sealed_dir / "out2")
    assert r.exit_code == 1 and not (sealed_dir / "out2").exists()
    assert "sealed" in r.output.lower()
    # same site and day as a listed flight counts too
    r = _match(tmp_path, s, outside, tmp_path / "ZZZA_20200101T1300" / "o")
    assert r.exit_code == 1 and not (tmp_path / "ZZZA_20200101T1300").exists()


def _two_points_survey(tmp_path):
    return _survey(tmp_path, [_shp("turtle_deep", "point", [[120, 120]]),
                              _shp("turtle_deep", "point", [[180, 180]])])


def _sorted_import(tmp_path, survey, roi, *extra):
    return runner.invoke(app, [
        "marks-import", "--source", "sorted_thumb", "--survey", str(survey),
        "--sealed", str(_sealed_file(tmp_path)), "--roi-csv", str(roi), *extra])


def _box_roi(tmp_path):
    return _roi_csv(tmp_path / "thumb_roi.csv", [[
        "deep", "t1.jpg", OPEN, 100, 100, 200, 200, 0.9, "turtle",
        "/p/" + STEM_B + ".JPG", "ok"]])


def test_sorted_thumb_refused_before_survey_marks(tmp_path):
    s = _two_points_survey(tmp_path)
    r = _sorted_import(tmp_path, s, _box_roi(tmp_path))
    assert r.exit_code == 1
    assert "survey_mark" in r.output and "Traceback" not in r.output
    assert not register_path(s).exists()


def test_no_survey_marks_flag_allows_sorted_thumb_first(tmp_path):
    s = tmp_path / OPEN
    s.mkdir()
    r = _sorted_import(tmp_path, s, _box_roi(tmp_path), "--no-survey-marks")
    assert r.exit_code == 0, r.output
    assert "built: 1" in r.output and "appended: 1" in r.output


def test_survey_mark_refused_after_sorted_thumb(tmp_path):
    s = _two_points_survey(tmp_path)
    assert _sorted_import(tmp_path, s, _box_roi(tmp_path),
                          "--no-survey-marks").exit_code == 0
    before = register_path(s).read_bytes()
    r = _import(tmp_path, s)
    assert r.exit_code == 1 and "sorted_thumb" in r.output
    assert register_path(s).read_bytes() == before


def test_box_with_two_points_stays_three_entries(tmp_path):
    s = _two_points_survey(tmp_path)
    assert _import(tmp_path, s).exit_code == 0
    r = _sorted_import(tmp_path, s, _box_roi(tmp_path))
    assert r.exit_code == 0, r.output
    assert "ambiguous_joins: 1" in r.output
    c = runner.invoke(app, ["marks-check", str(register_path(s)),
                            "--sealed", str(_sealed_file(tmp_path))])
    assert c.exit_code == 0, c.output
    assert "ok: 3 rows, 3 entries" in c.output


def _register_with(tmp_path, *rows):
    s = tmp_path / OPEN
    s.mkdir(exist_ok=True)
    p = register_path(s)
    lines = [json.dumps({"schema": schema.SCHEMA, "survey": OPEN})]
    lines += [json.dumps(r) for r in rows]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _good(entry="g1"):
    return _row(STEM_B, [[0, 0], [100, 100]], entry)


def _check(tmp_path, p):
    return runner.invoke(app, ["marks-check", str(p), "--sealed",
                               str(_sealed_file(tmp_path))])


def _assert_check_fails(tmp_path, p, needle):
    r = _check(tmp_path, p)
    assert r.exit_code == 1, r.output
    assert needle in r.output, r.output
    assert "Traceback" not in r.output and "ok:" not in r.output
    return r


def test_check_fails_on_missing_time(tmp_path):
    bad = _good("b1")
    del bad["time"]
    _assert_check_fails(tmp_path, _register_with(tmp_path, _good(), bad), "line 3:")


def test_check_fails_on_unparseable_time(tmp_path):
    bad = dict(_good("b1"), time="yesterday")
    _assert_check_fails(tmp_path, _register_with(tmp_path, bad), "line 2:")


def test_check_fails_on_unknown_label(tmp_path):
    bad = dict(_good("b1"), label="unicorn")
    _assert_check_fails(tmp_path, _register_with(tmp_path, bad), "line 2:")


def test_check_fails_on_source_that_is_a_string(tmp_path):
    bad = dict(_good("b1"), source="survey_mark")
    _assert_check_fails(tmp_path, _register_with(tmp_path, bad), "line 2:")


def test_check_fails_on_duplicate_row_id(tmp_path):
    a = _good("a1")
    b = dict(_good("b1"), row_id=a["row_id"])
    r = _assert_check_fails(tmp_path, _register_with(tmp_path, a, b), "line 3:")
    assert "duplicate row_id" in r.output


def test_check_reports_every_bad_line(tmp_path):
    p = _register_with(tmp_path, dict(_good("b1"), label="unicorn"), _good(),
                       dict(_good("b2"), time="yesterday"))
    r = _assert_check_fails(tmp_path, p, "line 2:")
    assert "line 4:" in r.output and "line 3:" not in r.output


def test_check_passes_rows_without_source_label_or_with_z_time(tmp_path):
    a = _good("a1")
    del a["source_label"]
    p = _register_with(tmp_path, a, dict(_good("b1"), time="2026-01-01T00:00:00Z"))
    r = _check(tmp_path, p)
    assert r.exit_code == 0, r.output
    assert "ok: 2 rows, 2 entries" in r.output


def test_import_and_match_refuse_a_register_with_a_bad_row(tmp_path):
    _register_with(tmp_path, _good(), dict(_good("b1"), label="unicorn"))
    s = tmp_path / OPEN
    (s / (STEM_B + ".json")).write_text(json.dumps({"shapes": [
        _shp("turtle_deep", "point", [[10, 10]])]}), encoding="utf-8")
    before = register_path(s).read_bytes()
    r = _import(tmp_path, s)
    assert r.exit_code == 1 and "line 3:" in r.output, r.output
    assert "Traceback" not in r.output
    assert register_path(s).read_bytes() == before
    dets = tmp_path / "d.jsonl"
    dets.write_text("", encoding="utf-8")
    r = _match(tmp_path, s, dets, tmp_path / "out")
    assert r.exit_code == 1 and "line 3:" in r.output, r.output
    assert not (tmp_path / "out").exists()


def _plain_failure(r):
    assert r.exit_code == 1, r.output
    assert "Traceback" not in r.output
    assert r.exception is None or isinstance(r.exception, SystemExit), repr(r.exception)


def test_register_without_trailing_newline_is_a_plain_error(tmp_path):
    s = _survey(tmp_path, [_shp("turtle_deep", "point", [[10, 10]])])
    register_path(s).write_text(
        json.dumps({"schema": schema.SCHEMA, "survey": OPEN}) + "\n"
        + json.dumps(_good()), encoding="utf-8")
    r = _import(tmp_path, s)
    _plain_failure(r)
    assert "newline" in r.output


def test_missing_or_unreadable_roi_csv_is_a_plain_error(tmp_path):
    s = tmp_path / OPEN
    s.mkdir()
    r = _sorted_import(tmp_path, s, tmp_path / "nope.csv", "--no-survey-marks")
    _plain_failure(r)
    assert "--roi-csv" in r.output
    r = _sorted_import(tmp_path, s, tmp_path, "--no-survey-marks")  # a folder
    _plain_failure(r)
    assert "--roi-csv" in r.output


def test_roi_csv_missing_columns_is_a_plain_error(tmp_path):
    s = tmp_path / OPEN
    s.mkdir()
    p = tmp_path / "c.csv"
    p.write_text("view,crop_basename,flight\ndeep,t.jpg," + OPEN + "\n")
    r = _sorted_import(tmp_path, s, p, "--no-survey-marks")
    _plain_failure(r)
    assert "missing columns" in r.output


def test_register_path_that_is_a_directory_is_a_plain_error(tmp_path):
    s = _survey(tmp_path, [_shp("turtle_deep", "point", [[10, 10]])])
    register_path(s).mkdir()
    _plain_failure(_import(tmp_path, s))
    _plain_failure(_check(tmp_path, register_path(s)))
    dets = tmp_path / "d.jsonl"
    dets.write_text("", encoding="utf-8")
    _plain_failure(_match(tmp_path, s, dets, tmp_path / "out"))


def test_unreadable_sealed_list_is_a_plain_error(tmp_path):
    s = _survey(tmp_path, [_shp("turtle_deep", "point", [[10, 10]])])
    bad = tmp_path / "bad_sealed.txt"
    bad.write_bytes(b"\xff\xfe\x00Z")
    for sealed in (bad, tmp_path / "missing.txt"):
        r = runner.invoke(app, [
            "marks-import", "--source", "survey_mark", "--survey", str(s),
            "--sealed", str(sealed)])
        _plain_failure(r)
        assert "sealed list" in r.output


def test_missing_survey_folder_exits_1_in_all_three_commands(tmp_path):
    s = tmp_path / OPEN  # never created
    dets = tmp_path / "d.jsonl"
    dets.write_text("", encoding="utf-8")
    _plain_failure(_import(tmp_path, s))
    _plain_failure(_check(tmp_path, register_path(s)))
    _plain_failure(_match(tmp_path, s, dets, tmp_path / "out"))
    assert not s.exists() and not (tmp_path / "out").exists()


def test_match_without_a_register_says_so_and_continues(tmp_path):
    s = tmp_path / OPEN
    s.mkdir()
    dets = tmp_path / "d.jsonl"
    dets.write_text(json.dumps({"frame": STEM_B + ".JPG",
                                "dets": [[1, 1, 9, 9, 0.5]]}) + "\n")
    r = _match(tmp_path, s, dets, tmp_path / "out")
    assert r.exit_code == 0, r.output
    assert "no register for this survey; every detection is new" in r.output
    assert "new: 1" in r.output


def test_sorted_root_option_is_gone(tmp_path):
    s = tmp_path / OPEN
    s.mkdir()
    r = _sorted_import(tmp_path, s, _box_roi(tmp_path), "--no-survey-marks",
                       "--sorted-root", str(tmp_path))
    assert r.exit_code == 2 and "No such option" in r.output


# ---- marks-import --source grid_label ----

def _grid_setup(tmp_path, answers=("turtle_deep", "waves"),
                reviewer_in_file="R-AAAA",
                table_reviewer="R-AAAA", table_survey=OPEN):
    s = tmp_path / OPEN
    s.mkdir(exist_ok=True)
    _register_with(tmp_path, _row(STEM_B, [[10, 10], [20, 20]], "e-1", view="deep"),
                   _row(STEM_B, [[50, 50], [60, 60]], "e-2", view="deep"))
    q = tmp_path / "queue"
    q.mkdir(exist_ok=True)
    files = ["q_%d.jpg" % i for i in range(len(answers))]
    (q / "marks_queue.json").write_text(json.dumps({
        "schema": "symsorter.marks_queue/1", "survey": table_survey,
        "reviewer": table_reviewer, "created": "2026-12-14T00:00:00+00:00",
        "items": [{"file": f, "entry_id": "e-%d" % (i + 1), "image": STEM_B,
                   "crop_left_top": [0, 0]} for i, f in enumerate(files)]}),
        encoding="utf-8")
    from symsorter.marks.queue import QUEUE_CLASSES
    coco = {"images": [{"id": i + 1, "file_name": f}
                       for i, f in enumerate(files)],
            "categories": [{"id": i + 1, "name": c}
                           for i, c in enumerate(QUEUE_CLASSES)],
            "annotations": [{"id": i + 1, "image_id": i + 1, "category_id": 1,
                             "category_name": a}
                            for i, a in enumerate(answers)]}
    if reviewer_in_file:
        coco["reviewer"] = {"id": reviewer_in_file}
    labels = q / "classifications.json"
    labels.write_text(json.dumps(coco), encoding="utf-8")
    return s, q, labels


def _grid(tmp_path, s, q, labels, *extra, reviewer="R-AAAA", sealed=None):
    return runner.invoke(app, [
        "marks-import", "--source", "grid_label", "--survey", str(s),
        "--sealed", str(sealed or _sealed_file(tmp_path)),
        "--labels", str(labels), "--queue", str(q),
        "--reviewer", reviewer, *extra])


def test_grid_label_import_then_again_adds_nothing(tmp_path):
    s, q, labels = _grid_setup(tmp_path)
    r = _grid(tmp_path, s, q, labels)
    assert r.exit_code == 0, r.output
    assert "appended: 2" in r.output and "built: 2" in r.output
    r = _grid(tmp_path, s, q, labels)
    assert r.exit_code == 0, r.output
    assert "appended: 0" in r.output


def _state(s):
    from symsorter.marks.register import read_register
    from symsorter.marks.state import current_entries
    return {e.entry_id: e for e in current_entries(read_register(register_path(s))[1])}


def _stamp(labels, cls, time):
    d = json.loads(labels.read_text(encoding="utf-8"))
    d["annotations"] = [{"id": 1, "image_id": 1, "category_id": 1,
                         "category_name": cls, "time": time}]
    labels.write_text(json.dumps(d), encoding="utf-8")


def test_grid_label_changed_answer_appends_a_new_row(tmp_path):
    s, q, labels = _grid_setup(tmp_path, answers=("turtle_deep",))
    assert "appended: 1" in _grid(tmp_path, s, q, labels).output
    _stamp(labels, "turtle_surface", "2099-01-01T00:00:00Z")
    r = _grid(tmp_path, s, q, labels)
    assert "appended: 1" in r.output, r.output
    e = _state(s)["e-1"]
    assert e.view == "surface" and e.certainty == "checked"


def test_grid_label_answer_changed_back_is_appended(tmp_path):
    s, q, labels = _grid_setup(tmp_path, answers=("turtle_deep",))
    _stamp(labels, "turtle_deep", "2098-01-01T00:00:00Z")
    assert "appended: 1" in _grid(tmp_path, s, q, labels).output
    for cls, day in (("waves", "2098-02-01"), ("turtle_deep", "2098-03-01")):
        _stamp(labels, cls, day + "T00:00:00Z")
        assert "appended: 1" in _grid(tmp_path, s, q, labels).output
    e = _state(s)["e-1"]
    assert e.label == "turtle" and e.view == "deep"
    assert "appended: 0" in _grid(tmp_path, s, q, labels).output


def test_grid_label_refuses_unstamped_labels_unless_allowed(tmp_path):
    s, q, labels = _grid_setup(tmp_path, reviewer_in_file=None)
    before = register_path(s).read_bytes()
    r = _grid(tmp_path, s, q, labels)
    assert r.exit_code == 1 and "without a reviewer id" in r.output
    assert register_path(s).read_bytes() == before
    r = _grid(tmp_path, s, q, labels, "--allow-unstamped")
    assert r.exit_code == 0 and "appended: 2" in r.output


def test_grid_label_needs_a_register(tmp_path):
    s, q, labels = _grid_setup(tmp_path)
    register_path(s).unlink()
    r = _grid(tmp_path, s, q, labels)
    assert r.exit_code == 1 and "no register for this survey" in r.output
    assert not register_path(s).exists()


def test_grid_label_reviewer_id_with_newline_is_refused(tmp_path):
    s, q, labels = _grid_setup(tmp_path)
    r = _grid(tmp_path, s, q, labels, reviewer="R-AAAA\n")
    assert r.exit_code == 1 and "R-XXXX" in r.output


def test_grid_label_malformed_queue_item_is_refused(tmp_path):
    s, q, labels = _grid_setup(tmp_path)
    before = register_path(s).read_bytes()
    t = json.loads((q / "marks_queue.json").read_text(encoding="utf-8"))
    t["items"][0]["entry_id"] = 5
    (q / "marks_queue.json").write_text(json.dumps(t), encoding="utf-8")
    r = _grid(tmp_path, s, q, labels)
    assert r.exit_code == 1 and "not a validation queue" in r.output
    assert len([x for x in r.output.splitlines() if x.strip()]) == 1
    assert register_path(s).read_bytes() == before


def test_grid_label_prints_image_mismatch(tmp_path):
    s, q, labels = _grid_setup(tmp_path)
    t = json.loads((q / "marks_queue.json").read_text(encoding="utf-8"))
    t["items"][0]["image"] = STEM_B.replace("0042", "0043")
    (q / "marks_queue.json").write_text(json.dumps(t), encoding="utf-8")
    r = _grid(tmp_path, s, q, labels)
    assert "image_mismatch: 1" in r.output and "appended: 1" in r.output


def test_grid_label_dry_run_writes_nothing(tmp_path):
    s, q, labels = _grid_setup(tmp_path)
    before = register_path(s).read_bytes()
    r = _grid(tmp_path, s, q, labels, "--dry-run")
    assert r.exit_code == 0 and "built: 2" in r.output
    assert "appended: 0" in r.output
    assert register_path(s).read_bytes() == before


def test_grid_label_refuses_labels_saved_by_another_reviewer(tmp_path):
    s, q, labels = _grid_setup(tmp_path, reviewer_in_file="R-BBBB")
    before = register_path(s).read_bytes()
    r = _grid(tmp_path, s, q, labels)
    assert r.exit_code == 1
    assert "different reviewer" in r.output and "R-BBBB" not in r.output
    assert register_path(s).read_bytes() == before


def test_grid_label_refuses_a_queue_made_for_another_reviewer_or_survey(tmp_path):
    s, q, labels = _grid_setup(tmp_path, table_reviewer="R-BBBB")
    assert _grid(tmp_path, s, q, labels).exit_code == 1
    s, q, labels = _grid_setup(tmp_path, table_survey="ZZZB_20200102T0900")
    before = register_path(s).read_bytes()
    assert _grid(tmp_path, s, q, labels).exit_code == 1
    assert register_path(s).read_bytes() == before


def test_grid_label_unknown_class_exits_2_and_is_listed(tmp_path):
    s, q, labels = _grid_setup(tmp_path, answers=("turtle_deep", "mystery"))
    r = _grid(tmp_path, s, q, labels)
    assert r.exit_code == 2
    assert "unknown_class mystery: 1" in r.output and "appended: 1" in r.output


def test_grid_label_refuses_a_sealed_survey_before_opening_it(tmp_path):
    missing = tmp_path / SEALED
    r = _grid(tmp_path, missing, tmp_path / "q", tmp_path / "l.json")
    assert r.exit_code == 1
    assert "sealed" in r.output.lower()
    assert "no such" not in r.output.lower()


def test_grid_label_refuses_paths_inside_a_sealed_folder(tmp_path):
    s, q, labels = _grid_setup(tmp_path)
    sealed_dir = tmp_path / SEALED
    sealed_dir.mkdir()
    for kind in ("labels", "queue"):
        a = sealed_dir / "classifications.json" if kind == "labels" else labels
        b = sealed_dir if kind == "queue" else q
        r = _grid(tmp_path, s, b, a)
        assert r.exit_code == 1 and "sealed" in r.output, r.output


def test_grid_label_requires_its_options_and_a_valid_reviewer(tmp_path):
    s, q, labels = _grid_setup(tmp_path)
    base = ["marks-import", "--source", "grid_label", "--survey", str(s),
            "--sealed", str(_sealed_file(tmp_path))]
    full = ["--labels", str(labels), "--queue", str(q), "--reviewer", "R-AAAA"]
    for drop in range(0, 6, 2):
        args = base + full[:drop] + full[drop + 2:]
        assert runner.invoke(app, args).exit_code == 1, args
    r = _grid(tmp_path, s, q, labels, reviewer="observer")
    assert r.exit_code == 1


def test_grid_label_options_are_refused_for_other_sources(tmp_path):
    s = _survey(tmp_path, [_shp("turtle_deep", "point", [[10, 10]])])
    for extra in (["--labels", "x"], ["--queue", "x"], ["--reviewer", "R-AAAA"]):
        r = _import(tmp_path, s, *extra)
        assert r.exit_code == 1, extra
    assert not register_path(s).exists()


def test_grid_label_needs_no_import_order(tmp_path):
    s, q, labels = _grid_setup(tmp_path)
    assert _grid(tmp_path, s, q, labels).exit_code == 0
    r = _import(tmp_path, s)  # survey_mark still runs
    assert "sorted_thumb rows" not in r.output
