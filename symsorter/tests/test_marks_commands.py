import csv
import json

from typer.testing import CliRunner

from symsorter.cli import app
from symsorter.marks import schema
from symsorter.marks.register import append_rows, register_path

runner = CliRunner()
OPEN = "ZZZB_20200101T0900"
SEALED = "ZZZA_20200101T0900"


def _sealed_file(tmp_path):
    p = tmp_path / "sealed.txt"
    p.write_text(SEALED + "\n", encoding="utf-8")
    return p


def _survey(tmp_path, shapes):
    d = tmp_path / OPEN
    d.mkdir()
    (d / "IMG_1.json").write_text(json.dumps({"shapes": shapes}), encoding="utf-8")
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
    assert "written: 2" in r.output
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
        _row("IMG_1", [[0, 0], [100, 100]], "k1"),
        _row("IMG_2", [[0, 0], [100, 100]], "m1"),
    ])
    dets = tmp_path / "dets.jsonl"
    dets.write_text(json.dumps({"frame": "x/IMG_1.JPG", "dets": [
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
    assert obj["frame"] == "x/IMG_1.JPG" and len(obj["dets"]) == 1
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
        _row("IMG_Known", [[0, 0], [100, 100]], "k1", view="just_below"),
        _row("IMG_Missed", [[0, 0], [100, 100]], "m1", view="just_below"),
    ])
    dets = tmp_path / "dets.jsonl"
    dets.write_text(
        json.dumps({"frame": "a\\b/img_known.JPG", "dets": [[10, 10, 90, 90, 0.9]]})
        + "\n" + json.dumps({"frame": "Other_Frame.jpg",
                             "dets": [[1, 1, 5, 5, 0.5]]}) + "\n", encoding="utf-8")
    out = tmp_path / "out"
    r = runner.invoke(app, ["marks-match", "--detections", str(dets), "--survey",
                            str(s), "--sealed", str(_sealed_file(tmp_path)),
                            "--out", str(out)])
    assert r.exit_code == 0, r.output
    assert _csv(out / "known.csv")[0]["image"] == "IMG_Known"
    assert _csv(out / "new.csv")[0]["image"] == "Other_Frame"
    assert _csv(out / "missed.csv")[0]["image"] == "IMG_Missed"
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
        json.dumps({"frame": "a", "dets": [[1, 2, 3, 4]]}),
        '{"frame": "a", "dets": [[1, 2, 3, 4, NaN]]}',
        '{"frame": "a", "dets": [[1, 2, 3, Infinity, 0.5]]}',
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
