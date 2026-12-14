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


def _row(image, pts, entry_id, label="turtle"):
    return schema.make_row(
        survey=OPEN, image=image, shape="box", points=pts, label=label,
        certainty="original", by="t", source_kind="k", source_ref=entry_id,
        time="2026-01-01T00:00:00Z", entry_id=entry_id)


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
