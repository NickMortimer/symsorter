"""Sealed-survey scoring. Synthetic folders and a fake predictor only."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from symsorter.blind.output import load_dets_manifest, sha256_file
from symsorter.blind.scoring import (
    card_weights,
    count_frames,
    count_lines,
    plan_flights,
    run_all,
)

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_KEYS = {
    "schema",
    "card_sha256",
    "weights_sha256",
    "thr",
    "script",
    "script_commit",
    "settings",
    "date",
    "flights",
}


def _cli():
    path = ROOT / "scripts" / "blind" / "score_sealed.py"
    spec = importlib.util.spec_from_file_location("score_sealed", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _card(tmp_path, *, sha=None):
    model_dir = tmp_path / "frozen"
    model_dir.mkdir()
    weights = model_dir / "weights.pt"
    payload = b"not-a-real-weight"
    weights.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    card = {
        "schema": "symsorter.model_card/1",
        "name": "detector",
        "weights_sha256": digest if sha is None else sha,
        "train_run": "run-1",
        "train_lists": [{"path": "lists/a.txt", "sha256": "cd" * 32}],
        "chosen_by": "nick",
        "date": "2026-12-05",
    }
    path = model_dir / "model.json"
    path.write_text(json.dumps(card), encoding="utf-8")
    return path, weights, digest


def _surveys(tmp_path, rows):
    """rows: (country/site/flight, frame count). None skips creating the folder."""
    root = tmp_path / "root"
    lines = ["# comment"]
    for line, count in rows:
        lines.append(line)
        if count is None:
            continue
        folder = root.joinpath(*line.split("/"))
        folder.mkdir(parents=True)
        for index in range(count):
            (folder / f"f{index}.jpg").write_bytes(b"\xff\xd8")
    surveys = tmp_path / "surveys.txt"
    surveys.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return root, surveys


def _argv(surveys, root, card, dets):
    return [
        "--surveys", str(surveys),
        "--survey-root", str(root),
        "--card", str(card),
        "--dets-dir", str(dets),
    ]


def _write_frames(folder, out):
    frames = sorted(path.name for path in Path(folder).iterdir() if path.suffix.lower() == ".jpg")
    with Path(out).open("a", encoding="utf-8") as handle:
        for name in frames:
            handle.write(json.dumps({"frame": name, "wh": [8, 8], "dets": []}) + "\n")


def _completing_predict(calls):
    def predict(folder, weights, out_jsonl, thr, log_path):
        calls.append(Path(folder).name)
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text("predictor\n", encoding="utf-8")
        _write_frames(folder, out_jsonl)
        return 0

    return predict


def _head():
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
    ).strip()


def test_rerun_resumes_after_failure(tmp_path):
    root, surveys = _surveys(tmp_path, [
        ("AU/SITEONE/FLIGHTA", 3),
        ("AU/SITEONE/FLIGHTB", 2),
    ])
    planned, excluded, missing = plan_flights(surveys, [root], ["*/GRAV/*"])
    assert [name for name, _folder in planned] == ["FLIGHTA", "FLIGHTB"]
    assert excluded == 0 and missing == 0
    card, weights, digest = _card(tmp_path)
    dets = tmp_path / "dets"
    calls = []

    def predict(folder, weights_path, out_jsonl, thr, log_path):
        folder = Path(folder)
        out_jsonl = Path(out_jsonl)
        calls.append(folder.name)
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text("predictor\n", encoding="utf-8")
        frames = sorted(path.name for path in folder.iterdir() if path.suffix.lower() == ".jpg")
        good, done = [], set()
        if out_jsonl.exists():
            for line in out_jsonl.read_text(encoding="utf-8").splitlines():
                try:
                    done.add(json.loads(line)["frame"])
                    good.append(line)
                except (json.JSONDecodeError, KeyError, TypeError):
                    pass
            out_jsonl.write_text("".join(line + "\n" for line in good), encoding="utf-8")
        remaining = [name for name in frames if name not in done]
        if folder.name == "FLIGHTA" and calls.count("FLIGHTA") == 1:
            with out_jsonl.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"frame": remaining[0]}) + "\n")
                handle.write("{torn")
            return 1
        with out_jsonl.open("a", encoding="utf-8") as handle:
            for name in remaining:
                handle.write(json.dumps({"frame": name}) + "\n")
        return 0

    run_all(
        planned, dets, weights, 0.2, predict,
        card_sha=sha256_file(card), weights_sha=digest, commit="abc123",
    )
    manifest = json.loads((dets / "manifest.json").read_text(encoding="utf-8"))
    assert calls == ["FLIGHTA"]
    assert manifest["flights"] == {"FLIGHTA": {"frames": 3, "lines": 1}}
    assert count_lines(dets / "FLIGHTA.jsonl") == 1
    assert not (dets / "FLIGHTB.jsonl").exists()

    run_all(
        planned, dets, weights, 0.2, predict,
        card_sha=sha256_file(card), weights_sha=digest, commit="abc123",
    )
    manifest = json.loads((dets / "manifest.json").read_text(encoding="utf-8"))
    assert calls == ["FLIGHTA", "FLIGHTA", "FLIGHTB"]
    assert manifest["flights"] == {
        "FLIGHTA": {"frames": 3, "lines": 3},
        "FLIGHTB": {"frames": 2, "lines": 2},
    }
    assert count_lines(dets / "FLIGHTA.jsonl") == 3
    assert count_lines(dets / "FLIGHTB.jsonl") == 2


def test_weights_sha_mismatch_refused(tmp_path, capsys):
    root, surveys = _surveys(tmp_path, [("AU/SITEONE/FLIGHTA", 1)])
    card, _weights, digest = _card(tmp_path, sha="ab" * 32)
    assert digest != "ab" * 32
    dets = tmp_path / "dets"
    calls = []
    code = _cli().main(
        _argv(surveys, root, card, dets),
        predict=_completing_predict(calls),
        git_status=lambda: "",
    )
    assert code != 0
    assert calls == []
    assert not dets.exists() or not (dets / "manifest.json").exists()
    with pytest.raises(ValueError, match="sha256"):
        card_weights(card)


def test_dirty_tree_refused(tmp_path, capsys):
    root, surveys = _surveys(tmp_path, [("AU/SITEONE/FLIGHTA", 1)])
    card, _weights, _digest = _card(tmp_path)
    dets = tmp_path / "dets"
    calls = []
    argv = _argv(surveys, root, card, dets)

    code = _cli().main(
        argv, predict=_completing_predict(calls),
        git_status=lambda: "?? scripts/blind/predict_fast.py\n",
    )
    err = capsys.readouterr().err
    assert code != 0 and calls == []
    assert "scripts/blind" in err
    assert "FLIGHTA" not in err

    code = _cli().main(
        argv, predict=_completing_predict(calls),
        git_status=lambda: " M symsorter/blind/scoring.py\n",
    )
    err = capsys.readouterr().err
    assert code != 0 and calls == []
    assert "scoring.py" in err

    code = _cli().main(
        argv, predict=_completing_predict(calls),
        git_status=lambda: " M README.md\n",
    )
    out = capsys.readouterr().out
    assert code == 0 and calls == ["FLIGHTA"]
    assert "FLIGHTA" not in out


def test_missing_survey_counted(tmp_path, capsys):
    root, surveys = _surveys(tmp_path, [
        ("AU/SITEONE/FLIGHTA", 2),
        ("AU/SITEONE/NOTHERE", None),
    ])
    planned, excluded, missing = plan_flights(surveys, [root], ["*/GRAV/*"])
    assert [name for name, _folder in planned] == ["FLIGHTA"]
    assert excluded == 0 and missing == 1
    card, _weights, _digest = _card(tmp_path)
    dets = tmp_path / "dets"
    calls = []
    code = _cli().main(
        _argv(surveys, root, card, dets),
        predict=_completing_predict(calls),
        git_status=lambda: "",
    )
    out = capsys.readouterr().out
    assert calls == ["FLIGHTA"]
    assert code != 0
    assert "missing 1" in out
    assert "NOTHERE" not in out
    assert "survey 1/1: frames 2, lines 2, complete" in out
    manifest = json.loads((dets / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["flights"] == {"FLIGHTA": {"frames": 2, "lines": 2}}


def test_empty_flight_incomplete(tmp_path, capsys):
    root, surveys = _surveys(tmp_path, [("AU/SITEONE/FLIGHTA", 0)])
    folder = root / "AU" / "SITEONE" / "FLIGHTA"
    (folder / "note.txt").write_text("ignore\n", encoding="utf-8")
    (folder / "skip.jpeg").write_bytes(b"\xff\xd8")
    nested = folder / "nested"
    nested.mkdir()
    (nested / "hidden.jpg").write_bytes(b"\xff\xd8")
    assert count_frames(folder) == 0
    card, _weights, _digest = _card(tmp_path)
    dets = tmp_path / "dets"
    calls = []
    code = _cli().main(
        _argv(surveys, root, card, dets),
        predict=_completing_predict(calls),
        git_status=lambda: "",
    )
    out = capsys.readouterr().out
    assert calls == []
    assert code != 0
    assert "survey 1/1: frames 0, lines 0, incomplete" in out
    assert "FLIGHTA" not in out
    manifest = json.loads((dets / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["flights"] == {"FLIGHTA": {"frames": 0, "lines": 0}}


def test_manifest_keys_exact(tmp_path, capsys):
    root, surveys = _surveys(tmp_path, [("AU/SITEONE/FLIGHTA", 1)])
    folder = root / "AU" / "SITEONE" / "FLIGHTA"
    (folder / "Extra.JPG").write_bytes(b"\xff\xd8")
    assert count_frames(folder) == 2
    card, _weights, digest = _card(tmp_path)
    dets = tmp_path / "dets"
    code = _cli().main(
        _argv(surveys, root, card, dets),
        predict=_completing_predict([]),
        git_status=lambda: "",
    )
    assert code == 0
    data = json.loads((dets / "manifest.json").read_text(encoding="utf-8"))
    assert set(data) == MANIFEST_KEYS
    assert data["schema"] == "symsorter.dets_manifest/1"
    assert data["script"] == "scripts/blind/predict_fast.py"
    assert data["script_commit"] == _head()
    assert data["card_sha256"] == sha256_file(card)
    assert data["weights_sha256"] == digest
    assert data["thr"] == 0.2
    assert set(data["flights"]["FLIGHTA"]) == {"frames", "lines"}
    assert data["flights"]["FLIGHTA"] == {"frames": 2, "lines": 2}
    capsys.readouterr()


def test_manifest_loads_with_load_dets_manifest(tmp_path, capsys):
    root, surveys = _surveys(tmp_path, [("AU/SITEONE/FLIGHTA", 1)])
    card, _weights, _digest = _card(tmp_path)
    dets = tmp_path / "dets"
    code = _cli().main(
        _argv(surveys, root, card, dets) + ["--thr", "0.25"],
        predict=_completing_predict([]),
        git_status=lambda: "",
    )
    assert code == 0
    loaded = load_dets_manifest(dets)
    assert loaded["schema"] == "symsorter.dets_manifest/1"
    assert loaded["thr"] == 0.25
    assert loaded["flights"]["FLIGHTA"]["frames"] == 1
    assert loaded["flights"]["FLIGHTA"]["lines"] == 1
    capsys.readouterr()


def test_excluded_grav_not_run(tmp_path, capsys):
    root, surveys = _surveys(tmp_path, [
        ("AU/SITEONE/FLIGHTA", 1),
        ("X/GRAV/HIDDENFLIGHT", None),
    ])
    grav = root / "X" / "GRAV" / "HIDDENFLIGHT"
    grav.mkdir(parents=True)
    (grav / "SECRET.txt").write_text("do-not-open\n", encoding="utf-8")
    (grav / "frame.jpg").write_bytes(b"\xff\xd8")
    planned, excluded, missing = plan_flights(surveys, [root], ())
    assert [name for name, _folder in planned] == ["FLIGHTA"]
    assert excluded == 1 and missing == 0
    card, _weights, _digest = _card(tmp_path)
    dets = tmp_path / "dets"
    calls = []
    code = _cli().main(
        _argv(surveys, root, card, dets),
        predict=_completing_predict(calls),
        git_status=lambda: "",
    )
    out = capsys.readouterr().out
    assert code == 0
    assert calls == ["FLIGHTA"]
    assert not (dets / "HIDDENFLIGHT.jsonl").exists()
    assert "HIDDENFLIGHT" not in out
    assert "GRAV" not in out
    assert "excluded 1" in out


def test_output_names_by_flight(tmp_path, capsys):
    root, surveys = _surveys(tmp_path, [("AU/SITEONE/ZZFLIGHTTOKEN", 1)])
    card, _weights, _digest = _card(tmp_path)
    dets = tmp_path / "dets"
    seen = {}

    def predict(folder, weights, out_jsonl, thr, log_path):
        seen["out"] = Path(out_jsonl).name
        seen["log"] = Path(log_path).name
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text("ZZFLIGHTTOKEN ZZFRAMETOKEN.jpg\n", encoding="utf-8")
        _write_frames(folder, out_jsonl)
        return 0

    code = _cli().main(
        _argv(surveys, root, card, dets),
        predict=predict,
        git_status=lambda: "",
    )
    assert code == 0
    assert seen["out"] == "ZZFLIGHTTOKEN.jsonl"
    assert seen["log"] == "1.log"
    assert (dets / "ZZFLIGHTTOKEN.jsonl").is_file()
    assert (dets / "logs" / "1.log").is_file()
    assert not (dets / "logs" / "ZZFLIGHTTOKEN.log").exists()
    capsys.readouterr()


def test_cli_prints_no_names(tmp_path, capsys):
    root, surveys = _surveys(tmp_path, [("AU/SITEONE/ZZFLIGHTTOKEN", 1)])
    folder = root / "AU" / "SITEONE" / "ZZFLIGHTTOKEN"
    (folder / "f0.jpg").unlink()
    (folder / "ZZFRAMETOKEN.jpg").write_bytes(b"\xff\xd8")
    card, _weights, _digest = _card(tmp_path)
    dets = tmp_path / "dets"

    def predict(folder, weights, out_jsonl, thr, log_path):
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        Path(log_path).write_text(
            "scoring ZZFLIGHTTOKEN ZZFRAMETOKEN.jpg\n", encoding="utf-8",
        )
        _write_frames(folder, out_jsonl)
        return 0

    code = _cli().main(
        _argv(surveys, root, card, dets),
        predict=predict,
        git_status=lambda: "",
    )
    captured = capsys.readouterr()
    assert code == 0
    assert captured.out.splitlines() == ["survey 1/1: frames 1, lines 1, complete"]
    assert "ZZFLIGHTTOKEN" not in captured.out
    assert "ZZFRAMETOKEN" not in captured.out
    assert "ZZFLIGHTTOKEN" not in captured.err
    log = (dets / "logs" / "1.log").read_text(encoding="utf-8")
    assert "ZZFLIGHTTOKEN" in log and "ZZFRAMETOKEN" in log


def test_limit_marks_flight_incomplete(tmp_path, capsys):
    root, surveys = _surveys(tmp_path, [("AU/SITEONE/FLIGHTA", 2)])
    card, _weights, _digest = _card(tmp_path)
    dets = tmp_path / "dets"
    code = _cli().main(
        _argv(surveys, root, card, dets) + ["--limit", "1"],
        predict=_completing_predict([]),
        git_status=lambda: "",
    )
    out = capsys.readouterr().out
    assert code != 0
    assert "survey 1/1: frames 2, lines 2, incomplete" in out
    manifest = json.loads((dets / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["flights"]["FLIGHTA"] == {"frames": 2, "lines": 2}


def test_manifest_records_run_settings(tmp_path):
    from symsorter.blind.scoring import write_manifest
    path = write_manifest(tmp_path, "c", "w", 0.2, "abc", {})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["settings"] == {"compile": True, "dtype": "float16", "batch": 26}
