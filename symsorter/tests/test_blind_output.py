"""Slice images, slices.csv, report, set card, and the gpg-only key writer."""
import csv
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from symsorter.blind.output import (
    KeyWriter,
    check_recipient,
    load_dets_manifest,
    load_model_card,
    sha256_file,
    write_report,
    write_set_card,
    write_slice,
    write_slices_csv,
)

RECIPIENT = "blind-test@example.invalid"
SLICE_COLUMNS = [
    "slice_uuid",
    "review_uuids",
    "stratum",
    "survey_index",
    "order",
    "pi",
    "w",
    "oceane_turtles",
    "predictor_score",
]


def _card():
    return {
        "schema": "symsorter.model_card/1",
        "name": "detector",
        "weights_sha256": "ab" * 32,
        "train_run": "run-1",
        "train_lists": [{"path": "lists/a.txt", "sha256": "cd" * 32}],
        "chosen_by": "nick",
        "date": "2026-12-05",
    }


def _manifest():
    return {
        "schema": "symsorter.dets_manifest/1",
        "card_sha256": "ab" * 32,
        "weights_sha256": "ab" * 32,
        "thr": 0.25,
        "script": "score.py",
        "script_commit": "abc123",
        "date": "2026-12-05",
        "flights": {"flight-a": {"frames": 10, "lines": 2}},
    }


def _set_card():
    return {
        "set_uuid": "set-1",
        "created": "2026-12-05T00:00:00Z",
        "git_commit": "abc123",
        "cli_version": "0.1.0",
        "predictor": {"name": "detector", "sha256": "ab" * 32},
        "golden_reject": ["v1", "v2"],
        "encoder": "dino",
        "budget": 1900,
        "shares": {"M": 0.25, "N": 0.25, "R": 0.5},
        "lam": 0.3,
        "eps": 0.01,
        "double": 0.25,
        "review_uuids": ["r1", "r2", "r3", "r4"],
        "slices_csv_sha256": "cd" * 32,
        "key_sha256": "ef" * 32,
    }


@pytest.fixture(scope="module")
def gnupg_home(tmp_path_factory):
    if shutil.which("gpg") is None:
        pytest.skip("gpg missing")
    home = tmp_path_factory.mktemp("gnupg")
    home.chmod(0o700)
    env = os.environ.copy()
    env["GNUPGHOME"] = str(home)
    proc = subprocess.run(
        [
            "gpg",
            "--batch",
            "--passphrase",
            "",
            "--quick-gen-key",
            RECIPIENT,
            "default",
            "default",
            "never",
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        pytest.fail(proc.stderr or proc.stdout or "gpg --quick-gen-key failed")
    return home


@pytest.fixture
def gpg_env(gnupg_home, monkeypatch):
    monkeypatch.setenv("GNUPGHOME", str(gnupg_home))
    return gnupg_home


def _decrypt(path: Path) -> bytes:
    proc = subprocess.run(
        ["gpg", "--batch", "--yes", "--decrypt", str(path)],
        check=True,
        capture_output=True,
    )
    return proc.stdout


def test_key_roundtrip(gpg_env, tmp_path):
    path = tmp_path / "key.jsonl.gpg"
    records = [{"slice": "abc", "cell": [1, 2]}, {"slice": "def", "n": 2}]
    with KeyWriter(path, RECIPIENT) as writer:
        for record in records:
            writer.write(record)
    lines = [json.loads(line) for line in _decrypt(path).decode().splitlines() if line]
    assert lines == records


def test_key_plaintext_never_on_disk(gpg_env, tmp_path):
    marker = "PLAINTEXTMARKER" + ("b7e1c4" * 12)
    path = tmp_path / "out" / "key.jsonl.gpg"
    with KeyWriter(path, RECIPIENT) as writer:
        writer.write({"secret": marker})
    assert path.is_file() and path.stat().st_size > 0
    needle = marker.encode("utf-8")
    roots = [tmp_path, gpg_env]
    for root in roots:
        for found in root.rglob("*"):
            if found.is_file():
                assert needle not in found.read_bytes()


def test_bad_recipient_refuses_before_work(gpg_env, tmp_path):
    out = tmp_path / "out"
    check_recipient(RECIPIENT)
    with pytest.raises(ValueError):
        check_recipient("")
    with pytest.raises(ValueError):
        check_recipient("nobody@example.invalid")
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []


def test_slice_has_no_metadata(tmp_path):
    src = tmp_path / "frame.jpg"
    image = Image.new("RGB", (900, 900), (8, 16, 24))
    for y in range(50, 82):
        for x in range(100, 132):
            image.putpixel((x, y), (255, 0, 0))
    for y in range(770, 802):
        for x in range(820, 852):
            image.putpixel((x, y), (0, 0, 255))
    exif = Image.Exif()
    exif[0x0132] = "2026:12:05 12:00:00"
    gps = exif.get_ifd(0x8825)
    gps[0x0001] = "S"
    gps[0x0002] = (10.0, 20.0, 30.0)
    gps[0x0003] = "E"
    gps[0x0004] = (40.0, 50.0, 60.0)
    xmp = (
        b'<?xpacket begin="\xef\xbb\xbf" id="W5M0MpCehiHzreSzNTczkc9d"?>'
        b'<x:xmpmeta xmlns:x="adobe:ns:meta/"></x:xmpmeta>'
        b'<?xpacket end="w"?>'
    )
    image.save(
        src,
        format="JPEG",
        quality=95,
        exif=exif,
        icc_profile=b"\x00" * 128,
        xmp=xmp,
    )
    with Image.open(src) as source:
        assert len(source.getexif()) > 0
        assert source.info.get("icc_profile")
        assert source.info.get("xmp") or any(
            key.lower().endswith("xmp") or key == "XML:com.adobe.xmp"
            for key in source.info
        )
    out = tmp_path / "slice.jpg"
    write_slice(src, 100, 50, out)
    with Image.open(out) as got:
        assert got.size == (752, 752)
        assert len(got.getexif()) == 0
        assert "icc_profile" not in got.info
        assert "exif" not in got.info
        assert "xmp" not in got.info
        assert not any("xmp" in key.lower() for key in got.info)
        red = got.getpixel((16, 16))
        blue = got.getpixel((736, 736))
        assert red[0] > 200 and red[1] < 40 and red[2] < 40
        assert blue[2] > 200 and blue[0] < 40 and blue[1] < 40


def test_slices_csv_header_and_columns(tmp_path):
    path = tmp_path / "slices.csv"
    write_slices_csv(
        path,
        [
            {
                "slice_uuid": "s1",
                "review_uuids": ["r1", "r2"],
                "stratum": "M",
                "survey_index": 1,
                "order": 0,
                "pi": 0.5,
                "w": 0.25,
                "oceane_turtles": 2,
                "predictor_score": 0.8,
            }
        ],
    )
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# symsorter.blind_slices/1"
    reader = csv.DictReader(lines[1:])
    assert reader.fieldnames == SLICE_COLUMNS
    row = next(reader)
    assert row["slice_uuid"] == "s1"
    assert row["review_uuids"] == "r1;r2"
    assert row["stratum"] == "M"
    assert row["survey_index"] == "1"
    assert row["order"] == "0"
    assert row["oceane_turtles"] == "2"
    assert float(row["pi"]) == 0.5
    assert float(row["w"]) == 0.25
    assert float(row["predictor_score"]) == 0.8


def test_report_adds_schema(tmp_path):
    report = {"surveys_used": 1, "surveys_excluded": 0}
    write_report(tmp_path / "report.json", report)
    raw = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert raw["schema"] == "symsorter.blind_slices/1"
    assert raw["surveys_used"] == 1
    assert "schema" not in report


def test_sha256_file(tmp_path):
    path = tmp_path / "blob.bin"
    path.write_bytes(b"abc")
    assert sha256_file(path) == hashlib.sha256(b"abc").hexdigest()


def test_model_card_and_manifest_validation(tmp_path):
    card_path = tmp_path / "model.json"
    card_path.write_text(json.dumps(_card()), encoding="utf-8")
    loaded = load_model_card(card_path)
    assert loaded["name"] == "detector"
    assert loaded["schema"] == "symsorter.model_card/1"

    missing = _card()
    del missing["weights_sha256"]
    card_path.write_text(json.dumps(missing), encoding="utf-8")
    with pytest.raises(ValueError):
        load_model_card(card_path)

    wrong = _card()
    wrong["schema"] = "other/1"
    card_path.write_text(json.dumps(wrong), encoding="utf-8")
    with pytest.raises(ValueError):
        load_model_card(card_path)

    bad_lists = _card()
    bad_lists["train_lists"] = [{"path": "lists/a.txt"}]
    card_path.write_text(json.dumps(bad_lists), encoding="utf-8")
    with pytest.raises(ValueError):
        load_model_card(card_path)

    dets = tmp_path / "dets"
    dets.mkdir()
    with pytest.raises(ValueError):
        load_dets_manifest(dets)

    (dets / "manifest.json").write_text(json.dumps(_manifest()), encoding="utf-8")
    manifest = load_dets_manifest(dets)
    assert manifest["schema"] == "symsorter.dets_manifest/1"
    assert manifest["flights"]["flight-a"]["frames"] == 10

    dropped = _manifest()
    del dropped["script_commit"]
    (dets / "manifest.json").write_text(json.dumps(dropped), encoding="utf-8")
    with pytest.raises(ValueError):
        load_dets_manifest(dets)

    bad_flights = _manifest()
    bad_flights["flights"] = {"flight-a": {"frames": 10}}
    (dets / "manifest.json").write_text(json.dumps(bad_flights), encoding="utf-8")
    with pytest.raises(ValueError):
        load_dets_manifest(dets)


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for key, value in obj.items():
            yield from _strings(key)
            yield from _strings(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _strings(value)


def test_set_card_has_no_paths_or_survey_names(tmp_path):
    set_dir = tmp_path / "set"
    write_set_card(set_dir, _set_card())
    raw = json.loads((set_dir / "set.json").read_text(encoding="utf-8"))
    readme = (set_dir / "README.md").read_text(encoding="utf-8")
    assert raw["schema"] == "symsorter.blind_set/1"
    assert raw["set_uuid"] == "set-1"
    assert "never train on this set; one scoring per final model" in readme
    assert "benchmark_uses.jsonl" in readme
    assert "sequential Poisson" in readme
    assert "blind" in readme.lower()
    for text in _strings(raw):
        if text == "symsorter.blind_set/1":
            continue
        assert "/" not in text
        assert "\\" not in text
    assert "/" not in readme
    assert "\\" not in readme
    for key in _strings(list(raw)):
        assert "survey" not in key.lower()

    leaked = _set_card()
    leaked["note"] = "country/site/flight"
    bad = tmp_path / "bad-path"
    with pytest.raises(ValueError):
        write_set_card(bad, leaked)
    assert not (bad / "set.json").exists()
    assert not (bad / "README.md").exists()

    named = _set_card()
    named["survey"] = "SyntheticSite"
    bad_name = tmp_path / "bad-name"
    with pytest.raises(ValueError):
        write_set_card(bad_name, named)
    assert not (bad_name / "set.json").exists()
