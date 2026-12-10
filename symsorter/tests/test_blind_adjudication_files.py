"""Adjudication project, answer rows, and gpg jsonl reader. Synthetic data only."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from symsorter.blind.adjudication_files import (
    ANSWERS,
    AdjPoint,
    AdjProject,
    AdjRow,
    append_adj_row,
    first_unanswered,
    load_adj_project,
    load_adj_rows,
    read_gpg_jsonl,
    save_adj_project,
)
from symsorter.blind.output import KeyWriter

RECIPIENT = "blind-test@example.invalid"
PROJECT_KEYS = {
    "schema", "set_uuid", "adjudication_uuid", "judge", "points", "legend",
}
POINT_KEYS = {"point", "image", "x", "y"}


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


def test_read_gpg_jsonl_roundtrip(gpg_env, tmp_path):
    path = tmp_path / "key.jsonl.gpg"
    marker = "PLAINTEXTMARKER" + ("c3a91e" * 12)
    records = [{"slice": "abc", "secret": marker}, {"slice": "def", "n": 2}]
    with KeyWriter(path, RECIPIENT) as writer:
        for record in records:
            writer.write(record)
    assert read_gpg_jsonl(path) == records
    needle = marker.encode("utf-8")
    for found in tmp_path.rglob("*"):
        if found.is_file():
            assert needle not in found.read_bytes()


def test_read_gpg_wrong_key_raises(gpg_env, tmp_path, monkeypatch):
    path = tmp_path / "key.jsonl.gpg"
    with KeyWriter(path, RECIPIENT) as writer:
        writer.write({"a": 1})
    other = tmp_path / "empty-gnupg"
    other.mkdir(mode=0o700)
    monkeypatch.setenv("GNUPGHOME", str(other))
    with pytest.raises(ValueError) as exc:
        read_gpg_jsonl(path)
    message = str(exc.value)
    assert message
    assert "secret key" in message.lower() or "decrypt" in message.lower()


def test_adj_project_roundtrip_exact_keys(tmp_path):
    image = tmp_path / "images" / "abc.jpg"
    image.parent.mkdir()
    image.write_bytes(b"\xff\xd8\xff\xd9")
    legend = {"turtle_surface": "legend/turtle_surface.jpg", "not_animal": None}
    project = AdjProject(
        set_uuid="set-1",
        adjudication_uuid="adj-1",
        judge="R-7Q4K",
        points=(AdjPoint("p1", "images/abc.jpg", 10.5, 20.25),),
        legend=legend,
    )
    save_adj_project(tmp_path, project)
    raw = json.loads((tmp_path / "project.json").read_text(encoding="utf-8"))
    assert set(raw) == PROJECT_KEYS
    assert raw["schema"] == "symsorter.adjudication_project/2"
    assert set(raw["points"][0]) == POINT_KEYS
    loaded = load_adj_project(tmp_path)
    assert loaded == project
    assert set(ANSWERS) == {"1", "2", "3", "4", "5", "6", "N", "U"}


def test_adj_rows_last_wins(tmp_path):
    path = tmp_path / "adjudication.jsonl"
    first = AdjRow("p1", "set-1", "adj-1", "R-7Q4K", "turtle_surface", "t1", 1.5)
    other = AdjRow("p2", "set-1", "adj-1", "R-7Q4K", "not_animal", "t2", 0.4)
    replacement = AdjRow("p1", "set-1", "adj-1", "R-7Q4K", "turtle_deep", "t3", 3.0)
    append_adj_row(path, first)
    append_adj_row(path, other)
    append_adj_row(path, replacement)
    rows = load_adj_rows(path)
    assert rows == {"p1": replacement, "p2": other}
    text = path.read_text(encoding="utf-8")
    assert text.count("\n") == 3


def test_unknown_answer_raises(tmp_path):
    path = tmp_path / "adjudication.jsonl"
    path.write_text(
        json.dumps({
            "schema": "symsorter.adjudication/2",
            "point": "p1",
            "set_uuid": "set-1",
            "adjudication_uuid": "adj-1",
            "judge": "R-7Q4K",
            "answer": "bird",
            "time": "t1",
            "seconds": 1.0,
        }) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="answer"):
        load_adj_rows(path)


def test_first_unanswered():
    points = (
        AdjPoint("p1", "images/a.jpg", 1.0, 2.0),
        AdjPoint("p2", "images/b.jpg", 3.0, 4.0),
        AdjPoint("p3", "images/c.jpg", 5.0, 6.0),
    )
    project = AdjProject("set-1", "adj-1", "R-7Q4K", points, {})
    assert first_unanswered(project, {}) == 0
    rows = {
        "p1": AdjRow("p1", "set-1", "adj-1", "R-7Q4K", "ray", "t", 1.0),
    }
    assert first_unanswered(project, rows) == 1
    rows["p2"] = AdjRow("p2", "set-1", "adj-1", "R-7Q4K", "shark", "t", 1.0)
    rows["p3"] = AdjRow("p3", "set-1", "adj-1", "R-7Q4K", "cant_tell", "t", 1.0)
    assert first_unanswered(project, rows) is None
