"""Permanent reviewer ids, the registry, and schema v2. Synthetic data only."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from symsorter.blind.adjudication_files import load_adj_project, load_adj_rows
from symsorter.blind.dots import (
    DotState,
    append_row,
    load_project,
    load_rows,
)
from symsorter.blind.reviewers import (
    ID_RE,
    add_reviewer,
    check_ids,
    load_registry,
    rename_reviewer,
)
from symsorter.cli import app
from symsorter.tests.test_blind_pipeline import _build_world, _run

ID_A = "R-7Q4K"
ID_B = "R-2M9D"
NAME_A = "ZebrinaQuillstone"
NAME_B = "MarrowtidePlover"
RECIPIENT = "blind-test@example.invalid"


def test_add_issues_valid_unique_id(tmp_path):
    path = tmp_path / "reviewers.jsonl"
    ids = [add_reviewer(path, f"person {i}") for i in range(100)]
    assert len(set(ids)) == 100
    assert all(ID_RE.fullmatch(rid) for rid in ids)
    assert len(load_registry(path)) == 100


def test_rename_last_line_wins(tmp_path):
    path = tmp_path / "reviewers.jsonl"
    rid = add_reviewer(path, "Ada")
    rename_reviewer(path, rid, "Ada Lovelace")
    rename_reviewer(path, rid, "A. Lovelace")
    assert load_registry(path) == {rid: "A. Lovelace"}
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [line["name"] for line in lines] == ["Ada", "Ada Lovelace", "A. Lovelace"]
    assert all(line["id"] == rid for line in lines)


def test_rename_unknown_raises(tmp_path):
    path = tmp_path / "reviewers.jsonl"
    add_reviewer(path, "Ada")
    with pytest.raises(KeyError):
        rename_reviewer(path, ID_A, "Nope")


def test_reviewer_cli_add_list_rename(tmp_path):
    registry = tmp_path / "reviewers.jsonl"
    runner = CliRunner()
    added = runner.invoke(app, ["reviewer", "add", "Ada", "--registry", str(registry)])
    assert added.exit_code == 0, added.output
    rid = added.output.strip()
    assert ID_RE.fullmatch(rid)
    listed = runner.invoke(app, ["reviewer", "list", "--registry", str(registry)])
    assert listed.exit_code == 0, listed.output
    assert listed.output == f"{rid}\tAda\n"
    renamed = runner.invoke(
        app, ["reviewer", "rename", rid, "Ada Lovelace", "--registry", str(registry)],
    )
    assert renamed.exit_code == 0, renamed.output
    listed = runner.invoke(app, ["reviewer", "list", "--registry", str(registry)])
    assert listed.output == f"{rid}\tAda Lovelace\n"


def test_unknown_reviewer_id_refused(tmp_path):
    registry = tmp_path / "reviewers.jsonl"
    registry.write_text(
        json.dumps({"id": "R-2222", "name": "Someone", "added": "2026-12-06T00:00:00+00:00"}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    result = CliRunner().invoke(app, [
        "blind-slices",
        "--surveys", str(tmp_path / "surveys.txt"),
        "--survey-root", str(tmp_path),
        "--dets-dir", str(tmp_path),
        "--golden-root", str(tmp_path),
        "--out", str(out),
        "--gpg-recipient", RECIPIENT,
        "--predictor-card", str(tmp_path / "model.json"),
        "--reviewers", f"{ID_A},{ID_B}",
        "--registry", str(registry),
    ])
    text = result.output or ""
    assert result.exit_code != 0
    assert ID_A in text and ID_B in text
    assert not out.exists()
    with pytest.raises(ValueError, match=ID_A):
        check_ids(registry, [ID_A, ID_B])


def test_v1_schema_refused(tmp_path):
    dot = tmp_path / "dot"
    dot.mkdir()
    (dot / "project.json").write_text(
        json.dumps({"schema": "symsorter.dot_project/1"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="symsorter.dot_project/2"):
        load_project(dot)

    review = tmp_path / "review.jsonl"
    review.write_text(json.dumps({"schema": "symsorter.dot_review/1"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="symsorter.dot_review/2"):
        load_rows(review)

    adj = tmp_path / "adj"
    adj.mkdir()
    (adj / "project.json").write_text(
        json.dumps({
            "schema": "symsorter.adjudication_project/1",
            "set_uuid": "set-1",
            "adjudication_uuid": "adj-1",
            "judge": ID_A,
            "points": [],
            "legend": {},
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="symsorter.adjudication_project/2"):
        load_adj_project(adj)

    rows = tmp_path / "adjudication.jsonl"
    rows.write_text(
        json.dumps({"schema": "symsorter.adjudication/1"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="symsorter.adjudication/2"):
        load_adj_rows(rows)


def test_judge_must_be_id(tmp_path):
    directory = tmp_path / "adj"
    directory.mkdir()
    (directory / "project.json").write_text(
        json.dumps({
            "schema": "symsorter.adjudication_project/2",
            "set_uuid": "set-1",
            "adjudication_uuid": "adj-1",
            "judge": "nick",
            "points": [],
            "legend": {},
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="judge"):
        load_adj_project(directory)

    path = tmp_path / "adjudication.jsonl"
    path.write_text(
        json.dumps({
            "schema": "symsorter.adjudication/2",
            "point": "p1",
            "set_uuid": "set-1",
            "adjudication_uuid": "adj-1",
            "judge": "nick",
            "answer": "ray",
            "time": "t",
            "seconds": 1.0,
        }) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="judge"):
        load_adj_rows(path)


def _gpg_home(home: Path) -> None:
    if shutil.which("gpg") is None:
        pytest.skip("gpg missing")
    home.mkdir()
    home.chmod(0o700)
    env = os.environ.copy()
    env["GNUPGHOME"] = str(home)
    proc = subprocess.run(
        ["gpg", "--batch", "--passphrase", "", "--quick-gen-key",
         RECIPIENT, "default", "default", "never"],
        env=env, capture_output=True, text=True,
    )
    if proc.returncode != 0:
        pytest.fail(proc.stderr or proc.stdout or "gpg --quick-gen-key failed")


@pytest.fixture(scope="module")
def named_set(tmp_path_factory):
    root = tmp_path_factory.mktemp("named-set")
    home = root / "gnupg"
    _gpg_home(home)
    old = os.environ.get("GNUPGHOME")
    os.environ["GNUPGHOME"] = str(home)
    try:
        registry = root / "reviewers.jsonl"
        registry.write_text(
            json.dumps({"id": ID_A, "name": NAME_A, "added": "2026-12-06T00:00:00+00:00"}) + "\n"
            + json.dumps({"id": ID_B, "name": NAME_B, "added": "2026-12-06T00:00:00+00:00"}) + "\n",
            encoding="utf-8",
        )
        world = _build_world(root / "world")
        out = root / "out"
        _run(world, out, reviewers=f"{ID_A},{ID_B}", registry=registry)
    finally:
        if old is None:
            os.environ.pop("GNUPGHOME", None)
        else:
            os.environ["GNUPGHOME"] = old
    return {"out": out, "ids": {ID_A, ID_B}, "names": (NAME_A, NAME_B)}


def test_folder_named_by_id(named_set):
    folders = [
        path for path in named_set["out"].iterdir()
        if path.is_dir() and path.name.startswith("reviewer-")
    ]
    assert len(folders) == 2
    seen = set()
    for folder in folders:
        project = json.loads((folder / "project.json").read_text(encoding="utf-8"))
        rid = project["reviewer_id"]
        assert rid in named_set["ids"]
        assert folder.name == f"reviewer-{rid}-{project['review_uuid'][:8]}"
        seen.add(rid)
    assert seen == named_set["ids"]


def test_rows_carry_reviewer_id_no_name(named_set):
    out = named_set["out"]
    for folder in out.iterdir():
        if not (folder.is_dir() and (folder / "project.json").is_file()):
            continue
        project = load_project(folder)
        assert project.reviewer_id in named_set["ids"]
        assert project.slices
        row = DotState(project.slices[0]).row(
            project.set_uuid, project.review_uuid, project.reviewer_id, 1.0,
        )
        assert row.reviewer_id == project.reviewer_id
        append_row(folder / "review.jsonl", row)
        raw = json.loads((folder / "review.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        assert raw["reviewer_id"] == project.reviewer_id
        assert "reviewer" not in raw
    blob = b"".join(path.read_bytes() for path in out.rglob("*") if path.is_file())
    for name in named_set["names"]:
        assert name.encode("utf-8") not in blob
