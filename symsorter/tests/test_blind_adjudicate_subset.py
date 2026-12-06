"""Reviewer subsets and the agreement report. Synthetic data only."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image
from typer.testing import CliRunner

from symsorter.blind.adjudicate import (
    agreement_report,
    build_subset,
    write_judge_folder,
)
from symsorter.blind.adjudication_files import (
    ANSWERS,
    AdjRow,
    append_adj_row,
    load_adj_project,
    read_gpg_jsonl,
)
from symsorter.blind.dots import DotProject, DotRow, append_row, save_project
from symsorter.cli import app

RECIPIENT = "blind-test@example.invalid"
JUDGE_ID = "R-7Q4K"
SUBSET_ID = "R-2M9D"


def _registry(directory: Path, *ids: str) -> Path:
    path = Path(directory) / "reviewers.jsonl"
    lines = [
        json.dumps({
            "id": rid,
            "name": "HiddenRegistryName",
            "added": "2026-12-06T00:00:00+00:00",
        })
        for rid in ids
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
_CLASS_NAMES = list(dict.fromkeys(ANSWERS.values()))


def _row(slice_id, review_uuid, set_uuid="set-1"):
    return DotRow(
        slice=slice_id,
        set_uuid=set_uuid,
        review_uuid=review_uuid,
        reviewer_id=SUBSET_ID,
        time="t",
        dots=(),
        seconds=1.0,
    )


def _point(point, slice_id, status, x, y):
    return {
        "point": point,
        "slice": slice_id,
        "status": status,
        "x": float(x),
        "y": float(y),
        "members": [{
            "kind": "dot",
            "ref": "rev-src",
            "x": float(x),
            "y": float(y),
            "score": None,
            "box": None,
        }],
    }


def _prefer_early(n):
    """Smaller index, smaller draw, so the front of the candidate list is taken first."""
    return [i / (n + 1) for i in range(n)]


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


def _jpeg(path, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color).save(path, format="JPEG")


def _reviewer(root, slice_ids, reviewed):
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    for sid in slice_ids:
        _jpeg(directory / "images" / f"{sid}.jpg", (20, 40, 60))
    save_project(directory, DotProject(
        "set-1",
        "rev-1",
        SUBSET_ID,
        tuple(slice_ids),
        legend={},
    ))
    for sid in reviewed:
        append_row(directory / "review.jsonl", _row(sid, "rev-1"))
    return directory


def _adjudication(tmp_path, points, name="adj"):
    set_dir = tmp_path / "set"
    for point in points:
        _jpeg(set_dir / "images" / f"{point['slice']}.jpg", (9, 9, 9))
    out = tmp_path / name
    write_judge_folder(out, set_dir, points, "set-1", JUDGE_ID, RECIPIENT)
    return set_dir, out


def _answer(directory, project, point, answer, judge):
    append_adj_row(Path(directory) / "adjudication.jsonl", AdjRow(
        point=point,
        set_uuid=project.set_uuid,
        adjudication_uuid=project.adjudication_uuid,
        judge=judge,
        answer=answer,
        time="t",
        seconds=1.0,
    ))


def test_subset_refuses_incomplete_reviewer(gpg_env, tmp_path):
    points = [_point("p-other", "slice-other", "disputed", 10, 10)]
    set_dir, adj = _adjudication(tmp_path, points)
    reviewer = _reviewer(tmp_path / "rev", ["slice-own", "slice-left"], ["slice-own"])
    out = tmp_path / "subset"
    before = sorted(path.name for path in adj.iterdir())

    result = CliRunner().invoke(app, [
        "adjudication-subset",
        "--adjudication", str(adj),
        "--set", str(set_dir),
        "--reviewer-dir", str(reviewer),
        "--n", "1",
        "--judge", SUBSET_ID,
        "--registry", str(_registry(tmp_path, SUBSET_ID)),
        "--out", str(out),
        "--gpg-recipient", RECIPIENT,
    ])

    text = (result.output or "") + (getattr(result, "stderr", None) or "")
    assert result.exit_code != 0
    assert "incomplete" in text
    assert not out.exists()
    assert sorted(path.name for path in adj.iterdir()) == before


def test_subset_excludes_own_slices(gpg_env, tmp_path):
    # Own slice is first, so a draw that forgets to drop it takes it.
    points = [
        _point("p-own", "slice-own", "disputed", 1, 1),
        _point("p-a", "slice-a", "disputed", 2, 2),
        _point("p-b", "slice-b", "disputed", 3, 3),
    ]
    set_dir, adj = _adjudication(tmp_path, points)
    reviewer = _reviewer(tmp_path / "rev", ["slice-own"], ["slice-own"])
    out = tmp_path / "subset"

    build_subset(
        adj, set_dir, reviewer, 2, SUBSET_ID, out, RECIPIENT, uniform=_prefer_early,
    )

    rows = read_gpg_jsonl(out / "points_key.jsonl.gpg")
    assert len(rows) == 2
    assert {row["slice"] for row in rows} == {"slice-a", "slice-b"}
    assert {row["parent"] for row in rows} == {"p-a", "p-b"}


def test_subset_excludes_controls(gpg_env, tmp_path):
    # Controls are first, so a draw that keeps them takes them instead of disputed points.
    points = [
        _point("c1", "slice-c", "control", 1, 1),
        _point("c2", "slice-d", "control", 2, 2),
        _point("p-a", "slice-a", "disputed", 3, 3),
        _point("p-b", "slice-b", "disputed", 4, 4),
    ]
    set_dir, adj = _adjudication(tmp_path, points)
    reviewer = _reviewer(tmp_path / "rev", ["slice-own"], ["slice-own"])
    out = tmp_path / "subset"

    build_subset(
        adj, set_dir, reviewer, 2, SUBSET_ID, out, RECIPIENT, uniform=_prefer_early,
    )

    rows = read_gpg_jsonl(out / "points_key.jsonl.gpg")
    assert len(rows) == 2
    assert {row["slice"] for row in rows} == {"slice-a", "slice-b"}
    assert {row["status"] for row in rows} == {"disputed"}
    assert {row["parent"] for row in rows} == {"p-a", "p-b"}


def test_subset_points_map_to_parent(gpg_env, tmp_path):
    points = [
        _point("p-own", "slice-own", "disputed", 1, 1),
        _point("p-a", "slice-a", "disputed", 10, 20),
    ]
    set_dir, adj = _adjudication(tmp_path, points)
    reviewer = _reviewer(tmp_path / "rev", ["slice-own"], ["slice-own"])
    out = tmp_path / "subset"

    build_subset(
        adj, set_dir, reviewer, 1, SUBSET_ID, out, RECIPIENT, uniform=_prefer_early,
    )

    parent_key = {row["point"]: row for row in read_gpg_jsonl(adj / "points_key.jsonl.gpg")}
    rows = read_gpg_jsonl(out / "points_key.jsonl.gpg")
    assert len(rows) == 1
    mapped = rows[0]
    assert mapped["parent"] == "p-a"
    assert mapped["point"] != mapped["parent"]
    assert mapped["slice"] == "slice-a"
    assert mapped["status"] == "disputed"
    assert mapped["members"] == parent_key["p-a"]["members"]
    assert mapped["image"] != parent_key["p-a"]["image"]
    assert "slice-a" not in mapped["image"]

    project = load_adj_project(out)
    assert len(project.points) == 1
    shown = project.points[0]
    assert shown.point == mapped["point"]
    assert shown.x == pytest.approx(10)
    assert shown.y == pytest.approx(20)
    assert shown.image == f"images/{mapped['image']}.jpg"
    raw = json.loads((out / "project.json").read_text(encoding="utf-8"))
    assert set(raw["points"][0]) == {"point", "image", "x", "y"}
    assert "p-a" not in (out / "project.json").read_text(encoding="utf-8")


def test_agreement_pooled_turtle(gpg_env, tmp_path):
    points = [_point("p-nick", "slice-a", "disputed", 4, 5)]
    set_dir, adj = _adjudication(tmp_path, points)
    reviewer = _reviewer(tmp_path / "rev", ["slice-own"], ["slice-own"])
    subset = tmp_path / "subset"
    build_subset(
        adj, set_dir, reviewer, 1, SUBSET_ID, subset, RECIPIENT, uniform=_prefer_early,
    )
    parent = load_adj_project(adj)
    sub = load_adj_project(subset)
    # Nick says deep, the reviewer says surface: same turtle, different split.
    _answer(adj, parent, "p-nick", "turtle_deep", JUDGE_ID)
    _answer(subset, sub, sub.points[0].point, "turtle_surface", SUBSET_ID)

    report = agreement_report(adj, [subset])

    assert len(report["subsets"]) == 1
    block = report["subsets"][0]
    assert block["judge"] == SUBSET_ID
    assert block["n"] == 1
    assert block["agreement"] == 0.0
    assert block["turtle_pooled"] == 1.0
    assert block["turtle_deep"] == 0.0
    assert block["turtle_surface"] == 0.0
    assert block["by_class"] == {
        name: (0.0 if name in ("turtle_surface", "turtle_deep") else 1.0)
        for name in _CLASS_NAMES
    }
    written = json.loads((adj / "agreement.json").read_text(encoding="utf-8"))
    assert written["subsets"][0]["turtle_pooled"] == 1.0
    assert written["subsets"][0]["turtle_deep"] == 0.0
    assert written["subsets"][0]["turtle_surface"] == 0.0


def test_control_consistency(gpg_env, tmp_path):
    points = [
        _point("c1", "slice-c", "control", 1, 1),
        _point("c2", "slice-d", "control", 2, 2),
        _point("d1", "slice-a", "disputed", 3, 3),
    ]
    _set_dir, adj = _adjudication(tmp_path, points)
    parent = load_adj_project(adj)
    _answer(adj, parent, "c1", "turtle_surface", JUDGE_ID)
    _answer(adj, parent, "c2", "not_animal", JUDGE_ID)
    # A disputed animal answer must not move the control ratio.
    _answer(adj, parent, "d1", "dugong", JUDGE_ID)

    report = agreement_report(adj, [])

    assert report["controls"] == {"animal": 1, "total": 2, "consistency": 0.5}
