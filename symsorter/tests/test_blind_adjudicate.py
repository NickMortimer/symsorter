"""Adjudication points builder. Synthetic data only."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image
from typer.testing import CliRunner

from symsorter.blind.adjudicate import (
    Source,
    build_adjudication,
    build_points,
    classify,
    cluster_sources,
    counts,
)
from symsorter.blind.adjudication_files import read_gpg_jsonl
from symsorter.blind.dots import Dot, DotProject, DotRow, append_row, save_project
from symsorter.blind.output import KeyWriter
from symsorter.cli import app

RECIPIENT = "blind-test@example.invalid"
JUDGE_ID = "R-7Q4K"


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
SURVEY = "XX/YY/FLIGHT"
FRAME = "frame01.jpg"


def _source(kind, ref, x, y, score=None, box=None):
    return Source(kind, ref, x, y, score, box)


def _row(slice_id, review_uuid, dots, set_uuid="set-1"):
    return DotRow(
        slice=slice_id,
        set_uuid=set_uuid,
        review_uuid=review_uuid,
        reviewer_id="ada",
        time="t",
        dots=tuple(dots),
        seconds=1.0,
    )


def _slice(slice_id, review_uuids, marks=None, window=(0, 0), frame=FRAME):
    return {
        "kind": "slice",
        "slice": slice_id,
        "survey": SURVEY,
        "frame": frame,
        "window": [window[0], window[1]],
        "marks": [] if marks is None else marks,
        "review_uuids": list(review_uuids),
    }


def _mark(mark_id, x, y, on_look=False):
    return {
        "mark_id": mark_id,
        "label": "turtle_surface",
        "x": x,
        "y": y,
        "on_look": on_look,
    }


def _animal(aid, mark_ids):
    return {
        "kind": "animal",
        "aid": aid,
        "survey": SURVEY,
        "marks": [{"mark_id": mark_id} for mark_id in mark_ids],
    }


def test_two_reviewers_agree_is_agreed():
    cluster = [
        _source("dot", "rev-a", 10, 10),
        _source("dot", "rev-b", 12, 11),
    ]
    assert classify(cluster, ["rev-a", "rev-b"], False) == "agreed"


def test_one_of_two_reviewers_is_disputed():
    cluster = [_source("dot", "rev-a", 10, 10)]
    assert classify(cluster, ["rev-a", "rev-b"], True) == "disputed"


def test_single_reviewer_plus_model_is_agreed():
    cluster = [
        _source("dot", "rev-a", 10, 10),
        _source("det", "det", 11, 10, 0.8, (5, 5, 17, 15)),
    ]
    assert classify(cluster, ["rev-a"], True) == "agreed"


def test_single_reviewer_no_model_is_disputed():
    cluster = [_source("dot", "rev-a", 10, 10)]
    assert classify(cluster, ["rev-a"], False) == "disputed"


def test_model_only_and_mark_only_disputed():
    model = [_source("det", "det", 10, 10, 0.9, (0, 0, 20, 20))]
    mark = [_source("mark", "m1", 10, 10)]
    assert classify(model, ["rev-a"], True) == "disputed"
    assert classify(mark, ["rev-a"], False) == "disputed"


def test_det_below_floor_ignored():
    lone = _slice("lone", ["ra"])
    near = _slice("near", ["ra"])
    reviews = {
        "ra": {
            "near": _row("near", "ra", [Dot(10, 10, "turtle_surface")]),
        }
    }
    # Centre is inside the window and the box covers the dot, but the score is below 0.3.
    dets = {"frame01": [[0, 0, 40, 40, 0.29]]}

    points = build_points([lone, near], reviews, dets, 0.3, lambda n: [0.5] * n)

    assert [point["slice"] for point in points] == ["near"]
    assert points[0]["status"] == "disputed"
    assert [member["kind"] for member in points[0]["members"]] == ["dot"]


def test_dot_in_grown_box_joins_cluster():
    # Centre (30, 10); the dot is inside the box and 29 px away, past the 25 px link.
    inside = [
        _source("det", "det", 30, 10, 0.9, (0, 0, 60, 20)),
        _source("dot", "ra", 1, 10),
    ]
    assert len(cluster_sources(inside)) == 1
    # Centre (20, 5). x=47 is outside the raw box and inside the box grown by 8, 27 px away.
    grown = [
        _source("det", "det", 20, 5, 0.9, (0, 0, 40, 10)),
        _source("dot", "ra", 47, 5),
    ]
    assert len(cluster_sources(grown)) == 1
    outside = [
        _source("det", "det", 20, 5, 0.9, (0, 0, 40, 10)),
        _source("dot", "ra", 49, 5),
    ]
    assert len(cluster_sources(outside)) == 2


def test_sources_24px_apart_one_point_26px_two():
    origin = _source("dot", "ra", 0, 0)
    near = _source("mark", "m", 24, 0)
    far = _source("mark", "m", 26, 0)
    assert len(cluster_sources([origin, near])) == 1
    assert len(cluster_sources([origin, far])) == 2


def test_controls_ten_percent_of_agreed():
    slices = [_slice(f"s{i:02d}", ["ra", "rb"]) for i in range(20)]
    reviews = {"ra": {}, "rb": {}}
    for sl in slices:
        reviews["ra"][sl["slice"]] = _row(
            sl["slice"], "ra", [Dot(10, 10, "turtle_surface")]
        )
        reviews["rb"][sl["slice"]] = _row(
            sl["slice"], "rb", [Dot(12, 11, "turtle_deep")]
        )
    calls = []

    def uniform(n):
        calls.append(n)
        if len(calls) == 1:
            vals = [0.5] * n
            vals[3] = 0.01
            vals[7] = 0.02
            return vals
        return [0.9, 0.1]

    points = build_points(slices, reviews, {}, 0.3, uniform)

    assert calls == [20, 2]
    assert [point["status"] for point in points] == ["control", "control"]
    assert [point["slice"] for point in points] == ["s07", "s03"]
    assert points[0]["x"] == pytest.approx(11.0)
    assert points[0]["y"] == pytest.approx(10.5)
    assert {member["ref"] for member in points[0]["members"]} == {"ra", "rb"}


def test_empty_slice_no_points():
    sl = _slice("empty", ["ra"], marks=[])
    reviews = {"ra": {"empty": _row("empty", "ra", [])}}

    def uniform(n):
        raise AssertionError(f"unexpected draw of {n}")

    assert build_points([sl], reviews, {}, 0.3, uniform) == []


def test_unreviewed_slice_no_points(gpg_env, tmp_path):
    """A slice produces points only after an assigned reviewer has a review row."""
    ra, rb = "rev-a", "rev-b"
    # rb reviewed "missed", but the slice is assigned to ra only, and ra has no row.
    missed = _slice(
        "missed", [ra], marks=[_mark("mm", 20, 30, on_look=True)], frame="other.jpg",
    )
    # One of the two assigned reviewers has a row (no dots). The mark still counts.
    half = _slice("half", [ra, rb], marks=[_mark("mh", 100, 110, on_look=True)])
    kept = _slice("kept", [ra])
    reviews = {
        ra: {
            "half": _row("half", ra, []),
            "kept": _row("kept", ra, [Dot(30, 40, "turtle_surface")]),
        },
        rb: {
            "missed": _row("missed", rb, [Dot(20, 30, "turtle_surface")]),
        },
    }
    # A detection on the unreviewed slice must not become a point either.
    dets = {"other": [[400, 400, 440, 440, 0.95]]}
    points = build_points(
        [missed, half, kept], reviews, dets, 0.3, lambda n: [0.5] * n,
    )
    assert {point["slice"] for point in points} == {"half", "kept"}
    assert counts(points, [missed, half, kept], reviews)["slices_unreviewed"] == 1

    set_uuid = "set-real"
    set_dir = tmp_path / "set"
    review_a = _review_folder(
        set_dir / "reviewer-a", set_uuid, ra, ["half", "kept"],
        [
            _row("half", ra, [], set_uuid=set_uuid),
            _row("kept", ra, [Dot(30, 40, "turtle_surface")], set_uuid=set_uuid),
        ],
    )
    review_b = _review_folder(
        set_dir / "reviewer-b", set_uuid, rb, ["missed"],
        [_row("missed", rb, [Dot(20, 30, "turtle_surface")], set_uuid=set_uuid)],
    )
    _write_key(set_dir / "key.jsonl.gpg", [
        {"kind": "run", "set_uuid": set_uuid},
        missed, half, kept,
    ])
    dets_dir = tmp_path / "dets"
    dets_dir.mkdir()
    (dets_dir / "FLIGHT.jsonl").write_text(
        json.dumps({"frame": "other.jpg", "dets": [[400, 400, 440, 440, 0.95]]}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "judge"
    result = CliRunner().invoke(app, [
        "adjudication-build",
        "--set", str(set_dir),
        "--reviews", str(review_a),
        "--reviews", str(review_b),
        "--dets-dir", str(dets_dir),
        "--judge", JUDGE_ID,
        "--registry", str(_registry(tmp_path, JUDGE_ID)),
        "--out", str(out),
        "--gpg-recipient", RECIPIENT,
    ])
    assert result.exit_code == 0, result.output
    assert "slices_unreviewed 1" in result.output.splitlines()
    assert "points 2" in result.output.splitlines()
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["slices_unreviewed"] == 1
    assert report["points"] == 2
    rows = read_gpg_jsonl(out / "points_key.jsonl.gpg")
    assert {row["slice"] for row in rows} == {"half", "kept"}


def test_animal_marks_from_three_frames_one_point():
    """Three marks of one animal, 40 px apart, are one point at the on-look mark."""
    sl = _slice("s", ["ra"], marks=[
        _mark("m1", 100, 80),
        _mark("m2", 140, 80),
        _mark("m3", 180, 80, on_look=True),
    ])
    reviews = {"ra": {"s": _row("s", "ra", [])}}
    animals = [_animal("turtle-1", ["m1", "m2", "m3"])]
    points = build_points(
        [sl], reviews, {}, 0.3, lambda n: [0.5] * n, animals=animals,
    )
    assert len(points) == 1
    assert len(points[0]["members"]) == 1
    mark = points[0]["members"][0]
    assert mark["kind"] == "mark"
    assert mark["ref"] == "turtle-1"
    assert mark["mark_ids"] == ["m1", "m2", "m3"]
    assert mark["x"] == pytest.approx(180)
    assert mark["y"] == pytest.approx(80)
    assert points[0]["x"] == pytest.approx(180)
    assert points[0]["y"] == pytest.approx(80)


def test_two_animals_two_points():
    """Each animal contributes one mark source, so two animals are two points."""
    sl = _slice("s", ["ra"], marks=[
        _mark("a1", 10, 10),
        _mark("a2", 50, 10, on_look=True),
        _mark("b1", 300, 400),
        _mark("b2", 340, 420),
    ])
    reviews = {"ra": {"s": _row("s", "ra", [])}}
    animals = [
        _animal("aid-a", ["a1", "a2"]),
        _animal("aid-b", ["b1", "b2"]),
    ]
    points = build_points(
        [sl], reviews, {}, 0.3, lambda n: [0.5] * n, animals=animals,
    )
    assert len(points) == 2
    by_ref = {point["members"][0]["ref"]: point for point in points}
    assert set(by_ref) == {"aid-a", "aid-b"}
    mark_a = by_ref["aid-a"]["members"][0]
    assert mark_a["mark_ids"] == ["a1", "a2"]
    assert by_ref["aid-a"]["x"] == pytest.approx(50)
    assert by_ref["aid-a"]["y"] == pytest.approx(10)
    mark_b = by_ref["aid-b"]["members"][0]
    assert mark_b["mark_ids"] == ["b1", "b2"]
    assert by_ref["aid-b"]["x"] == pytest.approx(320)
    assert by_ref["aid-b"]["y"] == pytest.approx(410)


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


def _write_key(path, records):
    with KeyWriter(path, RECIPIENT) as writer:
        for record in records:
            writer.write(record)


def _review_folder(root, set_uuid, review_uuid, slice_ids, rows):
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    for sid in slice_ids:
        _jpeg(directory / "images" / f"{sid}.jpg", (20, 40, 60))
    _jpeg(directory / "legend" / "turtle_surface.jpg", (1, 2, 3))
    save_project(directory, DotProject(
        set_uuid,
        review_uuid,
        "ada",
        tuple(slice_ids),
        legend={"turtle_surface": "legend/turtle_surface.jpg"},
    ))
    for row in rows:
        append_row(directory / "review.jsonl", row)
    return directory


def test_review_from_other_set_refused(gpg_env, tmp_path):
    set_dir = tmp_path / "set"
    set_dir.mkdir()
    _write_key(set_dir / "key.jsonl.gpg", [
        {"kind": "run", "set_uuid": "set-real"},
        _slice("s1", ["rev-real"]),
    ])
    review = _review_folder(
        tmp_path / "review-other",
        "set-other",
        "rev-other",
        ["s1"],
        [_row("s1", "rev-other", [Dot(4, 5, "ray")], set_uuid="set-other")],
    )
    out = tmp_path / "judge"
    before = sorted(path.name for path in set_dir.iterdir())
    result = CliRunner().invoke(app, [
        "adjudication-build",
        "--set", str(set_dir),
        "--reviews", str(review),
        "--dets-dir", str(tmp_path / "dets"),
        "--judge", JUDGE_ID,
        "--registry", str(_registry(tmp_path, JUDGE_ID)),
        "--out", str(out),
        "--gpg-recipient", RECIPIENT,
    ])
    text = (result.output or "") + (getattr(result, "stderr", None) or "")
    assert result.exit_code != 0
    assert "set_uuid" in text
    assert not out.exists()
    assert sorted(path.name for path in set_dir.iterdir()) == before


def test_judge_folder_has_no_source_hints(gpg_env, tmp_path):
    set_uuid = "set-real"
    review_uuid = "rev-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    slice_id = "slice-11111111-2222-3333-4444-555555555555"
    set_dir = tmp_path / "set"
    review = set_dir / f"reviewer-{review_uuid}"
    _review_folder(
        review, set_uuid, review_uuid, [slice_id],
        [_row(slice_id, review_uuid, [Dot(30, 40, "shark")], set_uuid=set_uuid)],
    )
    _write_key(set_dir / "key.jsonl.gpg", [
        {"kind": "run", "set_uuid": set_uuid},
        _slice(slice_id, [review_uuid]),
    ])
    dets = tmp_path / "dets"
    dets.mkdir()
    out = tmp_path / "judge"
    result = CliRunner().invoke(app, [
        "adjudication-build",
        "--set", str(set_dir),
        "--reviews", str(review),
        "--dets-dir", str(dets),
        "--thr-floor", "0.3",
        "--judge", JUDGE_ID,
        "--registry", str(_registry(tmp_path, JUDGE_ID)),
        "--out", str(out),
        "--gpg-recipient", RECIPIENT,
    ])
    assert result.exit_code == 0, result.output
    assert slice_id not in result.output
    assert review_uuid not in result.output
    lines = result.output.splitlines()
    assert "points 1" in lines
    assert "disputed 1" in lines
    assert "control 0" in lines

    assert {path.name for path in out.iterdir()} == {
        "project.json", "images", "legend", "report.json", "points_key.jsonl.gpg",
    }
    images = list((out / "images").iterdir())
    assert len(images) == 1
    assert images[0].suffix == ".jpg"
    assert slice_id not in images[0].name
    assert review_uuid not in images[0].name
    assert (out / "legend" / "turtle_surface.jpg").is_file()

    raw = json.loads((out / "project.json").read_text(encoding="utf-8"))
    assert set(raw) == {
        "schema", "set_uuid", "adjudication_uuid", "judge", "points", "legend",
    }
    assert raw["points"]
    for point in raw["points"]:
        assert set(point) == {"point", "image", "x", "y"}
        assert slice_id not in point["image"]
        assert Path(point["image"]).name == images[0].name
    report = (out / "report.json").read_text(encoding="utf-8")
    project_text = (out / "project.json").read_text(encoding="utf-8")
    assert slice_id not in report and slice_id not in project_text
    assert review_uuid not in report and review_uuid not in project_text
    assert slice_id.encode() not in (out / "points_key.jsonl.gpg").read_bytes()


def test_points_key_maps_back(gpg_env, tmp_path):
    set_uuid = "set-real"
    review_uuid = "rev-map"
    slice_id = "slice-map"
    mark_id = "mark-9"
    aid = "animal-9"
    set_dir = tmp_path / "set"
    review = set_dir / "reviewer-rev-map"
    _review_folder(
        review, set_uuid, review_uuid, [slice_id],
        [_row(slice_id, review_uuid, [Dot(10, 12, "turtle_surface")], set_uuid=set_uuid)],
    )
    sl = _slice(
        slice_id,
        [review_uuid],
        marks=[{
            "mark_id": mark_id,
            "label": "turtle_surface",
            "x": 15,
            "y": 12,
            "on_look": True,
        }],
        window=(100, 50),
    )
    _write_key(set_dir / "key.jsonl.gpg", [
        {"kind": "run", "set_uuid": set_uuid},
        _animal(aid, [mark_id]),
        sl,
    ])
    dets = tmp_path / "dets"
    dets.mkdir()
    # Slice centre (300, 300) is frame (400, 350). Far from the dot, so its own point.
    (dets / "FLIGHT.jsonl").write_text(
        json.dumps({
            "frame": FRAME,
            "wh": [800, 800],
            "dets": [[390, 340, 410, 360, 0.8]],
        }) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "judge"

    def uniform(n):
        return [0.2, 0.8][:n]

    build_adjudication(
        set_dir, [review], dets, 0.3, JUDGE_ID, out, RECIPIENT, uniform=uniform,
    )
    rows = read_gpg_jsonl(out / "points_key.jsonl.gpg")
    assert len(rows) == 2
    by_kinds = {
        tuple(sorted(member["kind"] for member in row["members"])): row for row in rows
    }
    assert set(by_kinds) == {("dot", "mark"), ("det",)}

    dotted = by_kinds[("dot", "mark")]
    assert dotted["schema"] == "symsorter.adjudication_points/1"
    assert dotted["slice"] == slice_id
    assert dotted["status"] == "disputed"
    assert {member["ref"] for member in dotted["members"]} == {review_uuid, aid}
    mark_member = next(member for member in dotted["members"] if member["kind"] == "mark")
    assert mark_member["mark_ids"] == [mark_id]
    assert mark_member["ref"] == aid

    detected = by_kinds[("det",)]
    assert detected["slice"] == slice_id
    member = detected["members"][0]
    assert member["ref"] == "det"
    assert member["x"] == pytest.approx(300)
    assert member["y"] == pytest.approx(300)
    assert member["score"] == pytest.approx(0.8)
    assert member["box"] == pytest.approx([290, 290, 310, 310])
    assert dotted["image"] == detected["image"]
    assert dotted["image"] != slice_id

    project = json.loads((out / "project.json").read_text(encoding="utf-8"))
    assert {point["point"] for point in project["points"]} == {
        dotted["point"], detected["point"],
    }
    images = {point["image"] for point in project["points"]}
    assert images == {f"images/{dotted['image']}.jpg"}


def test_only_reviewers_who_reviewed_count():
    """A double-assigned slice reviewed by one reviewer: that reviewer + model is agreed."""
    s = _slice("s", ["ra", "rb"])
    reviews = {"ra": {"s": _row("s", "ra", [Dot(10, 10, "turtle_surface")])}, "rb": {}}
    dets = {"frame01": [[0, 0, 20, 20, 0.9]]}
    points = build_points([s], reviews, dets, 0.3, lambda n: [0.5] * n)
    # the only cluster is agreed, so it appears only as the single control
    assert [p["status"] for p in points] == ["control"]
