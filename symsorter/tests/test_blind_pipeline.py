"""Pipeline and blind-slices CLI. Synthetic surveys only; one line is excluded by glob."""
from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from symsorter.blind.cells import build_cells, cell_side, cluster_animals, strata
from symsorter.blind.dots import DOT_CLASSES
from symsorter.blind.exifpose import LocalFrame, flights, poses_from_exif
from symsorter.blind.marks import read_labelme
from symsorter.blind.output import sha256_file
from symsorter.blind.pipeline import BlindOptions, _Cell, _Survey, _key_records, run
from symsorter.cli import app
from symsorter.review.contract import GOLDEN_SCHEMA, combined, save_embeddings
from symsorter.review.pose import unproject
from symsorter.tests.blind_fixtures import HEIGHT, WIDTH, make_survey, separated_turtles

RECIPIENT = "blind-test@example.invalid"
ENC = "test-enc"
USED = "AU/SITEALPHA/FLIGHTONE"
EXCLUDED = "X/GRAV/HIDDENFLIGHT"
BEACH = np.array([1, 0, 0, 0], np.float32)
OCEAN = np.array([0, 1, 0, 0], np.float32)
ANIMAL = np.array([0, 0, 1, 0], np.float32)
PROJECT_KEYS = {
    "schema", "set_uuid", "review_uuid", "reviewer_id", "slices",
    "slice_px", "margin_px", "classes", "legend",
}


class ColorEncoder:
    """Beach when the crop is red, ocean when it is blue. Matches the golden bank."""

    name = ENC

    def __call__(self, images):
        rows = []
        for image in images:
            rgb = image if image.mode == "RGB" else image.convert("RGB")
            arr = np.asarray(rgb)
            red = float(arr[..., 0].mean())
            blue = float(arr[..., 2].mean())
            rows.append(BEACH if red > blue else OCEAN)
        if not rows:
            return np.zeros((0, 4), np.float32)
        return np.stack(rows).astype(np.float32)


class BoomEncoder:
    name = ENC

    def __call__(self, images):
        raise RuntimeError("boom /tmp/secret-survey/frame")


def _uniform(n: int) -> np.ndarray:
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    return np.linspace(0.05, 0.95, n)


def _write_version(root: Path, cls: str, version: str, ids: list[str], reasons: list[str],
                   vector: np.ndarray) -> None:
    vdir = root / cls / version
    vdir.mkdir(parents=True)
    tight = np.stack([vector] * len(ids)).astype(np.float32)
    save_embeddings(vdir / "embeddings.npz", ids, tight, tight.copy(), ENC)
    items = [{"id": i, "thumb": f"thumbs/{i}.jpg", "reason": reason, "flight": "G",
              "frame_stem": i, "box": [0, 0, 8, 8], "view": "surface"}
             for i, reason in zip(ids, reasons)]
    manifest = {"schema": GOLDEN_SCHEMA, "version": version, "class": cls, "encoder": ENC,
                "items": items}
    (vdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _card() -> dict:
    return {
        "schema": "symsorter.model_card/1",
        "name": "detector",
        "weights_sha256": "ab" * 32,
        "train_run": "run-1",
        "train_lists": [{"path": "lists/a.txt", "sha256": "cd" * 32}],
        "chosen_by": "nick",
        "date": "2026-12-05",
    }


def _manifest(card: dict, flight: str, frames: int) -> dict:
    return {
        "schema": "symsorter.dets_manifest/1",
        "card_sha256": "11" * 32,
        "weights_sha256": card["weights_sha256"],
        "thr": 0.3,
        "script": "predict.py",
        "script_commit": "unknown",
        "date": "2026-12-05",
        "flights": {flight: {"frames": frames, "lines": 3}},
    }


def _paint(beach: bool, code: int) -> Image.Image:
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    base = np.array([230, 15, 15] if beach else [15, 15, 230], np.int16)
    arr = np.empty((HEIGHT, WIDTH, 3), np.int16)
    arr[..., 0] = base[0]
    arr[..., 1] = base[1] + code
    arr[..., 2] = base[2]
    arr[..., 0] += (xx % 17) - 8
    arr[..., 2] += (yy % 13) - 6
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def _centroid_frame(rows: list[dict]) -> LocalFrame:
    lats, lons = [], []
    for row in rows:
        lat, lon = row.get("GPSLatitude"), row.get("GPSLongitude")
        if lat is None or lon is None or lat == "" or lon == "":
            continue
        lats.append(float(lat))
        lons.append(float(lon))
    return LocalFrame(sum(lats) / len(lats), sum(lons) / len(lons))


def _build_world(root: Path):
    """Two survey lines. The GRAV line is excluded and must not be opened."""
    survey = make_survey(n_lines=3, frames_per_line=6, turtles=[])
    origin = LocalFrame(0.0, 0.0)
    rows_by_stem: dict[str, dict] = {}
    for stem, pose in survey.poses.items():
        lat, lon = origin.to_latlon(pose.easting, pose.northing)
        second = int(round(pose.time))
        rows_by_stem[stem] = {
            "SourceFile": f"{stem}.JPG",
            "Model": "FC6310R",
            "FocalLength": 13.2,
            "RelativeAltitude": 60.0,
            "GimbalPitchDegree": -90.0,
            "GimbalYawDegree": 0.0,
            "ImageWidth": WIDTH,
            "ImageHeight": HEIGHT,
            "GPSLatitude": lat,
            "GPSLongitude": lon,
            "DateTimeOriginal": f"2020:01:01 00:00:{second:02d}",
        }
    # One frame has no GPS, so it is dropped from the pose table.
    dropped_stem = "L00F00"
    rows_by_stem[dropped_stem].pop("GPSLatitude")

    kept = [row for row in rows_by_stem.values() if "GPSLatitude" in row]
    frame = _centroid_frame(kept)
    poses, dropped, _sources = poses_from_exif(kept, frame, 0.0)
    assert dropped == []
    wh = {stem: (WIDTH, HEIGHT) for stem in poses}
    side = cell_side(poses)
    covered, uncovered = build_cells(poses, wh, side)
    by_frame: dict[str, list] = defaultdict(list)
    for cell, look in covered.items():
        by_frame[look.frame].append(cell)
    beach = next(
        name for name, cells in sorted(by_frame.items()) if len(cells) >= 2 and name != dropped_stem
    )
    target = sorted(by_frame[beach])[0]
    east = (target[0] + 0.5) * side
    north = (target[1] + 0.5) * side

    flight = root / "surveys" / "AU" / "SITEALPHA" / "FLIGHTONE"
    flight.mkdir(parents=True)
    marks_by_frame: dict[str, list] = defaultdict(list)
    for stem, pose in poses.items():
        try:
            u, v = unproject(pose, east, north)
        except ValueError:
            continue
        if 0.0 <= u < WIDTH and 0.0 <= v < HEIGHT:
            marks_by_frame[stem].append((float(u), float(v)))
    assert beach in marks_by_frame

    images: dict[str, Path] = {}
    det_lines = []
    for index, stem in enumerate(sorted(survey.poses)):
        path = flight / f"{stem}.jpg"
        _paint(stem == beach, index % 40).save(path, format="JPEG", quality=95)
        images[stem] = path
        marks = marks_by_frame.get(stem) or []
        if marks:
            shapes = [{"label": "turtle_surface", "shape_type": "point", "points": [[u, v]]}
                      for u, v in marks]
            (flight / f"{stem}.json").write_text(json.dumps({"shapes": shapes}), encoding="utf-8")
            dets = []
            for u, v in marks:
                dets.append([u - 8, v - 8, u + 8, v + 8, 0.8])
            det_lines.append({"frame": f"{stem}.jpg", "wh": [WIDTH, HEIGHT], "dets": dets})

    grav = root / "surveys" / "X" / "GRAV" / "HIDDENFLIGHT"
    grav.mkdir(parents=True)
    (grav / "GRAVFRAME.jpg").write_bytes(b"not-a-real-jpeg")
    (grav / "note.txt").write_text("GRAV-SECRET-TOKEN GRAVFRAME\n", encoding="utf-8")

    decoy = root / "decoy"
    decoy.mkdir()

    labelme_marks = []
    for path in sorted(flight.glob("*.json")):
        labelme_marks.extend(read_labelme(path))
    animals = cluster_animals(labelme_marks, poses, flights(poses), side)
    turtle_cells = {animal.cell for animal in animals if animal.cell in covered}
    assert len(animals) == 1
    assert covered[animals[0].cell].frame == beach
    excluded = {cell for cell, look in covered.items()
                if look.frame == beach and cell not in turtle_cells}
    assert excluded
    counts = Counter(strata(set(covered), excluded, turtle_cells).values())
    strata_counts = {name: counts.get(name, 0) for name in ("M", "N", "R")}

    card = _card()
    card_path = root / "model.json"
    card_path.write_text(json.dumps(card), encoding="utf-8")
    dets_dir = root / "dets"
    dets_dir.mkdir()
    (dets_dir / "FLIGHTONE.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in det_lines), encoding="utf-8",
    )
    manifest = _manifest(card, "FLIGHTONE", len(images))
    manifest["card_sha256"] = sha256_file(card_path)
    (dets_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    golden = root / "golden"
    _write_version(golden, "reject", "v2",
                   [f"b{i}" for i in range(5)] + [f"o{i}" for i in range(3)],
                   ["beach: sand"] * 5 + ["ocean: blue"] * 3, BEACH)
    # v2 ocean rows were written with the beach vector; rewrite that version properly.
    ocean_ids = [f"o{i}" for i in range(3)]
    beach_ids = [f"b{i}" for i in range(5)]
    v2 = golden / "reject" / "v2"
    tight = np.stack([BEACH] * 5 + [OCEAN] * 3)
    save_embeddings(v2 / "embeddings.npz", beach_ids + ocean_ids, tight, tight.copy(), ENC)
    _write_version(golden, "reject", "v1", ["o3", "o4"], ["ocean: old"] * 2, OCEAN)
    _write_version(golden, "turtle", "v1", ["t0", "t1"], ["turtle: a"] * 2, ANIMAL)
    # The combined() of identical tight and context is what land_like sees.
    assert combined(tight[:1], tight[:1]).shape[1] == 8

    surveys = root / "surveys.txt"
    surveys.write_text(f"# comment\n{USED}\n{EXCLUDED}\n", encoding="utf-8")
    offsets = root / "offsets.csv"
    offsets.write_text(f"survey,offset\n{USED},0\n", encoding="utf-8")

    without_labelme = sum(1 for path in images.values() if not path.with_suffix(".json").is_file())
    stems = set(images)

    def exif_reader(paths):
        out = []
        for path in paths:
            text = str(path)
            if "GRAV" in text or "HIDDENFLIGHT" in text or "GRAVFRAME" in text:
                raise AssertionError("pipeline opened the excluded survey")
            stem = Path(path).stem
            if stem not in rows_by_stem:
                continue
            row = dict(rows_by_stem[stem])
            row["SourceFile"] = text
            out.append(row)
        return out

    return {
        "root": root,
        "decoy": decoy,
        "survey_root": root / "surveys",
        "surveys": surveys,
        "dets_dir": dets_dir,
        "golden": golden,
        "card": card_path,
        "offsets": offsets,
        "images": images,
        "stems": stems,
        "beach": beach,
        "strata": strata_counts,
        "uncovered": uncovered,
        "excluded_land": len(excluded),
        "without_labelme": without_labelme,
        "without_pose": 1,
        "exif_reader": exif_reader,
        "encoder": ColorEncoder(),
        "poses": poses,
        "covered": covered,
        "turtle_cells": turtle_cells,
    }


def _options(world: dict, out: Path, **over) -> BlindOptions:
    opts = dict(
        surveys=world["surveys"],
        survey_roots=(world["decoy"], world["survey_root"]),
        dets_dir=world["dets_dir"],
        golden_root=world["golden"],
        out=out,
        gpg_recipient=RECIPIENT,
        predictor_card=world["card"],
        budget=8,
        shares="0.25,0.25,0.50",
        lam=0.3,
        eps=0.01,
        reviewers="a,b,c,d",
        double=0.25,
        exclude=("*/GRAV/*",),
        height_offsets=world["offsets"],
        device=None,
    )
    opts.update(over)
    return BlindOptions(**opts)


def _run(world: dict, out: Path, **over):
    encoder = over.pop("encoder", world["encoder"])
    reader = over.pop("exif_reader", world["exif_reader"])
    uniform = over.pop("uniform", _uniform)
    return run(_options(world, out, **over), exif_reader=reader, encoder=encoder, uniform=uniform)


def _csv_rows(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# symsorter.blind_slices/1"
    return list(csv.DictReader(lines[1:]))


def _decrypt(path: Path) -> list[dict]:
    proc = subprocess.run(
        ["gpg", "--batch", "--yes", "--decrypt", str(path)],
        check=True, capture_output=True,
    )
    return [json.loads(line) for line in proc.stdout.decode().splitlines() if line]


def _assert_clean_jpeg(path: Path) -> None:
    with Image.open(path) as im:
        assert len(im.getexif()) == 0
        assert "icc_profile" not in im.info
        assert "exif" not in im.info
        assert "xmp" not in im.info


def _reviewer_dirs(out: Path) -> list[Path]:
    return sorted(p for p in out.iterdir() if p.is_dir() and p.name.startswith("reviewer-"))


@pytest.fixture(scope="module")
def gnupg_home(tmp_path_factory):
    if shutil.which("gpg") is None:
        pytest.skip("gpg missing")
    home = tmp_path_factory.mktemp("gnupg")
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
    return home


@pytest.fixture
def gpg_env(gnupg_home, monkeypatch):
    monkeypatch.setenv("GNUPGHOME", str(gnupg_home))
    return gnupg_home


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return _build_world(tmp_path_factory.mktemp("world"))


@pytest.fixture(scope="module")
def built(world, gnupg_home, tmp_path_factory):
    out = tmp_path_factory.mktemp("sets") / "set"
    old = os.environ.get("GNUPGHOME")
    os.environ["GNUPGHOME"] = str(gnupg_home)
    try:
        report = _run(world, out)
    finally:
        if old is None:
            os.environ.pop("GNUPGHOME", None)
        else:
            os.environ["GNUPGHOME"] = old
    return {"out": out, "report": report, "world": world}


def test_end_to_end_counts(built):
    report = built["report"]
    world = built["world"]
    assert report["surveys_used"] == 1
    assert report["surveys_excluded"] == 1
    assert report["surveys_refused"] == 0
    assert report["strata"] == world["strata"]
    assert report["excluded_land"] == world["excluded_land"]
    assert report["uncovered"] == world["uncovered"]
    assert not (built["out"] / "FAILED").exists()
    on_disk = json.loads((built["out"] / "report.json").read_text(encoding="utf-8"))
    assert on_disk["strata"] == world["strata"]
    assert on_disk["schema"] == "symsorter.blind_slices/1"


def test_no_leak(built):
    out = built["out"]
    world = built["world"]
    folders = _reviewer_dirs(out)
    assert len(folders) == 4
    forbidden = [USED, "SITEALPHA", "FLIGHTONE", "GRAV", "LAKE", "GRAVFRAME", "HIDDENFLIGHT"]
    forbidden.extend(sorted(world["stems"]))
    for folder in folders:
        names = {path.name for path in folder.iterdir()}
        assert names == {"project.json", "images", "legend"}
        images = list((folder / "images").iterdir())
        assert images and all(path.is_file() and path.suffix == ".jpg" for path in images)
        legend_dir = folder / "legend"
        assert legend_dir.is_dir()
        legend_files = list(legend_dir.iterdir())
        assert all(path.is_file() and path.suffix == ".jpg" and path.stem in DOT_CLASSES
                   for path in legend_files)
        raw = (folder / "project.json").read_text(encoding="utf-8")
        project = json.loads(raw)
        assert set(project) == PROJECT_KEYS
        assert set(project["legend"]) == set(DOT_CLASSES)
        for name, rel in project["legend"].items():
            if rel is None:
                assert not (legend_dir / f"{name}.jpg").exists()
            else:
                assert rel == f"legend/{name}.jpg"
                assert (folder / rel).is_file()
        blob = raw.encode("utf-8")
        for image in images:
            blob += image.read_bytes()
            _assert_clean_jpeg(image)
        for image in legend_files:
            blob += image.read_bytes()
            _assert_clean_jpeg(image)
        for token in forbidden:
            assert token.encode("utf-8") not in blob
    legends = [
        json.loads((folder / "project.json").read_text(encoding="utf-8"))["legend"]
        for folder in folders
    ]
    assert legends[0] == legends[1] == legends[2] == legends[3]
    packs = [
        sorted((path.name, path.read_bytes()) for path in (folder / "legend").iterdir())
        for folder in folders
    ]
    assert packs[0] == packs[1] == packs[2] == packs[3]


def test_reviewer_lists_follow_global_order(built):
    rows = _csv_rows(built["out"] / "slices.csv")
    order = [row["slice_uuid"] for row in sorted(rows, key=lambda row: int(row["order"]))]
    assert order == [row["slice_uuid"] for row in rows]
    seen = []
    for folder in _reviewer_dirs(built["out"]):
        project = json.loads((folder / "project.json").read_text(encoding="utf-8"))
        slices = [entry["slice"] for entry in project["slices"]]
        positions = [order.index(sid) for sid in slices]
        assert positions == sorted(positions)
        seen.extend(slices)
    assert set(seen) == set(order)


def test_doubles_in_two_reviewers_only(built):
    rows = {row["slice_uuid"]: row for row in _csv_rows(built["out"] / "slices.csv")}
    who: dict[str, list[str]] = defaultdict(list)
    for folder in _reviewer_dirs(built["out"]):
        project = json.loads((folder / "project.json").read_text(encoding="utf-8"))
        for entry in project["slices"]:
            who[entry["slice"]].append(project["review_uuid"])
    assert who
    doubles = 0
    for sid, reviewers in who.items():
        assert len(reviewers) in (1, 2)
        assert len(set(reviewers)) == len(reviewers)
        csv_ids = [part for part in rows[sid]["review_uuids"].split(";") if part]
        assert set(csv_ids) == set(reviewers)
        assert len(csv_ids) == len(reviewers)
        if len(reviewers) == 2:
            doubles += 1
    assert doubles >= 1
    assert built["report"]["effort"]["doubles"] == doubles
    assert built["report"]["effort"]["unique"] == len(rows)
    assert built["report"]["effort"]["slice_reviews"] == len(rows) + doubles


def test_turtle_cell_never_excluded(built, gpg_env):
    world = built["world"]
    records = _decrypt(built["out"] / "key.jsonl.gpg")
    cells = [rec for rec in records if rec["kind"] == "cell"]
    animals = [rec for rec in records if rec["kind"] == "animal"]
    assert animals
    turtle_cells = {tuple(rec["cell"]) for rec in animals}
    for rec in cells:
        if tuple(rec["cell"]) in turtle_cells:
            assert rec["stratum"] == "M"
        if rec["frame"] == world["beach"]:
            assert tuple(rec["cell"]) in turtle_cells
    assert any(rec["frame"] == world["beach"] and rec["stratum"] == "M" for rec in cells)
    survey = next(rec for rec in records if rec["kind"] == "survey")
    assert survey["excluded_land"] == world["excluded_land"]
    assert survey["excluded_land"] >= 1
    assert survey["pose_source"]["nominal"] > 0
    assert survey["pose_source"]["dewarp"] == 0
    assert built["report"]["pose_source"] == {"dewarp": 0, "nominal": survey["pose_source"]["nominal"]}


def test_budget_exceeds_population(world, gpg_env, tmp_path):
    out = tmp_path / "all"
    report = _run(world, out, budget=10**9)
    assert report["took_all"] is True
    assert "budget exceeds" in report["note"]
    rows = _csv_rows(out / "slices.csv")
    assert len(rows) == sum(report["strata"].values())
    assert rows
    assert all(float(row["pi"]) == pytest.approx(1.0) for row in rows)


def test_out_exists_refuses(world, gpg_env, tmp_path):
    out = tmp_path / "already"
    out.mkdir()
    marker = out / "marker.txt"
    marker.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="already exists"):
        _run(world, out)
    assert marker.read_text(encoding="utf-8") == "keep"
    assert not (out / "report.json").exists()
    assert not (out / "set.json").exists()
    assert not (out / "FAILED").exists()


def test_frames_without_labelme_or_pose_counted(built):
    report = built["report"]
    world = built["world"]
    assert report["frames_without_labelme"] == world["without_labelme"]
    assert report["frames_without_pose"] == world["without_pose"]
    assert world["without_labelme"] > 0
    assert world["without_pose"] == 1


def test_key_decrypts_and_maps_back(built, gpg_env):
    world = built["world"]
    records = _decrypt(built["out"] / "key.jsonl.gpg")
    slices = [rec for rec in records if rec["kind"] == "slice"]
    assert slices
    for rec in slices:
        assert rec["frame"] in world["images"]
        look = world["covered"][(rec["cell"][0], rec["cell"][1])]
        assert rec["frame"] == look.frame
        x0, y0 = rec["window"]
        assert (x0, y0) == look.window()
        with Image.open(world["images"][rec["frame"]]) as src:
            crop = np.asarray(src.convert("RGB").crop((x0, y0, x0 + 752, y0 + 752)))
        found = list(built["out"].glob(f"reviewer-*/images/{rec['slice']}.jpg"))
        assert found
        for path in found:
            with Image.open(path) as got:
                arr = np.asarray(got)
            assert arr.shape == (752, 752, 3)
            assert abs(arr.astype(np.int16) - crop.astype(np.int16)).mean() < 8


def test_cli_help_lists_blind_slices():
    from typer.testing import CliRunner
    result = CliRunner().invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "blind-slices" in result.output


def test_dets_manifest_must_match_card(world, gpg_env, tmp_path):
    dets = tmp_path / "dets"
    dets.mkdir()
    good = json.loads((world["dets_dir"] / "manifest.json").read_text(encoding="utf-8"))
    good["weights_sha256"] = "ff" * 32
    (dets / "manifest.json").write_text(json.dumps(good), encoding="utf-8")
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="weights_sha256"):
        _run(world, out, dets_dir=dets)
    assert not out.exists()


def test_key_lists_legend_version_and_item(built, gpg_env):
    from symsorter.blind.legend import legend_record

    records = _decrypt(built["out"] / "key.jsonl.gpg")
    run_rec = next(rec for rec in records if rec["kind"] == "run")
    assert run_rec["legend"] == legend_record(
        built["world"]["golden"], {USED.split("/")[-1]}
    )


def test_set_card_written(built, gpg_env):
    out = built["out"]
    card = json.loads((out / "set.json").read_text(encoding="utf-8"))
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    records = _decrypt(out / "key.jsonl.gpg")
    run_rec = next(rec for rec in records if rec["kind"] == "run")
    set_uuid = card["set_uuid"]
    assert report["set_uuid"] == set_uuid
    assert run_rec["set_uuid"] == set_uuid
    assert card["n_flights"] == 1
    assert "n_surveys" not in card
    projects = list(out.glob("reviewer-*/project.json"))
    assert len(projects) == 4
    for path in projects:
        assert json.loads(path.read_text(encoding="utf-8"))["set_uuid"] == set_uuid
    assert (out / "README.md").is_file()


def test_slice_record_has_marks_in_slice_px(tmp_path):
    """A turtle seen in three frames lists three marks in slice pixels."""
    turtle, _other = separated_turtles()
    poses, wh, marks, _dets = make_survey(turtles=[turtle])
    assert len(marks) == 3
    assert len({mark.frame for mark in marks}) == 3
    side = cell_side(poses)
    animals = cluster_animals(marks, poses, flights(poses), side)
    assert len(animals) == 1
    animal = animals[0]
    assert len(animal.marks) == 3
    covered, _uncovered = build_cells(poses, wh, side)
    assert animal.cell in covered
    look = covered[animal.cell]
    look_mark = next(mark for mark in animal.marks if mark.frame == look.frame)
    x0, y0 = look.window()

    survey = _Survey(
        line="AU/SYNTH/FLIGHT",
        index=1,
        folder=tmp_path,
        rows=[],
        marks=list(marks),
        frame=None,
        offset=0.0,
        offset_source="override",
        fit_info={},
        poses=poses,
        side=side,
        animals=animals,
        covered=covered,
    )
    cell = _Cell(
        survey_index=1,
        survey_line=survey.line,
        cell=animal.cell,
        stratum="M",
        look=look,
        score=0.5,
        turtles=1,
        mark_ids=[mark.mark_id for mark in animal.marks],
        image=tmp_path / "frame.jpg",
    )
    opts = BlindOptions(
        surveys=tmp_path / "surveys.txt",
        survey_roots=(tmp_path,),
        dets_dir=tmp_path / "dets",
        golden_root=tmp_path / "golden",
        out=tmp_path / "out",
        gpg_recipient=RECIPIENT,
        predictor_card=tmp_path / "model.json",
    )
    records = _key_records(
        opts, [survey], [], {"M": [cell], "N": [], "R": []}, [cell], [["a"]],
        "set-1", {"a": "rev-a", "b": "rev-b"}, ["slice-1"], ["a", "b"],
        {"M": 0.25, "N": 0.25, "R": 0.5}, 1, 0.25, [0.1], False, {},
    )
    slices = [rec for rec in records if rec["kind"] == "slice"]
    assert len(slices) == 1
    listed = slices[0]["marks"]
    assert len(listed) == 3
    assert {entry["mark_id"] for entry in listed} == {mark.mark_id for mark in animal.marks}
    on_look = [entry for entry in listed if entry["on_look"]]
    assert len(on_look) == 1
    got = on_look[0]
    assert set(got) == {"mark_id", "label", "x", "y", "on_look"}
    assert got["mark_id"] == look_mark.mark_id
    assert got["label"] == look_mark.label
    assert got["x"] == pytest.approx(look_mark.u - x0)
    assert got["y"] == pytest.approx(look_mark.v - y0)
    for entry in listed:
        assert set(entry) == {"mark_id", "label", "x", "y", "on_look"}
        if entry["on_look"]:
            continue
        assert entry["on_look"] is False
        assert math.hypot(entry["x"] - got["x"], entry["y"] - got["y"]) <= 2.0


def test_failed_run_marks_failed_not_finished(world, gpg_env, tmp_path):
    out = tmp_path / "boom"
    with pytest.raises(RuntimeError):
        _run(world, out, encoder=BoomEncoder())
    text = (out / "FAILED").read_text(encoding="utf-8")
    assert text == "RuntimeError\n"
    assert "/" not in text
    assert not (out / "report.json").exists()
    assert not (out / "set.json").exists()


def test_set_card_has_dets_manifest_sha(built, gpg_env):
    out = built["out"]
    manifest = built["world"]["dets_dir"] / "manifest.json"
    digest = sha256_file(manifest)
    card = json.loads((out / "set.json").read_text(encoding="utf-8"))
    assert card["dets_manifest_sha256"] == digest
    records = _decrypt(out / "key.jsonl.gpg")
    run_rec = next(rec for rec in records if rec["kind"] == "run")
    assert run_rec["dets_manifest_sha256"] == digest


def test_unreadable_frame_skipped_and_counted(world, gpg_env, tmp_path):
    import shutil
    dets = tmp_path / "dets_err"
    shutil.copytree(world["dets_dir"], dets)
    path = dets / "FLIGHTONE.jsonl"
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    bad = lines[0]["frame"]
    lines[0] = {"frame": bad, "wh": None, "dets": [], "error": "RuntimeError: Image is incomplete or truncated"}
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    out = tmp_path / "err_set"
    report = _run(world, out, dets_dir=dets)
    assert report["frames_unreadable"] == 1
    frames = {str(record.get("frame")) for record in _decrypt(out / "key.jsonl.gpg") if record.get("frame")}
    assert Path(bad).stem not in {Path(f).stem for f in frames}


def test_dry_run_counts_and_writes_nothing(world, gpg_env, tmp_path):
    out = tmp_path / "dry"
    report = _run(world, out, dry_run=True)
    assert report["dry_run"] is True
    assert not out.exists()
    assert set(report["strata"]) == set(report["would_take"])
    assert sum(report["would_take"].values()) == min(report["budget"], sum(report["strata"].values()))
    full = _run(world, tmp_path / "real")
    assert report["strata"] == full["strata"]
    text = json.dumps(report)
    assert "FLIGHTONE" not in text


def test_report_counts_pose_rows_by_origin(world, gpg_env, tmp_path):
    from symsorter.blind.exifpose import ROW_SOURCE

    def tagged(paths):
        rows = list(world["exif_reader"](paths))
        return [{**row, ROW_SOURCE: "csv" if i % 2 == 0 else "exif"} for i, row in enumerate(rows)]

    report = _run(world, tmp_path / "dry", dry_run=True, exif_reader=tagged)
    rows = report["pose_rows"]
    assert rows["csv"] > 0 and rows["exif"] > 0
    plain = _run(world, tmp_path / "dry2", dry_run=True)
    assert plain["pose_rows"]["csv"] == 0  # untagged rows count as exif
    assert plain["pose_rows"]["exif"] == rows["csv"] + rows["exif"]


def test_unknown_poses_option_refused(world, gpg_env, tmp_path):
    with pytest.raises(ValueError, match="poses must be csv or exif"):
        run(_options(world, tmp_path / "x", poses="gps"), encoder=world["encoder"], uniform=_uniform)
