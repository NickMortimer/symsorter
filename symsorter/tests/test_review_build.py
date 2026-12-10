import json

import pytest
from PIL import Image

from symsorter.review.build import build_flight, read_detections
from symsorter.review.contract import load_candidates, load_embeddings
from symsorter.tests.test_review_crops import FakeEncoder


def _setup(tmp_path, sealed_ids=""):
    frames = []
    for n in range(2):
        p = tmp_path / "F1" / f"fr{n}.jpg"
        p.parent.mkdir(exist_ok=True)
        Image.new("RGB", (400, 400), (60 * n + 30,) * 3).save(p)
        frames.append(p)
    dets = tmp_path / "dets.jsonl"
    with open(dets, "w") as f:
        f.write(json.dumps({"frame": str(frames[0]), "dets": [[10, 10, 50, 50, 0.1], [100, 100, 150, 150, 0.9], [200, 200, 240, 240, 0.5]]}) + "\n")
        f.write(json.dumps({"frame": str(frames[1]), "dets": [[10, 10, 50, 50, 0.05]]}) + "\n")
    sealed = tmp_path / "sealed.txt"
    sealed.write_text(sealed_ids)
    return frames, dets, sealed


def test_read_detections_ids_sorted_before_floor(tmp_path):
    _, dets, _ = _setup(tmp_path)
    out = read_detections(dets, 0.2)
    assert len(out) == 1  # frame with no kept dets omitted
    assert [c.id for c in out[0][1]] == ["fr0#0", "fr0#1"]
    assert [c.score for c in out[0][1]] == [0.9, 0.5]
    assert read_detections(dets, 0.0)[0][1][2].id == "fr0#2"


def test_build_flight_writes_contract_files(tmp_path):
    _, dets, sealed = _setup(tmp_path)
    out = tmp_path / "out"
    c = build_flight(dets, out, "F1", FakeEncoder(), sealed=sealed, detector="d", weights="w")
    c2 = load_candidates(out / "candidates.json")
    ids, t, ctx, enc = load_embeddings(out / "embeddings.npz")
    assert ids == [i.id for i in c2.items] == ["fr0#0", "fr0#1"]
    assert enc == "fake" == c2.encoder and c2.version == c.version
    assert c2.survey_id == "F1" and t.shape[0] == 2 and ctx.shape[0] == 2


def test_build_refuses_sealed_flight(tmp_path):
    _, dets, sealed = _setup(tmp_path, "site/F1\n")
    with pytest.raises(ValueError, match="sealed"):
        build_flight(dets, tmp_path / "out", "F1", FakeEncoder(), sealed=sealed)


def test_build_allows_dropped_flight(tmp_path):
    _, dets, sealed = _setup(tmp_path, "other\n")
    (tmp_path / "dropped.txt").write_text("F1\n")
    build_flight(dets, tmp_path / "out", "F1", FakeEncoder(), sealed=sealed)


def test_build_refuses_overwrite_when_decisions_exist_and_archives_with_new_version(tmp_path):
    _, dets, sealed = _setup(tmp_path)
    out = tmp_path / "out"
    build_flight(dets, out, "F1", FakeEncoder(), sealed=sealed)
    (out / "turtle").mkdir()
    (out / "turtle" / "decisions.jsonl").write_text("{}\n")
    with pytest.raises(FileExistsError, match="decisions.jsonl"):
        build_flight(dets, out, "F1", FakeEncoder(), sealed=sealed)
    build_flight(dets, out, "F1", FakeEncoder(), sealed=sealed, new_version=True)
    assert (out / "old_v1" / "candidates.json").exists()
    assert (out / "old_v1" / "embeddings.npz").exists()
    assert (out / "old_v1" / "turtle" / "decisions.jsonl").exists()
    assert not (out / "turtle").exists() and (out / "candidates.json").exists()
    (out / "turtle").mkdir()
    (out / "turtle" / "decisions.jsonl").write_text("{}\n")
    build_flight(dets, out, "F1", FakeEncoder(), sealed=sealed, new_version=True)
    assert (out / "old_v2" / "turtle").exists() and (out / "old_v1").exists()


def test_build_extras_have_no_score_and_source(tmp_path):
    frames, dets, sealed = _setup(tmp_path)
    ex = tmp_path / "ex.jsonl"
    ex.write_text(json.dumps({"frame": str(frames[1]), "box": [20, 20, 60, 60], "source": "sam"}) + "\n")
    c = build_flight(dets, tmp_path / "out", "F1", FakeEncoder(), sealed=sealed, extras=ex)
    x = [i for i in c.items if i.id == "fr1#x0"][0]
    assert x.score is None and x.source == "sam"
    assert load_embeddings(tmp_path / "out" / "embeddings.npz")[0] == [i.id for i in c.items]


def test_rebuild_with_new_floor_drops_stale_chunks(tmp_path):
    _, dets, sealed = _setup(tmp_path)
    out = tmp_path / "out"
    build_flight(dets, out, "F1", FakeEncoder(), sealed=sealed, floor=0.2)
    c = build_flight(dets, out, "F1", FakeEncoder(), sealed=sealed, floor=0.0)
    ids = load_embeddings(out / "embeddings.npz")[0]
    assert ids == [i.id for i in c.items] and len(ids) == 4


class OtherEncoder(FakeEncoder):
    name = "other"

    def __call__(self, images):
        return super().__call__(images)[:, ::-1].copy()


def test_rebuild_with_different_encoder_reencodes(tmp_path):
    _, dets, sealed = _setup(tmp_path)
    out = tmp_path / "out"
    build_flight(dets, out, "F1", FakeEncoder(), sealed=sealed)
    t1 = load_embeddings(out / "embeddings.npz")[1]
    enc = OtherEncoder()
    build_flight(dets, out, "F1", enc, sealed=sealed)
    assert enc.calls > 0
    ids, t2, _, name = load_embeddings(out / "embeddings.npz")
    assert name == "other" and not (t1 == t2).all()


def test_stale_chunks_without_fingerprint_are_dropped(tmp_path):
    _, dets, sealed = _setup(tmp_path)
    out = tmp_path / "out"
    build_flight(dets, out, "F1", FakeEncoder(), sealed=sealed)
    (out / "_work" / "fingerprint.txt").unlink()
    enc = FakeEncoder()
    build_flight(dets, out, "F1", enc, sealed=sealed)
    assert enc.calls > 0


def _bare_dets(tmp_path, names=("fr0.jpg", "fr1.jpg")):
    dets = tmp_path / "bare.jsonl"
    with open(dets, "w") as f:
        for name in names:
            f.write(json.dumps({"frame": name, "dets": [[10, 10, 50, 50, 0.9]]}) + "\n")
    return dets


def test_line_and_frame_index_are_null_until_the_chase(tmp_path):
    _, dets, sealed = _setup(tmp_path)
    c = build_flight(dets, tmp_path / "out", "F1", FakeEncoder(), sealed=sealed)
    assert all(i.line is None and i.frame_index is None for i in c.items)
    raw = json.loads((tmp_path / "out" / "candidates.json").read_text())
    assert all(i["line"] is None and i["frame_index"] is None for i in raw["items"])


def test_bare_frame_names_resolved_via_survey_roots(tmp_path):
    _, _, sealed = _setup(tmp_path)
    roots = tmp_path / "surveys"
    for n in range(2):
        p = roots / "AU" / "F1" / "F1" / f"fr{n}.JPG"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (400, 400), (90,) * 3).save(p)
    dets = _bare_dets(tmp_path)
    c = build_flight(dets, tmp_path / "out", "F1", FakeEncoder(), sealed=sealed,
                     survey_roots=[roots])
    assert [i.id for i in c.items] == ["fr0#0", "fr1#0"]


def test_unresolved_frames_fail_before_archive(tmp_path):
    _, dets, sealed = _setup(tmp_path)
    out = tmp_path / "out"
    build_flight(dets, out, "F1", FakeEncoder(), sealed=sealed)
    (out / "turtle").mkdir()
    (out / "turtle" / "decisions.jsonl").write_text("{}\n")
    before = (out / "candidates.json").read_bytes()
    bare = _bare_dets(tmp_path, ("fr0.jpg", "gone1.jpg", "gone2.jpg"))
    enc = FakeEncoder()
    with pytest.raises(ValueError, match=r"2 frames.*gone1"):
        build_flight(bare, out, "F1", enc, sealed=sealed, survey_roots=[tmp_path],
                     new_version=True)
    assert enc.calls == 0
    assert not (out / "old_v1").exists()
    assert (out / "candidates.json").read_bytes() == before
    assert (out / "turtle" / "decisions.jsonl").exists()


def test_build_refuses_sealed_survey_id(tmp_path):
    _, dets, sealed = _setup(tmp_path, "AU/SITE/SEALEDFLIGHT\n")
    with pytest.raises(ValueError, match="sealed"):
        build_flight(dets, tmp_path / "out", "F1", FakeEncoder(), sealed=sealed,
                     survey_id="AU/SITE/SEALEDFLIGHT")


def test_absolute_frame_in_wrong_flight_folder_refused(tmp_path):
    _, _, sealed = _setup(tmp_path)
    other = tmp_path / "F2" / "fr9.jpg"
    other.parent.mkdir()
    Image.new("RGB", (400, 400)).save(other)
    dets = tmp_path / "abs.jsonl"
    dets.write_text(json.dumps({"frame": str(other), "dets": [[10, 10, 50, 50, 0.9]]}) + "\n")
    with pytest.raises(ValueError, match="F1"):
        build_flight(dets, tmp_path / "out", "F1", FakeEncoder(), sealed=sealed)
    assert not (tmp_path / "out").exists()


def test_cli_review_build_reports_unresolved_frames(tmp_path):
    from typer.testing import CliRunner

    from symsorter.cli import app
    _, _, sealed = _setup(tmp_path)
    dets = _bare_dets(tmp_path, ("gone.jpg",))
    res = CliRunner().invoke(app, ["review-build", str(dets), "--flight", "F1", "--out",
                                   str(tmp_path / "out"), "--sealed", str(sealed),
                                   "--survey-root", str(tmp_path)])
    assert res.exit_code == 1 and "1 frames not found" in res.output and "gone" in res.output
    assert not (tmp_path / "out").exists()


def _pose_flight(tmp_path, drop=None):
    from symsorter.tests.review_fixtures import synthetic_line
    poses, _ = synthetic_line(3)
    rows = ["image,easting,northing,h,yaw,tilt,roll,fx,fy,cx,cy,time"]
    for s, p in poses.items():
        if s != drop:
            rows.append(f"{s}.jpg,{p.easting},{p.northing},{p.h},{p.yaw},{p.tilt},{p.roll},"
                        f"{p.fx},{p.fy},{p.cx},{p.cy},{p.time}")
    pose_csv = tmp_path / "pose.csv"
    pose_csv.write_text("\n".join(rows) + "\n")
    # two fixed ground points, seen in every frame at pixel centres via the inverse nadir mapping
    dets = tmp_path / "dets.jsonl"
    with open(dets, "w") as f:
        for s, p in poses.items():
            fr = tmp_path / "F1" / f"{s}.jpg"
            fr.parent.mkdir(exist_ok=True)
            Image.new("RGB", (1000, 800), (40,) * 3).save(fr)
            boxes = []
            for k, (oe, on) in enumerate(((0.0, 0.0), (6.0, 0.0))):
                u = p.cx + p.fx * (oe - p.easting) / p.h
                v = p.cy - p.fy * (on - p.northing) / p.h
                boxes.append([u - 20, v - 20, u + 20, v + 20, 0.9 - 0.1 * k])
            f.write(json.dumps({"frame": str(fr), "dets": boxes}) + "\n")
    sealed = tmp_path / "sealed.txt"
    sealed.write_text("")
    return dets, sealed, pose_csv


def test_build_with_pose_writes_groups(tmp_path):
    dets, sealed, pose_csv = _pose_flight(tmp_path)
    c = build_flight(dets, tmp_path / "out", "F1", FakeEncoder(), sealed=sealed, pose=pose_csv)
    members = {}
    for i in c.items:
        assert i.e is not None and i.line is not None and i.frame_index is not None
        members.setdefault(i.group, []).append(i.frame_stem)
    assert len(members) == 2 and all(len(v) == 3 for v in members.values())
    assert c.grouping["no_pose_frames"] == 0 and c.grouping["method"] == "link"
    assert len(c.grouping["pose_sha256"]) == 64
    assert load_candidates(tmp_path / "out" / "candidates.json").grouping == c.grouping


def test_build_with_pose_missing_row_gets_nopose_groups(tmp_path):
    dets, sealed, pose_csv = _pose_flight(tmp_path, drop="p1")
    c = build_flight(dets, tmp_path / "out", "F1", FakeEncoder(), sealed=sealed, pose=pose_csv)
    nop = [i for i in c.items if i.frame_stem == "p1"]
    assert len(nop) == 2 and all(i.group == f"nopose#{i.id}" and i.e is None for i in nop)
    assert c.grouping["no_pose_frames"] == 1
    assert len({i.group for i in c.items if i.frame_stem != "p1"}) == 2


def test_build_without_pose_has_no_group_fields(tmp_path):
    _, dets, sealed = _setup(tmp_path)
    c = build_flight(dets, tmp_path / "out", "F1", FakeEncoder(), sealed=sealed)
    raw = json.loads((tmp_path / "out" / "candidates.json").read_text())
    assert c.grouping is None and "grouping" not in raw and all("group" not in i for i in raw["items"])


def test_bad_pose_path_leaves_previous_output_unarchived(tmp_path):
    dets, sealed, pose_csv = _pose_flight(tmp_path)
    out = tmp_path / "out"
    build_flight(dets, out, "F1", FakeEncoder(), sealed=sealed, pose=pose_csv)
    (out / "r1").mkdir()
    (out / "r1" / "decisions.jsonl").write_text("")
    with pytest.raises(ValueError, match="pose"):
        build_flight(dets, out, "F1", FakeEncoder(), sealed=sealed, new_version=True,
                     pose=tmp_path / "typo.csv")
    assert (out / "candidates.json").exists() and (out / "r1" / "decisions.jsonl").exists()
    assert not (out / "old_v1").exists()


def test_v2_flight_log_refuses_rebuild_and_archives_log_and_summary(tmp_path):
    """v2 layout: decisions.jsonl and summary.json sit at the top of the flight folder."""
    _, dets, sealed = _setup(tmp_path)
    out = tmp_path / "out"
    build_flight(dets, out, "F1", FakeEncoder(), sealed=sealed)
    (out / "decisions.jsonl").write_text("{}\n")
    (out / "summary.json").write_text("{}\n")
    with pytest.raises(FileExistsError, match="decisions.jsonl"):
        build_flight(dets, out, "F1", FakeEncoder(), sealed=sealed)
    assert (out / "decisions.jsonl").exists() and not (out / "old_v1").exists()
    build_flight(dets, out, "F1", FakeEncoder(), sealed=sealed, new_version=True)
    for name in ("candidates.json", "embeddings.npz", "decisions.jsonl", "summary.json"):
        assert (out / "old_v1" / name).exists(), name
    assert not (out / "decisions.jsonl").exists() and not (out / "summary.json").exists()
    assert (out / "candidates.json").exists()


def test_v2_bad_pose_path_leaves_flight_log_unarchived(tmp_path):
    dets, sealed, pose_csv = _pose_flight(tmp_path)
    out = tmp_path / "out"
    build_flight(dets, out, "F1", FakeEncoder(), sealed=sealed, pose=pose_csv)
    (out / "decisions.jsonl").write_text("")
    with pytest.raises(ValueError, match="pose"):
        build_flight(dets, out, "F1", FakeEncoder(), sealed=sealed, new_version=True,
                     pose=tmp_path / "typo.csv")
    assert (out / "candidates.json").exists() and (out / "decisions.jsonl").exists()
    assert not (out / "old_v1").exists()


def test_build_look_above_horizon_gets_nopose_group_but_frame_has_pose(tmp_path):
    """project() ValueError (ray at/above the horizon): own nopose group, e/n unset, and the
    frame is not counted in no_pose_frames (it has a pose row)."""
    dets, sealed, pose_csv = _pose_flight(tmp_path)
    rows = pose_csv.read_text().splitlines()
    head = rows[0].split(",")
    cells = rows[1].split(",")                       # p0: both objects are ahead of the camera
    assert cells[0] == "p0.jpg"
    cells[head.index("tilt")] = "89"
    rows[1] = ",".join(cells)
    pose_csv.write_text("\n".join(rows) + "\n")
    c = build_flight(dets, tmp_path / "out", "F1", FakeEncoder(), sealed=sealed, pose=pose_csv)
    p0 = [i for i in c.items if i.frame_stem == "p0"]
    assert len(p0) == 2
    assert all(i.group == f"nopose#{i.id}" and i.e is None and i.n is None for i in p0)
    assert all(i.line is None and i.frame_index is None for i in p0)
    assert c.grouping["no_pose_frames"] == 0
    assert len({i.group for i in c.items if i.frame_stem != "p0"}) == 2
