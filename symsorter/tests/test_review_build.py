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
