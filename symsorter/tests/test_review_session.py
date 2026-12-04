import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from symsorter.review.contract import (
    GOLDEN_SCHEMA, Candidate, Candidates, ContractError, load_decisions, save_embeddings,
    write_candidates,
)
from symsorter.review.session import (
    ReviewSession, load_review_local, save_review_local,
)
from symsorter.slices.session import LocalSettings

ENC = "dinov3:dinov2-base"
FLIGHT = "F1"


def _unit(rng, n, d=8):
    a = rng.normal(size=(n, d)).astype(np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def make_flight(tmp_path: Path, n: int, *, n_extra: int = 0, golden_n: int = 4,
                frames_root: Path | None = None, encoder: str = ENC):
    """Write candidates.json, embeddings.npz and golden v1; returns (flight_dir, golden_dir)."""
    rng = np.random.default_rng(0)
    flight_dir = tmp_path / FLIGHT
    items = []
    for k in range(n):
        items.append(Candidate(f"img{k // 3:03d}#{k % 3}", f"img{k // 3:03d}",
                               (100.0 + k, 100.0 + k, 140.0 + k, 150.0 + k), 0.9 - 0.01 * k))
    for k in range(n_extra):
        items.append(Candidate(f"img000#x{k}", "img000", (50.0, 50.0, 90.0, 90.0), None,
                               source="human"))
    write_candidates(flight_dir / "candidates.json", Candidates(
        FLIGHT, FLIGHT, "det", "w.pt", 0.2, encoder, tuple(items)))
    ids = [c.id for c in items]
    save_embeddings(flight_dir / "embeddings.npz", ids, _unit(rng, len(ids)),
                    _unit(rng, len(ids)), encoder)
    gdir = tmp_path / "golden" / "v1"
    (gdir / "thumbs").mkdir(parents=True, exist_ok=True)
    gids = [f"g{k}" for k in range(golden_n)]
    for g in gids:
        Image.new("RGB", (8, 8)).save(gdir / "thumbs" / f"{g}.jpg")
    (gdir / "manifest.json").write_text(json.dumps({
        "schema": GOLDEN_SCHEMA, "version": "v1", "class": "turtle", "encoder": encoder,
        "items": [{"id": g, "thumb": f"thumbs/{g}.jpg", "flight": "G", "frame_stem": g,
                   "box": [0, 0, 8, 8], "view": "surface"} for g in gids]}))
    save_embeddings(gdir / "embeddings.npz", gids, _unit(rng, golden_n),
                    _unit(rng, golden_n), encoder)
    if frames_root is not None:
        for stem in sorted({c.frame_stem for c in items}):
            p = Path(frames_root) / FLIGHT / "images" / f"{stem}.JPG"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (400, 300), (60, 90, 120)).save(p)
    return flight_dir, gdir


def local(tmp_path):
    return LocalSettings([tmp_path], "nick")


def open_session(tmp_path, fd, gd, tiles=(4, 3)):
    return ReviewSession(fd, "turtle", gd, local(tmp_path), tiles_for=lambda: tiles)


def test_review_local_roundtrip(tmp_path):
    assert load_review_local(tmp_path) is None
    save_review_local(tmp_path, LocalSettings([Path("/a")], "x"))
    s = load_review_local(tmp_path)
    assert s.survey_roots == [Path("/a")] and s.reviewer == "x"


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_new_session_needs_grid_then_writes_rows(tmp_path):
    fd, gd = make_flight(tmp_path, 30)
    s = open_session(tmp_path, fd, gd)
    assert s.grid is None and len(s.current_screen()) == 12
    row = s.end_screen("R")
    assert row.grid == (4, 3) and len(row.shown) == 12 and row.reviewer == "nick"
    assert len((fd / "turtle" / "decisions.jsonl").read_text().splitlines()) == 1


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_no_grid_source_refuses(tmp_path):
    fd, gd = make_flight(tmp_path, 30)
    s = ReviewSession(fd, "turtle", gd, local(tmp_path))
    with pytest.raises(ValueError):
        s.end_screen("R")
    s.set_grid((4, 3))
    assert len(s.current_screen()) == 12
    s.end_screen("R")
    with pytest.raises(ValueError):
        s.set_grid((2, 2))


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_resume_gives_same_next_screen_and_zoom(tmp_path):
    fd, gd = make_flight(tmp_path, 40)
    a = open_session(tmp_path, fd, gd)
    a.zoom = 128
    a.end_screen("T", selected={a.current_screen()[0].id})
    a.end_screen("R")
    b = ReviewSession(fd, "turtle", gd, local(tmp_path))
    assert [c.id for c in b.current_screen()] == [c.id for c in a.current_screen()]
    assert b.zoom == 128 and b.grid == (4, 3)
    assert b.seed_candidates() == a.seed_candidates()


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_undo_after_reopen(tmp_path):
    fd, gd = make_flight(tmp_path, 40)
    a = open_session(tmp_path, fd, gd)
    first = [c.id for c in a.current_screen()]
    a.end_screen("R")
    b = ReviewSession(fd, "turtle", gd, local(tmp_path))
    assert b.undo() is True
    assert [c.id for c in b.current_screen()] == first
    rows = load_decisions(fd / "turtle" / "decisions.jsonl")
    assert rows[-1].key == "Z" and rows[-1].undo == 1
    assert b.undo() is False
    c = ReviewSession(fd, "turtle", gd, local(tmp_path))
    assert [x.id for x in c.current_screen()] == first


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_refuses_changed_candidates(tmp_path):
    fd, gd = make_flight(tmp_path, 30)
    open_session(tmp_path, fd, gd).end_screen("R")
    make_flight(tmp_path, 31)
    with pytest.raises(ContractError, match="candidates changed"):
        ReviewSession(fd, "turtle", gd, local(tmp_path))


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_refuses_changed_golden_and_encoder_mismatch(tmp_path):
    fd, gd = make_flight(tmp_path, 30)
    open_session(tmp_path, fd, gd).end_screen("R")
    m = json.loads((gd / "manifest.json").read_text())
    m["version"] = "v2"
    (gd / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ContractError, match="golden library changed"):
        ReviewSession(fd, "turtle", gd, local(tmp_path))
    t = tmp_path / "other"
    t.mkdir()
    fd2, _ = make_flight(t, 30)
    _, gd2 = make_flight(tmp_path / "g2", 5, encoder="other:enc")
    with pytest.raises(ValueError, match="encoder"):
        ReviewSession(fd2, "turtle", gd2, local(tmp_path))


@pytest.mark.skip(reason="v1 engine API, replaced in Task 6")
def test_frame_path(tmp_path):
    roots = tmp_path / "roots"
    fd, gd = make_flight(tmp_path, 6, frames_root=roots)
    s = ReviewSession(fd, "turtle", gd, LocalSettings([roots], "n"), tiles_for=lambda: (2, 2))
    assert s.frame_path(s.current_screen()[0]).is_file()
    roots2 = tmp_path / "empty"
    roots2.mkdir()
    s2 = ReviewSession(fd, "turtle", gd, LocalSettings([roots2], "n"), tiles_for=lambda: (2, 2))
    assert s2.frame_path(s2.current_screen()[0]) is None


@pytest.mark.skip(reason="v1 engine API, replaced in Task 6")
def test_frame_path_is_strict(tmp_path):
    fd, gd = make_flight(tmp_path, 6)
    roots = tmp_path / "roots"
    stray = roots / "somewhere" / "else" / "img000.JPG"
    stray.parent.mkdir(parents=True)
    Image.new("RGB", (40, 30)).save(stray)
    s = ReviewSession(fd, "turtle", gd, LocalSettings([roots], "n"), tiles_for=lambda: (2, 2))
    c = [c for c in s.current_screen() if c.frame_stem == "img000"][0]
    assert s.frame_path(c) is None
    flight_root = tmp_path / "LAKEROOT" / FLIGHT  # a root pointed straight at the flight folder
    flight_root.mkdir(parents=True)
    Image.new("RGB", (40, 30)).save(flight_root / "img000.JPG")
    s2 = ReviewSession(fd, "turtle", gd, LocalSettings([flight_root], "n"), tiles_for=lambda: (2, 2))
    assert s2.frame_path(c) == flight_root / "img000.JPG"


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_summary_counts_and_by_source(tmp_path):
    fd, gd = make_flight(tmp_path, 29, n_extra=1)
    s = open_session(tmp_path, fd, gd, tiles=(4, 3))
    keys = [("T", True, False), ("R", True, False), ("T", False, True)]
    n = 0
    while not s.done:
        scr = s.current_screen()
        k, sel, uns = keys[n % 3]
        n += 1
        s.end_screen(k, selected=[scr[0].id] if sel else (),
                     unsure=[scr[1].id] if uns and len(scr) > 1 else ())
    sm = s.write_summary()
    assert sm["screens"] == 3 and sm["tiles_shown"] == 30
    # last 10 % of 3 screens = the last screen: T with nothing selected and one unsure
    assert sm["positives_last_10pct"] == len(s.engine.history[-1].positive) == 5
    assert sm["positives"] + sm["unsure"] + sm["rejects"] == 30
    assert sm["by_source"]["human"]["shown"] == 1
    assert sum(v["shown"] for v in sm["by_source"].values()) == 30
    assert sum(v["positives"] for v in sm["by_source"].values()) == sm["positives"]
    assert (fd / "turtle" / "summary.json").exists()
    assert "score" not in json.dumps(sm)


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_tiles_for_change_before_first_end_screen(tmp_path):
    fd, gd = make_flight(tmp_path, 40)
    size = [(4, 3)]
    s = ReviewSession(fd, "turtle", gd, local(tmp_path), tiles_for=lambda: size[0])
    s.current_screen()
    size[0] = (3, 2)
    seen = [c.id for c in s.current_screen()]
    assert len(seen) == 6
    size[0] = (5, 5)  # changes after the last current_screen(): must be ignored
    row = s.end_screen("T")
    assert list(row.shown) == seen and row.grid == (3, 2)


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_failed_append_does_not_skip_a_screen(tmp_path, monkeypatch):
    import symsorter.review.session as sess
    fd, gd = make_flight(tmp_path, 40)
    s = open_session(tmp_path, fd, gd, tiles=(2, 2))
    s.end_screen("R")
    first = [c.id for c in s.current_screen()]
    real = sess.append_decision

    def boom(path, row):
        raise OSError("disk full")
    monkeypatch.setattr(sess, "append_decision", boom)
    with pytest.raises(OSError):
        s.end_screen("T")
    with pytest.raises(OSError):
        s.undo()
    assert [c.id for c in s.current_screen()] == first
    assert s.engine.screen_no == 2 and s.engine.undo_target == 1
    monkeypatch.setattr(sess, "append_decision", real)
    row = s.end_screen("T")
    assert row.screen == 2 and list(row.shown) == first
    assert [r.screen for r in load_decisions(fd / "turtle" / "decisions.jsonl")] == [1, 2]
    assert s.undo() and s.engine.screen_no == 2


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_failed_first_append_keeps_grid_provisional(tmp_path, monkeypatch):
    import symsorter.review.session as sess
    fd, gd = make_flight(tmp_path, 40)
    size = [(2, 2)]
    s = ReviewSession(fd, "turtle", gd, local(tmp_path), tiles_for=lambda: size[0])
    s.current_screen()

    def boom(path, row):
        raise OSError("disk full")
    monkeypatch.setattr(sess, "append_decision", boom)
    with pytest.raises(OSError):
        s.end_screen("R")
    assert s.grid is None


def _set_score_weight(gd, w):
    m = json.loads((gd / "manifest.json").read_text())
    m["score_weight"] = w
    (gd / "manifest.json").write_text(json.dumps(m))


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_golden_score_weight_sets_the_blend_and_is_logged(tmp_path):
    fd, gd = make_flight(tmp_path, 30)
    _set_score_weight(gd, 0.0)
    s = ReviewSession(fd, "waves", gd, LocalSettings([tmp_path], "nick"), tiles_for=lambda: (4, 2))
    assert s.blend == 0.0
    # similarity only: the first screen is the 8 candidates most similar to the golden set
    sim = s._emb @ s.golden.emb.T
    top = {s.candidates.items[i].id for i in np.argsort(-sim.max(axis=1))[:8]}
    assert {c.id for c in s.current_screen()} == top
    s.end_screen("R")
    assert load_decisions(fd / "waves" / "decisions.jsonl")[0].blend == 0.0


@pytest.mark.skip(reason="v1 engine API, replaced in Task 6")
def test_default_blend_without_score_weight(tmp_path):
    fd, gd = make_flight(tmp_path, 30)
    s = ReviewSession(fd, "turtle", gd, LocalSettings([tmp_path], "nick"), tiles_for=lambda: (4, 2))
    assert s.blend == 0.8


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_resume_keeps_the_logged_blend(tmp_path):
    fd, gd = make_flight(tmp_path, 30)
    s = ReviewSession(fd, "turtle", gd, LocalSettings([tmp_path], "nick"), tiles_for=lambda: (4, 2))
    s.end_screen("R")
    _set_score_weight(gd, 0.0)  # edited in place after the log started: the log wins
    s2 = ReviewSession(fd, "turtle", gd, LocalSettings([tmp_path], "nick"), tiles_for=lambda: (4, 2))
    assert s2.blend == 0.8
