import json
import shutil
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
from symsorter.tests.review_fixtures import make_lib

ENC = "dinov3:dinov2-base"
FLIGHT = "F1"


def _unit(rng, n, d=8):
    a = rng.normal(size=(n, d)).astype(np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def make_flight(tmp_path: Path, n: int, *, n_extra: int = 0, golden_n: int = 4,
                frames_root: Path | None = None, encoder: str = ENC, groups=None,
                cand_kw=None, turtle_version: str = "v1"):
    """Write candidates.json, embeddings.npz and golden/turtle/<turtle_version>/; returns
    (flight_dir, golden_root). ``groups[k]`` sets candidate k's group; ``cand_kw(k)`` returns
    extra Candidate fields (line, frame_index, e, n)."""
    rng = np.random.default_rng(0)
    flight_dir = tmp_path / FLIGHT
    items = []
    for k in range(n):
        items.append(Candidate(f"img{k // 3:03d}#{k % 3}", f"img{k // 3:03d}",
                               (100.0 + k, 100.0 + k, 140.0 + k, 150.0 + k), 0.9 - 0.01 * k,
                               group=None if groups is None else groups[k],
                               **({} if cand_kw is None else cand_kw(k))))
    for k in range(n_extra):
        items.append(Candidate(f"img000#x{k}", "img000", (50.0, 50.0, 90.0, 90.0), None,
                               source="human"))
    write_candidates(flight_dir / "candidates.json", Candidates(
        FLIGHT, FLIGHT, "det", "w.pt", 0.2, encoder, tuple(items)))
    ids = [c.id for c in items]
    save_embeddings(flight_dir / "embeddings.npz", ids, _unit(rng, len(ids)),
                    _unit(rng, len(ids)), encoder)
    groot = tmp_path / "golden"
    gdir = groot / "turtle" / turtle_version
    (gdir / "thumbs").mkdir(parents=True, exist_ok=True)
    gids = [f"g{k}" for k in range(golden_n)]
    for g in gids:
        Image.new("RGB", (8, 8)).save(gdir / "thumbs" / f"{g}.jpg")
    (gdir / "manifest.json").write_text(json.dumps({
        "schema": GOLDEN_SCHEMA, "version": turtle_version, "class": "turtle", "encoder": encoder,
        "items": [{"id": g, "thumb": f"thumbs/{g}.jpg", "flight": "G", "frame_stem": g,
                   "box": [0, 0, 8, 8], "view": "surface"} for g in gids]}))
    save_embeddings(gdir / "embeddings.npz", gids, _unit(rng, golden_n),
                    _unit(rng, golden_n), encoder)
    if frames_root is not None:
        for stem in sorted({c.frame_stem for c in items}):
            p = Path(frames_root) / FLIGHT / "images" / f"{stem}.JPG"
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (400, 300), (60, 90, 120)).save(p)
    return flight_dir, groot


def local(tmp_path):
    return LocalSettings([tmp_path], "nick")


def open_session(tmp_path, fd, gd, tiles=(5, 1)):
    """Default grid 5x1: four candidate tiles beside the reference cell."""
    return ReviewSession(fd, gd, local(tmp_path), tiles_for=lambda: tiles)


def reopen(tmp_path, fd, gd):
    return ReviewSession(fd, gd, local(tmp_path))


def add_class(tmp_path, cls, n=2, version="v1"):
    make_lib(tmp_path, cls, version, [{} for _ in range(n)], score_range=None, encoder=ENC, seed=7)


def ids(cands):
    return [c.id for c in cands]


def test_review_local_roundtrip(tmp_path):
    assert load_review_local(tmp_path) is None
    save_review_local(tmp_path, LocalSettings([Path("/a")], "x"))
    s = load_review_local(tmp_path)
    assert s.survey_roots == [Path("/a")] and s.reviewer == "x"


def test_new_session_defaults_to_first_turtle_ref_and_writes_v2_rows(tmp_path):
    fd, gd = make_flight(tmp_path, 30)
    add_class(tmp_path, "algae")
    s = open_session(tmp_path, fd, gd)
    assert s.active_ref().cls == "turtle" and s.refs[0].cls == "turtle"
    assert s.golden_versions == {"algae": "v1", "turtle": "v1"}
    assert s.grid is None and len(s.current_screen()) == 4
    row = s.commit({s.current_screen()[0].id: "turtle"})
    assert row.grid == (5, 1) and row.reviewer == "nick" and row.key == "Enter"
    assert row.active_ref == s.active_ref().id and row.golden_versions == s.golden_versions
    lines = (fd / "decisions.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["schema"] == "symsorter.review_decisions/2"
    assert not (fd / "turtle").exists()


def test_no_grid_source_refuses_until_set(tmp_path):
    fd, gd = make_flight(tmp_path, 30)
    s = reopen(tmp_path, fd, gd)
    with pytest.raises(ValueError):
        s.commit({})
    s.set_grid((5, 1))
    assert len(s.current_screen()) == 4
    s.commit({})
    with pytest.raises(ValueError):
        s.set_grid((3, 3))


def test_members_in_photo_order(tmp_path):
    groups = [f"L1#{k % 10}" for k in range(40)]
    fd, gd = make_flight(tmp_path, 40, groups=groups,
                         cand_kw=lambda k: {"frame_index": 100 - k})
    s = open_session(tmp_path, fd, gd)
    m = s.members(s.current_screen()[0].id)
    assert len(m) == 4 and [c.frame_index for c in m] == sorted(c.frame_index for c in m)


def _grouped_flight(tmp_path):
    groups = [f"L1#{k % 10}" for k in range(40)]
    fd, gd = make_flight(tmp_path, 40, groups=groups)
    add_class(tmp_path, "rock")
    return fd, gd


def test_resume_replays_to_same_screen(tmp_path):
    fd, gd = _grouped_flight(tmp_path)
    a = open_session(tmp_path, fd, gd)
    a.zoom = 128
    scr = a.current_screen()
    other = [m for m in a.members(scr[3].id) if m.id != scr[3].id][0]
    a.commit({scr[0].id: "turtle", scr[1].id: "rock"}, unsure=[scr[2].id],
             single_rejects=[other.id])
    rock = next(r for r in a.refs if r.cls == "rock")
    a.set_active(rock.id)
    scr = a.current_screen()
    a.commit({scr[0].id: "rock"})
    scr = a.current_screen()
    a.commit({scr[0].id: "rock"})
    assert a.undo() is True
    a.set_active(next(r for r in a.refs if r.cls == "turtle").id)
    a.commit({a.current_screen()[0].id: "turtle"})
    b = reopen(tmp_path, fd, gd)
    assert ids(b.current_screen()) == ids(a.current_screen())
    assert b.active_ref().id == a.active_ref().id and b.zoom == 128 and b.grid == (5, 1)
    assert b.seed_candidates() == a.seed_candidates()
    before = ids(b.current_screen())
    assert b.undo() is True
    assert ids(b.current_screen()) != before
    assert ids(reopen(tmp_path, fd, gd).current_screen()) == ids(b.current_screen())
    rows = load_decisions(fd / "decisions.jsonl")
    assert rows[-1].key == "Z" and rows[-1].undo is not None


def test_set_active_now_reranks_and_resume_replays_it(tmp_path):
    fd, gd = _grouped_flight(tmp_path)
    a = open_session(tmp_path, fd, gd)
    first = ids(a.current_screen())
    rock = next(r for r in a.refs if r.cls == "rock")
    a.set_active(rock.id, now=True)  # no row: nothing was decided
    scr = ids(a.current_screen())
    assert scr != first and not a.log_path.exists()
    row = a.commit({scr[0]: "rock"})
    assert row.active_ref == rock.id and list(row.shown) == scr
    b = reopen(tmp_path, fd, gd)
    assert ids(b.current_screen()) == ids(a.current_screen())
    assert b.active_ref().id == rock.id and b.seed_candidates() == a.seed_candidates()


def test_resume_uses_logged_golden_versions(tmp_path):
    fd, gd = make_flight(tmp_path, 30, turtle_version="v3")
    s = open_session(tmp_path, fd, gd)
    s.commit({})
    make_lib(tmp_path, "turtle", "v4", [{}, {}], encoder=ENC, seed=3)
    b = reopen(tmp_path, fd, gd)
    assert b.golden_versions == {"turtle": "v3"}
    assert {r.version for r in b.refs} == {"v3"}
    shutil.rmtree(gd / "turtle" / "v3")
    with pytest.raises(FileNotFoundError, match="v3"):
        reopen(tmp_path, fd, gd)


def test_refuses_changed_candidates_and_new_class_and_encoder(tmp_path):
    fd, gd = make_flight(tmp_path, 30)
    open_session(tmp_path, fd, gd).commit({})
    add_class(tmp_path, "algae")
    b = reopen(tmp_path, fd, gd)  # a class added mid-review is ignored on resume
    assert b.golden_versions == {"turtle": "v1"} and {r.cls for r in b.refs} == {"turtle"}
    shutil.rmtree(gd / "algae")
    make_flight(tmp_path, 31)
    with pytest.raises(ContractError, match="candidates changed"):
        reopen(tmp_path, fd, gd)
    t = tmp_path / "other"
    t.mkdir()
    fd2, _ = make_flight(t, 30)
    _, gd2 = make_flight(tmp_path / "g2", 5, encoder="other:enc")
    with pytest.raises(ValueError, match="encoder"):
        reopen(tmp_path, fd2, gd2)


def test_frame_path(tmp_path):
    roots = tmp_path / "roots"
    fd, gd = make_flight(tmp_path, 6, frames_root=roots)
    s = ReviewSession(fd, gd, LocalSettings([roots], "n"), tiles_for=lambda: (2, 2))
    assert s.frame_path(s.current_screen()[0]).is_file()
    roots2 = tmp_path / "empty"
    roots2.mkdir()
    s2 = ReviewSession(fd, gd, LocalSettings([roots2], "n"), tiles_for=lambda: (2, 2))
    assert s2.frame_path(s2.current_screen()[0]) is None


def test_frame_path_is_strict(tmp_path):
    fd, gd = make_flight(tmp_path, 6)
    roots = tmp_path / "roots"
    stray = roots / "somewhere" / "else" / "img000.JPG"
    stray.parent.mkdir(parents=True)
    Image.new("RGB", (40, 30)).save(stray)
    s = ReviewSession(fd, gd, LocalSettings([roots], "n"), tiles_for=lambda: (2, 2))
    c = [c for c in s.current_screen() if c.frame_stem == "img000"][0]
    assert s.frame_path(c) is None
    flight_root = tmp_path / "LAKEROOT" / FLIGHT  # a root pointed straight at the flight folder
    flight_root.mkdir(parents=True)
    Image.new("RGB", (40, 30)).save(flight_root / "img000.JPG")
    s2 = ReviewSession(fd, gd, LocalSettings([flight_root], "n"), tiles_for=lambda: (2, 2))
    assert s2.frame_path(c) == flight_root / "img000.JPG"


def _floats(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _floats(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from _floats(v)
    elif isinstance(x, float):
        yield x


def test_summary_counts_turtle_groups_by_line_and_range(tmp_path):
    # 12 singleton groups on two lines; sightings 5 (line 1) and 6 (line 2) sit 5 m apart
    fd, gd = make_flight(tmp_path, 12, cand_kw=lambda k: {
        "line": 1 if k < 6 else 2, "frame_index": k, "e": 500000.0 + 100 * k - (95 if k == 6 else 0),
        "n": 6000000.0})
    add_class(tmp_path, "rock")
    s = open_session(tmp_path, fd, gd, tiles=(5, 1))
    pair = {"img001#2", "img002#0"}
    assert pair == {s.candidates.items[5].id, s.candidates.items[6].id}
    first = True
    while not s.done:
        scr = s.current_screen()
        labels = {c.id: "turtle" for c in scr}
        if first:
            odd = next(c for c in scr if c.id not in pair)
            labels[odd.id] = "rock"
            first = False
        s.commit(labels)
    sm = s.write_summary()
    total = sm["turtle_groups"]
    assert total == 11 and sm["by_label"]["rock"]["groups"] == 1
    assert sm["by_label"]["turtle"]["groups"] == 11
    assert sum(sm["turtle_groups_by_line"].values()) == total
    assert sm["turtle_between_lines"]["radius_m"] == 15
    assert sm["turtle_between_lines"]["range"] == [total - 1, total]
    assert sm["turtle_between_lines"]["max_possible_repeats"] == 1
    assert sm["screens"] == 3 and sm["tiles_shown"] == 12 and sm["groups_decided"] == 12
    assert sm["sightings_seen"] == 12 and sm["sightings_carried"] == 0
    assert sm["no_pose_groups"] == 0
    assert (fd / "summary.json").exists() and s.summary_path == fd / "summary.json"
    assert not any(v > 1000 for v in _floats(sm))
    assert "500" not in json.dumps(sm["turtle_between_lines"])


def test_summary_without_positions_notes_it(tmp_path):
    fd, gd = make_flight(tmp_path, 8)
    s = open_session(tmp_path, fd, gd)
    while not s.done:
        s.commit({c.id: "turtle" for c in s.current_screen()})
    sm = s.write_summary()
    b = sm["turtle_between_lines"]
    assert sm["turtle_groups"] == 8 and "range" not in b and "8 of 8" in b["note"]
    assert sm["no_pose_groups"] == 8


def test_summary_counts_carried_unsure_and_single_rejects(tmp_path):
    fd, gd = _grouped_flight(tmp_path)
    s = open_session(tmp_path, fd, gd)
    scr = s.current_screen()
    other = [m for m in s.members(scr[3].id) if m.id != scr[3].id][0]
    s.commit({scr[0].id: "turtle"}, unsure=[scr[2].id], single_rejects=[other.id])
    sm = s.write_summary()
    assert sm["sightings_carried"] == 3 + 3 + 3  # stamped, rejected and unsure groups; the single reject carries nothing
    assert sm["by_label"]["turtle"] == {"groups": 1, "seen": 1, "carried": 3}
    assert sm["unsure_groups"] == 1 and sm["single_rejects"] == 1


def test_tiles_for_change_before_first_commit(tmp_path):
    fd, gd = make_flight(tmp_path, 40)
    size = [(2, 2)]
    s = ReviewSession(fd, gd, local(tmp_path), tiles_for=lambda: size[0])
    s.current_screen()
    size[0] = (7, 1)
    seen = ids(s.current_screen())
    assert len(seen) == 6
    size[0] = (5, 5)  # changes after the last current_screen(): must be ignored
    row = s.commit({})
    assert list(row.shown) == seen and row.grid == (7, 1)


def test_active_choice_survives_provisional_rebuild(tmp_path):
    fd, gd = make_flight(tmp_path, 40)
    add_class(tmp_path, "algae")
    size = [(2, 2)]
    s = ReviewSession(fd, gd, local(tmp_path), tiles_for=lambda: size[0])
    algae = next(r for r in s.refs if r.cls == "algae")
    s.set_active(algae.id)
    size[0] = (3, 2)
    s.current_screen()
    assert s.active_ref().id == algae.id


def test_failed_append_does_not_skip_a_screen(tmp_path, monkeypatch):
    import symsorter.review.session as sess
    fd, gd = make_flight(tmp_path, 40)
    s = open_session(tmp_path, fd, gd, tiles=(2, 2))
    s.commit({})
    first = ids(s.current_screen())
    real = sess.append_decision

    def boom(path, row):
        raise OSError("disk full")
    monkeypatch.setattr(sess, "append_decision", boom)
    with pytest.raises(OSError):
        s.commit({first[0]: "turtle"})
    with pytest.raises(OSError):
        s.undo()
    assert ids(s.current_screen()) == first
    assert s.engine.screen_no == 2 and s.engine.undo_target == 1
    monkeypatch.setattr(sess, "append_decision", real)
    row = s.commit({})
    assert row.screen == 2 and list(row.shown) == first
    assert [r.screen for r in load_decisions(fd / "decisions.jsonl")] == [1, 2]
    assert s.undo() and s.engine.screen_no == 2


def test_failed_first_append_keeps_grid_provisional(tmp_path, monkeypatch):
    import symsorter.review.session as sess
    fd, gd = make_flight(tmp_path, 40)
    s = ReviewSession(fd, gd, local(tmp_path), tiles_for=lambda: (2, 2))
    s.current_screen()

    def boom(path, row):
        raise OSError("disk full")
    monkeypatch.setattr(sess, "append_decision", boom)
    with pytest.raises(OSError):
        s.commit({})
    assert s.grid is None


def test_turtle_group_ids_count_turtle_class_labels_only(tmp_path):
    fd, gd = make_flight(tmp_path, 30)
    add_class(tmp_path, "rock")
    s = open_session(tmp_path, fd, gd)
    scr = s.current_screen()
    s.commit({scr[0].id: "turtle", scr[1].id: "rock", scr[2].id: "turtle"})
    assert s.turtle_group_ids() == [scr[0].id, scr[2].id]
    assert s.write_summary()["turtle_groups"] == 2
    assert s.is_decided(scr[3].id) and not s.is_decided(s.current_screen()[0].id)


def test_summary_single_rejects_count_sightings_and_seen_counts_each_once(tmp_path):
    fd, gd = _grouped_flight(tmp_path)               # groups of 4 sightings
    s = open_session(tmp_path, fd, gd)
    scr = s.current_screen()
    o1, o2 = [m.id for m in s.members(scr[3].id) if m.id != scr[3].id][:2]
    # two from one group, plus the shown sighting of another group itself
    s.commit({}, single_rejects=[o1, o2, scr[2].id])
    sm = s.write_summary()
    assert sm["single_rejects"] == 3
    assert sm["tiles_shown"] == 4
    assert sm["sightings_seen"] == 4 + 2           # the shown sighting's own X is not counted twice


def test_resume_ignores_a_malformed_class_added_since(tmp_path):
    fd, gd = make_flight(tmp_path, 30)
    open_session(tmp_path, fd, gd).commit({})
    bad = gd / "broken" / "v1"
    bad.mkdir(parents=True)
    (bad / "manifest.json").write_text("not json")
    b = reopen(tmp_path, fd, gd)
    assert b.golden_versions == {"turtle": "v1"} and {r.cls for r in b.refs} == {"turtle"}
    shutil.rmtree(gd / "turtle" / "v1")
    with pytest.raises(FileNotFoundError, match="v1"):
        reopen(tmp_path, fd, gd)


def test_tiles_leave_the_top_left_cell_for_the_reference(tmp_path):
    fd, gd = make_flight(tmp_path, 40)
    s = open_session(tmp_path, fd, gd, tiles=(3, 2))
    assert len(s.current_screen()) == 5  # rows*cols - 1
    row = s.commit({})
    assert row.grid == (3, 2) and len(row.shown) == 5
    assert len(reopen(tmp_path, fd, gd).current_screen()) == 5


def test_set_sort_now_or_after_enter_logs_and_resumes(tmp_path):
    fd, gd = _grouped_flight(tmp_path)
    a = open_session(tmp_path, fd, gd, tiles=(3, 2))
    assert a.active_sort() == "high" and a.sort_of("rock") == "look"
    first = ids(a.current_screen())
    a.set_sort("turtle", "low", now=True)  # no marks: re-ranked at once, nothing logged
    assert ids(a.current_screen()) != first and not a.log_path.exists()
    shown = ids(a.current_screen())
    a.set_sort("turtle", "look")  # marks on: the screen stays, the next one is ranked by look
    assert ids(a.current_screen()) == shown
    row = a.commit({shown[0]: "turtle"})
    assert row.sort == "low" and list(row.shown) == shown
    assert json.loads((fd / "decisions.jsonl").read_text().splitlines()[0])["sort"] == "low"
    row2 = a.commit({})
    assert row2.sort == "look"
    b = reopen(tmp_path, fd, gd)
    assert ids(b.current_screen()) == ids(a.current_screen()) and b.active_sort() == "look"
    assert a.undo() and a.active_sort() == "look"
    assert load_decisions(fd / "decisions.jsonl")[-1].sort == "look"  # undo rows carry it too


def test_sort_survives_provisional_rebuild(tmp_path):
    fd, gd = make_flight(tmp_path, 40)
    size = [(2, 2)]
    s = ReviewSession(fd, gd, local(tmp_path), tiles_for=lambda: size[0])
    s.set_sort("turtle", "look")
    size[0] = (3, 2)
    s.current_screen()
    assert s.active_sort() == "look"


def test_log_from_before_the_reference_cell_is_refused_clearly(tmp_path):
    fd, gd = make_flight(tmp_path, 30)
    open_session(tmp_path, fd, gd).commit({})
    lines = (fd / "decisions.jsonl").read_text().splitlines()
    old = json.loads(lines[0])
    del old["sort"]  # written by the strip window
    (fd / "decisions.jsonl").write_text(json.dumps(old) + "\n")
    with pytest.raises(ContractError, match="before the reference cell.*move decisions.jsonl aside"):
        reopen(tmp_path, fd, gd)


def test_one_cell_grid_is_clamped_to_two_cells(tmp_path):
    fd, gd = make_flight(tmp_path, 30)
    s = open_session(tmp_path, fd, gd, tiles=(1, 1))
    assert len(s.current_screen()) == 1
    assert s.commit({}).grid == (2, 1)
    s2 = reopen(tmp_path, fd, gd)
    with pytest.raises(ValueError):
        s2.set_grid((1, 1))  # started: the grid is fixed
    fd2, gd2 = make_flight(tmp_path / "b", 30)
    s4 = reopen(tmp_path / "b", fd2, gd2)
    s4.set_grid((1, 1))
    assert s4.grid == (2, 1) and len(s4.current_screen()) == 1
