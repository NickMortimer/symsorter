import dataclasses
import json

import numpy as np
import pytest

from symsorter.review.contract import (
    CANDIDATES_SCHEMA, DECISIONS_SCHEMA, GOLDEN_SCHEMA, Candidate, Candidates, ContractError,
    DecisionRow, append_decision, combined, load_candidates, load_decisions, load_embeddings,
    make_id, save_embeddings, candidates_version, write_candidates,
)


def _cands():
    return Candidates("F1", "AU/X/F1", "runC", "/w.pth", 0.2, "dinov3:dinov2-base",
                      (Candidate("a#0", "a", (1, 2, 3, 4), 0.9),
                       Candidate("a#x0", "a", (5, 6, 7, 8), None, "human")))


def _row(screen=1, **kw):
    d = dict(flight="F1", candidates_version="cv", golden_versions={"turtle": "gv"}, blend=0.5,
             grid=(4, 5), reviewer="nick", time="2026-12-04T10:00:00", screen=screen, key="Enter",
             active_ref="g1", active_range=None, shown=("a#0", "a#1"), labels={"a#0": "turtle"},
             unsure=(), single_rejects=(), carried={}, seeds_added={}, zoom=None)
    d.update(kw)
    return DecisionRow(**d)


def test_schemas():
    assert CANDIDATES_SCHEMA == "symsorter.review_candidates/1"
    assert DECISIONS_SCHEMA == "symsorter.review_decisions/2"
    assert GOLDEN_SCHEMA == "symsorter.review_golden/1"


def test_make_id():
    assert make_id("DJI_0001", 3) == "DJI_0001#3"
    assert make_id("DJI_0001", 0, extra=True) == "DJI_0001#x0"


def test_candidates_round_trip_and_version(tmp_path):
    written = write_candidates(tmp_path / "candidates.json", _cands())
    assert len(written.version) == 16
    back = load_candidates(tmp_path / "candidates.json")
    assert back == written and back.items[1].score is None and back.items[1].source == "human"


def test_load_candidates_rejects_tampering(tmp_path):
    p = tmp_path / "candidates.json"
    write_candidates(p, _cands())
    d = json.loads(p.read_text())
    d["items"][0]["score"] = 0.1
    p.write_text(json.dumps(d))
    with pytest.raises(ContractError, match="candidates_version"):
        load_candidates(p)


def test_load_candidates_rejects_duplicate_ids_and_wrong_schema(tmp_path):
    p = tmp_path / "candidates.json"
    c = _cands()
    dup = Candidates(c.flight, c.survey_id, c.detector, c.weights, c.score_floor, c.encoder,
                     (c.items[0], c.items[0]))
    write_candidates(p, dup)
    with pytest.raises(ContractError, match="duplicate"):
        load_candidates(p)
    write_candidates(p, c)
    d = json.loads(p.read_text())
    d["schema"] = "nope/1"
    p.write_text(json.dumps(d))
    with pytest.raises(ContractError, match="schema"):
        load_candidates(p)


def test_embeddings_round_trip_and_combined(tmp_path):
    rng = np.random.default_rng(0)
    t = rng.normal(size=(3, 4)).astype(np.float32)
    c = rng.normal(size=(3, 6)).astype(np.float32)
    p = tmp_path / "embeddings.npz"
    save_embeddings(p, ["a", "b", "c"], t, c, "enc")
    ids, t2, c2, enc = load_embeddings(p)
    assert ids == ["a", "b", "c"] and enc == "enc"
    assert np.array_equal(t, t2) and np.array_equal(c, c2)
    m = combined(t, c)
    assert m.shape == (3, 10) and m.dtype == np.float32
    assert np.allclose(np.linalg.norm(m, axis=1), 1.0, atol=1e-5)


def test_decisions_append_load_and_undo_row(tmp_path):
    p = tmp_path / "turtle" / "decisions.jsonl"
    r1 = _row(1, zoom=2)
    r2 = _row(2, key="Z", shown=(), labels={}, unsure=(), undo=1)
    append_decision(p, r1)
    append_decision(p, r2)
    assert load_decisions(p) == [r1, r2]
    first = json.loads(p.read_text().splitlines()[0])
    assert first["labels"] == {"a#0": "turtle"} and first["schema"] == DECISIONS_SCHEMA


def test_load_decisions_missing(tmp_path):
    assert load_decisions(tmp_path / "x.jsonl") == []


def test_load_decisions_skips_truncated_final_line(tmp_path):
    p = tmp_path / "d.jsonl"
    append_decision(p, _row(1))
    append_decision(p, _row(2))
    with open(p, "a") as f:
        f.write('{"schema": "symsorter.rev')
    with pytest.warns(UserWarning):
        rows = load_decisions(p)
    assert len(rows) == 2


def test_load_decisions_rejects_bad_middle_line(tmp_path):
    p = tmp_path / "d.jsonl"
    append_decision(p, _row(1))
    with open(p, "a") as f:
        f.write("garbage\n")
    append_decision(p, _row(2))
    with pytest.raises(ContractError):
        load_decisions(p)


def test_append_after_torn_final_line_keeps_log_valid(tmp_path):
    p = tmp_path / "d.jsonl"
    append_decision(p, _row(1))
    append_decision(p, _row(2))
    with open(p, "a") as f:
        f.write('{"schema": "symsorter.rev')
    with pytest.warns(UserWarning):
        append_decision(p, _row(3))
    append_decision(p, _row(4))
    assert [r.screen for r in load_decisions(p)] == [1, 2, 3, 4]


def test_candidate_group_round_trips_and_old_files_keep_their_version(tmp_path):
    old = Candidates("F", "F", "d", "w", 0.2, "enc", (Candidate("a#0", "a", (0, 0, 1, 1), 0.5),))
    v_old = write_candidates(tmp_path / "o.json", old).version
    assert v_old == candidates_version(old)  # no group key written
    assert "group" not in (tmp_path / "o.json").read_text()
    g = dataclasses.replace(old, grouping={"method": "link", "gate_m": 4.0, "max_gap": 1},
                            items=(dataclasses.replace(old.items[0], group="0/0#0"),))
    write_candidates(tmp_path / "g.json", g)
    back = load_candidates(tmp_path / "g.json")
    assert back.items[0].group == "0/0#0" and back.grouping["gate_m"] == 4.0
    assert back.version != v_old


def test_decision_row_v2_round_trip(tmp_path):
    row = DecisionRow("F", "cv", {"turtle": "v3", "waves": "v2"}, 0.8, (6, 3), "nick", "t", 1, "Enter",
                      "g1", (0.1, 0.9), ("a#0", "b#0"), {"a#0": "turtle_deep"}, (), ("c#1",),
                      {"a#1": "turtle_deep", "b#1": "rejected"}, {"turtle_deep": "a#0"}, None)
    append_decision(tmp_path / "d.jsonl", row)
    assert load_decisions(tmp_path / "d.jsonl") == [row]


def test_v1_log_is_refused(tmp_path):
    (tmp_path / "d.jsonl").write_text(json.dumps({"schema": "symsorter.review_decisions/1"}) + "\n")
    with pytest.raises(ContractError, match="v1 review log.*aside"):
        load_decisions(tmp_path / "d.jsonl")


def test_decision_row_sort_round_trips_and_old_rows_read_as_none(tmp_path):
    row = _row(sort="low")
    assert row.to_dict()["sort"] == "low"
    assert _row().to_dict()["sort"] is None  # the key is always written
    append_decision(tmp_path / "d.jsonl", row)
    assert load_decisions(tmp_path / "d.jsonl")[0].sort == "low"
    old = _row().to_dict()
    del old["sort"]  # a row written before the sort switch
    assert DecisionRow.from_dict(old).sort is None
    with pytest.raises(ContractError, match="sort"):
        DecisionRow.from_dict({**old, "sort": "sideways"})


def test_decision_row_how_round_trips_and_old_rows_read_as_none(tmp_path):
    row = _row(how={"a#0": "click", "a#1": "fill"})
    assert row.to_dict()["how"] == {"a#0": "click", "a#1": "fill"}
    append_decision(tmp_path / "d.jsonl", row)
    assert load_decisions(tmp_path / "d.jsonl")[0].how == {"a#0": "click", "a#1": "fill"}
    old = _row().to_dict()
    del old["how"]  # a row written before drag-to-paint
    assert DecisionRow.from_dict(old).how is None
    with pytest.raises(ContractError, match="how"):
        DecisionRow.from_dict({**old, "how": {"a#0": "telepathy"}})
