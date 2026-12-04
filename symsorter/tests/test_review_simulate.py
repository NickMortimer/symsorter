import numpy as np
import pytest

from symsorter.review.simulate import simulate
from symsorter.tests.review_fixtures import engine, ref

REFS = [ref("t", "turtle"), ref("r", "rock")]
MAP = {"turtle": "t", "rock": "r"}


def _eng(n=10, tiles=2, groups=None, refs=None):
    # pure score order: c0 has the top score, so the first screen is (c0, c1), then (c2, c3)...
    return engine(groups=groups, scores=[1.0 - 0.01 * k for k in range(n)],
                  refs=refs or [ref("t", "turtle", weight=1.0)], tiles=tiles)


def test_simulate_reaches_all_turtle_groups_and_counts_wrong_carries():
    # group A = {c0 (rock, shown first), c9 (turtle)}; c2, c4 turtles on their own
    groups = ["A"] + [None] * 8 + ["A"]
    truth = {"c0": "rock", "c9": "turtle", "c2": "turtle", "c4": "turtle"}
    r = simulate(_eng(groups=groups, refs=[ref("t", "turtle", weight=1.0)]), truth, {"turtle": "t"})
    # c0 has no reference: unstamped -> rejected, carrying c9 (a turtle) as rejected = wrong
    assert r["carried_wrong"] == 1
    assert r["groups"] == {50: 3, 80: None, 95: None, 100: None}  # group A never found
    assert r["sightings"] == r["groups"]  # c9 was carried rejected


def test_rock_carried_as_rock_is_not_wrong_and_group_found():
    groups = ["A"] + [None] * 8 + ["A"]
    truth = {"c0": "turtle", "c9": "turtle", "c4": "turtle"}
    r = simulate(_eng(groups=groups), truth, {"turtle": "t"})
    assert r["carried_wrong"] == 0
    assert r["groups"] == {50: 1, 80: 3, 95: 3, 100: 3}
    assert r["sightings"] == {50: 1, 80: 3, 95: 3, 100: 3}


def test_rock_stamped_with_reference_carries_turtle_as_rock_wrong():
    groups = ["A"] + [None] * 8 + ["A"]
    truth = {"c0": "rock", "c9": "turtle", "c2": "turtle"}
    r = simulate(_eng(groups=groups, refs=[ref("t", "turtle", weight=1.0), ref("r", "rock")]),
                 truth, MAP)
    assert r["carried_wrong"] == 1
    assert r["groups"] == {50: 2, 80: None, 95: None, 100: None}


def test_rock_carried_as_rejected_is_not_wrong():
    truth = {"c0": "turtle", "c1": "rock", "c2": "turtle"}
    r = simulate(_eng(), truth, {"turtle": "t"})
    assert r["carried_wrong"] == 0 and r["screens"] == 5


def test_milestones_hand_computed():
    truth = {"c0": "turtle", "c2": "turtle", "c4": "turtle", "c6": "turtle"}
    r = simulate(_eng(), truth, {"turtle": "t"})
    assert r["screens"] == 5
    assert r["groups"] == {50: 2, 80: 4, 95: 4, 100: 4}
    assert r["sightings"] == r["groups"]


def test_switches_active_reference_to_most_frequent_truth_label():
    # screen 1 is ranked by turtle (c0, c1) and both are rocks: next screen ranks by rock
    refs = [ref("t", "turtle", weight=1.0), ref("r", "rock", weight=1.0)]
    e = _eng(refs=refs)
    simulate(e, {"c0": "rock", "c1": "rock", "c2": "turtle"}, MAP)
    assert [h.active_ref for h in e.history][:2] == ["t", "r"]


def test_stops_when_nothing_on_screen_for_any_reference():
    refs = [ref("t", "turtle", score_range=(0.995, 1.0), weight=1.0)]
    e = _eng(n=10, refs=refs)
    r = simulate(e, {"c0": "turtle", "c9": "turtle"}, {"turtle": "t"})
    assert r["screens"] == 1  # c9 is outside the only reference's range
    assert r["groups"] == {50: 1, 80: None, 95: None, 100: None}


def test_no_turtle_in_truth_raises():
    with pytest.raises(ValueError):
        simulate(_eng(), {"c0": "rock"}, MAP)


def test_unknown_truth_id_raises():
    with pytest.raises(ValueError):
        simulate(_eng(), {"nope": "turtle"}, MAP)


def _cli(tmp_path, golden_encoder="dinov3:dinov2-base", truth=None):
    import json

    from typer.testing import CliRunner

    from symsorter.cli import app
    from symsorter.tests.test_review_session import make_flight
    fd, _ = make_flight(tmp_path / "a", 12)
    _, gd = make_flight(tmp_path / "b", 12, encoder=golden_encoder)
    t = tmp_path / "truth.json"
    t.write_text(json.dumps(truth or {"img000#0": "turtle", "img001#1": "turtle"}))
    return CliRunner().invoke(
        app, ["review-simulate", str(fd), "--golden-root", str(gd), "--truth", str(t),
              "--tiles", "4"])


def test_cli_runs(tmp_path):
    r = _cli(tmp_path)
    assert r.exit_code == 0, r.output
    assert "screens" in r.stdout


def test_cli_golden_encoder_mismatch_fails(tmp_path):
    r = _cli(tmp_path, golden_encoder="other:enc")
    assert r.exit_code != 0
    assert "encoder mismatch" in (r.stdout + r.stderr)


def test_cli_warns_on_turtle_label_without_reference(tmp_path):
    r = _cli(tmp_path, truth={"img000#0": "turtle", "img001#1": "turtle-deep"})
    assert r.exit_code == 0, r.output
    assert "turtle-deep" in r.stderr
