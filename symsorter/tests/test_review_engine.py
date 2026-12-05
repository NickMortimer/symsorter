import numpy as np
import pytest
from scipy.stats import rankdata

from symsorter.review.contract import ContractError, DecisionRow
from symsorter.review.engine import BLEND, ScreenResult
from symsorter.tests.review_fixtures import D, engine, ref


def _vec(*xs):
    v = np.zeros(D, dtype=np.float32)
    v[: len(xs)] = xs
    return v / np.linalg.norm(v)


# --- the brief's tests ----------------------------------------------------------------------

def test_one_tile_per_group_highest_score_shown():
    e = engine(groups=["g1", "g1", "g1", None], scores=[0.3, 0.9, 0.5, 0.4], tiles=4)
    assert e.current_screen() == ["c1", "c3"]


def test_stamp_carries_label_reject_takes_group():
    e = engine(groups=["g1", "g1", "g2", "g2"], scores=[0.9, 0.5, 0.8, 0.4], tiles=2)
    r = e.commit({"c0": "turtle_deep"})
    assert r.labels == {"c0": "turtle_deep"}
    assert r.carried == {"c1": "turtle_deep", "c3": "rejected"}
    assert e.done


def test_single_reject_keeps_rest_of_group():
    e = engine(groups=["g1", "g1", "g1"], scores=[0.9, 0.5, 0.4], tiles=1)
    r = e.commit({}, single_rejects=["c0"])
    assert r.carried == {} and e.current_screen() == ["c1"]


def test_group_leaves_queue_when_all_sightings_rejected():
    e = engine(groups=["g1", "g1"], scores=[0.9, 0.5], tiles=1)
    e.commit({}, single_rejects=["c0"]); e.commit({}, single_rejects=["c1"])
    assert e.done and e.current_screen() == []


def test_range_filters_and_set_active_waits_for_next_screen():
    e = engine(scores=[0.9, 0.25, 0.2], refs=[ref("t", "turtle", None), ref("w", "waves", (0.1, 0.3))],
               tiles=1, active="t")
    first = e.current_screen(); e.set_active("w")
    assert e.current_screen() == first                     # screen on view unchanged
    e.commit({})
    assert e.current_screen()[0] in {"c1", "c2"}


def test_no_eligible_groups_for_active_ref():
    e = engine(scores=[0.9], refs=[ref("w", "waves", (0.1, 0.3))], tiles=1, active="w")
    assert e.current_screen() == [] and not e.done
    with pytest.raises(ValueError):
        e.commit({})


def test_seed_per_label_and_unsure_never_seeds():
    # deep ref along x, surface ref along y; c0 = x (sim 1), c1 at 60 deg from x (sim .5) -> deep seed c1
    emb = np.stack([_vec(1), _vec(1, 0, np.sqrt(3)), _vec(0, 1), _vec(0, 0, 0, 1), _vec(1, 1)])
    refs = [ref("d", "turtle_deep", emb=_vec(1)), ref("s", "turtle_surface", emb=_vec(0, 1))]
    e = engine(scores=[0.9, 0.8, 0.7, 0.6, 0.5], refs=refs, tiles=4, emb=emb)
    assert e.current_screen() == ["c0", "c1", "c2", "c3"]
    r = e.commit({"c0": "turtle_deep", "c1": "turtle_deep", "c2": "turtle_surface"}, unsure=["c3"])
    assert r.seeds_added == {"turtle_deep": "c1", "turtle_surface": "c2"}
    assert r.unsure == ("c3",)
    assert e.seeds == {"turtle_deep": ["c1"], "turtle_surface": ["c2"]}
    r = e.commit({}, unsure=["c4"])
    assert r.seeds_added == {} and e.seeds == {"turtle_deep": ["c1"], "turtle_surface": ["c2"]}


def test_undo_restores_groups_exactly():
    e = engine(groups=["g1", "g1", "g2"], scores=[0.9, 0.5, 0.8], tiles=2)
    before = e.current_screen()
    e.commit({"c0": "turtle_deep"}, single_rejects=["c1"]); e.undo()
    assert e.current_screen() == before and e.remaining == 3 and e.seeds == {}


def _row(r: ScreenResult, **kw):
    d = dict(flight="F", candidates_version="v", golden_versions={"turtle": "v3"}, blend=r.blend,
             grid=(2, 2), reviewer="n", time="t", screen=r.screen, key="Enter",
             active_ref=r.active_ref, active_range=r.active_range, shown=r.shown, labels=r.labels,
             unsure=r.unsure, single_rejects=r.single_rejects, carried=r.carried,
             seeds_added=r.seeds_added, zoom=None)
    d.update(kw)
    return DecisionRow(**d)


def _undo_row(n):
    return DecisionRow("F", "v", {"turtle": "v3"}, 0.8, (2, 2), "n", "t", n, "Z", "d", None,
                       (), {}, (), (), {}, {}, None, undo=n)


_GROUPS = ["a", "a", "a", "b", "b", None, "c", "c", None, "d", "d", "d", None, None, "e", "e"]
_REFS2 = [ref("d", "turtle_deep"), ref("s", "turtle_surface"), ref("w", "waves", (0.2, 0.6), 0.5)]


def _replay_engine():
    return engine(groups=_GROUPS, refs=_REFS2, tiles=3, seed=3)


def _with_mates(e, n):
    """The first n ids on screen whose group has another undecided member."""
    return [s for s in e.current_screen() if len(e.members(s)) > 1][:n]


def _drive(a):
    """Four screens with stamps, unsure and single rejects, active-ref switches, then an undo."""
    g = _with_mates(a, 2)
    r1 = a.commit({g[0]: "turtle_deep", g[1]: "turtle_surface"},
                  single_rejects=[m for m in a.members(g[0]) if m != g[0]][:1])
    a.set_active("w")
    s = a.current_screen()
    r2 = a.commit({s[0]: "turtle_deep"}, unsure=[s[1]])
    a.set_active("s")
    s = a.current_screen()
    g = _with_mates(a, 1)
    r3 = a.commit({s[0]: "turtle_surface"} if s[0] not in g else {},
                  single_rejects=[m for m in a.members(g[0]) if m != g[0]][:1])
    r4 = a.commit({a.current_screen()[0]: "turtle_deep"})
    assert a.undo() == 4
    assert r1.carried and r1.single_rejects and r3.single_rejects
    return [_row(r1), _row(r2), _row(r3), _row(r4), _undo_row(4)]


def test_apply_replays_rows():
    a = _replay_engine()
    rows = _drive(a)
    assert [r.active_ref for r in rows[:4]] == ["d", "w", "s", "s"]
    b = _replay_engine()
    for r in rows:
        b.apply(r)
    assert b.current_screen() == a.current_screen()
    assert b.seeds == a.seeds and b.remaining == a.remaining and b.groups_left == a.groups_left
    assert b.screen_no == a.screen_no == 4 and b.active == a.active == "s"
    c = _replay_engine()                         # undo works straight after replay
    for r in rows[:3]:
        c.apply(r)
    assert c.undo() == 3 and c.current_screen() == list(a.history[2].shown) and c.active == "s"


# --- further rules ----------------------------------------------------------------------------

def test_unsure_carries_unsure_and_single_rejects_still_apply():
    e = engine(groups=["g", "g", "g"], scores=[0.9, 0.5, 0.4], tiles=1)
    r = e.commit({}, unsure=["c0"], single_rejects=["c2"])
    assert r.unsure == ("c0",) and r.carried == {"c1": "unsure"} and r.single_rejects == ("c2",)
    assert e.done and e.remaining == 0


def test_stamp_with_single_reject_rejects_only_that_member():
    e = engine(groups=["g", "g", "g"], scores=[0.9, 0.5, 0.4], tiles=1)
    r = e.commit({"c0": "turtle_deep"}, single_rejects=["c1"])
    assert r.carried == {"c2": "turtle_deep"} and r.single_rejects == ("c1",) and e.done


def test_single_reject_of_other_member_keeps_unstamped_shown_in_queue():
    e = engine(groups=["g", "g", "g"], scores=[0.9, 0.5, 0.4], tiles=1)
    r = e.commit({}, single_rejects=["c1"])
    assert r.carried == {} and e.current_screen() == ["c0"] and e.remaining == 2


def test_members_in_candidate_order_including_decided():
    e = engine(groups=["g", None, "g", "g"], scores=[0.2, 0.1, 0.9, 0.5], tiles=1)
    assert e.current_screen() == ["c2"]
    assert e.members("c2") == ["c0", "c2", "c3"]
    e.commit({}, single_rejects=["c2"])
    assert e.current_screen() == ["c3"] and e.members("c3") == ["c0", "c2", "c3"]
    assert e.members("c1") == ["c1"]


def test_counts_and_properties():
    e = engine(groups=["g", "g", None, None], scores=[0.9, 0.5, 0.8, 0.1], tiles=2)
    assert (e.remaining, e.groups_left, e.screen_no, e.done) == (4, 3, 1, False)
    assert e.undo_target is None and e.history == [] and e.active == "t"
    r = e.commit({"c0": "turtle_deep"})
    assert (e.remaining, e.groups_left, e.screen_no) == (1, 1, 2)
    assert e.undo_target == 1 and e.history == [r]
    assert r.blend == BLEND and r.active_ref == "t" and r.active_range is None and r.screen == 1


def test_ties_take_candidate_order():
    e = engine(groups=["g", "g", None], scores=[0.5, 0.5, 0.5], tiles=3,
               refs=[ref("t", "turtle_deep", weight=1.0)])
    assert e.current_screen() == ["c0", "c2"]


def _expected_screen(scores, emb, groups, decided, ref_emb, seed_embs, w, rng, tiles):
    n = len(scores)
    key = np.array([-np.inf if s is None else s for s in scores])
    score_pct = rankdata(key, method="average") / n
    gkey = [("_", k) if g is None else g for k, g in enumerate(groups)]
    shown = {}
    for k in range(n):
        if decided[k]:
            continue
        g = gkey[k]
        if g not in shown or key[k] > key[shown[g]]:
            shown[g] = k
    elig = np.array(sorted(k for k in shown.values()
                           if rng is None or (scores[k] is not None and rng[0] <= scores[k] <= rng[1])))
    sim = emb[elig] @ ref_emb
    for s in seed_embs:
        sim = np.maximum(sim, emb[elig] @ s)
    has = np.array([scores[k] is not None for k in elig])
    top, rest = elig[has], elig[~has]
    rank = w * score_pct[top] + (1 - w) * rankdata(sim[has], method="average") / len(top)
    order = list(top[np.argsort(-rank, kind="stable")]) + list(rest[np.argsort(-sim[~has], kind="stable")])
    return [f"c{k}" for k in order[:tiles]]


def _decide_groups(decided, groups, shown):
    for k, g in enumerate(groups):
        if any(int(i[1:]) == k or (g is not None and g == groups[int(i[1:])]) for i in shown):
            decided[k] = True


def test_ranking_formula_with_range_and_seeds():
    rng_ = np.random.default_rng(7)
    n = 120
    groups = [None if k % 3 == 0 else f"g{k // 4}" for k in range(n)]
    scores = [None if k == 5 else float(v) for k, v in enumerate(rng_.random(n))]
    refs = [ref("d", "turtle_deep", None, 0.7), ref("w", "waves", (0.3, 0.7), 0.5)]
    emb = engine(scores=scores, seed=11)._emb
    e = engine(groups=groups, scores=scores, refs=refs, tiles=6, emb=emb)
    decided = np.zeros(n, dtype=bool)
    exp = _expected_screen(scores, emb, groups, decided, refs[0].emb, [], 0.7, None, 6)
    assert e.current_screen() == exp
    r = e.commit({exp[0]: "turtle_deep", exp[1]: "turtle_deep"})
    seed = r.seeds_added["turtle_deep"]
    _decide_groups(decided, groups, r.shown)
    e.set_active("w")
    exp = _expected_screen(scores, emb, groups, decided, refs[1].emb, [], 0.5, (0.3, 0.7), 6)
    assert e.current_screen() == exp and e.history[-1].active_ref == "d"
    e.commit({})
    _decide_groups(decided, groups, exp)
    e.set_active("d")
    exp = _expected_screen(scores, emb, groups, decided, refs[0].emb, [emb[int(seed[1:])]],
                           0.7, None, 6)
    assert e.current_screen() == exp


def test_none_score_ranks_last_and_is_outside_every_range():
    e = engine(scores=[None, 0.0, 0.2], tiles=3, refs=[ref("t", "turtle_deep", weight=1.0)])
    assert e.current_screen() == ["c2", "c1", "c0"]
    e = engine(scores=[None, 0.2], tiles=3, refs=[ref("w", "waves", (0.0, 1.0))])
    assert e.current_screen() == ["c1"]
    e = engine(groups=["g", "g"], scores=[None, 0.1], tiles=1)
    assert e.current_screen() == ["c1"]


def test_none_score_ranks_last_at_default_weight():
    # c0 has no score but is the closest match to the reference: still last on screen
    emb = np.stack([_vec(1)] + [_vec(k % 3 - 1, 1, 0.5) for k in range(1, 20)])
    scores = [None] + [0.01 * k for k in range(1, 20)]
    e = engine(scores=scores, tiles=20, emb=emb, refs=[ref("t", "turtle_deep", emb=_vec(1))])
    screen = e.current_screen()
    assert len(screen) == 20 and screen[-1] == "c0"


def test_unscored_groups_ranked_among_themselves_by_sim():
    emb = np.stack([_vec(0, 1), _vec(1, 1), _vec(1), _vec(1, 1)])
    e = engine(scores=[None, None, 0.1, None], tiles=4, emb=emb,
               refs=[ref("t", "turtle_deep", emb=_vec(1))])
    assert e.current_screen() == ["c2", "c1", "c3", "c0"]   # c1/c3 tie on sim: candidate order


def test_commit_validation():
    e = engine(groups=["g", "g", None, None], scores=[0.9, 0.5, 0.8, 0.1], tiles=2)
    assert e.current_screen() == ["c0", "c2"]
    for kw in [dict(labels={"c3": "turtle_deep"}), dict(labels={}, unsure=["c1"]),
               dict(labels={}, single_rejects=["c3"]), dict(labels={"c0": "nope"}),
               dict(labels={"c0": "turtle_deep"}, unsure=["c0"]),
               dict(labels={"c0": "turtle_deep"}, single_rejects=["c0"])]:
        with pytest.raises(ValueError):
            e.commit(**kw)
    assert e.screen_no == 1 and e.remaining == 4


def test_constructor_errors():
    with pytest.raises(ValueError):
        engine(scores=[0.1, 0.2], groups=[None])
    with pytest.raises(ValueError):
        engine(scores=[0.1], tiles=0)
    with pytest.raises(ValueError):
        engine(scores=[0.1], refs=[])
    with pytest.raises(ValueError):
        engine(scores=[0.1], active="nope")
    with pytest.raises(ValueError):
        engine(scores=[0.1], refs=[ref("t", "x"), ref("t", "y")])
    with pytest.raises(ValueError):
        engine(scores=[0.1]).set_active("nope")


def test_rollback_keeps_undo_for_screen_before():
    e = engine(scores=[0.9, 0.8, 0.7], tiles=1)
    e.commit({"c0": "turtle_deep"}); s2 = e.current_screen()
    e.commit({"c1": "turtle_deep"})
    e.rollback()
    assert e.current_screen() == s2 and e.seeds == {"turtle_deep": ["c0"]} and e.undo_target == 1
    assert e.undo() == 1 and e.seeds == {} and e.remaining == 3


def test_apply_detects_mismatch_and_leaves_state():
    a = _replay_engine()
    rows = _drive(a)
    h0 = a.history[0]
    for bad in [_row(h0, shown=tuple(reversed(h0.shown))), _row(h0, screen=2),
                _row(h0, carried={}), _row(h0, seeds_added={"turtle_deep": "c999"}),
                _row(h0, active_ref="nope"), _row(h0, labels={"c999": "turtle_deep"})]:
        b = _replay_engine()
        with pytest.raises(ContractError):
            b.apply(bad)
        assert b.screen_no == 1 and b.remaining == 16 and b.seeds == {} and b.active == "d"
    b = _replay_engine()
    with pytest.raises(ContractError):
        b.apply(rows[-1])                       # undo with nothing to undo
    b.apply(rows[0])
    with pytest.raises(ContractError):
        b.apply(_undo_row(5))                   # undo of a screen that isn't the last


def test_is_decided():
    e = engine(groups=["g", "g", None], scores=[0.9, 0.5, 0.8], tiles=1)
    assert not any(e.is_decided(c) for c in ("c0", "c1", "c2"))
    e.commit({}, single_rejects=["c0"])
    assert e.is_decided("c0") and not e.is_decided("c1")
    with pytest.raises(ValueError):
        e.is_decided("nope")


def test_rerank_ranks_the_screen_on_view_by_the_active_reference():
    e = engine(scores=[0.9, 0.25, 0.2], refs=[ref("t", "turtle", None), ref("w", "waves", (0.1, 0.3))],
               tiles=1, active="t")
    first = e.current_screen()
    e.set_active("w")
    assert e.current_screen() == first
    e.rerank()
    now = e.current_screen()
    assert now != first and now[0] in {"c1", "c2"}
    r = e.commit({})
    assert r.active_ref == "w" and r.shown == tuple(now)


# --- sort per class: high / low / look --------------------------------------------------------

def _sort_case():
    """c0..c4 scored, c5..c6 unscored; sim to the reference falls from c6 down to c0."""
    emb = np.stack([_vec(1, k) for k in (6, 5, 4, 3, 2, 1, 0.5)])
    scores = [0.9, 0.7, 0.5, 0.3, 0.1, None, None]
    return emb, scores


def _blend(scores, emb, r, w, invert):
    top = [k for k, v in enumerate(scores) if v is not None]
    key = np.array([-np.inf if v is None else v for v in scores])
    pct = rankdata(key, method="average") / len(scores)
    sim = emb @ r
    sp = rankdata(sim[top], method="average") / len(top)
    sc = 1 - pct[top] if invert else pct[top]
    rank = w * sc + (1 - w) * sp
    return [f"c{top[k]}" for k in np.argsort(-rank, kind="stable")]


def test_sort_high_low_and_look_rank_as_specified():
    emb, scores = _sort_case()
    r = _vec(1)
    for sort, w in (("high", 0.8), ("low", 0.8), ("high", 0.3), ("low", 0.3)):
        e = engine(scores=scores, emb=emb, tiles=7,
                   refs=[ref("t", "turtle_deep", weight=w, emb=r, cls="turtle", sort=sort)])
        exp = _blend(scores, emb, r, w, sort == "low") + ["c6", "c5"]  # unscored last, by sim
        assert e.current_screen() == exp, (sort, w)
    e = engine(scores=scores, emb=emb, tiles=7,
               refs=[ref("t", "turtle_deep", emb=r, cls="turtle", sort="low")])
    assert e.current_screen()[0] == "c4"  # lowest score first at the default weight
    e = engine(scores=scores, emb=emb, tiles=7,
               refs=[ref("w", "waves", weight=0.8, emb=r, cls="waves", sort="look")])
    # look: sim alone over every eligible group, scored and unscored together
    assert e.current_screen() == ["c6", "c5", "c4", "c3", "c2", "c1", "c0"]


def test_look_mixes_unscored_by_sim_and_keeps_score_range():
    emb = np.stack([_vec(1, 3), _vec(1), _vec(1, 1), _vec(1, 2)])
    e = engine(scores=[0.9, None, 0.5, 0.2], emb=emb, tiles=4,
               refs=[ref("w", "waves", emb=_vec(1), cls="waves", sort="look")])
    assert e.current_screen() == ["c1", "c2", "c3", "c0"]  # unscored c1 is closest: first
    e = engine(scores=[0.9, None, 0.5, 0.2], emb=emb, tiles=4,
               refs=[ref("w", "waves", (0.3, 1.0), emb=_vec(1), cls="waves", sort="look")])
    assert e.current_screen() == ["c2", "c0"]  # the range still filters (NaN is outside)


def test_set_sort_applies_to_every_reference_of_the_class_after_rerank():
    emb, scores = _sort_case()
    refs = [ref("d", "turtle_deep", emb=_vec(1), cls="turtle"),
            ref("s", "turtle_surface", emb=_vec(1), cls="turtle"),
            ref("w", "waves", emb=_vec(1), cls="waves", sort="look")]
    e = engine(scores=scores, emb=emb, tiles=7, refs=refs)
    assert e.sort_of("turtle") == "high" and e.sort_of("waves") == "look"
    first = e.current_screen()
    e.set_sort("turtle", "look")
    assert e.current_screen() == first  # the screen on view stays until rerank()
    assert e.active_sort == "look"
    e.rerank()
    assert e.current_screen() == ["c6", "c5", "c4", "c3", "c2", "c1", "c0"]
    e.set_active("s")
    e.rerank()
    assert e.current_screen() == ["c6", "c5", "c4", "c3", "c2", "c1", "c0"]
    with pytest.raises(ValueError):
        e.set_sort("turtle", "sideways")
    with pytest.raises(ValueError):
        e.set_sort("nope", "high")


def test_commit_logs_the_sort_that_ranked_the_screen_and_undo_restores_it():
    emb, scores = _sort_case()
    e = engine(scores=scores, emb=emb, tiles=2,
               refs=[ref("d", "turtle_deep", emb=_vec(1), cls="turtle")])
    shown = e.current_screen()
    e.set_sort("turtle", "low")  # marks on: pending until Enter
    r1 = e.commit({})
    assert r1.sort == "high" and tuple(shown) == r1.shown
    r2 = e.commit({})
    assert r2.sort == "low"
    e.set_sort("turtle", "look")
    assert e.undo() == 2 and e.sort_of("turtle") == "low"  # back as it was shown
    assert e.current_screen() == list(r2.shown)


def test_apply_sets_the_sort_from_the_row_and_old_rows_keep_it():
    emb, scores = _sort_case()

    def mk():
        return engine(scores=scores + [0.6] * 6, emb=np.concatenate([emb, emb[:6]]), tiles=2,
                      refs=[ref("d", "turtle_deep", emb=_vec(1), cls="turtle")])
    a = mk()
    rows = [_row(a.commit({}))]
    a.set_sort("turtle", "low")
    a.rerank()
    rows.append(_row(a.commit({}), sort="low"))
    a.current_screen()  # on view (the window shows it at once), then a pending change
    a.set_sort("turtle", "look")
    rows.append(_row(a.commit({}), sort="high"))  # pending change: ranked by "low"
    b = mk()
    with pytest.raises(ContractError):
        for r in rows:
            b.apply(r)
    assert b.screen_no == 3 and b.sort_of("turtle") == "low"  # failed row left no trace
    b = mk()
    rows[2] = _row(a.history[2], sort="low")
    for r in rows:
        b.apply(r)
    assert [h.shown for h in b.history] == [h.shown for h in a.history]
    assert [h.sort for h in b.history] == ["high", "low", "low"] and b.sort_of("turtle") == "low"
    c = mk()
    c.apply(_row(a.history[0], sort=None))  # an old row: no sort, manifest default kept
    assert c.sort_of("turtle") == "high"


# --- reject references: rejected tiles seed the reject sort ------------------------------------

def test_reject_seed_is_least_like_reject_refs():
    # reject ref along x; c1 (sim .5) is less like it than c0 (sim 1) -> seed c1
    emb = np.stack([_vec(1), _vec(1, 0, np.sqrt(3)), _vec(0, 1), _vec(0, 0, 0, 1)])
    refs = [ref("t", "turtle_deep", emb=_vec(0, 1)), ref("r", "reject", emb=_vec(1), cls="reject")]
    e = engine(scores=[0.9, 0.8, 0.7, 0.6], refs=refs, tiles=4, emb=emb)
    assert e.current_screen() == ["c0", "c1", "c2", "c3"]
    r = e.commit({"c2": "turtle_deep"}, unsure=["c3"])
    assert r.seeds_added == {"turtle_deep": "c2", "reject": "c1"}
    assert r.labels == {"c2": "turtle_deep"}
    assert e.seeds["reject"] == ["c1"]


def test_no_reject_seed_without_reject_refs():
    e = engine(scores=[0.9, 0.8], refs=[ref("t", "turtle_deep")], tiles=2)
    assert e.commit({}).seeds_added == {}


def test_reject_seed_skips_x_groups_and_unsure():
    # c0 (group g, mate c2 ✕'d) stays in the queue; c1 unsure: nothing rejected outright
    e = engine(groups=["g", "h", "g"], scores=[0.9, 0.8, 0.1], tiles=2,
               refs=[ref("t", "turtle_deep"), ref("r", "reject", cls="reject")])
    assert e.current_screen() == ["c0", "c1"]
    r = e.commit({}, unsure=["c1"], single_rejects=["c2"])
    assert "reject" not in r.seeds_added


def test_reject_is_not_a_stamp_label():
    e = engine(scores=[0.9], refs=[ref("t", "turtle_deep"), ref("r", "reject", cls="reject")],
               tiles=1)
    with pytest.raises(ValueError, match="reject"):
        e.commit({"c0": "reject"})


def test_reject_seed_replays():
    refs = _REFS2 + [ref("r", "reject", cls="reject")]
    a = engine(groups=_GROUPS, refs=refs, tiles=3, seed=3)
    s = a.current_screen()
    r1 = a.commit({s[0]: "turtle_deep"})
    a.set_active("r")
    r2 = a.commit({})
    assert "reject" in r1.seeds_added and "reject" in r2.seeds_added
    b = engine(groups=_GROUPS, refs=refs, tiles=3, seed=3)
    for r in (r1, r2):
        b.apply(_row(r))
    assert b.seeds == a.seeds and b.current_screen() == a.current_screen()
