import numpy as np
import pytest
from scipy.stats import rankdata

from symsorter.review.contract import ContractError, DecisionRow
from symsorter.review.engine import ReviewEngine


def _unit(a):
    a = np.asarray(a, dtype=np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def _ang(deg):
    t = np.radians(deg)
    return np.stack([np.cos(t), np.sin(t)], axis=1)


def _eng(n=10, tiles=2, blend=0.8, seed=0, d=2, scores=None):
    rng = np.random.default_rng(seed)
    emb = _unit(rng.normal(size=(n, d)))
    gold = _unit(rng.normal(size=(2, d)))
    sc = list(rng.random(n)) if scores is None else scores
    return ReviewEngine([f"i{k}" for k in range(n)], sc, emb, gold, tiles, blend), emb, gold, sc


def test_score_only_when_blend_one():
    e, *_ = _eng(4, 2, blend=1.0, scores=[0.1, 0.9, 0.5, 0.7])
    assert e.current_screen() == ["i1", "i3"]


def _ref_screen(sc, maxsim, pool, tiles, blend=0.8):
    n = len(sc)
    pct = rankdata(np.array([0.0 if v is None else v for v in sc]), method="average") / n
    pool = np.array(pool)
    r = blend * pct[pool] + (1 - blend) * rankdata(maxsim[pool], method="average") / len(pool)
    return list(pool[np.argsort(-r, kind="stable")[:tiles]])


def test_blend_formula_matches_reference():
    e, emb, gold, sc = _eng(200, 10, d=8)
    maxsim = (emb @ gold.T).max(axis=1)
    exp = _ref_screen(sc, maxsim, range(200), 10)
    assert e.current_screen() == [f"i{k}" for k in exp]
    pick = e.current_screen()[3]
    res = e.end_screen("T", selected=[pick])
    assert res.seed_added == pick
    maxsim = np.maximum(maxsim, emb @ emb[int(pick[1:])])
    pool = [k for k in range(200) if k not in exp]
    exp2 = _ref_screen(sc, maxsim, pool, 10)
    assert e.current_screen() == [f"i{k}" for k in exp2]


def test_none_score_ranks_as_zero():
    a, *_ = _eng(4, 4, blend=1.0, scores=[None, 0.5, 0.0, 0.2])
    b, *_ = _eng(4, 4, blend=1.0, scores=[0.0, 0.5, 0.0, 0.2])
    assert a.current_screen() == b.current_screen()


def _screen4():
    e, *_ = _eng(4, 4, blend=1.0, scores=[0.4, 0.3, 0.2, 0.1])
    assert e.current_screen() == ["i0", "i1", "i2", "i3"]
    return e


@pytest.mark.parametrize("key,sel,pos", [
    ("T", [], ("i0", "i2", "i3")),
    ("T", ["i0", "i1"], ("i0",)),
    ("R", [], ()),
    ("R", ["i0", "i1"], ("i2", "i3")),
])
def test_keys_table(key, sel, pos):
    e = _screen4()
    r = e.end_screen(key, selected=sel, unsure=["i1"])
    assert r.positive == pos and r.unsure == ("i1",)
    assert r.shown == ("i0", "i1", "i2", "i3") and r.key == key and r.screen == 1


def test_bad_key():
    with pytest.raises(ValueError):
        _screen4().end_screen("X")


def test_seed_is_least_similar_positive_and_unsure_never_seeds():
    emb = _ang([0, 10, 90, 45])
    gold = _ang([0])
    e = ReviewEngine(["a", "b", "c", "d"], [0.4, 0.3, 0.2, 0.1], emb, gold, 2, blend=1.0)
    assert e.current_screen() == ["a", "b"]
    r = e.end_screen("T")
    assert r.seed_added == "b" and e.seeds == ["b"]
    assert e.current_screen() == ["c", "d"]
    r = e.end_screen("T", unsure=["c", "d"])
    assert r.positive == () and r.seed_added is None and e.seeds == ["b"]


def test_view_once_every_id_shown_exactly_once():
    e, *_ = _eng(103, 10, d=4)
    out, n = [], 0
    while not e.done:
        out += e.end_screen("R").shown
        n += 1
    assert n == 11 and len(out) == 103 and sorted(out) == sorted(f"i{k}" for k in range(103))
    assert len(e.history[-1].shown) == 3 and e.current_screen() == [] and e.remaining == 0


def test_selected_must_be_on_screen():
    e = _screen4()
    with pytest.raises(ValueError):
        e.end_screen("T", selected=["nope"])
    with pytest.raises(ValueError):
        e.end_screen("T", unsure=["nope"])


def test_constructor_errors():
    emb = _ang([0, 1])
    with pytest.raises(ValueError):
        ReviewEngine(["a", "b"], [1, 2], emb, emb[:0], 1)
    with pytest.raises(ValueError):
        ReviewEngine(["a"], [1, 2], emb, emb, 1)
    with pytest.raises(ValueError):
        ReviewEngine(["a", "b"], [1, 2], emb, emb, 0)


def test_undo_restores_pool_seeds_and_same_screen():
    e, *_ = _eng(20, 4, d=4)
    assert e.undo() is None
    s1 = e.current_screen()
    e.end_screen("T", selected=[s1[0]])
    assert e.undo() == 1
    assert e.current_screen() == s1 and e.seeds == [] and e.screen_no == 1
    assert e.history == [] and e.remaining == 20
    assert e.undo() is None


def _row(r, **kw):
    d = dict(flight="F", cls="c", candidates_version="v", golden_version="g", blend=0.8, grid=(2, 2),
             reviewer="n", time="t", screen=r.screen, key=r.key, shown=r.shown, positive=r.positive,
             unsure=r.unsure, seed_added=r.seed_added)
    d.update(kw)
    return DecisionRow(**d)


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_replay_apply_rebuilds_state_and_detects_mismatch():
    a, *_ = _eng(30, 4, d=4)
    rows = []
    for key, sel, uns in [("T", 1, 0), ("R", 1, 1), ("T", 0, 0)]:
        s = a.current_screen()
        rows.append(_row(a.end_screen(key, [s[0]] if sel else [], [s[1]] if uns else [])))
    assert a.undo() == 3
    rows.append(DecisionRow("F", "c", "v", "g", 0.8, (2, 2), "n", "t", 3, "Z", (), (), (), None, undo=3))

    e0, emb, gold, sc = _eng(30, 4, d=4)
    b = ReviewEngine(e0._ids, sc, emb, gold, 4)
    for r in rows:
        b.apply(r)
    assert b.current_screen() == a.current_screen() and b.seeds == a.seeds
    assert b.screen_no == a.screen_no == 3
    # ruling 2: undo works straight after replay
    c = ReviewEngine(e0._ids, sc, emb, gold, 4)
    for r in rows[:3]:
        c.apply(r)
    assert c.undo() == 3 and c.screen_no == 3

    d = ReviewEngine(e0._ids, sc, emb, gold, 4)
    bad = _row(a.history[0], shown=tuple(reversed(a.history[0].shown)))
    with pytest.raises(ContractError):
        d.apply(bad)
    with pytest.raises(ContractError):
        d.apply(_row(a.history[0], screen=2))
    with pytest.raises(ContractError):
        d.apply(_row(a.history[0], seed_added="i999"))
    d2 = ReviewEngine(e0._ids, sc, emb, gold, 4)
    with pytest.raises(ContractError):
        d2.apply(rows[-1])  # undo with nothing to undo
    d2.apply(rows[0])
    with pytest.raises(ContractError):
        d2.apply(_row(a.history[1], positive=()))


@pytest.mark.parametrize("key", ["T", "R"])
@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_replay_selection_subset_of_unsure(key):
    a, *_ = _eng(20, 4, d=4)
    x = a.current_screen()[1]
    row = _row(a.end_screen(key, [x], [x]))
    b, *_ = _eng(20, 4, d=4)
    b.apply(row)
    assert b.current_screen() == a.current_screen() and b.seeds == a.seeds


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_second_undo_row_rejected():
    a, *_ = _eng(20, 2, d=4)
    rows = [_row(a.end_screen("R")), _row(a.end_screen("R"))]
    z = lambda n: DecisionRow("F", "c", "v", "g", 0.8, (2, 2), "n", "t", n, "Z", (), (), (), None, undo=n)
    b, *_ = _eng(20, 2, d=4)
    for r in rows + [z(2)]:
        b.apply(r)
    with pytest.raises(ContractError):
        b.apply(z(1))


def test_pool_smaller_than_screen():
    e, *_ = _eng(3, 10, d=4)
    assert len(e.current_screen()) == 3
    r = e.end_screen("T", selected=[e.current_screen()[0]])
    assert len(r.shown) == 3 and len(r.positive) == 1
    assert e.done and e.current_screen() == []
