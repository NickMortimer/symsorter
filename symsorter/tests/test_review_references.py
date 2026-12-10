from pathlib import Path

import numpy as np
import pytest

from symsorter.review.contract import ContractError
from symsorter.review.golden import load_golden
from symsorter.review.references import Reference, is_reject, load_references, resolve_range
from symsorter.tests.review_fixtures import make_lib, unit


def test_load_references_labels_ranges_and_order(tmp_path):
    make_lib(tmp_path, "turtle", "v1", items=[{"label": "turtle_deep"}, {"label": "turtle_surface"}])
    make_lib(tmp_path, "waves", "v1", items=[{}], score_range="auto")
    make_lib(tmp_path, "waves", "v2", items=[{}, {}], score_range=[0.2, 0.4])
    refs, used = load_references(tmp_path / "golden")
    assert [r.label for r in refs] == ["turtle_deep", "turtle_surface", "waves", "waves"]
    assert used == {"turtle": "v1", "waves": "v2"}
    assert refs[0].score_range is None and refs[2].score_range == (0.2, 0.4)
    refs1, _ = load_references(tmp_path / "golden", {"turtle": "v1", "waves": "v1"})
    assert refs1[2].score_range == "auto"
    with pytest.raises(FileNotFoundError, match="v9"):
        load_references(tmp_path / "golden", {"turtle": "v9"})


def test_defaults_item_override_weight_and_newest_numeric(tmp_path):
    make_lib(tmp_path, "glare", "v2", items=[{}, {"score_range": None}, {"score_range": [0, 1]}])
    make_lib(tmp_path, "glare", "v10", items=[{}], score_weight=0.5)
    make_lib(tmp_path, "turtle", "v1", items=[{}, {"score_range": "auto"}])
    refs, used = load_references(tmp_path / "golden")
    assert used["glare"] == "v10"  # numeric, not lexical
    assert [r.cls for r in refs] == ["turtle", "turtle", "glare"]
    assert [r.score_range for r in refs] == [None, "auto", None]
    assert [r.score_weight for r in refs] == [0.8, 0.8, 0.5]
    assert [r.label for r in refs] == ["turtle", "turtle", "glare"]
    refs2, _ = load_references(tmp_path / "golden", {"glare": "v2"})
    assert [r.score_range for r in refs2 if r.cls == "glare"] == [None, None, (0.0, 1.0)]


def test_bad_score_range_rejected(tmp_path):
    vdir = make_lib(tmp_path, "waves", "v1", items=[{}], score_range=[0.9, 0.1])
    with pytest.raises(ContractError, match="score_range"):
        load_golden(vdir)


def test_resolve_auto_range_is_10_90_of_50_nearest():
    rng = np.random.default_rng(0); emb = unit(rng.normal(size=(200, 8)))
    scores = np.linspace(0, 1, 200)
    ref = Reference("r", "waves", "waves", "v1", emb[0], Path("x"), "auto", 0.8)
    near = np.argsort(-(emb @ emb[0]))[:50]
    lo, hi = resolve_range(ref, emb, scores)
    assert (lo, hi) == pytest.approx(tuple(np.percentile(scores[near], [10, 90])))


def test_resolve_none_and_explicit_and_nan_scores():
    emb = unit(np.random.default_rng(1).normal(size=(10, 8)))
    mk = lambda r: Reference("r", "c", "c", "v1", emb[0], Path("x"), r, 0.8)
    assert resolve_range(mk(None), emb, np.zeros(10)) is None
    assert resolve_range(mk((0.1, 0.2)), emb, np.zeros(10)) == (0.1, 0.2)
    sc = np.full(10, np.nan); sc[3] = 0.5
    assert resolve_range(mk("auto"), emb, sc) == (0.5, 0.5)
    assert resolve_range(mk("auto"), emb, np.full(10, np.nan)) is None


def test_pinned_only_loads_just_the_pinned_classes(tmp_path):
    make_lib(tmp_path, "turtle", "v1", items=[{}])
    bad = tmp_path / "golden" / "broken" / "v1"
    bad.mkdir(parents=True)
    (bad / "manifest.json").write_text("not json")
    refs, used = load_references(tmp_path / "golden", {"turtle": "v1"}, pinned_only=True)
    assert used == {"turtle": "v1"} and {r.cls for r in refs} == {"turtle"}
    with pytest.raises(FileNotFoundError, match="v9"):
        load_references(tmp_path / "golden", {"turtle": "v9"}, pinned_only=True)


def test_sort_resolves_from_manifest_weight_and_class(tmp_path):
    make_lib(tmp_path, "turtle", "v1", items=[{}])
    make_lib(tmp_path, "waves", "v1", items=[{}])
    make_lib(tmp_path, "glare", "v1", items=[{}], score_weight=0.5)
    make_lib(tmp_path, "sand", "v1", items=[{}], score_weight=0.0)
    make_lib(tmp_path, "rock", "v1", items=[{}], score_weight=0.0, lib_extra={"sort": "high"})
    make_lib(tmp_path, "kelp", "v1", items=[{}], lib_extra={"sort": "low"})
    refs, _ = load_references(tmp_path / "golden")
    assert {r.cls: r.sort for r in refs} == {"turtle": "high", "waves": "look", "glare": "look",
                                             "sand": "look", "rock": "high", "kelp": "low"}
    t0 = make_lib(tmp_path / "t0", "turtle", "v1", items=[{}], score_weight=0.0)
    assert load_golden(t0).sort == "look"  # weight 0 wins over the class rule


def test_bad_sort_rejected_naming_the_dir(tmp_path):
    vdir = make_lib(tmp_path, "waves", "v1", items=[{}], lib_extra={"sort": "sideways"})
    with pytest.raises(ContractError, match=r"sort.*sideways") as e:
        load_golden(vdir)
    assert str(vdir) in str(e.value)


def test_non_turtle_default_range_is_none_and_auto_still_works(tmp_path):
    make_lib(tmp_path, "turtle", "v1", items=[{}])
    make_lib(tmp_path, "waves", "v1", items=[{}, {"score_range": "auto"}])
    make_lib(tmp_path, "glare", "v1", items=[{}], score_range="auto")
    refs, _ = load_references(tmp_path / "golden")
    assert [(r.cls, r.score_range) for r in refs] == [
        ("turtle", None), ("glare", "auto"), ("waves", None), ("waves", "auto")]


def test_real_golden_library_loads():
    """The live library (read-only): reject/v1 sorts look with no score range, turtle/v3 high,
    and the whole root passes the reserved-name check."""
    root = Path.home() / "proj" / "review" / "golden"
    if not (root / "reject" / "v1").is_dir() or not (root / "turtle" / "v3").is_dir():
        pytest.skip("golden library not on this machine")
    rej = load_golden(root / "reject" / "v1")
    assert rej.sort == "look" and all(r is None for r in rej.score_ranges)
    assert set(rej.labels) == {"reject"}
    assert load_golden(root / "turtle" / "v3").sort == "high"
    refs, used = load_references(root)
    assert "waves" not in used and "boat" not in used and "reject" in used
    # reject ids never clash with a retired library a laptop may still hold (it is not deleted
    # by review-sync pull): "duplicate reference id" would stop the session opening
    retired = {i for d in (root.parent / "golden_retired").glob("*/v*") if d.is_dir()
               for i in load_golden(d).ids}
    assert not retired & {r.id for r in refs if is_reject(r)}


# --- the reserved class "reject" ------------------------------------------------------------

def test_reject_class_loads_with_label_reject(tmp_path):
    make_lib(tmp_path, "turtle", "v1", items=[{"label": "turtle_deep"}], seed=1)
    make_lib(tmp_path, "reject", "v1", items=[{}, {}], seed=2)
    refs, used = load_references(tmp_path / "golden")
    rej = [r for r in refs if is_reject(r)]
    assert [r.label for r in rej] == ["reject", "reject"] and used["reject"] == "v1"
    assert refs[0].label == "turtle_deep"


def test_reject_label_outside_reject_class_is_refused(tmp_path):
    make_lib(tmp_path, "waves", "v1", items=[{"label": "reject"}], seed=1)
    with pytest.raises(ValueError, match="reject"):
        load_references(tmp_path / "golden")


def test_other_label_inside_reject_class_is_refused(tmp_path):
    make_lib(tmp_path, "reject", "v1", items=[{"label": "waves"}], seed=1)
    with pytest.raises(ValueError, match="reject"):
        load_references(tmp_path / "golden")
