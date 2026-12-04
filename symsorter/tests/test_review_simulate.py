import numpy as np
import pytest

from symsorter.review.engine import ReviewEngine
from symsorter.review.simulate import simulate

pytestmark = pytest.mark.skip(reason="v1 engine API, replaced in Task 8")


def _engine(n=10, tiles=2):
    # blend 1.0: pure score order, i0 has the top score, so screens are (i0,i1),(i2,i3),...
    emb = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (n, 1))
    scores = [1.0 - 0.01 * k for k in range(n)]
    return ReviewEngine([f"i{k}" for k in range(n)], scores, emb, emb[:1], tiles, blend=1.0)


def test_milestones_hand_computed():
    # looks: i0 (screen 1), i2 (screen 2), i4 (screen 3), i6 (screen 4); animals A={i0,i2}, B={i4}, C={i6}
    truth = {"i0": "A", "i2": "A", "i4": "B", "i6": "C"}
    r = simulate(_engine(), truth)
    assert r["screens"] == 5
    assert r["looks"] == {50: 2, 80: 4, 95: 4, 100: 4}
    assert r["animals"] == {50: 3, 80: 4, 95: 4, 100: 4}


def test_animal_first_look_counts():
    truth = {"i0": "A", "i1": "A", "i8": "A", "i4": "B"}
    r = simulate(_engine(), truth)
    assert r["looks"] == {50: 1, 80: 5, 95: 5, 100: 5}
    assert r["animals"] == {50: 1, 80: 3, 95: 3, 100: 3}


def test_empty_truth_raises():
    with pytest.raises(ValueError):
        simulate(_engine(), {})


def test_unknown_truth_id_raises():
    with pytest.raises(ValueError):
        simulate(_engine(), {"nope": "A"})
