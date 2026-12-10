"""Sampling weights, inclusion probabilities, order, interleave, and assignment."""
import itertools
import sys
from collections import Counter

import numpy as np

from symsorter.blind.sampling import (
    allocate,
    assign,
    interleave,
    pips,
    sp_order,
    stratum_weights,
    urandom_uniform,
    weights,
)


def test_weights_sum_one_and_floor():
    scores = np.array([0.0, 0.2, 1.0, 5.0])
    lam = 0.3
    eps = 0.01
    w = weights(scores, lam=lam, eps=eps)
    lifted = scores + eps
    expected = (1 - lam) * lifted / lifted.sum() + lam / len(scores)
    assert np.allclose(w, expected)
    assert abs(w.sum() - 1.0) < 1e-12
    assert w.min() >= lam / len(scores) - 1e-12


def test_pips_sum_and_cap():
    w = np.array([0.70, 0.10, 0.10, 0.05, 0.05])
    n = 2.0
    pi = pips(n, w)
    assert abs(pi.sum() - n) < 1e-9
    assert pi.max() <= 1.0
    assert pi[0] == 1.0


def test_pips_n_ge_N_all_one():
    w = np.array([0.70, 0.20, 0.10])
    assert np.array_equal(pips(len(w), w), np.ones(len(w)))
    assert np.array_equal(pips(len(w) + 2, w), np.ones(len(w)))


def test_allocate_take_all_m():
    shares = {"M": 0.25, "N": 0.25, "R": 0.50}
    counts = {"M": 100, "N": 900, "R": 5000}
    got = allocate(1900, shares, counts)
    assert got["M"] == 100
    assert got["N"] + got["R"] == 1800
    assert got["N"] * 2 == got["R"]
    assert sum(got.values()) == 1900


def test_allocate_budget_exceeds_population():
    shares = {"M": 0.25, "N": 0.25, "R": 0.50}
    counts = {"M": 100, "N": 900, "R": 5000}
    got = allocate(10_000, shares, counts)
    assert got == counts
    assert sum(got.values()) == sum(counts.values())


def test_stratum_weights_proportional_allocation():
    survey = np.array([0] * 300 + [1] * 100)
    scores = np.ones(400)
    got = stratum_weights(survey, scores, 0.3, 0.01)
    assert abs(got[survey == 0].sum() - 0.75) < 1e-12
    assert abs(got[survey == 1].sum() - 0.25) < 1e-12
    assert abs(got.sum() - 1.0) < 1e-12

    # Survey mass stays proportional to its cell count when scores differ,
    # and within a survey the cell weights are `weights`.
    survey2 = np.array([0, 0, 0, 1])
    scores2 = np.array([0.0, 0.0, 100.0, 0.5])
    got2 = stratum_weights(survey2, scores2, 0.3, 0.01)
    assert abs(got2[:3].sum() - 0.75) < 1e-12
    assert abs(got2[3] - 0.25) < 1e-12
    assert np.allclose(got2[:3], 0.75 * weights(scores2[:3], lam=0.3, eps=0.01))


def test_sp_order_inclusion_matches_pips():
    scores = np.zeros(200)
    scores[:10] = [0.95, 0.9, 0.8, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
    w = weights(scores)
    pi = pips(40, w)
    reps = 20_000
    counts = np.zeros(scores.shape[0])
    rng = np.random.default_rng(0)
    for _ in range(reps):
        u = rng.random(scores.shape[0])
        u[u == 0.0] = 1e-12
        taken = sp_order(w, u)[:40]
        counts[taken] += 1
    freq = counts / reps
    assert np.all(np.abs(freq - pi) <= 0.03)


def test_interleave_prefix_shares():
    take = {"M": 475, "N": 475, "R": 950}
    order = interleave(take)
    total = sum(take.values())
    assert len(order) == total
    running = Counter()
    for k, stratum in enumerate(order, start=1):
        running[stratum] += 1
        for name, n_take in take.items():
            assert abs(running[name] - (n_take / total) * k) <= 1.0
    assert running["M"] == 475
    assert running["N"] == 475
    assert running["R"] == 950


def test_assign_load_balance():
    reviewers = ["a", "b", "c", "d"]
    rows = assign(1920, reviewers, double=0.25)
    assert len(rows) == 1920
    period = round(1 / 0.25)
    pairs = list(itertools.combinations(reviewers, 2))
    doubles = []
    singles = []
    load = Counter()
    for p, row in enumerate(rows):
        assert len(row) >= 1
        assert len(set(row)) == len(row)
        for name in row:
            load[name] += 1
        if p % period == period - 1:
            assert len(row) == 2
            doubles.append(row)
        else:
            assert len(row) == 1
            singles.append(row[0])
    assert len(doubles) == 480
    assert doubles == [pairs[i % len(pairs)] for i in range(480)]
    pair_counts = Counter(tuple(sorted(pair)) for pair in doubles)
    assert len(pair_counts) == 6
    assert set(pair_counts.values()) == {80}
    assert singles == [reviewers[i % len(reviewers)] for i in range(len(singles))]
    for name in reviewers:
        assert abs(load[name] - 600) <= 1


def test_urandom_uniform_open_unit_interval(monkeypatch):
    from symsorter.blind import sampling

    vals = [0, 1, 2**64 - 1]
    payload = b"".join(int(v).to_bytes(8, sys.byteorder) for v in vals)

    def fake_urandom(n, _payload=payload):
        assert n == len(_payload)
        return _payload

    monkeypatch.setattr(sampling.os, "urandom", fake_urandom)
    u = urandom_uniform(3)
    assert u.shape == (3,)
    assert u[0] == 2.0**-64
    assert u[1] == 2.0**-64
    assert 0.0 < u[2] < 1.0
