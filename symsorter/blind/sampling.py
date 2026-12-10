"""Inclusion weights, sequential Poisson order, stratum interleave, reviewer assignment.

Pure numpy. Uniforms for a real draw come from os.urandom; tests inject their own.
"""
from __future__ import annotations

import itertools
import os

import numpy as np

# Tie order for strata that land on the same deficit or the same remainder.
_TIE = {"M": 0, "N": 1, "R": 2}


def urandom_uniform(n: int) -> np.ndarray:
    """n floats in (0, 1) from os.urandom, as uint64 / 2**64.

    A zero uint64 becomes the smallest positive value on that lattice (2**-64).
    Float64 cannot tell the largest uint64s from 2**64, so a result of 1 is
    replaced by the next float below 1.
    """
    raw = np.frombuffer(os.urandom(8 * n), dtype=np.uint64).astype(np.float64)
    u = raw / np.float64(2.0**64)
    u[u == 0.0] = np.float64(2.0**-64)
    u[u >= 1.0] = np.nextafter(np.float64(1.0), np.float64(0.0))
    return u


def weights(scores: np.ndarray, lam: float = 0.3, eps: float = 0.01) -> np.ndarray:
    """Defensive mixture: (1-λ)·(s+ε)/Σ(s+ε) + λ/N. Sums to 1, each entry ≥ λ/N."""
    s = np.asarray(scores, dtype=np.float64)
    n = s.size
    lifted = s + eps
    return (1.0 - lam) * (lifted / lifted.sum()) + lam / n


def pips(n: float, w: np.ndarray) -> np.ndarray:
    """πps inclusion probabilities for a draw of size n.

    π = min(1, n·w) with iterative capping: capped units are fixed at 1 and the
    remaining n − (number capped) is spread over the others in proportion to w,
    repeating until nothing exceeds 1. Sums to n. If n ≥ N every probability is 1.
    """
    w = np.asarray(w, dtype=np.float64)
    units = int(w.size)
    if units == 0:
        return np.zeros(0, dtype=np.float64)
    if n >= units:
        return np.ones(units, dtype=np.float64)
    active = np.ones(units, dtype=bool)
    pi = np.zeros(units, dtype=np.float64)
    left = float(n)
    for _ in range(units):
        idx = np.flatnonzero(active)
        share = left * w[idx] / w[idx].sum()
        over = share > 1.0 + 1e-10
        if not np.any(over):
            np.minimum(share, 1.0, out=share)
            pi[idx] = share
            return pi
        pi[idx[over]] = 1.0
        active[idx[over]] = False
        left -= float(np.count_nonzero(over))
        if left <= 0.0 or not np.any(active):
            return pi
    return pi


def allocate(
    budget: int, shares: dict[str, float], counts: dict[str, int]
) -> dict[str, int]:
    """Stratum sample sizes for `budget` slices.

    A stratum with fewer cells than its current share is taken in full and the
    remainder is shared by the others in proportion to their shares, repeating.
    The last split is rounded by largest remainder (ties M, then N, then R) so
    the sizes sum to min(budget, Σ counts).
    """
    keys = list(shares)
    cap = {k: int(counts.get(k, 0)) for k in keys}
    target = min(int(budget), sum(cap.values()))
    assigned = {k: 0 for k in keys}
    free = [k for k in keys if cap[k] > 0 and shares[k] > 0]
    left = target
    while free and left > 0:
        share_sum = sum(shares[k] for k in free)
        quotas = {k: left * shares[k] / share_sum for k in free}
        locked = [k for k in free if cap[k] <= quotas[k] + 1e-8]
        if not locked:
            break
        for k in locked:
            assigned[k] = cap[k]
            left -= cap[k]
            free.remove(k)
    if left > 0 and free:
        share_sum = sum(shares[k] for k in free)
        quotas = {k: left * shares[k] / share_sum for k in free}
        floors: dict[str, int] = {}
        fracs: dict[str, float] = {}
        for k, quota in quotas.items():
            floor = int(np.floor(quota + 1e-9))
            if floor > cap[k]:
                floor = cap[k]
            floors[k] = floor
            frac = quota - floor
            fracs[k] = frac if frac > 0.0 else 0.0
        remainder = left - sum(floors.values())
        order = sorted(free, key=lambda k: (-fracs[k], _TIE.get(k, 99), str(k)))
        for k in order:
            if remainder <= 0:
                break
            if floors[k] >= cap[k]:
                continue
            floors[k] += 1
            remainder -= 1
        for k in free:
            assigned[k] = floors[k]
    return assigned


def stratum_weights(
    survey: np.ndarray, scores: np.ndarray, lam: float, eps: float
) -> np.ndarray:
    """Stratum weights W_i = (N_hs / N_h) · w_si.

    w_si is `weights` inside the cell's survey. For stratum M, pass scores of 1.
    The result sums to 1 over the stratum, and each survey's mass is N_hs / N_h.
    """
    survey = np.asarray(survey)
    scores = np.asarray(scores, dtype=np.float64)
    n_h = int(scores.shape[0])
    out = np.empty(n_h, dtype=np.float64)
    for label in np.unique(survey):
        mask = survey == label
        n_hs = int(np.count_nonzero(mask))
        out[mask] = (n_hs / n_h) * weights(scores[mask], lam=lam, eps=eps)
    return out


def sp_order(W: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Indices of a sequential Poisson order: ascending ξ = u / W.

    Ties keep the original index order. A prefix of length n is the sample.
    """
    xi = np.asarray(u, dtype=np.float64) / np.asarray(W, dtype=np.float64)
    return np.argsort(xi, kind="mergesort")


def interleave(take: dict[str, int]) -> list[str]:
    """Global stratum order of length Σ take.

    Position k (1-based) goes to the stratum with the largest deficit
    share·k − count so far, share = take / Σ take. Ties break M, N, R.
    """
    keys = [k for k, n in take.items() if n > 0]
    total = sum(take[k] for k in keys)
    counts = {k: 0 for k in keys}
    order: list[str] = []
    for k in range(1, total + 1):
        best: str | None = None
        best_key: tuple[int, int] | None = None
        for name in keys:
            if counts[name] >= take[name]:
                continue
            deficit = take[name] * k - counts[name] * total
            key = (deficit, -_TIE.get(name, 99))
            if best_key is None or key > best_key:
                best = name
                best_key = key
        if best is None:
            raise RuntimeError("interleave ran out of strata")
        counts[best] += 1
        order.append(best)
    return order


def assign(
    n: int, reviewers: list[str], double: float = 0.25
) -> list[tuple[str, ...]]:
    """Reviewer tuple per slice.

    Position p is a double when p % round(1/double) == round(1/double) − 1.
    Doubles walk itertools.combinations(reviewers, 2) in turn. Singles walk the
    reviewer list round-robin, and that turn continues across doubles so the
    loads stay as even as the draw allows.
    """
    reviewers = list(reviewers)
    period = int(round(1.0 / double))
    pairs = list(itertools.combinations(reviewers, 2))
    out: list[tuple[str, ...]] = []
    pair_i = 0
    single_i = 0
    n_rev = len(reviewers)
    for p in range(n):
        if p % period == period - 1:
            out.append(pairs[pair_i % len(pairs)])
            pair_i += 1
        else:
            out.append((reviewers[single_i % n_rev],))
            single_i += 1
    return out
