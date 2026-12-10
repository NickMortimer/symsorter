"""Truth table: true animals and model detections per reviewed slice.

A point counts only when its position is inside the 624 cell, slice pixels
[64, 688). Adjudicated answers, including controls, are the truth. An agreed
point that was not adjudicated takes the majority of its dots' classes.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from symsorter.blind.adjudicate import (
    Source,
    _aid_by_mark,
    _sources_for,
    classify,
    cluster_sources,
)
from symsorter.blind.dots import DotRow

# 752 px slice with a 64 px margin: the cell is [64, 688).
_CELL_LO = 64.0
_CELL_HI = 688.0
_NOT_ANIMAL = "not_animal"
_CANT_TELL = "cant_tell"


@dataclass(frozen=True)
class TrueAnimal:
    slice: str
    stratum: str
    pi: float
    survey_index: int
    cls: str
    cant_tell: bool
    found_by_reviewers: frozenset[str]
    reviewers: tuple[str, ...]
    model_score: float
    oceane: bool


@dataclass(frozen=True)
class ModelDet:
    slice: str
    stratum: str
    pi: float
    survey_index: int
    score: float
    true: bool | None


@dataclass(frozen=True)
class SliceInfo:
    slice: str
    stratum: str
    pi: float
    survey_index: int
    reviewers: tuple[str, ...]
    assigned: tuple[str, ...]


def _in_cell(x: float, y: float) -> bool:
    return _CELL_LO <= x < _CELL_HI and _CELL_LO <= y < _CELL_HI


def _assigned(record: dict) -> tuple[str, ...]:
    return tuple(str(reviewer) for reviewer in (record.get("review_uuids") or []))


def _who_reviewed(
    record: dict, reviews: dict[str, dict[str, DotRow]]
) -> tuple[str, ...]:
    """Assigned reviewers who have a row for this slice, in assignment order."""
    slice_id = str(record.get("slice") or "")
    found: list[str] = []
    for reviewer in _assigned(record):
        rows = reviews.get(reviewer)
        if rows is not None and slice_id in rows:
            found.append(reviewer)
    return tuple(found)


def _answer_map(adj_rows: Mapping[str, object] | Sequence[object]) -> dict[str, str]:
    """Point id to answer. A dict of answer strings, rows, or AdjRow values."""
    if isinstance(adj_rows, Mapping):
        found: dict[str, str] = {}
        for key, value in adj_rows.items():
            point, answer = _point_answer(value, key)
            found[point] = answer
        return found
    found = {}
    for value in adj_rows:
        point, answer = _point_answer(value, None)
        found[point] = answer
    return found


def _point_answer(value: object, key: object | None) -> tuple[str, str]:
    if isinstance(value, str):
        if key is None:
            raise ValueError("answer string needs a point id")
        return str(key), value
    if isinstance(value, dict):
        point = value["point"] if "point" in value else key
        return str(point), str(value["answer"])
    point = getattr(value, "point", key)
    return str(point), str(getattr(value, "answer"))


def _xy(member: object) -> tuple[str, str, float, float]:
    if isinstance(member, Source):
        kind, ref, x, y = member.kind, member.ref, member.x, member.y
    elif isinstance(member, dict):
        kind, ref, x, y = member["kind"], member["ref"], member["x"], member["y"]
    else:
        raise TypeError("cluster member is not a source")
    return (str(kind), str(ref), round(float(x), 5), round(float(y), 5))


def _sig(members: Sequence[object]) -> tuple[tuple[str, str, float, float], ...]:
    return tuple(sorted(_xy(member) for member in members))


def _median(cluster: Sequence[Source]) -> tuple[float, float]:
    xs = np.asarray([src.x for src in cluster], dtype=np.float64)
    ys = np.asarray([src.y for src in cluster], dtype=np.float64)
    return float(np.median(xs)), float(np.median(ys))


def _model_score(cluster: Sequence[Source]) -> float:
    scores = [
        float(src.score)
        for src in cluster
        if src.kind == "det" and src.score is not None
    ]
    if not scores:
        return 0.0
    return max(scores)


def _found_by(cluster: Sequence[Source]) -> frozenset[str]:
    return frozenset(src.ref for src in cluster if src.kind == "dot")


def _oceane(cluster: Sequence[Source]) -> bool:
    return any(src.kind == "mark" for src in cluster)


def _has_det(cluster: Sequence[Source]) -> bool:
    return any(src.kind == "det" for src in cluster)


def _dot_class(
    reviews: dict[str, dict[str, DotRow]],
    review_uuid: str,
    slice_id: str,
    x: float,
    y: float,
) -> str:
    row = reviews.get(review_uuid, {}).get(slice_id)
    if row is None:
        raise ValueError(f"no review row for {review_uuid}")
    for dot in row.dots:
        if abs(float(dot.x) - x) < 1e-3 and abs(float(dot.y) - y) < 1e-3:
            return dot.cls
    raise ValueError(f"dot class not found for {review_uuid}")


def _majority_class(
    cluster: Sequence[Source],
    reviewers: tuple[str, ...],
    reviews: dict[str, dict[str, DotRow]],
    slice_id: str,
) -> str:
    """Majority of the dots' classes. A tie uses the first reviewer's class."""
    by_reviewer: dict[str, list[str]] = {}
    for src in cluster:
        if src.kind != "dot":
            continue
        cls = _dot_class(reviews, src.ref, slice_id, float(src.x), float(src.y))
        by_reviewer.setdefault(src.ref, []).append(cls)
    counts: Counter[str] = Counter()
    for reviewer in reviewers:
        counts.update(by_reviewer.get(reviewer, []))
    if not counts:
        raise ValueError("agreed point has no dot class")
    best = max(counts.values())
    tied = {cls for cls, count in counts.items() if count == best}
    if len(tied) == 1:
        return next(iter(tied))
    for reviewer in reviewers:
        for cls in by_reviewer.get(reviewer, []):
            if cls in tied:
                return cls
    raise ValueError("tied dot classes have no reviewer")


def _animal(
    slice_id: str,
    stratum: str,
    pi: float,
    survey_index: int,
    cls: str,
    cant_tell: bool,
    cluster: Sequence[Source],
    reviewers: tuple[str, ...],
) -> TrueAnimal:
    return TrueAnimal(
        slice=slice_id,
        stratum=stratum,
        pi=pi,
        survey_index=survey_index,
        cls=cls,
        cant_tell=cant_tell,
        found_by_reviewers=_found_by(cluster),
        reviewers=reviewers,
        model_score=_model_score(cluster),
        oceane=_oceane(cluster),
    )


def _detection(
    slice_id: str,
    stratum: str,
    pi: float,
    survey_index: int,
    cluster: Sequence[Source],
    true: bool | None,
) -> ModelDet | None:
    if not _has_det(cluster):
        return None
    return ModelDet(
        slice=slice_id,
        stratum=stratum,
        pi=pi,
        survey_index=survey_index,
        score=_model_score(cluster),
        true=true,
    )


def build_truth(
    key_records: Sequence[dict],
    reviews: dict[str, dict[str, DotRow]],
    adj_rows: Mapping[str, object] | Sequence[object],
    points_key: Sequence[dict],
    dets: dict[str, list],
    floor: float = 0.3,
) -> tuple[list[SliceInfo], list[TrueAnimal], list[ModelDet], dict[str, int]]:
    """Reviewed slices, true animals, detection clusters, and counts.

    Counts are slices sampled, reviewed and not reviewed, plus adjudication
    points answered, unanswered and cant_tell. Margin points are ignored.
    """
    slices = [record for record in key_records if record.get("kind") == "slice"]
    aid_of = _aid_by_mark(
        [record for record in key_records if record.get("kind") == "animal"]
    )
    answers = _answer_map(adj_rows)
    by_sig = {
        (str(row["slice"]), _sig(row.get("members") or [])): row
        for row in points_key
    }
    info: list[SliceInfo] = []
    animals: list[TrueAnimal] = []
    model_dets: list[ModelDet] = []
    answered = 0
    unanswered = 0
    cant_tell_n = 0

    for record in slices:
        reviewers = _who_reviewed(record, reviews)
        if not reviewers:
            continue
        slice_id = str(record["slice"])
        stratum = str(record.get("stratum") or "")
        pi = float(record["pi"])
        survey_index = int(record["survey_index"])
        info.append(
            SliceInfo(
                slice_id,
                stratum,
                pi,
                survey_index,
                reviewers,
                _assigned(record),
            )
        )
        sources = _sources_for(record, reviews, dets, float(floor), aid_of)
        for cluster in cluster_sources(sources):
            x, y = _median(cluster)
            if not _in_cell(x, y):
                continue
            matched = by_sig.get((slice_id, _sig(cluster)))
            if matched is None:
                if classify(cluster, list(reviewers), _has_det(cluster)) != "agreed":
                    unanswered += 1
                    continue
                animals.append(
                    _animal(
                        slice_id,
                        stratum,
                        pi,
                        survey_index,
                        _majority_class(cluster, reviewers, reviews, slice_id),
                        False,
                        cluster,
                        reviewers,
                    )
                )
                det = _detection(
                    slice_id, stratum, pi, survey_index, cluster, True
                )
                if det is not None:
                    model_dets.append(det)
                continue
            answer = answers.get(str(matched["point"]))
            if answer is None:
                unanswered += 1
                continue
            answered += 1
            if answer == _CANT_TELL:
                cant_tell_n += 1
                animals.append(
                    _animal(
                        slice_id,
                        stratum,
                        pi,
                        survey_index,
                        _CANT_TELL,
                        True,
                        cluster,
                        reviewers,
                    )
                )
                det_true: bool | None = None
            elif answer == _NOT_ANIMAL:
                det_true = False
            else:
                animals.append(
                    _animal(
                        slice_id,
                        stratum,
                        pi,
                        survey_index,
                        answer,
                        False,
                        cluster,
                        reviewers,
                    )
                )
                det_true = True
            det = _detection(
                slice_id, stratum, pi, survey_index, cluster, det_true
            )
            if det is not None:
                model_dets.append(det)

    reviewed_n = len(info)
    counts = {
        "slices_sampled": len(slices),
        "slices_reviewed": reviewed_n,
        "slices_not_reviewed": len(slices) - reviewed_n,
        "points_answered": answered,
        "points_unanswered": unanswered,
        "cant_tell": cant_tell_n,
    }
    return info, animals, model_dets, counts
