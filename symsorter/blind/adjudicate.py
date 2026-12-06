"""Adjudication points from a blind set, its reviews, and scored detections.

Judge-folder image names are fresh uuids. Which source made a point is written
only into the encrypted points key.
"""
from __future__ import annotations

import json
import os
import shutil
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from symsorter.blind.adjudication_files import (
    ANSWERS,
    AdjPoint,
    AdjProject,
    load_adj_project,
    load_adj_rows,
    read_gpg_jsonl,
    save_adj_project,
)
from symsorter.blind.dots import DotRow, load_project, load_rows
from symsorter.blind.output import WINDOW_PX, KeyWriter, check_recipient

POINTS_SCHEMA = "symsorter.adjudication_points/1"
_CLUSTER_RADIUS = 25.0
_BOX_GROW = 8.0
_CLASS_NAMES = list(dict.fromkeys(ANSWERS.values()))
_ANIMAL = {name for name in _CLASS_NAMES if name not in ("not_animal", "cant_tell")}
_TURTLE = {"turtle_surface", "turtle_deep"}


@dataclass(frozen=True)
class Source:
    kind: str
    ref: str
    x: float
    y: float
    score: float | None
    box: tuple | None
    mark_ids: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        box = None if self.box is None else [float(value) for value in self.box]
        data = {
            "kind": self.kind,
            "ref": self.ref,
            "x": float(self.x),
            "y": float(self.y),
            "score": None if self.score is None else float(self.score),
            "box": box,
        }
        if self.kind == "mark":
            data["mark_ids"] = [str(mark_id) for mark_id in self.mark_ids]
        return data


class _Union:
    def __init__(self, n: int):
        self._parent = list(range(n))

    def find(self, index: int) -> int:
        while self._parent[index] != index:
            self._parent[index] = self._parent[self._parent[index]]
            index = self._parent[index]
        return index

    def union(self, left: int, right: int) -> None:
        root_left, root_right = self.find(left), self.find(right)
        if root_left != root_right:
            self._parent[root_right] = root_left


def cluster_sources(
    sources: list[Source], radius: float = _CLUSTER_RADIUS, grow: float = _BOX_GROW,
) -> list[list[Source]]:
    """Single linkage on positions, then a det joins any dot or mark in its grown box."""
    sources = list(sources)
    count = len(sources)
    if count == 0:
        return []
    groups = _Union(count)
    if count > 1:
        coords = np.asarray([[src.x, src.y] for src in sources], dtype=np.float64)
        labels = fcluster(
            linkage(pdist(coords), method="single"),
            t=float(radius),
            criterion="distance",
        )
        first: dict[int, int] = {}
        for index, label in enumerate(labels):
            key = int(label)
            if key not in first:
                first[key] = index
            else:
                groups.union(first[key], index)
    for index, src in enumerate(sources):
        if src.kind != "det" or src.box is None:
            continue
        x1, y1, x2, y2 = (float(value) for value in src.box)
        for other_index, other in enumerate(sources):
            if other.kind not in ("dot", "mark"):
                continue
            inside = (x1 - grow) <= other.x <= (x2 + grow) and (y1 - grow) <= other.y <= (y2 + grow)
            if inside:
                groups.union(index, other_index)
    ordered: dict[int, list[Source]] = {}
    roots: list[int] = []
    for index, src in enumerate(sources):
        root = groups.find(index)
        if root not in ordered:
            roots.append(root)
            ordered[root] = []
        ordered[root].append(src)
    return [ordered[root] for root in roots]


def classify(cluster: Sequence[Source], reviewers_on_slice: list[str], has_model: bool) -> str:
    """Agreed only when every reviewer dotted it and the rule for that slice holds.

    Two reviewers agreeing is enough. One reviewer agrees only when the model
    also has a detection at or above the floor in the cluster (`has_model`).
    """
    dot_refs = {src.ref for src in cluster if src.kind == "dot"}
    if not reviewers_on_slice or any(reviewer not in dot_refs for reviewer in reviewers_on_slice):
        return "disputed"
    if len(reviewers_on_slice) >= 2 or has_model:
        return "agreed"
    return "disputed"


def _draw(uniform: Callable[[int], list[float]], n: int) -> list[float]:
    drawn = list(uniform(n))
    if len(drawn) != n:
        raise ValueError("uniform draw has the wrong length")
    return drawn


def _urandom_uniform(n: int) -> list[float]:
    return [int.from_bytes(os.urandom(8), "big") / float(2**64) for _ in range(n)]


def _flight_name(survey: object) -> str:
    text = str(survey or "").strip().rstrip("/")
    if not text:
        return ""
    return Path(text).name


def _frame_stem(frame: object) -> str:
    text = str(frame or "").strip()
    if not text:
        return ""
    return Path(text).stem


def _in_slice(x: float, y: float) -> bool:
    return 0.0 <= x < WINDOW_PX and 0.0 <= y < WINDOW_PX


def _boxes_for(record: dict, dets: dict[str, list]) -> list:
    stem = _frame_stem(record.get("frame"))
    flight = _flight_name(record.get("survey"))
    qualified = f"{flight}/{stem}" if flight and stem else ""
    if qualified and qualified in dets:
        return list(dets[qualified])
    if stem and stem in dets:
        return list(dets[stem])
    return []


def _det_sources(record: dict, dets: dict[str, list], floor: float) -> list[Source]:
    window = record.get("window") or [0, 0]
    x0, y0 = float(window[0]), float(window[1])
    found: list[Source] = []
    for box in _boxes_for(record, dets):
        if not isinstance(box, (list, tuple)) or len(box) < 5:
            raise ValueError("detection box is malformed")
        x1, y1, x2, y2, score = (float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(box[4]))
        if score < floor:
            continue
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        if not (x0 <= cx < x0 + WINDOW_PX and y0 <= cy < y0 + WINDOW_PX):
            continue
        found.append(Source(
            "det",
            "det",
            cx - x0,
            cy - y0,
            score,
            (x1 - x0, y1 - y0, x2 - x0, y2 - y0),
        ))
    return found


def _slice_reviewed(record: dict, reviews: dict[str, dict[str, DotRow]]) -> bool:
    """True when at least one assigned reviewer has a row for this slice."""
    slice_id = str(record.get("slice") or "")
    for review_uuid in record.get("review_uuids") or []:
        rows = reviews.get(str(review_uuid))
        if rows and slice_id in rows:
            return True
    return False


def _aid_by_mark(animals: list[dict] | None) -> dict[str, str]:
    found: dict[str, str] = {}
    for animal in animals or []:
        aid = animal.get("aid")
        if aid is None or aid == "":
            continue
        aid_text = str(aid)
        for mark in animal.get("marks") or []:
            if not isinstance(mark, dict):
                continue
            mark_id = mark.get("mark_id")
            if mark_id is None or mark_id == "":
                continue
            found.setdefault(str(mark_id), aid_text)
    return found


def _one_mark_source(ref: str, marks: list[dict]) -> Source | None:
    """One mark source: the on-look position, otherwise the median. Dropped outside the window."""
    on_look = next((mark for mark in marks if mark.get("on_look")), None)
    if on_look is None:
        xs = np.asarray([float(mark["x"]) for mark in marks], dtype=np.float64)
        ys = np.asarray([float(mark["y"]) for mark in marks], dtype=np.float64)
        x, y = float(np.median(xs)), float(np.median(ys))
    else:
        x, y = float(on_look["x"]), float(on_look["y"])
    if not _in_slice(x, y):
        return None
    mark_ids = tuple(
        str(mark["mark_id"]) for mark in marks if mark.get("mark_id") not in (None, "")
    )
    return Source("mark", ref, x, y, None, None, mark_ids)


def _mark_sources(record: dict, aid_of: dict[str, str]) -> list[Source]:
    """Group this slice's marks by animal. One source per animal; ref is the aid."""
    groups: dict[tuple, tuple[str, list]] = {}
    order: list[tuple] = []
    for index, mark in enumerate(record.get("marks") or []):
        mark_id = str(mark.get("mark_id") or "")
        aid = aid_of.get(mark_id) if mark_id else None
        if aid is not None:
            key = ("aid", aid)
            ref = aid
        else:
            key = ("mark", index)
            ref = mark_id
        bucket = groups.get(key)
        if bucket is None:
            bucket = (ref, [])
            groups[key] = bucket
            order.append(key)
        bucket[1].append(mark)
    sources: list[Source] = []
    for key in order:
        source = _one_mark_source(*groups[key])
        if source is not None:
            sources.append(source)
    return sources


def _sources_for(
    record: dict,
    reviews: dict[str, dict[str, DotRow]],
    dets: dict[str, list],
    floor: float,
    aid_of: dict[str, str] | None = None,
) -> list[Source]:
    slice_id = str(record["slice"])
    sources: list[Source] = []
    for review_uuid in record.get("review_uuids") or []:
        row = reviews.get(str(review_uuid), {}).get(slice_id)
        if row is None:
            continue
        for dot in row.dots:
            sources.append(Source("dot", str(review_uuid), float(dot.x), float(dot.y), None, None))
    sources.extend(_mark_sources(record, aid_of or {}))
    sources.extend(_det_sources(record, dets, floor))
    return sources


def build_points(
    slices: list[dict],
    reviews: dict[str, dict[str, DotRow]],
    dets: dict[str, list],
    floor: float,
    uniform: Callable[[int], list[float]],
    animals: list[dict] | None = None,
) -> list[dict]:
    """Disputed points plus ceil(10%) of agreed points, shuffled by `uniform`.

    A slice whose assigned reviewers have no review row contributes nothing.
    Marks are one source per animal (`animals` are the key's animal records):
    `ref` is the aid and `mark_ids` lists every mark in the group.

    `uniform` is called once with the agreed count (smallest draws become
    controls) and, when anything is kept, once more with the output count.
    """
    aid_of = _aid_by_mark(animals)
    drafted: list[dict] = []
    for record in slices:
        if not _slice_reviewed(record, reviews):
            continue
        # Only reviewers who actually reviewed this slice count as observers.
        reviewers = [str(reviewer) for reviewer in (record.get("review_uuids") or [])
                     if str(record["slice"]) in reviews.get(str(reviewer), {})]
        for cluster in cluster_sources(_sources_for(record, reviews, dets, floor, aid_of)):
            has_model = any(src.kind == "det" for src in cluster)
            xs = np.asarray([src.x for src in cluster], dtype=np.float64)
            ys = np.asarray([src.y for src in cluster], dtype=np.float64)
            drafted.append({
                "point": str(uuid.uuid4()),
                "slice": str(record["slice"]),
                "x": float(np.median(xs)),
                "y": float(np.median(ys)),
                "status": classify(cluster, reviewers, has_model),
                "members": [src.as_dict() for src in cluster],
            })
    agreed_at = [index for index, point in enumerate(drafted) if point["status"] == "agreed"]
    n_controls = (len(agreed_at) + 9) // 10
    chosen: set[int] = set()
    if agreed_at:
        draws = _draw(uniform, len(agreed_at))
        ranked = sorted(range(len(agreed_at)), key=lambda index: (float(draws[index]), index))
        chosen = {agreed_at[index] for index in ranked[:n_controls]}
    kept: list[dict] = []
    for index, point in enumerate(drafted):
        if point["status"] == "agreed":
            if index not in chosen:
                continue
            point["status"] = "control"
        kept.append(point)
    if not kept:
        return []
    order = _draw(uniform, len(kept))
    ranked = sorted(range(len(kept)), key=lambda index: (float(order[index]), index))
    return [kept[index] for index in ranked]


def counts(
    points: list[dict],
    slices: list[dict] | None = None,
    reviews: dict | None = None,
) -> dict:
    patterns: Counter[str] = Counter()
    for point in points:
        kinds = sorted({member["kind"] for member in point["members"]})
        patterns["+".join(kinds)] += 1
    if slices is None:
        unreviewed = 0
    else:
        unreviewed = sum(1 for record in slices if not _slice_reviewed(record, reviews or {}))
    return {
        "points": len(points),
        "disputed": sum(point["status"] == "disputed" for point in points),
        "control": sum(point["status"] == "control" for point in points),
        "slices_unreviewed": unreviewed,
        "patterns": dict(sorted(patterns.items())),
    }


def _find_slice_image(set_dir: Path, slice_id: str) -> Path:
    matches = sorted(path for path in set_dir.glob(f"reviewer-*/images/{slice_id}.jpg") if path.is_file())
    direct = set_dir / "images" / f"{slice_id}.jpg"
    if direct.is_file():
        matches.append(direct)
    if not matches:
        raise ValueError(f"slice image not found: {slice_id}")
    return matches[0]


def _legend(set_dir: Path, out: Path) -> dict:
    sources = [path for path in sorted(set_dir.glob("reviewer-*/legend")) if path.is_dir()]
    if not sources and (set_dir / "legend").is_dir():
        sources = [set_dir / "legend"]
    destination = out / "legend"
    if sources:
        shutil.copytree(sources[0], destination)
    else:
        destination.mkdir(parents=True, exist_ok=True)
    projects = sorted(set_dir.glob("reviewer-*/project.json"))
    if not projects:
        return {}
    data = json.loads(projects[0].read_text(encoding="utf-8"))
    legend = data.get("legend")
    if not isinstance(legend, dict):
        return {}
    return dict(legend)


def write_judge_folder(
    out: Path,
    set_dir: Path,
    points: list[dict],
    set_uuid: str,
    judge: str,
    recipient: str,
    slices: list[dict] | None = None,
    reviews: dict | None = None,
) -> AdjProject:
    """Copy used slices under fresh image uuids and encrypt the points key."""
    from symsorter.blind.reviewers import ID_RE
    if ID_RE.fullmatch(str(judge)) is None:
        raise ValueError(f"judge {judge!r} is not a reviewer id")
    out = Path(out)
    set_dir = Path(set_dir)
    if out.exists():
        raise ValueError("output directory already exists")
    out.mkdir(parents=True)
    image_of: dict[str, str] = {}
    adj_points: list[AdjPoint] = []
    for point in points:
        slice_id = str(point["slice"])
        if slice_id not in image_of:
            image_uuid = str(uuid.uuid4())
            image_of[slice_id] = image_uuid
            destination = out / "images" / f"{image_uuid}.jpg"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(_find_slice_image(set_dir, slice_id), destination)
        image_uuid = image_of[slice_id]
        adj_points.append(AdjPoint(
            point=str(point["point"]),
            image=f"images/{image_uuid}.jpg",
            x=float(point["x"]),
            y=float(point["y"]),
        ))
    project = AdjProject(
        set_uuid=str(set_uuid),
        adjudication_uuid=str(uuid.uuid4()),
        judge=str(judge),
        points=tuple(adj_points),
        legend=_legend(set_dir, out),
    )
    save_adj_project(out, project)
    with KeyWriter(out / "points_key.jsonl.gpg", recipient) as writer:
        for point in points:
            record = {
                "schema": POINTS_SCHEMA,
                "point": point["point"],
                "slice": point["slice"],
                "status": point["status"],
                "members": point["members"],
                "image": image_of[str(point["slice"])],
            }
            if point.get("parent"):
                record["parent"] = str(point["parent"])
            writer.write(record)
    report = counts(points, slices, reviews)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return project


def _set_uuid(records: list[dict]) -> str:
    for record in records:
        if record.get("kind") == "run" and record.get("set_uuid"):
            return str(record["set_uuid"])
    raise ValueError("key has no set uuid")


def _load_dets(dets_dir: Path, slices: list[dict]) -> dict[str, list]:
    flights: list[str] = []
    seen: set[str] = set()
    for record in slices:
        flight = _flight_name(record.get("survey"))
        if flight and flight not in seen:
            seen.add(flight)
            flights.append(flight)
    loaded: dict[str, list] = {}
    bare: dict[str, str] = {}
    for flight in flights:
        path = Path(dets_dir) / f"{flight}.jsonl"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise ValueError("detection line is not an object")
            stem = _frame_stem(record.get("frame"))
            if not stem:
                continue
            boxes = list(record.get("dets") or [])
            loaded[f"{flight}/{stem}"] = boxes
            previous = bare.get(stem)
            if previous is None:
                bare[stem] = flight
                loaded[stem] = boxes
            elif previous != flight:
                loaded.pop(stem, None)
    return loaded


def build_adjudication(
    set_dir: Path,
    review_dirs: list[Path],
    dets_dir: Path,
    floor: float,
    judge: str,
    out: Path,
    recipient: str,
    uniform: Callable[[int], list[float]] | None = None,
) -> dict:
    """Check the recipient, the output path and every review, then write the judge folder.

    Returns the counts dict (points, disputed, control, patterns).
    """
    check_recipient(recipient)
    out = Path(out)
    if out.exists():
        raise ValueError("output directory already exists")
    records = read_gpg_jsonl(Path(set_dir) / "key.jsonl.gpg")
    set_uuid = _set_uuid(records)
    loaded = []
    for directory in review_dirs:
        project = load_project(directory)
        if project.set_uuid != set_uuid:
            raise ValueError("review set_uuid does not match the set")
        loaded.append((Path(directory), project))
    reviews: dict[str, dict[str, DotRow]] = {}
    for directory, project in loaded:
        reviews[project.review_uuid] = load_rows(directory / "review.jsonl")
    slices = [record for record in records if record.get("kind") == "slice"]
    animals = [record for record in records if record.get("kind") == "animal"]
    draw = _urandom_uniform if uniform is None else uniform
    points = build_points(
        slices, reviews, _load_dets(dets_dir, slices), float(floor), draw, animals,
    )
    write_judge_folder(
        out, Path(set_dir), points, set_uuid, judge, recipient, slices, reviews,
    )
    return counts(points, slices, reviews)


def _select_subset(
    rows: list[dict],
    reviewer_slices: set[str],
    n: int,
    uniform: Callable[[int], list[float]],
) -> list[dict]:
    """Disputed points on slices this reviewer did not have. n of them, by uniform draw."""
    eligible = [
        row for row in rows
        if row.get("status") == "disputed" and str(row.get("slice")) not in reviewer_slices
    ]
    if n < 0:
        raise ValueError("n must be non-negative")
    if n > len(eligible):
        raise ValueError("not enough disputed points")
    draw = _draw(uniform, len(eligible))
    order = sorted(range(len(eligible)), key=lambda index: (draw[index], index))
    return [eligible[index] for index in order[:n]]


def build_subset(
    adjudication_dir: Path,
    set_dir: Path,
    reviewer_dir: Path,
    n: int,
    judge: str,
    out: Path,
    recipient: str,
    uniform: Callable[[int], list[float]] | None = None,
) -> AdjProject:
    """Hand a reviewer n disputed points from slices outside their own list.

    Refuses, writing nothing, when review.jsonl does not cover every slice in
    the reviewer folder. The subset folder uses fresh point and image ids; its
    points key maps each point back to the parent adjudication point id.
    """
    reviewer_dir = Path(reviewer_dir)
    review = load_project(reviewer_dir)
    reviewed = load_rows(reviewer_dir / "review.jsonl")
    if any(slice_id not in reviewed for slice_id in review.slices):
        raise ValueError("review is incomplete")
    check_recipient(recipient)
    out = Path(out)
    if out.exists():
        raise ValueError("output directory already exists")
    parent = load_adj_project(adjudication_dir)
    key_rows = read_gpg_jsonl(Path(adjudication_dir) / "points_key.jsonl.gpg")
    position = {point.point: (point.x, point.y) for point in parent.points}
    draw = _urandom_uniform if uniform is None else uniform
    chosen = _select_subset(key_rows, set(review.slices), int(n), draw)
    points = []
    for row in chosen:
        parent_id = str(row["point"])
        try:
            x, y = position[parent_id]
        except KeyError as exc:
            raise ValueError("points key does not match the project") from exc
        points.append({
            "point": str(uuid.uuid4()),
            "parent": parent_id,
            "slice": row["slice"],
            "x": x,
            "y": y,
            "status": row["status"],
            "members": row["members"],
        })
    return write_judge_folder(
        out, Path(set_dir), points, parent.set_uuid, str(judge), recipient,
    )


def _indicator(left: str, right: str, names: set[str]) -> bool:
    return (left in names) == (right in names)


def _rate(pairs: list[tuple[str, str]], pred: Callable[[str, str], bool]) -> float | None:
    if not pairs:
        return None
    return sum(1 for left, right in pairs if pred(left, right)) / len(pairs)


def agreement_report(adjudication_dir: Path, subset_dirs: list[Path]) -> dict:
    """Compare each subset judge with Nick and write agreement.json (counts only).

    Pooled turtle treats surface and deep as the same class. Deep and surface
    are also scored on their own. Nick's control consistency is the share of
    control points he answered as an animal class.
    """
    adjudication_dir = Path(adjudication_dir)
    nick = load_adj_rows(adjudication_dir / "adjudication.jsonl")
    key_rows = read_gpg_jsonl(adjudication_dir / "points_key.jsonl.gpg")
    control_ids = [str(row["point"]) for row in key_rows if row.get("status") == "control"]
    animal = sum(
        1 for point_id in control_ids
        if point_id in nick and nick[point_id].answer in _ANIMAL
    )
    total = len(control_ids)
    subsets = []
    for subset_dir in subset_dirs:
        subset_dir = Path(subset_dir)
        project = load_adj_project(subset_dir)
        rows = load_adj_rows(subset_dir / "adjudication.jsonl")
        parent_of = {
            str(row["point"]): str(row.get("parent", row["point"]))
            for row in read_gpg_jsonl(subset_dir / "points_key.jsonl.gpg")
        }
        pairs: list[tuple[str, str]] = []
        for point in project.points:
            sub_row = rows.get(point.point)
            if sub_row is None:
                continue
            nick_row = nick.get(parent_of.get(point.point, point.point))
            if nick_row is None:
                continue
            pairs.append((nick_row.answer, sub_row.answer))
        subsets.append({
            "judge": project.judge,
            "n": len(pairs),
            "agreement": _rate(pairs, lambda left, right: left == right),
            "by_class": {
                name: _rate(pairs, lambda left, right, name=name: _indicator(left, right, {name}))
                for name in _CLASS_NAMES
            },
            "turtle_pooled": _rate(pairs, lambda left, right: _indicator(left, right, _TURTLE)),
            "turtle_deep": _rate(
                pairs, lambda left, right: _indicator(left, right, {"turtle_deep"}),
            ),
            "turtle_surface": _rate(
                pairs, lambda left, right: _indicator(left, right, {"turtle_surface"}),
            ),
        })
    report = {
        "controls": {
            "animal": animal,
            "total": total,
            "consistency": (animal / total) if total else None,
        },
        "subsets": subsets,
    }
    (adjudication_dir / "agreement.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8",
    )
    return report
