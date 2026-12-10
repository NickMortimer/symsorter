"""Adjudication project, answer rows, and the gpg jsonl reader.

Plaintext from a key is read only from gpg's stdout pipe. It is never written
to a file. Answer rows append to adjudication.jsonl; the last row for a point
wins.
"""
from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from symsorter.blind.reviewers import ID_RE

PROJECT_SCHEMA = "symsorter.adjudication_project/2"
ROW_SCHEMA = "symsorter.adjudication/2"
ANSWERS = {
    "1": "turtle_surface",
    "2": "turtle_deep",
    "3": "dugong",
    "4": "ray",
    "5": "shark",
    "6": "other_animal",
    "N": "not_animal",
    "U": "cant_tell",
}
_ANSWER_NAMES = set(ANSWERS.values())
_PROJECT_KEYS = {
    "schema", "set_uuid", "adjudication_uuid", "judge", "points", "legend",
}
_POINT_KEYS = {"point", "image", "x", "y"}


@dataclass(frozen=True)
class AdjPoint:
    point: str
    image: str
    x: float
    y: float


@dataclass(frozen=True)
class AdjProject:
    set_uuid: str
    adjudication_uuid: str
    judge: str
    points: tuple[AdjPoint, ...]
    legend: dict


@dataclass(frozen=True)
class AdjRow:
    point: str
    set_uuid: str
    adjudication_uuid: str
    judge: str
    answer: str
    time: str
    seconds: float


def read_gpg_jsonl(path: Path) -> list[dict]:
    """Decrypt a gpg jsonl file to a pipe. Non-zero gpg status raises ValueError."""
    path = Path(path)
    proc = subprocess.run(
        ["gpg", "--batch", "--yes", "--decrypt", str(path)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise ValueError(detail or f"gpg --decrypt failed with status {proc.returncode}")
    rows: list[dict] = []
    for lineno, line in enumerate(proc.stdout.splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
        if not isinstance(item, dict):
            raise ValueError(f"{path}:{lineno}: line is not an object")
        rows.append(item)
    return rows


def save_adj_project(directory: Path, project: AdjProject) -> None:
    directory = Path(directory)
    payload = {
        "schema": PROJECT_SCHEMA,
        "set_uuid": project.set_uuid,
        "adjudication_uuid": project.adjudication_uuid,
        "judge": project.judge,
        "points": [
            {
                "point": point.point,
                "image": point.image,
                "x": float(point.x),
                "y": float(point.y),
            }
            for point in project.points
        ],
        "legend": dict(project.legend),
    }
    path = directory / "project.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_adj_project(directory: Path) -> AdjProject:
    directory = Path(directory)
    path = directory / "project.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be an object")
    if set(data) != _PROJECT_KEYS:
        raise ValueError(
            f"{path}: keys {sorted(data)} != {sorted(_PROJECT_KEYS)}"
        )
    if data.get("schema") != PROJECT_SCHEMA:
        raise ValueError(
            f"{path}: unknown schema {data.get('schema')!r}, "
            f"expected {PROJECT_SCHEMA!r}"
        )
    legend = data["legend"]
    if not isinstance(legend, dict):
        raise ValueError(f"{path}: legend must be an object")
    points: list[AdjPoint] = []
    raw_points = data["points"]
    if not isinstance(raw_points, list):
        raise ValueError(f"{path}: points must be a list")
    for entry in raw_points:
        if not isinstance(entry, dict) or set(entry) != _POINT_KEYS:
            raise ValueError(f"{path}: point keys must be {sorted(_POINT_KEYS)}")
        image = entry["image"]
        if not isinstance(image, str) or not image or Path(image).is_absolute():
            raise ValueError(f"{path}: bad image {image!r}")
        if not (directory / image).is_file():
            raise ValueError(f"{path}: missing image {image}")
        try:
            points.append(AdjPoint(
                point=str(entry["point"]),
                image=image,
                x=float(entry["x"]),
                y=float(entry["y"]),
            ))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: bad point ({exc})") from exc
    return AdjProject(
        set_uuid=str(data["set_uuid"]),
        adjudication_uuid=str(data["adjudication_uuid"]),
        judge=_require_judge(data["judge"], str(path)),
        points=tuple(points),
        legend=dict(legend),
    )


def _require_judge(value: object, where: str) -> str:
    if not isinstance(value, str) or ID_RE.fullmatch(value) is None:
        raise ValueError(f"{where}: judge {value!r} is not a reviewer id")
    return value


def _check_answer(answer: object) -> str:
    if not isinstance(answer, str) or answer not in _ANSWER_NAMES:
        raise ValueError(f"unknown answer {answer!r}")
    return answer


def _row_dict(row: AdjRow) -> dict:
    return {
        "schema": ROW_SCHEMA,
        "point": row.point,
        "set_uuid": row.set_uuid,
        "adjudication_uuid": row.adjudication_uuid,
        "judge": row.judge,
        "answer": _check_answer(row.answer),
        "time": row.time,
        "seconds": float(row.seconds),
    }


def append_adj_row(path: Path, row: AdjRow) -> None:
    path = Path(path)
    line = json.dumps(_row_dict(row)) + "\n"
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def load_adj_rows(path: Path) -> dict[str, AdjRow]:
    """Last row per point wins. A missing file is an empty adjudication."""
    path = Path(path)
    if not path.exists():
        return {}
    out: dict[str, AdjRow] = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        where = f"{path}:{lineno}"
        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{where}: invalid JSON ({exc})") from exc
        row = _row_from(data, where)
        out[row.point] = row
    return out


def _row_from(data: object, where: str) -> AdjRow:
    if not isinstance(data, dict):
        raise ValueError(f"{where}: row must be an object")
    if data.get("schema") != ROW_SCHEMA:
        raise ValueError(
            f"{where}: unknown schema {data.get('schema')!r}, "
            f"expected {ROW_SCHEMA!r}"
        )
    try:
        return AdjRow(
            point=str(data["point"]),
            set_uuid=str(data["set_uuid"]),
            adjudication_uuid=str(data["adjudication_uuid"]),
            judge=_require_judge(data["judge"], where),
            answer=_check_answer(data["answer"]),
            time=str(data["time"]),
            seconds=float(data["seconds"]),
        )
    except ValueError:
        raise
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{where}: malformed row ({exc})") from exc


def first_unanswered(project: AdjProject, rows: dict[str, AdjRow]) -> int | None:
    for index, point in enumerate(project.points):
        if point.point not in rows:
            return index
    return None
