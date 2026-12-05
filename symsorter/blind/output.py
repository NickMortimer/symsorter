"""Slice files, the set card, and the encrypted key.

The key plaintext is written only to a gpg --encrypt stdin pipe. It is never
written to a file.
"""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from pathlib import Path

from PIL import Image

BLIND_SLICES_SCHEMA = "symsorter.blind_slices/1"
BLIND_SET_SCHEMA = "symsorter.blind_set/1"
MODEL_CARD_SCHEMA = "symsorter.model_card/1"
DETS_MANIFEST_SCHEMA = "symsorter.dets_manifest/1"
WINDOW_PX = 752

SLICE_COLUMNS = (
    "slice_uuid",
    "review_uuids",
    "stratum",
    "survey_index",
    "order",
    "pi",
    "w",
    "oceane_turtles",
    "predictor_score",
)
_MODEL_CARD_KEYS = (
    "name",
    "weights_sha256",
    "train_run",
    "train_lists",
    "chosen_by",
    "date",
)
_MANIFEST_KEYS = (
    "card_sha256",
    "weights_sha256",
    "thr",
    "script",
    "script_commit",
    "date",
    "flights",
)
_README = """\
# Blind skill-review slice set

This set is a blind collection of image slices for skill review.
Slices are drawn by sequential Poisson sampling within strata,
interleaved, and assigned to reviewers.
The rule is: never train on this set; one scoring per final model.
Record each scoring in benchmark_uses.jsonl.
"""


def check_recipient(recipient: str) -> None:
    """Raise ValueError unless gpg can see this recipient. Writes nothing."""
    if not isinstance(recipient, str) or not recipient.strip():
        raise ValueError("gpg recipient is required")
    proc = subprocess.run(
        ["gpg", "--batch", "--list-keys", recipient],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise ValueError(f"gpg recipient not found: {recipient}")


class KeyWriter:
    """Encrypt JSON lines to `path` through gpg. Plaintext stays on the pipe."""

    def __init__(self, path: Path, recipient: str):
        self.path = Path(path)
        self.recipient = recipient
        self._proc: subprocess.Popen | None = None

    def __enter__(self) -> "KeyWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._proc = subprocess.Popen(
            [
                "gpg",
                "--batch",
                "--yes",
                "--trust-model",
                "always",
                "--encrypt",
                "--recipient",
                self.recipient,
                "--output",
                str(self.path),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return self

    def write(self, record: dict) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("KeyWriter is not open")
        line = json.dumps(record, ensure_ascii=False) + "\n"
        self._proc.stdin.write(line.encode("utf-8"))
        self._proc.stdin.flush()

    def __exit__(self, exc_type, exc, tb) -> bool:
        proc = self._proc
        self._proc = None
        if proc is None:
            return False
        try:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        except BrokenPipeError:
            pass
        err = b""
        if proc.stderr is not None:
            err = proc.stderr.read()
        rc = proc.wait()
        if rc != 0:
            self.path.unlink(missing_ok=True)
            if exc_type is None:
                detail = err.decode("utf-8", "replace").strip()
                raise RuntimeError(detail or f"gpg --encrypt failed with status {rc}")
        return False


def write_slice(src: Path, x0: int, y0: int, out: Path) -> None:
    """752×752 JPEG, quality 92, rebuilt so EXIF, XMP and ICC are dropped."""
    canvas = Image.new("RGB", (WINDOW_PX, WINDOW_PX))
    left, top = int(x0), int(y0)
    with Image.open(src) as image:
        crop = image.convert("RGB").crop(
            (left, top, left + WINDOW_PX, top + WINDOW_PX)
        )
        canvas.paste(crop, (0, 0))
    destination = Path(out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, format="JPEG", quality=92)


def write_slices_csv(path, rows: list[dict]) -> None:
    destination = Path(path)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        handle.write(f"# {BLIND_SLICES_SCHEMA}\n")
        writer = csv.DictWriter(
            handle,
            fieldnames=SLICE_COLUMNS,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            written = {column: row.get(column, "") for column in SLICE_COLUMNS}
            reviews = written["review_uuids"]
            if isinstance(reviews, (list, tuple)):
                written["review_uuids"] = ";".join(str(part) for part in reviews)
            writer.writerow(written)


def write_report(path, report: dict) -> None:
    payload = dict(report)
    payload["schema"] = BLIND_SLICES_SCHEMA
    Path(path).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid json: {Path(path).name}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"expected object: {Path(path).name}")
    return data


def _require(data: dict, schema: str, keys: tuple[str, ...]) -> None:
    if data.get("schema") != schema:
        raise ValueError(f"schema must be {schema}")
    missing = [key for key in keys if key not in data]
    if missing:
        raise ValueError("missing " + ", ".join(missing))


def load_model_card(path) -> dict:
    data = _read_json(Path(path))
    _require(data, MODEL_CARD_SCHEMA, _MODEL_CARD_KEYS)
    lists = data["train_lists"]
    if not isinstance(lists, list) or any(
        not isinstance(item, dict) or "path" not in item or "sha256" not in item
        for item in lists
    ):
        raise ValueError("train_lists must be a list of {path, sha256}")
    return data


def load_dets_manifest(dets_dir) -> dict:
    path = Path(dets_dir) / "manifest.json"
    if not path.is_file():
        raise ValueError(f"missing manifest: {path.name}")
    data = _read_json(path)
    _require(data, DETS_MANIFEST_SCHEMA, _MANIFEST_KEYS)
    flights = data["flights"]
    if not isinstance(flights, dict) or any(
        not isinstance(info, dict) or "frames" not in info or "lines" not in info
        for info in flights.values()
    ):
        raise ValueError("flights entries need frames and lines")
    return data


def _reject_set_card_leaks(obj, key: str | None = None) -> None:
    if isinstance(key, str) and "survey" in key.lower():
        raise ValueError("set card must not contain a survey name or path")
    if isinstance(obj, dict):
        for child_key, value in obj.items():
            if not isinstance(child_key, str):
                raise ValueError("set card must not contain a survey name or path")
            _reject_set_card_leaks(value, child_key)
        return
    if isinstance(obj, (list, tuple)):
        for value in obj:
            _reject_set_card_leaks(value)
        return
    if isinstance(obj, str):
        if obj == BLIND_SET_SCHEMA:
            return
        if "/" in obj or "\\" in obj:
            raise ValueError("set card must not contain a survey name or path")


def write_set_card(set_dir, card: dict) -> None:
    if not isinstance(card, dict):
        raise ValueError("set card must be an object")
    _reject_set_card_leaks(card)
    payload = dict(card)
    payload["schema"] = BLIND_SET_SCHEMA
    directory = Path(set_dir)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "set.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    (directory / "README.md").write_text(_README, encoding="utf-8")
