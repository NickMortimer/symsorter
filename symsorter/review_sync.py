"""Pull and push reviewer projects. No Qt.

Shared-folder and SSH backends share list_projects, pull and push. SSH runs the
system ssh and scp as argument lists (never a shell string).
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ANSWERS_FILES = ("review.jsonl", "adjudication.jsonl")
_ADJ_SCHEMA = "symsorter.adjudication_project/2"
_REFUSE = (
    "the copy at the source has answers this machine doesn't; "
    "the audit copy was saved — tell the coordinator"
)


class SyncError(Exception):
    """A pull or push could not finish. The message is safe to show."""


@dataclass(frozen=True)
class Source:
    mode: str  # "folder" | "ssh"
    location: str  # folder: a path; ssh: host:path


def _as_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return value


def _ssh_failed(proc: subprocess.CompletedProcess) -> SyncError:
    tail = _as_text(proc.stderr).strip()[-500:]
    return SyncError(f"ssh failed (exit {proc.returncode}): {tail}")


def _missing(proc: subprocess.CompletedProcess) -> bool:
    if proc.returncode in (0, 255):
        return False
    return "No such file" in _as_text(proc.stderr)


def _run(args: list[str]) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            args,
            check=False,
            capture_output=True,
            timeout=600,
            text=True,
        )
    except FileNotFoundError:
        raise SyncError("ssh is not installed on this computer") from None


def _split_ssh(location: str) -> tuple[str, str]:
    """``host:path``. A leading ``~/`` is dropped: remote paths are quoted, so ``~`` would not expand,
    and ssh and scp already start in the remote home."""
    if ":" not in location:
        raise SyncError(f"SSH location must be host:path, got {location!r}")
    host, path = location.split(":", 1)
    if path in ("~", "~/"):
        path = "."
    elif path.startswith("~/"):
        path = path[2:]
    return host, path


def _ssh(host: str, remote_cmd: str) -> subprocess.CompletedProcess:
    return _run(["ssh", "-o", "BatchMode=yes", host, remote_cmd])


def _require_ok(proc: subprocess.CompletedProcess) -> None:
    if proc.returncode != 0:
        raise _ssh_failed(proc)


def _reviewer_dir(name: str, reviewer_id: str) -> bool:
    return name.startswith(f"reviewer-{reviewer_id}-")


def _for_judge(text: str, reviewer_id: str) -> bool:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return False
    if not isinstance(data, dict):
        return False
    return data.get("schema") == _ADJ_SCHEMA and data.get("judge") == reviewer_id


def _entry_names(source: Source) -> list[str]:
    if source.mode == "folder":
        return [child.name for child in Path(source.location).iterdir()]
    if source.mode != "ssh":
        raise SyncError(f"unknown sync mode {source.mode!r}")
    host, root = _split_ssh(source.location)
    proc = _ssh(host, f"ls -1 {shlex.quote(root)}")
    _require_ok(proc)
    return [line for line in _as_text(proc.stdout).splitlines() if line]


def _project_text(source: Source, name: str) -> str | None:
    if source.mode == "folder":
        path = Path(source.location) / name / "project.json"
        if not path.is_file():
            return None
        return path.read_text(encoding="utf-8")
    host, root = _split_ssh(source.location)
    remote = str(Path(root) / name / "project.json")
    proc = _ssh(host, f"cat {shlex.quote(remote)}")
    if proc.returncode == 0:
        return _as_text(proc.stdout)
    if _missing(proc):
        return None
    raise _ssh_failed(proc)


def list_projects(source: Source, reviewer_id: str) -> list[str]:
    """Project folder names at `source` that belong to `reviewer_id`, sorted."""
    chosen: list[str] = []
    root = Path(source.location) if source.mode == "folder" else None
    for name in _entry_names(source):
        if _reviewer_dir(name, reviewer_id):
            if root is not None and not (root / name).is_dir():
                continue
            chosen.append(name)
            continue
        text = _project_text(source, name)
        if text is not None and _for_judge(text, reviewer_id):
            chosen.append(name)
    return sorted(chosen)


def _differs(src: Path, dst: Path) -> bool:
    src_stat, dst_stat = src.stat(), dst.stat()
    return (
        src_stat.st_size != dst_stat.st_size
        or src_stat.st_mtime_ns != dst_stat.st_mtime_ns
    )


def _merge(src: Path, dst: Path, *, always: bool) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for path in src.rglob("*"):
        target = dst / path.relative_to(src)
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        if not path.is_file():
            continue
        if target.is_file() and path.name in ANSWERS_FILES:
            continue
        if target.is_file() and not always and not _differs(path, target):
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def _write_sync(local: Path, source: Source, name: str) -> None:
    payload = {"mode": source.mode, "location": source.location, "name": name}
    text = json.dumps(payload) + "\n"
    (local / ".sync.json").write_text(text, encoding="utf-8")


def pull(source: Source, name: str, local_root: Path) -> Path:
    """Copy `<source>/<name>/` into `local_root/name/` and write `.sync.json`."""
    local = Path(local_root) / name
    local.mkdir(parents=True, exist_ok=True)
    if source.mode == "folder":
        _merge(Path(source.location) / name, local, always=False)
    elif source.mode == "ssh":
        host, root = _split_ssh(source.location)
        remote_dir = str(Path(root) / name)
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            proc = _run(
                [
                    "scp",
                    "-o",
                    "BatchMode=yes",
                    "-r",
                    f"{host}:{shlex.quote(remote_dir)}",
                    str(parent),
                ]
            )
            _require_ok(proc)
            _merge(parent / name, local, always=True)
    else:
        raise SyncError(f"unknown sync mode {source.mode!r}")
    _write_sync(local, source, name)
    return local


def _is_prefix(remote: str, local: str) -> bool:
    remote_lines = remote.splitlines()
    local_lines = local.splitlines()
    return local_lines[: len(remote_lines)] == remote_lines


def _write_remote(source: Source, rel: Path, data: bytes) -> None:
    if source.mode == "folder":
        dest = Path(source.location) / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return
    if source.mode != "ssh":
        raise SyncError(f"unknown sync mode {source.mode!r}")
    host, root = _split_ssh(source.location)
    remote = str(Path(root) / rel)
    proc = _ssh(host, f"mkdir -p {shlex.quote(str(Path(remote).parent))}")
    _require_ok(proc)
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(tmp) / rel.name
        local.write_bytes(data)
        proc = _run(
            [
                "scp",
                "-o",
                "BatchMode=yes",
                str(local),
                f"{host}:{shlex.quote(remote)}",
            ]
        )
        _require_ok(proc)


def _read_remote(source: Source, rel: Path) -> str:
    """Remote file text. A missing file is empty."""
    if source.mode == "folder":
        path = Path(source.location) / rel
        if not path.is_file():
            return ""
        return path.read_text(encoding="utf-8")
    if source.mode != "ssh":
        raise SyncError(f"unknown sync mode {source.mode!r}")
    host, root = _split_ssh(source.location)
    proc = _ssh(host, f"cat {shlex.quote(str(Path(root) / rel))}")
    if proc.returncode == 0:
        return _as_text(proc.stdout)
    if _missing(proc):
        return ""
    raise _ssh_failed(proc)


def push(
    local_dir: Path, reviewer_id: str, now: datetime | None = None
) -> str:
    """Upload answers. Refuse when the source is not a line prefix of local."""
    local_dir = Path(local_dir)
    meta = json.loads((local_dir / ".sync.json").read_text(encoding="utf-8"))
    source = Source(meta["mode"], meta["location"])
    name = meta["name"]
    when = now if now is not None else datetime.now()
    stamp = when.strftime("%Y%m%dT%H%M%S")
    total = 0
    for fname in ANSWERS_FILES:
        src_file = local_dir / fname
        if not src_file.is_file():
            continue
        data = src_file.read_bytes()
        audit = Path("returns") / f"{reviewer_id}_{stamp}_{fname}"
        _write_remote(source, audit, data)
        remote_text = _read_remote(source, Path(name) / fname)
        local_text = data.decode("utf-8")
        if not _is_prefix(remote_text, local_text):
            raise SyncError(_REFUSE)
        _write_remote(source, Path(name) / fname, data)
        total += sum(1 for line in local_text.splitlines() if line.strip())
    return f"pushed {total} answers"
