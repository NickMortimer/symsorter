"""One opener per flight. The lock file is ``<flight>/.symsorter.lock``."""
from __future__ import annotations

import errno
import json
import os
import socket
import threading
import time
from pathlib import Path

from symsorter.reviewer import utc_now_z

LOCK_NAME = ".symsorter.lock"


def lock_message(info: dict) -> str:
    return (
        f"Open in {info.get('screen', '?')} by {info.get('holder', '?')} "
        f"on {info.get('host', '?')} since {info.get('since', '?')}"
    )


class FlightLocked(Exception):
    def __init__(self, info: dict):
        self.info = dict(info)
        super().__init__(lock_message(self.info))


class Lock:
    """The lock acquired by this call. ``release`` removes it if it is still ours."""

    def __init__(self, path: Path, info: dict, dev: int, ino: int, mtime_ns: int):
        self.path = path
        self.info = info
        self._dev = dev
        self._ino = ino
        self._mtime_ns = mtime_ns

    def release(self) -> None:
        try:
            st = self.path.stat()
        except FileNotFoundError:
            return
        same = (
            st.st_dev == self._dev
            and st.st_ino == self._ino
            and st.st_mtime_ns == self._mtime_ns
        )
        if same:
            os.unlink(self.path)


def _read_lock(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    return data


def _write_temp(flight_dir: Path, payload: bytes) -> Path:
    name = f".symsorter.lock.{os.getpid()}.{threading.get_ident()}.{time.time_ns()}.tmp"
    tmp = flight_dir / name
    fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        os.write(fd, payload)
        os.fsync(fd)
    finally:
        os.close(fd)
    return tmp


def _publish_excl(tmp: Path, lock_path: Path) -> None:
    """Claim the name, then replace it. Only when ``os.link`` is unsupported.

    The lock name is empty until ``os.replace`` runs.
    """
    claimed = False
    try:
        claim = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        claimed = True
        os.close(claim)
        os.replace(tmp, lock_path)
        claimed = False
    except FileExistsError:
        raise FlightLocked(_read_lock(lock_path)) from None
    finally:
        if claimed:
            try:
                os.unlink(lock_path)
            except FileNotFoundError:
                pass


def _publish(tmp: Path, lock_path: Path) -> None:
    """Publish the finished temp file under the lock name.

    ``os.link`` is atomic: the name appears with the full record, or it fails
    with EEXIST because a lock is already there. A filesystem that rejects
    hard links falls back to ``_publish_excl``.
    """
    try:
        os.link(tmp, lock_path)
    except OSError as exc:
        if exc.errno == errno.EEXIST:
            raise FlightLocked(_read_lock(lock_path)) from None
        _publish_excl(tmp, lock_path)


def acquire(flight_dir: Path, holder: str, screen: str) -> Lock:
    """Create the lock, or raise ``FlightLocked`` with the current file's info.

    The body is written to a temp file in the flight folder and published with
    ``os.link``, so the lock name appears with the full record. If this
    filesystem rejects hard links, publication falls back to an exclusive
    create plus ``os.replace``.
    """
    flight_dir = Path(flight_dir)
    lock_path = flight_dir / LOCK_NAME
    if lock_path.exists():
        raise FlightLocked(_read_lock(lock_path))
    info = {
        "holder": holder,
        "screen": screen,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "since": utc_now_z(),
    }
    payload = (json.dumps(info) + "\n").encode("utf-8")
    tmp = _write_temp(flight_dir, payload)
    try:
        _publish(tmp, lock_path)
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
    st = lock_path.stat()
    return Lock(lock_path, info, st.st_dev, st.st_ino, st.st_mtime_ns)


def break_lock(flight_dir: Path) -> dict:
    """Remove the lock and return the info it held, or ``{}`` if there was none."""
    path = Path(flight_dir) / LOCK_NAME
    info = _read_lock(path) if path.exists() else {}
    try:
        path.unlink()
    except FileNotFoundError:
        return info
    return info
