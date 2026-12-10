"""Flight lock and the append-only audit log. decisions.jsonl is only read."""
import json
import os
import re
import socket
import threading

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QMessageBox

from symsorter.review.contract import DecisionRow, append_decision
from symsorter.tests.test_review_window import flight, local
from symsorter.ui import review_window as rw

TIME = "2026-12-10T05:12:33Z"
TIME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _row(screen, labels, *, undo=None, single_rejects=(), carried=None, key=None):
    if key is None:
        key = "Z" if undo is not None else "Enter"
    return DecisionRow(
        flight="F1",
        candidates_version="cv",
        golden_versions={"turtle": "gv"},
        blend=0.5,
        grid=(4, 5),
        reviewer="nick",
        time="2026-12-04T10:00:00",
        screen=screen,
        key=key,
        active_ref="g1",
        active_range=None,
        shown=tuple(labels),
        labels=dict(labels),
        unsure=(),
        single_rejects=tuple(single_rejects),
        carried={} if carried is None else dict(carried),
        seeds_added={},
        zoom=None,
        undo=undo,
    )


def _commit(flight_dir, screen, labels, **kw):
    append_decision(flight_dir / "decisions.jsonl", _row(screen, labels, **kw))


def _undo(flight_dir, screen):
    append_decision(
        flight_dir / "decisions.jsonl", _row(screen, {}, key="Z", undo=screen)
    )


def _close_review(window):
    if window is not None:
        window.close()
        window.deleteLater()
    rw._OPEN.clear()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_audit_overrides_decision(tmp_path):
    from symsorter.review.audit import (
        AUDIT_SCHEMA,
        AuditRow,
        append_audit,
        current_labels,
        load_audit,
    )

    assert AUDIT_SCHEMA == "symsorter.audit/1"
    _commit(
        tmp_path,
        1,
        {"c0": "turtle", "c1": "waves"},
        single_rejects=("c9",),
        carried={"c8": "turtle"},
    )
    assert current_labels(tmp_path) == {"c0": "turtle", "c1": "waves"}
    append_audit(tmp_path, AuditRow("c0", "dugong", "nick", TIME))
    append_audit(tmp_path, AuditRow("c0", "deep", "ada", TIME, "grid"))
    append_audit(tmp_path, AuditRow("c3", "seagrass", "ada", TIME))
    assert current_labels(tmp_path) == {
        "c0": "deep",
        "c1": "waves",
        "c3": "seagrass",
    }
    rows, problems = load_audit(tmp_path)
    assert problems == []
    assert [(r.id, r.label, r.reviewer, r.how) for r in rows] == [
        ("c0", "dugong", "nick", "grid"),
        ("c0", "deep", "ada", "grid"),
        ("c3", "seagrass", "ada", "grid"),
    ]
    assert rows[0].time == TIME
    text = (tmp_path / "audit.jsonl").read_text(encoding="utf-8")
    assert text.count("\n") == 3
    assert [json.loads(line)["label"] for line in text.splitlines()] == [
        "dugong",
        "deep",
        "seagrass",
    ]


def test_audit_clear_label(tmp_path):
    from symsorter.review.audit import AuditRow, append_audit, current_labels

    _commit(tmp_path, 1, {"c0": "turtle", "c1": "waves"})
    append_audit(tmp_path, AuditRow("c0", None, "nick", TIME))
    assert current_labels(tmp_path) == {"c0": None, "c1": "waves"}
    assert "c2" not in current_labels(tmp_path)


def test_undo_removes_that_screens_labels(tmp_path):
    """An undo drops that screen; a later commit of the same number counts."""
    from symsorter.review.audit import current_labels

    _commit(tmp_path, 1, {"c0": "turtle", "c1": "waves"})
    _commit(tmp_path, 2, {"c2": "dugong"})
    _undo(tmp_path, 2)
    assert current_labels(tmp_path) == {"c0": "turtle", "c1": "waves"}
    _commit(tmp_path, 2, {"c2": "deep"})
    assert current_labels(tmp_path)["c2"] == "deep"
    _undo(tmp_path, 2)
    _undo(tmp_path, 1)
    assert current_labels(tmp_path) == {}
    _commit(tmp_path, 1, {"c0": "waves"})
    assert current_labels(tmp_path) == {"c0": "waves"}


def test_truncated_audit_line_skipped(tmp_path):
    from symsorter.review.audit import (
        AuditRow, append_audit, current_labels, load_audit,
    )

    assert load_audit(tmp_path) == ([], [])
    _commit(tmp_path, 1, {"c0": "turtle"})
    append_audit(tmp_path, AuditRow("c0", "waves", "nick", TIME))
    path = tmp_path / "audit.jsonl"
    with open(path, "a", encoding="utf-8") as handle:
        handle.write("not-json\n")
        handle.write('{"id": "cut", "label": "tur')
    rows, problems = load_audit(tmp_path)
    assert [r.id for r in rows] == ["c0"]
    assert len(problems) == 2
    assert problems[0].startswith(f"{path}:2:")
    assert "invalid JSON" in problems[0]
    assert problems[1].startswith(f"{path}:3:")
    assert current_labels(tmp_path) == {"c0": "waves"}
    append_audit(tmp_path, AuditRow("c1", "dugong", "ada", TIME))
    rows, problems = load_audit(tmp_path)
    assert [r.id for r in rows] == ["c0", "c1"]
    assert len(problems) == 2
    assert current_labels(tmp_path) == {"c0": "waves", "c1": "dugong"}


def test_append_audit_fsyncs(tmp_path, monkeypatch):
    from symsorter.review import audit as audit_mod
    from symsorter.review.audit import AuditRow, append_audit

    calls = []
    real = os.fsync

    def spy(fd):
        calls.append(fd)
        return real(fd)

    monkeypatch.setattr(audit_mod.os, "fsync", spy)
    append_audit(tmp_path, AuditRow("c0", "turtle", "nick", TIME))
    assert calls


def test_lock_refuses_second_open(tmp_path):
    from symsorter.review.flightlock import FlightLocked, acquire

    first = acquire(tmp_path, "nick", "review")
    with pytest.raises(FlightLocked) as caught:
        acquire(tmp_path, "ada", "grid")
    info = caught.value.info
    assert info["holder"] == "nick"
    assert info["screen"] == "review"
    assert info["host"] == socket.gethostname()
    assert info["pid"] == os.getpid()
    assert TIME_RE.fullmatch(info["since"])
    on_disk = json.loads((tmp_path / ".symsorter.lock").read_text(encoding="utf-8"))
    assert on_disk == info
    assert set(on_disk) == {"holder", "screen", "host", "pid", "since"}
    first.release()
    assert not (tmp_path / ".symsorter.lock").exists()
    second = acquire(tmp_path, "ada", "grid")
    try:
        assert json.loads((tmp_path / ".symsorter.lock").read_text())["holder"] == "ada"
    finally:
        second.release()


def test_concurrent_acquire_has_one_winner(tmp_path):
    from symsorter.review.flightlock import FlightLocked, acquire

    barrier = threading.Barrier(6)
    won = []
    lost = []

    def opener():
        barrier.wait()
        try:
            won.append(acquire(tmp_path, "nick", "review"))
        except FlightLocked as exc:
            lost.append(exc.info)

    threads = [threading.Thread(target=opener) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(won) == 1
    assert len(lost) == 5
    info = json.loads((tmp_path / ".symsorter.lock").read_text(encoding="utf-8"))
    assert info == won[0].info
    assert list(tmp_path.glob(".symsorter.lock.*.tmp")) == []
    won[0].release()


def test_stale_lock_can_be_broken(tmp_path, monkeypatch):
    from symsorter.review import flightlock as flightlock_mod
    from symsorter.review.flightlock import acquire, break_lock

    monkeypatch.setattr(flightlock_mod, "utc_now_z", lambda: TIME)
    stale = acquire(tmp_path, "nick", "review")
    old = break_lock(tmp_path)
    assert old["holder"] == "nick"
    assert old["screen"] == "review"
    assert old["since"] == TIME
    assert not (tmp_path / ".symsorter.lock").exists()
    fresh = acquire(tmp_path, "nick", "review")
    try:
        stale.release()
        kept = json.loads((tmp_path / ".symsorter.lock").read_text(encoding="utf-8"))
        assert kept["holder"] == "nick"
        assert kept["since"] == TIME
        assert kept == fresh.info
    finally:
        fresh.release()
    assert not (tmp_path / ".symsorter.lock").exists()
    assert break_lock(tmp_path) == {}


def test_review_window_takes_and_releases_lock(qapp, tmp_path, monkeypatch):
    fd, _gd = flight(tmp_path)
    monkeypatch.setattr(
        rw, "_settings_for", lambda parent, root: (local(tmp_path), False)
    )
    monkeypatch.setattr(
        rw, "_ask_break_lock", lambda *a, **k: pytest.fail("asked"), raising=False
    )
    monkeypatch.setattr(QMessageBox, "exec", lambda *a, **k: pytest.fail("modal"))
    window = rw.open_review_session_dialog(None, fd)
    try:
        assert window is not None
        info = json.loads((fd / ".symsorter.lock").read_text(encoding="utf-8"))
        assert info["holder"] == "nick"
        assert info["screen"] == "review"
        assert info["pid"] == os.getpid()
        assert info["host"] == socket.gethostname()
        assert TIME_RE.fullmatch(info["since"])
        window.close()
        assert not (fd / ".symsorter.lock").exists()
    finally:
        _close_review(window)


def test_review_window_cancel_keeps_lock(qapp, tmp_path, monkeypatch):
    from symsorter.review.flightlock import acquire

    fd, _gd = flight(tmp_path)
    held = acquire(fd, "Ada", "grid")
    monkeypatch.setattr(
        rw, "_settings_for", lambda parent, root: (local(tmp_path), False)
    )
    asked = []

    def refuse(parent, info):
        asked.append(dict(info))
        return False

    monkeypatch.setattr(rw, "_ask_break_lock", refuse, raising=False)
    monkeypatch.setattr(QMessageBox, "exec", lambda *a, **k: pytest.fail("modal"))
    window = rw.open_review_session_dialog(None, fd)
    try:
        assert window is None
        assert asked == [
            {
                "holder": "Ada",
                "screen": "grid",
                "host": socket.gethostname(),
                "pid": os.getpid(),
                "since": held.info["since"],
            }
        ]
        still = json.loads((fd / ".symsorter.lock").read_text(encoding="utf-8"))
        assert still["holder"] == "Ada"
        assert still["screen"] == "grid"
    finally:
        held.release()
        _close_review(window)


def test_review_window_break_lock_takes_over(qapp, tmp_path, monkeypatch):
    from symsorter.review.flightlock import acquire

    fd, _gd = flight(tmp_path)
    held = acquire(fd, "Ada", "grid")
    monkeypatch.setattr(
        rw, "_settings_for", lambda parent, root: (local(tmp_path), False)
    )
    monkeypatch.setattr(rw, "_ask_break_lock", lambda parent, info: True, raising=False)
    monkeypatch.setattr(QMessageBox, "exec", lambda *a, **k: pytest.fail("modal"))
    window = rw.open_review_session_dialog(None, fd)
    try:
        assert window is not None
        info = json.loads((fd / ".symsorter.lock").read_text(encoding="utf-8"))
        assert info["holder"] == "nick"
        assert info["screen"] == "review"
        assert info["holder"] != held.info["holder"]
        window.close()
        assert not (fd / ".symsorter.lock").exists()
    finally:
        held.release()
        _close_review(window)


def test_ask_break_lock_names_the_holder(qapp, monkeypatch):
    seen = {}

    def fake_exec(self):
        seen["text"] = self.text()
        seen["buttons"] = sorted(button.text() for button in self.buttons())
        return 0

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    assert (
        rw._ask_break_lock(
            None,
            {
                "screen": "grid",
                "holder": "Ada",
                "host": "laptop",
                "since": "2026-12-10T01:02:03Z",
            },
        )
        is False
    )
    assert seen["text"] == "Open in grid by Ada on laptop since 2026-12-10T01:02:03Z"
    assert seen["buttons"] == ["Break lock", "Cancel"]
