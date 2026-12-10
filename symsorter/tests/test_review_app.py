"""Start window, folder routing, and settings for the light review app."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QDialog, QMessageBox, QPushButton

import symsorter.review_app as review_app
from symsorter.review_app import SettingsDialog, StartWindow, route
from symsorter.review_sync import SyncError


def _ini_settings(path: Path):
    def factory(*_args, **_kwargs):
        return QSettings(str(path), QSettings.Format.IniFormat)

    return factory


def _project(folder: Path, schema: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "project.json").write_text(
        json.dumps({"schema": schema}) + "\n", encoding="utf-8"
    )
    return folder


def test_route_dots_adjudication_review(tmp_path):
    dots = _project(tmp_path / "dots", "symsorter.dot_project/2")
    adjudication = _project(tmp_path / "adj", "symsorter.adjudication_project/2")
    flight = tmp_path / "set" / "flight"
    (flight.parent / "golden").mkdir(parents=True)
    flight.mkdir()
    (flight / "candidates.json").write_text("{}", encoding="utf-8")
    assert route(dots) == "dots"
    assert route(adjudication) == "adjudication"
    assert route(flight) == "review"


def test_route_outline_refused(tmp_path):
    folder = _project(tmp_path / "slices", "marine_count.slice_project/1")
    with pytest.raises(
        ValueError, match="Outline slice projects need the full SymSorter"
    ):
        route(folder)


def test_v1_folder_refused_with_message(tmp_path):
    dots = _project(tmp_path / "old-dots", "symsorter.dot_project/1")
    adjudication = _project(tmp_path / "old-adj", "symsorter.adjudication_project/1")
    with pytest.raises(ValueError) as dots_err:
        route(dots)
    assert str(dots_err.value) == (
        "made by an older version; ask for a new folder — "
        "expected symsorter.dot_project/2"
    )
    with pytest.raises(ValueError) as adj_err:
        route(adjudication)
    assert str(adj_err.value) == (
        "made by an older version; ask for a new folder — "
        "expected symsorter.adjudication_project/2"
    )


def test_no_heavy_imports():
    root = Path(__file__).resolve().parents[2]
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    code = (
        "import sys, symsorter.review_app as a; "
        "from PySide6.QtWidgets import QApplication; "
        "app=QApplication([]); w=a.StartWindow(); "
        "bad={'torch','transformers','open_clip','sklearn','ultralytics',"
        "'symsorter.image_browser','symsorter.ui.slice_review',"
        "'symsorter.outline.backends'} & set(sys.modules); "
        "print(sorted(bad)); sys.exit(1 if bad else 0)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_settings_rejects_bad_id(qapp, tmp_path, monkeypatch):
    ini = tmp_path / "settings.ini"
    monkeypatch.setattr(review_app, "QSettings", _ini_settings(ini))
    warned = []
    monkeypatch.setattr(
        review_app.QMessageBox,
        "warning",
        lambda *args, **_kwargs: warned.append(args[2]),
    )
    dialog = SettingsDialog()
    dialog.id_edit.setText("nick")
    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert warned
    stored = QSettings(str(ini), QSettings.Format.IniFormat)
    assert not stored.value("reviewer_id")


def test_push_shows_sync_error(qapp, tmp_path, monkeypatch):
    root = tmp_path / "local"
    project = root / "reviewer-R-7Q4K-abcd1234"
    project.mkdir(parents=True)
    (project / ".sync.json").write_text("{}\n", encoding="utf-8")
    ini = tmp_path / "settings.ini"
    stored = QSettings(str(ini), QSettings.Format.IniFormat)
    stored.setValue("reviewer_id", "R-7Q4K")
    stored.setValue("local_root", str(root))
    stored.sync()
    monkeypatch.setattr(review_app, "QSettings", _ini_settings(ini))

    def boom(*_args, **_kwargs):
        raise SyncError(
            "the copy at the source has answers this machine doesn't; "
            "the audit copy was saved — tell the coordinator"
        )

    monkeypatch.setattr(review_app, "push", boom)
    shown = []
    monkeypatch.setattr(
        review_app.QMessageBox,
        "warning",
        lambda *args, **_kwargs: shown.append(args[2]),
    )
    window = StartWindow()
    push = next(
        button
        for button in window.findChildren(QPushButton)
        if button.text() == "Push\u2026"
    )
    push.click()
    assert shown
    assert "this machine doesn't" in shown[-1]
    assert "audit copy was saved" in shown[-1]


def test_start_window_shows_id(qapp, tmp_path, monkeypatch):
    ini = tmp_path / "settings.ini"
    monkeypatch.setattr(review_app, "QSettings", _ini_settings(ini))
    window = StartWindow()
    assert window.id_label.text() == "Set your reviewer id in Settings"
    stored = QSettings(str(ini), QSettings.Format.IniFormat)
    stored.setValue("reviewer_id", "R-7Q4K")
    stored.sync()
    again = StartWindow()
    assert again.id_label.text() == "You are R-7Q4K"


def test_module_run_selftest():
    import os
    import subprocess
    import sys
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    out = subprocess.run([sys.executable, "-m", "symsorter.review_app", "--selftest"],
                         capture_output=True, text=True, timeout=120, env=env)
    assert out.returncode == 0 and "ok" in out.stdout


def test_route_review_messages(tmp_path):
    flight = tmp_path / "set" / "flight"
    (flight.parent / "golden").mkdir(parents=True)
    flight.mkdir()
    with pytest.raises(ValueError, match="no candidates.json"):
        route(flight)
    lone = tmp_path / "lone"
    lone.mkdir()
    (lone / "candidates.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="golden"):
        route(lone)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="isn't a dot, adjudication or review-thumbs folder"):
        route(empty)
