"""SAM weights are found wherever the app was launched from, and the GUI never downloads them."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

import symsorter.outline.backends as backends
from symsorter.outline.backends import load_sam_model, resolve_sam_weights


def test_bare_name_found_in_search_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "weights"
    d.mkdir()
    (d / "sam_b.pt").write_bytes(b"x")
    assert resolve_sam_weights("sam_b.pt", [tmp_path / "nope", d]) == (d / "sam_b.pt").resolve()


def test_missing_returns_none_and_explicit_path_not_searched(tmp_path):
    (tmp_path / "sam_b.pt").write_bytes(b"x")
    assert resolve_sam_weights("sam_b.pt", [tmp_path / "empty"]) is None
    assert resolve_sam_weights(str(tmp_path / "sub" / "sam_b.pt"), [tmp_path]) is None
    assert resolve_sam_weights(str(tmp_path / "sam_b.pt"), []) == (tmp_path / "sam_b.pt").resolve()


def test_default_dirs_include_repo_checkout_and_env(tmp_path, monkeypatch):
    monkeypatch.setenv("SYMSORTER_WEIGHTS_DIR", str(tmp_path))
    dirs = backends.default_weight_dirs()
    assert Path(backends.__file__).resolve().parents[2] in dirs and tmp_path in dirs


def _fake_ultralytics(monkeypatch):
    seen = []
    mod = types.ModuleType("ultralytics")
    mod.SAM = lambda name: seen.append(name) or types.SimpleNamespace()
    monkeypatch.setitem(sys.modules, "ultralytics", mod)
    return seen


def test_load_uses_resolved_path(tmp_path, monkeypatch):
    seen = _fake_ultralytics(monkeypatch)
    (tmp_path / "sam_b.pt").write_bytes(b"x")
    monkeypatch.setattr(backends, "default_weight_dirs", lambda: [tmp_path])
    load_sam_model("sam_b.pt", allow_download=False)
    assert seen == [str((tmp_path / "sam_b.pt").resolve())]


def test_no_download_raises_with_where_it_looked(tmp_path, monkeypatch):
    seen = _fake_ultralytics(monkeypatch)
    monkeypatch.setattr(backends, "default_weight_dirs", lambda: [tmp_path])
    with pytest.raises(FileNotFoundError, match=r"sam_b\.pt.*not found") as e:
        load_sam_model("sam_b.pt", allow_download=False)
    assert str(tmp_path) in str(e.value) and seen == []


def test_download_allowed_passes_name_through(tmp_path, monkeypatch):
    seen = _fake_ultralytics(monkeypatch)
    monkeypatch.setattr(backends, "default_weight_dirs", lambda: [tmp_path])
    load_sam_model("sam_b.pt")
    assert seen == ["sam_b.pt"]
