import os
import shutil
import sys
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "review-sync"


def _run(mode, env_extra):
    env = {**os.environ, **env_extra}
    return subprocess.run([str(SCRIPT), mode], env=env, capture_output=True, text=True)


def _argv(mode, tmp_path):
    r = _run(mode, {"RSYNC_DRYRUN_ECHO": "1", "REVIEW_DIR": str(tmp_path / "local"),
                    "REVIEW_PYTHON": sys.executable, "PYTHONPATH": str(SCRIPT.parents[1])})
    assert r.returncode == 0, r.stderr
    return r.stdout.split()


def test_pull_argv(tmp_path):
    (tmp_path / "local").mkdir()
    a = _argv("pull", tmp_path)
    for want in ("--include=candidates.json", "--include=embeddings.npz", "--include=manifest.json",
                 "--include=shortlist.json", "--include=classes.yaml", "--include=grid.npz",
                 "--include=golden/**/thumbs/*.jpg", "--include=*/", "--exclude=_work/",
                 "--exclude=old_v*/", "--exclude=*", "deepthinker:proj/review/"):
        assert want in a, want
    assert "--include=/*/*/decisions.jsonl" not in a
    assert "--backup" in a and "--suffix=.prev" in a
    assert a.index("--exclude=_work/") < a.index("--include=*/")


def test_push_argv(tmp_path):
    (tmp_path / "local").mkdir()
    a = _argv("push", tmp_path)
    for want in ("--include=/*/*/decisions.jsonl", "--include=/*/*/summary.json",
                 "--include=/golden/*/shortlist_v*/classifications.json",
                 "--exclude=_work/", "--exclude=old_v*/"):
        assert want in a, want
    assert "--include=candidates.json" not in a
    assert a[-1] == "deepthinker:proj/review/"


@pytest.mark.skipif(shutil.which("rsync") is None, reason="rsync missing")
def test_real_rsync_roundtrip(tmp_path):
    remote, local = tmp_path / "remote", tmp_path / "local"
    files_pull = [
        "F1/candidates.json", "F1/embeddings.npz",
        "golden/turtle/v1/manifest.json", "golden/turtle/v1/embeddings.npz",
        "golden/turtle/v1/thumbs/a.jpg",
        "golden/turtle/shortlist_v1/shortlist.json", "golden/turtle/shortlist_v1/classes.yaml",
        "golden/turtle/shortlist_v1/grid.npz", "golden/turtle/shortlist_v1/thumbs/b.jpg",
    ]
    never = ["F1/_work/x.json", "F1/_work/embeddings.npz", "F1/old_v1/candidates.json",
             "F1/turtle/decisions.jsonl.bak", "F1/notes.txt", "F1/frame.jpg"]
    for rel in files_pull + never + ["F1/turtle/decisions.jsonl"]:
        p = remote / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
    env = {"REVIEW_HOST": "", "REVIEW_REMOTE": str(remote), "REVIEW_DIR": str(local)}
    r = _run("pull", env)
    assert r.returncode == 0, r.stderr
    got = {str(p.relative_to(local)) for p in local.rglob("*") if p.is_file()}
    assert got == set(files_pull)
    (remote / "F1/candidates.json").write_text("rebuilt")
    assert _run("pull", env).returncode == 0
    assert (local / "F1/candidates.json").read_text() == "rebuilt"
    assert (local / "F1/candidates.json.prev").read_text() == "x"
    (local / "F1/candidates.json.prev").unlink()
    (local / "F1/candidates.json").write_text("x")

    for rel, name in (("F1/turtle/decisions.jsonl", "d"), ("F1/turtle/summary.json", "s"),
                      ("golden/turtle/shortlist_v1/classifications.json", "c"),
                      ("F1/old_v1/turtle/decisions.jsonl", "old"), ("F1/_work/decisions.jsonl", "w")):
        p = local / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(name)
    (remote / "F1/turtle/decisions.jsonl").unlink()
    for rel in ("F1/classifications.json", "golden/turtle/v1/thumbs/classifications.json",
                "F1/turtle/classifications.json"):
        (local / rel).parent.mkdir(parents=True, exist_ok=True)
        (local / rel).write_text("nope")
    (local / "F1/candidates.json").write_text("CHANGED")
    (local / "F1/embeddings.npz").write_text("CHANGED")
    env["REVIEW_PYTHON"] = "true"  # fixture files are not real contract files; guard tested below
    r = _run("push", env)
    assert r.returncode == 0, r.stderr
    assert (remote / "F1/candidates.json").read_text() == "rebuilt"
    assert (remote / "F1/embeddings.npz").read_text() == "x"
    assert not (remote / "F1/classifications.json").exists()
    assert not (remote / "golden/turtle/v1/thumbs/classifications.json").exists()
    assert not (remote / "F1/turtle/classifications.json").exists()
    assert (remote / "F1/turtle/decisions.jsonl").read_text() == "d"
    assert (remote / "F1/turtle/summary.json").exists()
    assert (remote / "golden/turtle/shortlist_v1/classifications.json").exists()
    assert not (remote / "F1/old_v1/turtle").exists()
    assert not (remote / "F1/_work/decisions.jsonl").exists()


def test_empty_host_requires_absolute_remote(tmp_path):
    r = _run("pull", {"REVIEW_HOST": "", "REVIEW_REMOTE": "rel/path", "REVIEW_DIR": str(tmp_path)})
    assert r.returncode == 1 and "absolute" in r.stderr


def _flight(root, log_version):
    from symsorter.review.contract import (Candidate, Candidates, DecisionRow, append_decision,
                                            write_candidates)
    c = write_candidates(root / "F1" / "candidates.json", Candidates(
        "F1", "AU/X/F1", "runC", "/w.pth", 0.2, "dinov3:dinov2-base",
        (Candidate("a#0", "a", (1, 2, 3, 4), 0.9),)))
    append_decision(root / "F1" / "turtle" / "decisions.jsonl", DecisionRow(
        flight="F1", cls="turtle", candidates_version=log_version or c.version, golden_version="g",
        blend=0.5, grid=(4, 5), reviewer="n", time="2026-12-04T10:00:00", screen=1, key="T",
        shown=("a#0",), positive=("a#0",), unsure=(), seed_added=None))
    return c


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_stale_logs(tmp_path):
    from symsorter.review.syncguard import stale_logs
    _flight(tmp_path, None)
    assert stale_logs(tmp_path) == []
    (tmp_path / "F2" / "turtle").mkdir(parents=True)  # no candidates.json: ignored
    (tmp_path / "F2" / "turtle" / "decisions.jsonl").write_text("garbage")
    assert stale_logs(tmp_path) == []
    shutil.rmtree(tmp_path / "F1")
    _flight(tmp_path, "oldversion")
    assert stale_logs(tmp_path) == [tmp_path / "F1" / "turtle" / "decisions.jsonl"]


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_push_aborts_on_stale_log(tmp_path):
    local = tmp_path / "local"
    _flight(local, "oldversion")
    env = {"RSYNC_DRYRUN_ECHO": "1", "REVIEW_DIR": str(local), "REVIEW_PYTHON": sys.executable,
           "PYTHONPATH": str(SCRIPT.parents[1])}
    r = _run("push", env)
    assert r.returncode == 1  # the script's own exit code; the guard itself exits 3
    assert "aborted" in r.stderr and "decisions.jsonl" in r.stderr
    assert "rsync" not in r.stdout
    shutil.rmtree(local / "F1")
    _flight(local, None)
    r = _run("push", env)
    assert r.returncode == 0 and "rsync" in r.stdout


def test_push_check_failure_message(tmp_path):
    local = tmp_path / "local"
    local.mkdir()
    fake = tmp_path / "py3"
    fake.write_text("#!/bin/sh\nexit 4\n")
    fake.chmod(0o755)
    r = _run("push", {"RSYNC_DRYRUN_ECHO": "1", "REVIEW_DIR": str(local), "REVIEW_PYTHON": str(fake)})
    assert r.returncode == 1
    assert "push check failed" in r.stderr and "REVIEW_PYTHON" in r.stderr
    assert "do not match" not in r.stderr and "rsync" not in r.stdout


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_stale_logs_skips_work_and_old_versions(tmp_path):
    from symsorter.review.syncguard import stale_logs
    _flight(tmp_path, None)
    for d in ("_work", "old_v1"):
        (tmp_path / d / "turtle").mkdir(parents=True)
        (tmp_path / d / "turtle" / "decisions.jsonl").write_text("garbage")
        (tmp_path / d / "candidates.json").write_text("garbage")
    assert stale_logs(tmp_path) == []


@pytest.mark.skip(reason="v1, replaced in Task 5/6")
def test_syncguard_exit_codes(tmp_path):
    from symsorter.review.syncguard import main
    _flight(tmp_path, "oldversion")
    assert main([str(tmp_path)]) == 3
    shutil.rmtree(tmp_path / "F1")
    (tmp_path / "F1" / "turtle").mkdir(parents=True)
    (tmp_path / "F1" / "turtle" / "decisions.jsonl").write_text("garbage")
    (tmp_path / "F1" / "candidates.json").write_text("garbage")
    assert main([str(tmp_path)]) == 2


def test_push_check_failed_when_symsorter_not_importable(tmp_path):
    py = shutil.which("python3", path="/usr/bin:/bin")
    if py is None:
        pytest.skip("no system python3")
    probe = subprocess.run([py, "-I", "-c", "import symsorter"], capture_output=True, cwd=tmp_path)
    if probe.returncode == 0:
        pytest.skip("symsorter importable from system python3")
    wrapper = tmp_path / "py3"
    wrapper.write_text(f"#!/bin/sh\nexec {py} -I \"$@\"\n")
    wrapper.chmod(0o755)
    local = tmp_path / "local"
    local.mkdir()
    r = _run("push", {"RSYNC_DRYRUN_ECHO": "1", "REVIEW_DIR": str(local), "REVIEW_PYTHON": str(wrapper)})
    assert r.returncode == 1
    assert "No module named" in r.stderr
    assert "push check failed" in r.stderr and "do not match" not in r.stderr
