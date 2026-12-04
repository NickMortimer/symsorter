import os
import shutil
import sys
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "review-sync"


def _run(mode, env_extra, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("REVIEW_")}
    env = {"REVIEW_SYNC_CONF": "/nonexistent/review-sync.conf", **env, **env_extra}
    return subprocess.run([str(SCRIPT), mode, *args], env=env, capture_output=True, text=True)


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
    assert "--include=/*/decisions.jsonl" not in a
    assert "--backup" in a and "--suffix=.prev" in a
    assert a.index("--exclude=_work/") < a.index("--include=*/")


def test_push_argv(tmp_path):
    (tmp_path / "local").mkdir()
    a = _argv("push", tmp_path)
    for want in ("--include=/*/decisions.jsonl", "--include=/*/summary.json",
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
             "F1/decisions.jsonl.bak", "F1/notes.txt", "F1/frame.jpg"]
    for rel in files_pull + never + ["F1/decisions.jsonl"]:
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

    for rel, name in (("F1/decisions.jsonl", "d"), ("F1/summary.json", "s"),
                      ("golden/turtle/shortlist_v1/classifications.json", "c"),
                      ("F1/old_v1/decisions.jsonl", "old"), ("F1/_work/decisions.jsonl", "w")):
        p = local / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(name)
    (remote / "F1/decisions.jsonl").unlink()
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
    assert (remote / "F1/decisions.jsonl").read_text() == "d"
    assert (remote / "F1/summary.json").exists()
    assert (remote / "golden/turtle/shortlist_v1/classifications.json").exists()
    assert not (remote / "F1/old_v1/decisions.jsonl").exists()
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
    append_decision(root / "F1" / "decisions.jsonl", DecisionRow(
        flight="F1", candidates_version=log_version or c.version, golden_versions={"turtle": "v1"},
        blend=0.8, grid=(4, 5), reviewer="n", time="2026-12-04T10:00:00", screen=1, key="Enter",
        active_ref="g0", active_range=None, shown=("a#0",), labels={"a#0": "turtle"}, unsure=(),
        single_rejects=(), carried={}, seeds_added={"turtle": "a#0"}, zoom=None))
    return c


def test_stale_logs(tmp_path):
    from symsorter.review.syncguard import stale_logs
    _flight(tmp_path, None)
    assert stale_logs(tmp_path) == []
    (tmp_path / "F2").mkdir(parents=True)  # no candidates.json: ignored
    (tmp_path / "F2" / "decisions.jsonl").write_text("garbage")
    assert stale_logs(tmp_path) == []
    shutil.rmtree(tmp_path / "F1")
    _flight(tmp_path, "oldversion")
    assert stale_logs(tmp_path) == [tmp_path / "F1" / "decisions.jsonl"]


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


def test_stale_logs_skips_work_and_old_versions(tmp_path):
    from symsorter.review.syncguard import stale_logs
    _flight(tmp_path, None)
    for d in ("_work", "old_v1"):
        (tmp_path / d).mkdir(parents=True)
        (tmp_path / d / "decisions.jsonl").write_text("garbage")
        (tmp_path / d / "candidates.json").write_text("garbage")
    assert stale_logs(tmp_path) == []


def test_syncguard_exit_codes(tmp_path):
    from symsorter.review.syncguard import main
    _flight(tmp_path, "oldversion")
    assert main([str(tmp_path)]) == 3
    shutil.rmtree(tmp_path / "F1")
    (tmp_path / "F1").mkdir(parents=True)
    (tmp_path / "F1" / "decisions.jsonl").write_text("garbage")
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


def _dry(tmp_path, mode="push", *args, **env):
    base = {"RSYNC_DRYRUN_ECHO": "1", "REVIEW_PYTHON": sys.executable,
            "PYTHONPATH": str(SCRIPT.parents[1])}
    r = _run(mode, {**base, **env}, *args)
    assert r.returncode == 0, r.stderr
    return r.stdout.split(), r.stderr


def test_config_file_sets_host_and_env_wins(tmp_path):
    (tmp_path / "local").mkdir()
    conf = tmp_path / "rs.conf"
    conf.write_text(f"# laptop\nREVIEW_HOST=deep\nREVIEW_DIR={tmp_path / 'local'}\n")
    a, _ = _dry(tmp_path, REVIEW_SYNC_CONF=str(conf))
    assert a[-1] == "deep:proj/review/"
    a, _ = _dry(tmp_path, REVIEW_SYNC_CONF=str(conf), REVIEW_HOST="other")
    assert a[-1] == "other:proj/review/"


def test_config_command_writes_and_replaces(tmp_path):
    conf = tmp_path / "cfg" / "rs.conf"
    env = {"REVIEW_SYNC_CONF": str(conf)}
    assert _run("config", env, "REVIEW_HOST=deep").returncode == 0
    assert _run("config", env, "REVIEW_HOST=deep2", "REVIEW_PYTHON=/x/python").returncode == 0
    assert conf.read_text().splitlines() == ["REVIEW_HOST=deep2", "REVIEW_PYTHON=/x/python"]
    r = _run("config", env, "BOGUS=1")
    assert r.returncode == 2 and "unknown setting" in r.stderr


def test_folder_argument_sets_both_ends_and_says_so(tmp_path):
    hyb = tmp_path / "review_hybrid"
    hyb.mkdir()
    a, err = _dry(tmp_path, "push", str(hyb) + "/", REVIEW_HOST="deep")
    assert a[-2] == f"{hyb}/" and a[-1] == "deep:proj/review_hybrid/"
    assert f"push {hyb} -> deep:proj/review_hybrid" in err


def test_folder_argument_keeps_remote_given_in_env_not_in_config(tmp_path):
    hyb = tmp_path / "review_hybrid"
    hyb.mkdir()
    conf = tmp_path / "rs.conf"
    conf.write_text("REVIEW_REMOTE=proj/review\n")
    a, _ = _dry(tmp_path, "push", str(hyb), REVIEW_SYNC_CONF=str(conf))
    assert a[-1] == "deepthinker:proj/review_hybrid/"
    a, _ = _dry(tmp_path, "push", str(hyb), REVIEW_REMOTE="proj/elsewhere")
    assert a[-1] == "deepthinker:proj/elsewhere/"
