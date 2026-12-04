import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "review-sync"


def _run(mode, env_extra):
    env = {**os.environ, **env_extra}
    return subprocess.run([str(SCRIPT), mode], env=env, capture_output=True, text=True)


def _argv(mode, tmp_path):
    r = _run(mode, {"RSYNC_DRYRUN_ECHO": "1", "REVIEW_DIR": str(tmp_path / "local")})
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
    assert "--include=decisions.jsonl" not in a
    assert a.index("--exclude=_work/") < a.index("--include=*/")


def test_push_argv(tmp_path):
    (tmp_path / "local").mkdir()
    a = _argv("push", tmp_path)
    for want in ("--include=decisions.jsonl", "--include=summary.json",
                 "--include=classifications.json", "--exclude=_work/", "--exclude=old_v*/"):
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

    for rel, name in (("F1/turtle/decisions.jsonl", "d"), ("F1/turtle/summary.json", "s"),
                      ("golden/turtle/shortlist_v1/classifications.json", "c"),
                      ("F1/old_v1/turtle/decisions.jsonl", "old"), ("F1/_work/decisions.jsonl", "w")):
        p = local / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(name)
    (remote / "F1/turtle/decisions.jsonl").unlink()
    r = _run("push", env)
    assert r.returncode == 0, r.stderr
    assert (remote / "F1/turtle/decisions.jsonl").read_text() == "d"
    assert (remote / "F1/turtle/summary.json").exists()
    assert (remote / "golden/turtle/shortlist_v1/classifications.json").exists()
    assert not (remote / "F1/old_v1/turtle").exists()
    assert not (remote / "F1/_work/decisions.jsonl").exists()
