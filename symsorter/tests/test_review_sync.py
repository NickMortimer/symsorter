import json
import os
import shlex
import shutil
import sys
import subprocess
from datetime import datetime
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


# symsorter.review_sync — review-app pull/push (shared folder or ssh).
# The tests above cover scripts/review-sync and stay as they are.

RID = "R-7Q4K"
OTHER = "R-2M9D"
_REFUSE = (
    "the copy at the source has answers this machine doesn't; "
    "the audit copy was saved — tell the coordinator"
)
_BACKENDS = ["folder", "ssh"]


def _mod():
    import symsorter.review_sync as review_sync

    return review_sync


def _is_remote(spec):
    if ":" not in spec:
        return False
    host, _rest = spec.split(":", 1)
    return bool(host) and "/" not in host


def _remote_path(spec):
    _host, raw = spec.split(":", 1)
    if raw[:1] in {"'", '"'}:
        return shlex.split(raw)[0]
    return raw


def _fake_run(args):
    """Map ssh/scp argv onto the real filesystem (the test's temp source)."""
    if not isinstance(args, list):
        raise AssertionError(f"args must be a list, got {type(args).__name__}")
    if not args or args[0] not in {"ssh", "scp"}:
        raise AssertionError(f"unexpected command: {args}")
    if args[1:3] != ["-o", "BatchMode=yes"]:
        raise AssertionError(f"expected -o BatchMode=yes, got {args}")
    if args[0] == "ssh":
        return _fake_ssh(args)
    return _fake_scp(args)


def _fake_ssh(args):
    if len(args) != 5:
        raise AssertionError(f"unexpected ssh argv: {args}")
    parts = shlex.split(args[4])
    op = parts[0]
    if op == "ls":
        if parts[1:2] != ["-1"] or len(parts) != 3:
            raise AssertionError(f"unexpected ls: {args[4]}")
        path = Path(parts[2])
        if not path.is_dir():
            err = f"ls: cannot access '{path}': No such file or directory\n"
            return subprocess.CompletedProcess(args, 2, "", err)
        names = sorted(child.name for child in path.iterdir())
        stdout = ("\n".join(names) + "\n") if names else ""
        return subprocess.CompletedProcess(args, 0, stdout, "")
    if op == "cat":
        if len(parts) != 2:
            raise AssertionError(f"unexpected cat: {args[4]}")
        path = Path(parts[1])
        if not path.is_file():
            err = f"cat: {path}: No such file or directory\n"
            return subprocess.CompletedProcess(args, 1, "", err)
        text = path.read_text(encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, text, "")
    if op == "mkdir":
        if parts[1:2] != ["-p"] or len(parts) != 3:
            raise AssertionError(f"unexpected mkdir: {args[4]}")
        Path(parts[2]).mkdir(parents=True, exist_ok=True)
        return subprocess.CompletedProcess(args, 0, "", "")
    raise AssertionError(f"unexpected remote command: {args[4]}")


def _fake_scp(args):
    rest = args[3:]
    recursive = False
    if rest[:1] == ["-r"]:
        recursive = True
        rest = rest[1:]
    if len(rest) != 2:
        raise AssertionError(f"unexpected scp argv: {args}")
    src, dest = rest
    if _is_remote(src) and not _is_remote(dest):
        src_path = Path(_remote_path(src))
        dest_path = Path(dest)
        if not recursive:
            raise AssertionError(f"download should be recursive: {args}")
        if not dest_path.is_dir():
            err = f"scp: {dest_path}: No such file or directory\n"
            return subprocess.CompletedProcess(args, 1, "", err)
        shutil.copytree(src_path, dest_path / src_path.name)
        return subprocess.CompletedProcess(args, 0, "", "")
    if not _is_remote(src) and _is_remote(dest):
        dest_path = Path(_remote_path(dest))
        if not dest_path.parent.is_dir():
            err = f"scp: {dest_path.parent}: No such file or directory\n"
            return subprocess.CompletedProcess(args, 1, "", err)
        if recursive:
            shutil.copytree(src, dest_path)
        else:
            shutil.copy2(src, dest_path)
        return subprocess.CompletedProcess(args, 0, "", "")
    raise AssertionError(f"unexpected scp direction: {args}")


def _use(monkeypatch, backend, remote):
    review_sync = _mod()
    if backend == "folder":
        return review_sync, review_sync.Source("folder", str(remote))
    if backend == "ssh":
        monkeypatch.setattr(review_sync, "_run", _fake_run)
        return review_sync, review_sync.Source("ssh", f"testhost:{remote}")
    raise AssertionError(backend)


def _adj(folder, judge, schema="symsorter.adjudication_project/2"):
    folder.mkdir(parents=True)
    (folder / "project.json").write_text(
        json.dumps({"schema": schema, "judge": judge}) + "\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize("backend", _BACKENDS)
def test_list_projects_filters_by_id(tmp_path, monkeypatch, backend):
    remote = tmp_path / "remote"
    mine = remote / f"reviewer-{RID}-abcd1234"
    mine.mkdir(parents=True)
    (mine / "marker.txt").write_text("mine\n", encoding="utf-8")
    other = remote / f"reviewer-{OTHER}-abcd1234"
    other.mkdir(parents=True)
    (other / "marker.txt").write_text("other\n", encoding="utf-8")
    _adj(remote / "set-alpha", RID)
    _adj(remote / "set-beta", OTHER)
    _adj(remote / "set-old", RID, schema="symsorter.adjudication_project/1")
    (remote / "loose.txt").write_text("nope\n", encoding="utf-8")
    plain = remote / "plain-dir"
    plain.mkdir()
    (plain / "notes.txt").write_text("hi\n", encoding="utf-8")

    review_sync, source = _use(monkeypatch, backend, remote)
    assert review_sync.list_projects(source, RID) == [
        f"reviewer-{RID}-abcd1234",
        "set-alpha",
    ]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_pull_copies_and_writes_sync_json(tmp_path, monkeypatch, backend):
    remote = tmp_path / "remote"
    name = f"reviewer-{RID}-abcd1234"
    proj = remote / name
    proj.mkdir(parents=True)
    (proj / "project.json").write_text(
        '{"schema": "symsorter.dot_project/2"}\n', encoding="utf-8"
    )
    (proj / "review.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
    (proj / "frames").mkdir()
    (proj / "frames" / "note.txt").write_text("pixel\n", encoding="utf-8")
    review_sync, source = _use(monkeypatch, backend, remote)

    result = review_sync.pull(source, name, tmp_path / "local")

    assert result == tmp_path / "local" / name
    assert (result / "project.json").read_text(encoding="utf-8") == (
        '{"schema": "symsorter.dot_project/2"}\n'
    )
    assert (result / "review.jsonl").read_text(encoding="utf-8") == '{"a": 1}\n'
    assert (result / "frames" / "note.txt").read_text(encoding="utf-8") == "pixel\n"
    meta = json.loads((result / ".sync.json").read_text(encoding="utf-8"))
    assert meta == {"mode": source.mode, "location": source.location, "name": name}


@pytest.mark.parametrize("backend", _BACKENDS)
def test_pull_never_overwrites_answers(tmp_path, monkeypatch, backend):
    remote = tmp_path / "remote"
    name = f"reviewer-{RID}-abcd1234"
    proj = remote / name
    proj.mkdir(parents=True)
    (proj / "project.json").write_text("remote-project\n", encoding="utf-8")
    (proj / "other.txt").write_text("remote-other\n", encoding="utf-8")
    (proj / "review.jsonl").write_bytes(b'{"from": "remote"}\n')
    (proj / "adjudication.jsonl").write_bytes(b'{"adj": "remote"}\n')

    local = tmp_path / "local" / name
    local.mkdir(parents=True)
    (local / "project.json").write_text("local-project\n", encoding="utf-8")
    (local / "other.txt").write_text("local-other\n", encoding="utf-8")
    review = local / "review.jsonl"
    adj = local / "adjudication.jsonl"
    review.write_bytes(b'{"from": "local"}\n')
    adj.write_bytes(b'{"adj": "local"}\n')
    review_bytes, adj_bytes = review.read_bytes(), adj.read_bytes()
    review_mtime, adj_mtime = review.stat().st_mtime_ns, adj.stat().st_mtime_ns

    review_sync, source = _use(monkeypatch, backend, remote)
    review_sync.pull(source, name, tmp_path / "local")

    assert review.read_bytes() == review_bytes
    assert adj.read_bytes() == adj_bytes
    assert review.stat().st_mtime_ns == review_mtime
    assert adj.stat().st_mtime_ns == adj_mtime
    assert (local / "project.json").read_text(encoding="utf-8") == "remote-project\n"
    assert (local / "other.txt").read_text(encoding="utf-8") == "remote-other\n"


def _synced_pair(tmp_path, monkeypatch, backend, name=None):
    name = name or f"reviewer-{RID}-abcd1234"
    remote = tmp_path / "remote"
    (remote / name).mkdir(parents=True)
    (remote / name / "project.json").write_text("{}\n", encoding="utf-8")
    local = tmp_path / "local" / name
    local.mkdir(parents=True)
    review_sync, source = _use(monkeypatch, backend, remote)
    (local / ".sync.json").write_text(
        json.dumps(
            {"mode": source.mode, "location": source.location, "name": name}
        )
        + "\n",
        encoding="utf-8",
    )
    return review_sync, remote, local, name


@pytest.mark.parametrize("backend", _BACKENDS)
def test_push_audit_name_format(tmp_path, monkeypatch, backend):
    review_sync, remote, local, name = _synced_pair(tmp_path, monkeypatch, backend)
    (local / "review.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
    now = datetime(2026, 12, 6, 10, 15, 0)

    result = review_sync.push(local, RID, now=now)

    audit = remote / "returns" / f"{RID}_20261206T101500_review.jsonl"
    assert audit.is_file()
    assert audit.read_text(encoding="utf-8") == '{"a": 1}\n'
    assert (remote / name / "review.jsonl").read_text(encoding="utf-8") == '{"a": 1}\n'
    assert result == "pushed 1 answers"


@pytest.mark.parametrize("backend", _BACKENDS)
def test_push_replaces_when_prefix(tmp_path, monkeypatch, backend):
    review_sync, remote, local, name = _synced_pair(tmp_path, monkeypatch, backend)
    (remote / name / "review.jsonl").write_text('{"a": 1}\n', encoding="utf-8")
    (local / "review.jsonl").write_text('{"a": 1}\n{"a": 2}\n', encoding="utf-8")

    result = review_sync.push(local, RID, now=datetime(2026, 12, 6, 10, 15, 0))

    assert (remote / name / "review.jsonl").read_text(encoding="utf-8") == (
        '{"a": 1}\n{"a": 2}\n'
    )
    assert result == "pushed 2 answers"


@pytest.mark.parametrize("backend", _BACKENDS)
def test_push_refuses_non_prefix_keeps_audit(tmp_path, monkeypatch, backend):
    review_sync, remote, local, name = _synced_pair(tmp_path, monkeypatch, backend)
    remote_answers = remote / name / "review.jsonl"
    remote_answers.write_text('{"a": 1}\n{"a": 9}\n', encoding="utf-8")
    (local / "review.jsonl").write_text('{"a": 1}\n{"a": 2}\n', encoding="utf-8")
    before = remote_answers.read_bytes()

    with pytest.raises(review_sync.SyncError) as caught:
        review_sync.push(local, RID, now=datetime(2026, 12, 6, 10, 15, 0))

    assert str(caught.value) == _REFUSE
    assert remote_answers.read_bytes() == before
    audit = remote / "returns" / f"{RID}_20261206T101500_review.jsonl"
    assert audit.read_text(encoding="utf-8") == '{"a": 1}\n{"a": 2}\n'


def test_ssh_commands_use_batchmode_and_lists(monkeypatch):
    review_sync = _mod()
    calls = []

    def fake(args):
        calls.append(args)
        assert isinstance(args, list)
        assert "-o" in args
        assert "BatchMode=yes" in args
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(review_sync, "_run", fake)
    found = review_sync.list_projects(
        review_sync.Source("ssh", "host:/remote"), RID
    )
    assert found == []
    assert calls
    assert calls[0][0] == "ssh"
    assert "ls" in calls[0][-1] and "-1" in calls[0][-1]


def test_ssh_failure_message(monkeypatch):
    review_sync = _mod()

    def fake(args):
        assert isinstance(args, list)
        return subprocess.CompletedProcess(args, 255, "", "Permission denied")

    monkeypatch.setattr(review_sync, "_run", fake)
    with pytest.raises(review_sync.SyncError) as caught:
        review_sync.list_projects(review_sync.Source("ssh", "host:/remote"), RID)
    message = str(caught.value)
    assert "Permission denied" in message
    assert "255" in message


def test_ssh_missing_binary(monkeypatch):
    review_sync = _mod()

    def missing(args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", args[0])

    monkeypatch.setattr(review_sync.subprocess, "run", missing)
    with pytest.raises(
        review_sync.SyncError, match="ssh is not installed on this computer"
    ):
        review_sync.list_projects(review_sync.Source("ssh", "host:/remote"), RID)


def test_split_ssh_drops_tilde_and_requires_colon():
    import pytest
    from symsorter import review_sync
    assert review_sync._split_ssh("deep:~/proj/x") == ("deep", "proj/x")
    assert review_sync._split_ssh("deep:proj/x") == ("deep", "proj/x")
    with pytest.raises(review_sync.SyncError):
        review_sync._split_ssh("no-colon")
