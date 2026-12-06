# SymSorter Review app — Implementation Plan

> **For agentic workers:** you are a Cursor agent working one task. Read `AGENTS.md`, this header, the Global
> Constraints, the Review Focus and your task only. TDD; commit with the task's message; do not push.

**Goal:** a light installable app (Mac, Windows) for reviewers: start window, dot review / adjudication / review
thumbs, Pull and Push buttons (shared folder or SSH), permanent reviewer ids issued on deepthinker.

**Architecture:** backend registry + schema v2 in `symsorter/blind/`; a Qt-free sync module
`symsorter/review_sync.py`; a Qt start window `symsorter/review_app.py` that imports only the reviewing windows;
PyInstaller packaging under `packaging/` with per-platform build scripts and a GitHub workflow.

**Tech Stack:** Python 3.12, PySide6, numpy, Pillow, scipy, PyInstaller; system `ssh`/`scp`.

**Spec:** `docs/superpowers/specs/2026-12-06-review-app-design.md`.

## Global Constraints

- Reviewer id format: `R-` + 4 chars from `23456789ABCDEFGHJKMNPQRSTUVWXYZ`, drawn with `secrets.choice`, unique in
  the registry. Registry default `~/proj/slices/reviewers.jsonl`; lines `{"id", "name", "added"}`; last line per id wins.
- No backwards compatibility: schemas become `symsorter.dot_project/2`, `symsorter.dot_review/2`,
  `symsorter.adjudication_project/2`, `symsorter.adjudication/2`. Old schemas are refused with a message naming the
  expected schema. The free-text `reviewer` field is gone; `reviewer_id` replaces it. `judge` holds a registry id.
- Names never leave deepthinker: no name in any reviewer or judge folder, row, or app screen.
- The light app must not import `torch, transformers, open_clip, sklearn, ultralytics, symsorter.image_browser,
  symsorter.ui.slice_review, symsorter.outline.backends`.
- Answers files are append-only: `review.jsonl`, `adjudication.jsonl`. Pull never overwrites a local one.
- Pull/Push v1 handles dot-review and adjudication folders only. Review thumbs opens a local flight folder
  (its frames come from local survey roots); syncing it is a follow-up.
- SSH backend runs `ssh`/`scp` via `subprocess.run([...], check=False, capture_output=True, timeout=600)` with
  `-o BatchMode=yes` (no password prompts inside the app); never a shell string.

## Review Focus

1. **Push when the source has answers this machine doesn't** (the remote file is not a line prefix of local) →
   refuse to replace it, keep the audit copy, message says so. Task 2 `test_push_refuses_non_prefix_keeps_audit`.
2. **Pull into a folder that already has answers** → the local answers file is untouched byte for byte; other
   files refreshed. Task 2 `test_pull_never_overwrites_answers`.
3. **SSH login fails / `ssh` missing** → a `SyncError` with a plain message (exit code and stderr tail), no hang.
   Task 2 `test_ssh_failure_message`, `test_ssh_missing_binary`.
4. **An id not in the registry passed to `blind-slices` / `blind-adjudicate`** → refuse before writing anything.
   Task 1 `test_unknown_reviewer_id_refused`.
5. **Opening an old-schema (v1) folder in the app** → message naming the expected schema, no crash. Task 3
   `test_v1_folder_refused_with_message`.

---

### Task 1: reviewer registry, CLI, schema v2

**Files:**
- Create: `symsorter/blind/reviewers.py`; Test: `symsorter/tests/test_blind_reviewers.py`
- Modify: `symsorter/blind/dots.py`, `symsorter/blind/adjudication_files.py`, `symsorter/blind/pipeline.py`,
  `symsorter/blind/adjudicate.py`, `symsorter/cli.py` (new `reviewer` command group; `blind-slices --reviewers`,
  `blind-adjudicate --judge`, `blind-adjudicate-subset --judge` take ids, new `--registry PATH`),
  `symsorter/ui/dot_review.py` / `symsorter/ui/adjudication.py` (only where they write `reviewer`/`judge`),
  and the blind tests + `symsorter/tests/blind_fixtures.py`.

**Interfaces (Produces):**
- `reviewers.py`: `DEFAULT_REGISTRY = Path("~/proj/slices/reviewers.jsonl").expanduser()`;
  `load_registry(path) -> dict[str, str]` (id → current name); `add_reviewer(path, name) -> str`;
  `rename_reviewer(path, rid, name) -> None` (KeyError if unknown); `check_ids(path, ids: list[str]) -> None`
  (ValueError naming the unknown ids); `ID_RE = re.compile(r"^R-[2-9A-HJKMNP-Z]{4}$")`.
- `DotProject.reviewer_id: str`, `DotRow.reviewer_id: str` (field `reviewer` removed);
  `DotState.row(set_uuid, review_uuid, reviewer_id, seconds)`.
- Reviewer folders named `reviewer-<id>-<review_uuid[:8]>`.
- `AdjProject.judge` / `AdjRow.judge` hold a registry id (validated with `ID_RE` on load).
- CLI: `symsorter reviewer add NAME` prints the id; `symsorter reviewer list` prints `id<TAB>name` lines;
  `symsorter reviewer rename ID NAME`.

- [ ] **Step 1: Failing tests:** `test_add_issues_valid_unique_id` (100 adds → 100 distinct ids matching `ID_RE`);
  `test_rename_last_line_wins`; `test_rename_unknown_raises`; `test_unknown_reviewer_id_refused` (CLI
  `blind-slices` with an id not in a temp registry → non-zero exit, output dir not created);
  `test_folder_named_by_id`; `test_rows_carry_reviewer_id_no_name` (pipeline fixture: no registry name string in any
  file under the output); `test_v1_schema_refused` (dots and adjudication loaders); `test_judge_must_be_id`.
  Update the existing blind tests to v2 fixtures.
- [ ] **Step 2:** `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest symsorter/tests -q -k "blind"` → new tests FAIL.
- [ ] **Step 3: Implement** as in Interfaces. `symsorter/blind/analysis/truth.py` keeps working off `review_uuids`
  (check its tests still pass).
- [ ] **Step 4:** full suite passes (`QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q`).
- [ ] **Step 5: Commit** `feat(blind): permanent reviewer ids, registry CLI, schema v2`

### Task 2: sync module (no Qt)

**Files:** Create `symsorter/review_sync.py`; Test `symsorter/tests/test_review_sync.py`.

**Interfaces (Produces, used by Task 3):**
- `class SyncError(Exception)`.
- `ANSWERS_FILES = ("review.jsonl", "adjudication.jsonl")`.
- `@dataclass(frozen=True) class Source: mode: str  # "folder" | "ssh"; location: str` (`folder`: a path;
  `ssh`: `host:path`).
- `list_projects(source, reviewer_id) -> list[str]` — names of project folders at the source that belong to the id:
  `reviewer-<id>-*`, plus folders whose `project.json` has schema `symsorter.adjudication_project/2` and
  `judge == id`. Sorted.
- `pull(source, name, local_root: Path) -> Path` — copies `<source>/<name>/` into `local_root/name/`; files in
  `ANSWERS_FILES` are copied only if absent locally; other files copied when size or mtime differ (folder) or
  always (ssh, via `scp -r` into a temp dir then moved file by file under the same rule). Writes
  `local_root/name/.sync.json` `{"mode", "location", "name"}`. Returns the local folder.
- `push(local_dir: Path, reviewer_id: str, now: datetime | None = None) -> str` — reads `.sync.json`; for each
  answers file present: uploads an audit copy to `<source>/returns/<id>_<YYYYmmddTHHMMSS>_<file>`; then reads the
  remote answers file (missing = empty) and replaces it only if its lines are a prefix of the local lines.
  Returns a result line: `"pushed N answers"` or raises `SyncError("the copy at the source has answers this
  machine doesn't; the audit copy was saved — tell the coordinator")` after the audit copy is written.
- SSH: `_run(args: list[str]) -> subprocess.CompletedProcess` module-level, injectable in tests
  (`monkeypatch.setattr(review_sync, "_run", fake)`); listing via `ssh -o BatchMode=yes host ls -1 path`, reading a
  file via `ssh host cat path/file`, copying via `scp -o BatchMode=yes -r`. Paths quoted with `shlex.quote` on the
  remote side. `FileNotFoundError` from `subprocess` → `SyncError("ssh is not installed on this computer")`.

- [ ] **Step 1: Failing tests** (folder backend on `tmp_path`; ssh backend with a fake `_run` that maps commands
  onto a temp dir): `test_list_projects_filters_by_id`; `test_pull_copies_and_writes_sync_json`;
  `test_pull_never_overwrites_answers`; `test_push_audit_name_format` (fixed `now` →
  `returns/R-7Q4K_20261206T101500_review.jsonl`); `test_push_replaces_when_prefix`;
  `test_push_refuses_non_prefix_keeps_audit`; `test_ssh_commands_use_batchmode_and_lists` (args are lists,
  contain `-o`, `BatchMode=yes`); `test_ssh_failure_message` (fake returns code 255, stderr "Permission denied" →
  SyncError containing "Permission denied"); `test_ssh_missing_binary`.
- [ ] **Step 2:** `.venv/bin/python -m pytest symsorter/tests/test_review_sync.py -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4:** full suite passes.
- [ ] **Step 5: Commit** `feat(review-app): Qt-free pull/push sync (shared folder or ssh)`

### Task 3: start window and settings (after Tasks 1 and 2 are merged)

**Files:** Create `symsorter/review_app.py`; Modify `pyproject.toml` (`symsorter-review = "symsorter.review_app:main"`);
Test `symsorter/tests/test_review_app.py`.

**Interfaces:**
- Consumes: Task 1 schemas, Task 2 `Source, list_projects, pull, push, SyncError`.
- `route(folder: Path) -> str` — `"dots"` (`symsorter.dot_project/2`), `"adjudication"`
  (`symsorter.adjudication_project/2`), `"review"` (a flight folder: `open_review_session_dialog` accepts it — a
  folder with no `project.json` whose parent has `golden/`); raises `ValueError` with a message for an outline
  slice project ("Outline slice projects need the full SymSorter") or any v1 schema ("made by an older version;
  ask for a new folder — expected <schema>").
- `class StartWindow(QMainWindow)`: buttons **Review thumbs…**, **Dots / adjudication…**, **Pull…**, **Push…**,
  **Settings…**; a line "You are <id>" (or "Set your reviewer id in Settings"); version line from
  `symsorter._build_info` (`VERSION`, `COMMIT`; falls back to package version and "dev" when the module is absent).
- Settings dialog (QSettings org `symsorter`, app `review`): reviewer id (validated with `ID_RE`), mode
  (Shared folder / SSH), location, local root (default `~/SymSorter Review`).
- Pull: list from `list_projects` in a QListWidget dialog, pull the chosen one with a busy cursor, then offer to
  open it. Push: choose among local project folders under the local root that have `.sync.json`; show the result
  line or the `SyncError` text.
- `main(argv=None)`: QApplication; a folder argument opens it via `route`; otherwise shows the start window.

- [ ] **Step 1: Failing tests:** `test_route_dots_adjudication_review`; `test_route_outline_refused`;
  `test_v1_folder_refused_with_message`; `test_no_heavy_imports` (subprocess:
  `QT_QPA_PLATFORM=offscreen python -c "import sys, symsorter.review_app as a; from PySide6.QtWidgets import
  QApplication; app=QApplication([]); w=a.StartWindow(); bad={'torch','transformers','open_clip','sklearn',
  'ultralytics','symsorter.image_browser','symsorter.ui.slice_review','symsorter.outline.backends'} &
  set(sys.modules); print(sorted(bad)); sys.exit(1 if bad else 0)"` exits 0); `test_settings_rejects_bad_id`;
  `test_push_shows_sync_error` (monkeypatch `review_app.push` to raise; message box text captured);
  `test_start_window_shows_id`.
- [ ] **Step 2:** `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest symsorter/tests/test_review_app.py -q` → FAIL.
- [ ] **Step 3: Implement.** If `test_no_heavy_imports` fails because a reviewing window imports a heavy module at
  module level, move that import inside the function that uses it (no behaviour change) and note it in the report.
- [ ] **Step 4:** full suite passes.
- [ ] **Step 5: Commit** `feat(review-app): start window, settings, pull/push buttons`

### Task 4: packaging and build scripts

**Files:** Create `packaging/symsorter_review.spec`, `packaging/review_app_entry.py` (calls
`symsorter.review_app.main()`), `packaging/write_build_info.py`, `packaging/symsorter_review.iss`,
`scripts/build_mac.sh`, `scripts/build_windows.ps1`, `scripts/build_linux_smoke.sh`,
`.github/workflows/review-app.yml`; Modify `README.md` (section "SymSorter Review app"), `.gitignore`
(`symsorter/_build_info.py`, `build/`, `dist/`).

**Interfaces:**
- Consumes: `symsorter.review_app:main` (Task 3; until it is merged, the spec only needs the module path).
- `write_build_info.py` writes `symsorter/_build_info.py` with `VERSION` (from `pyproject.toml`) and `COMMIT`
  (`git rev-parse --short HEAD`, or `"unknown"`).
- Spec: one-folder, windowed, name `SymSorter Review`, `excludes=["torch", "torchvision", "transformers",
  "open_clip", "timm", "sklearn", "pandas", "ultralytics", "matplotlib", "tkinter"]`, Mac `BUNDLE` with
  `bundle_identifier="au.csiro.symsorter.review"`.
- Build scripts: create a clean venv in `build/venv`; `pip install PySide6 numpy Pillow scipy PyYAML pyinstaller`;
  `pip install --no-deps .`; run `write_build_info.py`; `pyinstaller packaging/symsorter_review.spec`.
  Mac: then `hdiutil create -volname "SymSorter Review" -srcfolder "dist/SymSorter Review.app" -ov -format UDZO
  "dist/SymSorter-Review-<version>-<arch>.dmg"`. Windows: zip `dist\SymSorter Review\` to
  `dist\SymSorter-Review-<version>-win64.zip`; if `iscc` is on PATH, build the installer from the `.iss`.
  Linux smoke: same build, then run the bundled binary with `QT_QPA_PLATFORM=offscreen` and `--selftest`
  (Task 3's `main` must accept `--selftest`: create the start window, print `ok`, exit 0 — add it here if Task 3
  has not).
- Workflow: `on: workflow_dispatch` and `push: tags: ["review-v*"]`; jobs `macos-14` (Apple silicon),
  `macos-13` (Intel), `windows-latest`; Python 3.12; run the matching script; `actions/upload-artifact@v4` the
  dmg / zip / installer. No release publishing.
- README: how to build on each platform, the first-launch steps for unsigned apps (Mac: right-click → Open;
  Windows: More info → Run anyway), and that it covers dot review, adjudication and review thumbs only.

- [ ] **Step 1:** `scripts/build_linux_smoke.sh` written first; run it on deepthinker → fails while the spec is missing.
- [ ] **Step 2:** write the spec, entry, build info and the three platform scripts.
- [ ] **Step 3:** run `scripts/build_linux_smoke.sh` → prints `ok`; report the size of `dist/SymSorter Review/`
  (`du -sh`) and confirm no `torch` directory is in it.
- [ ] **Step 4:** `bash -n scripts/build_mac.sh`; YAML parses (`python -c "import yaml,sys;
  yaml.safe_load(open('.github/workflows/review-app.yml'))"`). The PowerShell script and the Mac/Windows builds
  can't run here: say so.
- [ ] **Step 5: Commit** `feat(review-app): PyInstaller packaging, Mac/Windows build scripts, CI workflow`
