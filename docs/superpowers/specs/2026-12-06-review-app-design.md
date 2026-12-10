# SymSorter Review: a light installable app for reviewers (Mac and Windows)

**Why (Nick):** reviewers should install an app and review, with no Python, git or pip. Only the reviewing
tools; polygon (outline) editing stays in the full SymSorter for non-reviewers.

## What it is

One app, **SymSorter Review**, with a small start window:

- **Review thumbs…** → choose a flight folder → `open_review_session_dialog` (the review window).
- **Dots / adjudication…** → choose a folder → routed by `project.json` schema to `DotReviewDialog`
  (`symsorter.dot_project/…`) or `AdjudicationDialog` (adjudication schema). Any other folder (an outline slice
  project) → message: "Outline slice projects need the full SymSorter."
- Also opens a folder given on the command line (`SymSorter Review <folder>`), routed the same way.

## Pull and Push buttons (Nick: "a way to pull and push data needs to be a button")

Two buttons on the start window, **Pull** and **Push**, with two ways of reaching the data. Nick works over SSH
today; a shared folder is preferred for the future. One small sync module (`symsorter/review_sync.py`, no Qt) with
two backends behind the same three calls: `list_remote()`, `pull(name, local_dir)`, `push(local_dir)`.

- **Shared folder** (preferred): a folder path (a synced OneDrive/SharePoint folder or a network drive). Plain file
  copies.
- **SSH** (current): `host:path`, e.g. `deepthinker:proj/slices/lake_dot_v2`. Uses the system `scp`/`ssh`
  (built into macOS and Windows 10/11), so the reviewer's own keys and `~/.ssh/config` aliases work and the app
  stores no passwords or keys. A clear message if `ssh` is missing or the login fails.
- **Settings** (once, in a small dialog): mode and location, plus the local folder where projects live (default
  `~/SymSorter Review/`). Stored in the app's QSettings.
- **Pull:** lists the project folders at the location; pick one; copies it into the local folder. Never
  overwrites a local answers file (`review.jsonl`, `adjudication.jsonl`); other files are refreshed only if the
  size or time differs. Writes `.sync.json` in the local folder recording where it came from, so Push needs no
  questions. Then offers to open it.
- **Push:** for an opened or chosen local project, uploads the answers file to two places: an audit copy
  `returns/<judge-or-reviewer>_<YYYYmmddTHHMMSS>_<file>` (never overwritten) and the project's own answers file,
  replaced **only if** the remote copy is a line-for-line prefix of the local one (the files are append-only).
  Otherwise refuse with "the copy at the source has answers this machine doesn't; tell Nick", leaving the audit
  copy in place.
- Push and Pull show progress and a plain result line ("pushed 63 answers").
- Tests: both backends against a temp dir (SSH backend tested with an injected command runner, no real ssh);
  prefix rule; never-overwrite-local rule; audit name format.

## Permanent reviewer IDs (made in the backend)

Nick: each reviewer gets an ID from the central system, with a name attached, and keeps it. Made on deepthinker,
not in the app.

- **Registry:** `~/proj/slices/reviewers.jsonl` (path overridable with `--registry`), one line per person:
  `{"id": "R-7Q4K", "name": "...", "added": "<ISO time>"}`. IDs are `R-` + 4 characters from
  `23456789ABCDEFGHJKMNPQRSTUVWXYZ` (no 0/O/1/I/L), drawn with `secrets`, unique in the file, never reused or
  changed. A name change appends a line with the same id and the new name; the last line wins.
- **CLI:** `symsorter reviewer add "Name"` (prints the new id), `symsorter reviewer list`,
  `symsorter reviewer rename R-7Q4K "New Name"`.
- **Sets:** `symsorter blind-slices --reviewers R-7Q4K,R-2M9D` refuses ids not in the registry. Reviewer folders
  are named `reviewer-<id>-<review_uuid8>`; `project.json` and every answer row carry `reviewer_id` (the permanent
  id) alongside the existing `review_uuid` (this assignment). The old free-text `reviewer` field is removed (schemas bump:
  `symsorter.dot_project/2`, `symsorter.dot_review/2`; the adjudication project/rows likewise). Adjudication: `--judge` takes a registry id too; rows carry it as `judge`.
- **Names stay in the backend:** folders sent to reviewers carry only ids; the app shows "You are R-7Q4K" (no
  name lookup needed). The name is used only in Nick's reports on deepthinker.
- **App:** the reviewer types their id once in Settings. Pull lists only folders `reviewer-<their id>-*` (and
  adjudication folders whose `judge` is their id). Push names the audit copy with the id.
- **Analysis:** groups by `reviewer_id`, so a person can be followed across sets.
- No backwards compatibility (Nick: still in development). Old-schema folders are refused with a clear message;
  the LAKE folders are rebuilt with registry ids.

## Goals / non-goals

- Goals: one install per platform, ~200–250 MB, starts without importing torch, transformers, open_clip,
  sklearn, ultralytics or the main `ImageBrowser`.
- Non-goals: slice review / polygon editing, SAM, encoding, any CLI command, auto-update, an upload server.
- Anti-goal: the light app silently writing a different file format from the full app. It uses the same modules,
  so it can't.

## Approaches

1. **One light app with a start window (chosen).** One build, one install, one update.
2. Three separate apps: same size each (Qt + numpy dominate), three builds to keep in step.
3. Light app plus SAM: ~1.5–2 GB for one tool reviewers don't use.

## How (my calls)

- **Entry point:** `symsorter/review_app.py` (`main()`), plus project script `symsorter-review`. It imports only
  `symsorter.ui.review_window`, `symsorter.ui.dot_review`, `symsorter.ui.adjudication` (and what they import).
- **Runtime deps for the build:** PySide6, numpy, Pillow, scipy, PyYAML (only if the imports above need it;
  the builder checks). The package is installed with `--no-deps` into a clean build venv.
- **Guard test:** a subprocess imports `symsorter.review_app`, builds the start window offscreen, and asserts
  none of `torch, transformers, open_clip, sklearn, ultralytics, symsorter.image_browser` is in `sys.modules`.
- **Packaging:** PyInstaller with one shared spec `packaging/symsorter_review.spec` (excludes the heavy packages
  above explicitly; one-folder build, windowed).
  - `scripts/build_mac.sh` (run on a Mac): clean venv → build → `dist/SymSorter Review.app` → `.dmg` via
    `hdiutil`. Builds for the Mac it runs on (Apple silicon or Intel).
  - `scripts/build_windows.ps1` (run on Windows): clean venv → build → `dist\SymSorter Review\` → zip; plus an
    installer `packaging/symsorter_review.iss` built if Inno Setup's `iscc` is on PATH.
  - `.github/workflows/review-app.yml`: builds both on `workflow_dispatch` and on tags `review-v*`, uploads the
    dmg and zip/installer as run artifacts. Nothing is published as a release.
- **Unsigned:** first launch on Mac is right-click → Open; on Windows, "More info → Run anyway". Documented in
  README and the instructions artifact. Signing can be added later if CSIRO certificates exist.
- **Version:** the app shows the package version and the git commit it was built from (written into a
  `_build_info.py` at build time) so a reviewer's bug report names the build.

## Left to the builder

Icon (a plain placeholder is fine), exact PyInstaller hidden imports, Inno Setup details.

## Checks

Guard test and start-window routing tests run on deepthinker (offscreen). The Mac and Windows builds can't run
here: Nick (or the GitHub workflow) runs them; I can do a Linux PyInstaller build on deepthinker as a smoke test of
the spec.
