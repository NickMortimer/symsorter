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

## Goals / non-goals

- Goals: one install per platform, ~200–250 MB, starts without importing torch, transformers, open_clip,
  sklearn, ultralytics or the main `ImageBrowser`.
- Non-goals: slice review / polygon editing, SAM, encoding, any CLI command, auto-update.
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
