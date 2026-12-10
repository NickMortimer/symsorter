# Two app builds: SymSorter (full) and SymSorter Review (min) — Implementation Plan

> **For agentic workers:** you are a Cursor agent working one task. Read `AGENTS.md`, this header, the Global
> Constraints, the Review Focus and the task. TDD where testable; commit with the task's message; do not push.

**Goal (Nick):** a build script for each of two apps: the **full** SymSorter (everything: image browser, CLIP/DINO
encode and sorting, outline slice review with SAM, review thumbs, blind tools) and **SymSorter min** (the existing
light SymSorter Review app). Mac and Windows.

**Architecture:** keep `packaging/symsorter_review.spec` as the min build; add `packaging/symsorter_full.spec` with
entry `packaging/full_app_entry.py` → `symsorter.gui.main()`. One script per platform takes the variant:
`scripts/build_mac.sh [min|full]`, `scripts/build_windows.ps1 [-Variant min|full]` (default `min`, so existing
instructions still work). The GitHub workflow builds both variants.

**Tech Stack:** PyInstaller; torch, torchvision, transformers, open-clip-torch, timm, scikit-learn, pandas,
ultralytics (SAM), PySide6, numpy, Pillow, scipy, PyYAML.

**Spec:** this header (small change; decisions recorded here and in `docs/superpowers/specs/2026-12-06-review-app-design.md`).

## Global Constraints

- Product names: full = `SymSorter` (`SymSorter.app`, bundle id `au.csiro.symsorter`); min = `SymSorter Review`
  (unchanged). Artifacts: `dist/SymSorter-<version>-<arch>.dmg` / `dist/SymSorter-<version>-win64.zip` (+ Inno
  installer if `iscc`), and the existing min names.
- Full build installs into a clean `build/venv-full` venv: `pip install --no-deps .` after installing the
  dependency list from `pyproject.toml` plus `ultralytics` and `pyinstaller`. On Linux and Windows install torch and
  torchvision from the CPU wheel index (`--index-url https://download.pytorch.org/whl/cpu`) so the bundle has no
  CUDA libraries; on macOS the default wheels (MPS) are used.
- Model weights are **not** bundled (CLIP/DINO download to the user's cache on first use; SAM weights as now).
  README says so.
- `symsorter.gui.main` gains `--selftest`: build `ImageBrowser` offscreen-capable, import
  `symsorter.clip_encode` and `symsorter.outline.backends` (no model download), print `ok`, exit 0.
- Spec must collect package data PyInstaller misses: `collect_data_files("open_clip")` (model configs and
  tokenizer vocab), `collect_data_files("timm")`, `collect_all("ultralytics")` (its cfg YAMLs),
  `collect_submodules("transformers.models")` only if the selftest proves it's needed. Excludes:
  `tkinter`, `matplotlib.tests`, `torch.utils.tensorboard`.
- Windows full build: console=False, one-folder. Mac: `BUNDLE` only on darwin. Keep `PySide6.QtNetwork` excluded
  only if the full app doesn't import it (check: `grep -rn QtNetwork symsorter`).
- Both variants: `packaging/write_build_info.py` writes the build info; the full GUI shows version + commit in its
  About/Help or window title (whichever exists; title suffix is fine).

## Review Focus

1. **Full bundle can't find open_clip model configs / tokenizer** → `--selftest` must import open_clip and call
   `open_clip.list_models()` (non-empty) so the smoke catches missing data. `scripts/build_linux_smoke.sh full`.
2. **Bundle accidentally ships CUDA** (Linux/Windows) → smoke script fails if any `libcudnn*` / `libcublas*` /
   `cudnn*.dll` is under `dist/SymSorter/`.
3. **Default variant changed** → `bash scripts/build_mac.sh` with no argument still builds min. Covered by
   `bash -n` plus a dry-run flag `--print-plan` that prints the variant, spec and venv path and exits.
4. **Unknown variant** → scripts exit 2 with `usage: build_mac.sh [min|full]`.
5. **Workflow** → matrix over `variant: [min, full]` × the three OS jobs; artifact names include the variant.

---

### Task 1: full spec, variant scripts, selftest, workflow

**Files:** Create `packaging/symsorter_full.spec`, `packaging/full_app_entry.py`; Modify `scripts/build_mac.sh`,
`scripts/build_windows.ps1`, `scripts/build_linux_smoke.sh` (variant arg), `symsorter/gui.py` (`--selftest`),
`.github/workflows/review-app.yml` (rename display name to "SymSorter apps"; matrix), `README.md` (section
"SymSorter apps: full and min"), `symsorter/tests/test_gui_selftest.py` (subprocess `python -m symsorter.gui
--selftest` offscreen → exit 0, `ok`).

- [ ] **Step 1:** write `test_gui_selftest.py`; run → FAIL.
- [ ] **Step 2:** add `--selftest` to `symsorter/gui.py`; test passes.
- [ ] **Step 3:** variant handling + `--print-plan` in the three scripts; `bash -n` both bash scripts;
  `bash scripts/build_mac.sh --print-plan` prints `variant min`; `bash scripts/build_mac.sh bogus` exits 2.
- [ ] **Step 4:** full spec + entry; run `bash scripts/build_linux_smoke.sh full` on deepthinker (CPU torch wheels;
  takes a while). It must print `ok` from the bundled binary's `--selftest`, and no CUDA libraries in the bundle.
  Report `du -sh dist/SymSorter`. Then `bash scripts/build_linux_smoke.sh min` still prints `ok`.
- [ ] **Step 5:** workflow matrix; YAML parses.
- [ ] **Step 6:** full test suite passes. **Commit** `feat(build): full SymSorter app build alongside the min review app (Mac/Windows/CI)`
