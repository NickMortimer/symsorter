# SymSorter modes, Plan 1: shared labels, keys, class editor, and the outline data-loss fixes

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give every screen one source of key bindings and class numbers, let classes be created and edited in
the app, record who labelled what, give drone flights an audit log the grid can write, and fix the three
outline-viewer bugs that lose work.

**Architecture:** New Qt-free modules hold the rules (`symsorter/keymap.py`, `symsorter/items.py`,
`symsorter/review/audit.py`, `symsorter/review/flightlock.py`, additions to `symsorter/core/class_manager.py`);
widgets call them. The grid's menus read their shortcuts from the keymap. Later plans (scores and sightings in the
grid, goldens, drone review for thumb folders, shared zoom and pan) build on these interfaces.

**Tech Stack:** Python 3, PySide6, PyYAML, numpy, Pillow, typer (CLI), pytest with `QT_QPA_PLATFORM=offscreen`.

**Spec:** `docs/superpowers/specs/2026-12-10-modes-labels-goldens-design.md` (approved by Nick, 10 December 2026).
This plan covers spec Part 1 and Part 5.1, except two Part 1 items that need the screens of later plans: the grid's
seen/unseen marking for flights (Plan 2, with scores and sightings) and `golden/classes.yaml` for drone review
brushes (Plan 4). Parts 2, 3, 4 and 5.2–5.4 get their own plans.

## Global Constraints

- Tests use **synthetic data only**: generated images, embeddings, poses and labels in `tmp_path`. No test,
  fixture or code path in this plan reads `~/proj`, `/mnt` or any survey data.
- Qt tests run headless: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest ...`.
- Existing files must still load: `classifications.json` without the new fields, `classes.yaml` with letter
  `keystroke` values, `decisions.jsonl` v2 rows. `decisions.jsonl` and its schema are **not changed**.
- Classes are identified by **name** in every store; a rename adds `aliases: [old name]` in `classes.yaml`; readers
  map an alias to the current name; nothing rewrites logs or goldens.
- Number keys `1`–`9` are the classes in `classes.yaml` order. A class's own `keystroke` is kept as an extra key
  only if it is free in that screen's keymap; a clashing one is ignored with a warning naming the clash, and the
  file still loads (Nick, 10 December).
- Grid edits on a flight go to `<flight>/audit.jsonl`, schema `symsorter.audit/1`, append-only.
- `items.json` schema `symsorter.items/1`. Post a board NOTE (format in the repo `CLAUDE.md`) when this plan's
  branch is pushed, since marine_objects will write it.
- Implementers do not dispatch subagents, push, or merge. Commit on the task branch only.

## Review Focus

1. A `classes.yaml` with ten or more classes: the tenth and later get no number key, keep a free own key, and are
   still in the Classes menu. (Task 2 test `test_tenth_class_has_no_number`.)
2. Two classes in one file with the same letter `keystroke`: neither letter is bound, both warned, the file loads.
   (Task 2 test `test_duplicate_own_keys_both_dropped`.)
3. An `audit.jsonl` with a truncated last line (laptop lost power mid-write): earlier rows still load, the bad
   line is reported, not raised. (Task 6 test `test_truncated_audit_line_skipped`.)
4. A stale lock left by a crashed session: opening reports who holds it and since when, and offers to break it
   rather than blocking forever. (Task 6 test `test_stale_lock_can_be_broken`.)
5. Renaming a class to a name an alias already uses, or to another class's name: refused. (Task 2 test
   `test_rename_to_existing_name_refused`.)

---

### Task 1: Shared keymap module, and the grid reads it

**Files:**
- Create: `symsorter/keymap.py`
- Modify: `symsorter/ui/menus.py` (every `setShortcut(QKeySequence('...'))` for the grid)
- Test: `symsorter/tests/test_keymap.py`

**Interfaces:**
- Produces:
  - `Binding = NamedTuple("Binding", [("action", str), ("keys", tuple[str, ...]), ("help", str)])`
  - `SCREENS: dict[str, tuple[Binding, ...]]` with keys `"grid"`, `"outline"`, `"slice"`, `"review"`, `"dot"`,
    `"dropcam"`. Each screen's bindings are copied from what the screen binds **today** (grid: `menus.py`;
    outline: `OutlineViewerDialog._bind_shortcut` calls in `symsorter/ui/outline_dialog.py`; slice, review, dot,
    dropcam: their `keyPressEvent`/shortcut code and README key lists). Number keys `1`–`9` are **not** in any
    screen's tuple; they belong to classes.
  - `keys_for(screen: str, action: str) -> tuple[str, ...]` (KeyError on unknown).
  - `reserved(screen: str) -> set[str]`: every key in the screen, normalised with
    `QKeySequence(k).toString(QKeySequence.PortableText)`.
  - `duplicates(screen: str) -> dict[str, list[str]]`: normalised key -> actions, only where two or more.
  - `help_text(screen: str) -> str`: one line per binding, `"<keys joined by ' / '> — <help>"`.
  - `CLASS_NUMBER_KEYS = tuple("123456789")`.

- [ ] **Step 1: Write the failing tests**

```python
from symsorter import keymap

def test_no_duplicate_bindings_on_any_screen():
    for screen in keymap.SCREENS:
        assert keymap.duplicates(screen) == {}, screen

def test_numbers_are_never_tool_keys():
    for screen in keymap.SCREENS:
        assert not (keymap.reserved(screen) & set(keymap.CLASS_NUMBER_KEYS)), screen

def test_grid_keys_match_todays_menu():
    assert keymap.keys_for("grid", "reset_order") == ("R",)
    assert keymap.keys_for("grid", "show_labels") == ("L",)
    assert keymap.keys_for("grid", "outline_overlays") == ("Shift+O",)
    assert keymap.keys_for("grid", "save") == ("Ctrl+S",)

def test_help_text_lists_every_action():
    text = keymap.help_text("grid")
    for b in keymap.SCREENS["grid"]:
        assert b.help in text
```

Plus `test_menus_use_keymap`: build the grid window headless, and for each action in `SCREENS["grid"]` find the
`QAction` by `objectName() == action` and assert its `shortcuts()` (PortableText) equal `keys_for("grid", action)`.

- [ ] **Step 2: Run and see them fail**

Run: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest symsorter/tests/test_keymap.py -v`
Expected: FAIL with `ModuleNotFoundError: symsorter.keymap`.

- [ ] **Step 3: Implement `symsorter/keymap.py`, then in `menus.py` set each grid action's `objectName` to its
keymap action name and its shortcuts from `keys_for("grid", ...)`.** Behaviour of the grid must not change: same
keys as today. If today's code has a duplicate within one screen, keep the binding the screen actually honours,
drop the other, and list it in the commit message.

- [ ] **Step 4: Run the new tests and the whole suite**

Run: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q symsorter/tests`
Expected: all pass (baseline 1001 passed, 1 skipped, plus the new tests).

- [ ] **Step 5: Commit** — `feat(keys): shared keymap module; grid menus read their shortcuts from it`

---

### Task 2: Class rules in ClassManager: number keys, own keys, aliases, save

**Files:**
- Modify: `symsorter/core/class_manager.py`
- Test: `symsorter/tests/test_class_manager_keys.py`

**Interfaces:**
- Consumes: `keymap.reserved(screen)`, `keymap.CLASS_NUMBER_KEYS` (Task 1).
- Produces (on `ClassManager`):
  - `aliases: dict[int, list[str]]` (idx -> old names), loaded from each YAML entry's `aliases` list.
  - `bindings(screen: str) -> tuple[dict[int, tuple[str, ...]], list[str]]`: idx -> keys (number key first if
    idx < 9, then the class's own `keystroke` if allowed), and warnings. An own key is dropped, with a warning
    naming the clash, if it is in `keymap.reserved(screen)`, is a number key, or is used by another class's own
    key (then both are dropped).
  - `resolve(name: str) -> int | None`: index for a current name or an alias.
  - `add(name: str, keystroke: str = "", description: str = "", colour: str = "") -> int` (new `class_id` =
    max existing + 1).
  - `rename(idx: int, new_name: str) -> None`: appends the old name to `aliases[idx]`; raises `ValueError` if
    `new_name` equals any class's current name or alias.
  - `remove(idx: int) -> None`, `move(idx: int, new_idx: int) -> None`.
  - `save(path: Path) -> None`: writes YAML `classes:` entries with `name`, `class_id`, `keystroke` (if set),
    `description` (if set), `colour` (if set), `aliases` (if any). Round-trips through `load`.
  - `colours: dict[int, str]` loaded from `colour`.

- [ ] **Step 1: Write the failing tests**

```python
def test_numbers_follow_file_order(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "surface"}, {"name": "deep"}])
    keys, warnings = cm.bindings("grid")
    assert keys[0][0] == "1" and keys[1][0] == "2" and warnings == []

def test_clashing_own_key_ignored_with_warning(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "plastic", "keystroke": "p"}])   # P is a grid tool
    keys, warnings = cm.bindings("grid")
    assert keys[0] == ("1",)
    assert any("plastic" in w and "P" in w for w in warnings)

def test_free_own_key_kept_as_extra(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "kelp", "keystroke": "k"}])
    assert cm.bindings("grid")[0][0] == ("1", "K")

def test_tenth_class_has_no_number(tmp_path):
    cm = load_yaml(tmp_path, [{"name": f"c{i}"} for i in range(10)] )
    assert cm.bindings("grid")[0][9] == ()

def test_duplicate_own_keys_both_dropped(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "a", "keystroke": "k"}, {"name": "b", "keystroke": "k"}])
    keys, warnings = cm.bindings("grid")
    assert keys[0] == ("1",) and keys[1] == ("2",) and len(warnings) == 2

def test_rename_keeps_old_name_as_alias_and_round_trips(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "turtle_deep", "class_id": 7}])
    cm.rename(0, "deep")
    cm.save(tmp_path / "out.yaml")
    cm2 = ClassManager(); cm2.load(tmp_path / "out.yaml")
    assert cm2.classes == ["deep"] and cm2.resolve("turtle_deep") == 0 and cm2.class_ids[0] == 7

def test_rename_to_existing_name_refused(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "a", "aliases": ["old"]}, {"name": "b"}])
    with pytest.raises(ValueError): cm.rename(1, "a")
    with pytest.raises(ValueError): cm.rename(1, "old")

def test_old_files_still_load(tmp_path):   # letter keystrokes, no aliases, plain-text format
    ...
```

(`load_yaml` is a test helper that writes `{"classes": entries}` to `tmp_path/"classes.yaml"` and loads it.)

- [ ] **Step 2: Run and see them fail** — `... -m pytest symsorter/tests/test_class_manager_keys.py -v`.
- [ ] **Step 3: Implement** the interfaces above in `class_manager.py`. Key strings are compared after
`QKeySequence(k).toString(QKeySequence.PortableText)` normalisation (so `"p"` and `"P"` match).
- [ ] **Step 4: Run the file, then the whole suite** — all pass.
- [ ] **Step 5: Commit** — `feat(classes): number keys by order, own keys only when free, aliases, save`

---

### Task 3: Grid uses the class bindings, and reports ambiguous shortcuts

**Files:**
- Modify: `symsorter/ui/class_ui.py` (`update_classes_menu`), `symsorter/image_browser.py` (`load_class_file`,
  and where `classifications.json` categories are loaded in `symsorter/core/folder_flow.py`
  `load_classifications_json`)
- Test: `symsorter/tests/test_grid_class_keys.py`

**Interfaces:**
- Consumes: `ClassManager.bindings("grid")`, `ClassManager.resolve` (Task 2).
- Produces: the grid's class actions bound to `bindings("grid")` keys; each class action's
  `activatedAmbiguously` and every grid action's `activatedAmbiguously` show
  `"Key <key> is bound twice: <action names>"` in the status bar; load warnings from `bindings` are shown in the
  status bar and printed. Categories loaded from `classifications.json` with no class file are put into a
  `ClassManager` so they get the same number rules.

- [ ] **Step 1: Failing tests** (headless window, synthetic folder of 3 generated JPEGs + npz via
`save_folder_embeddings`):
  - `test_number_keys_assign_classes`: load a 2-class YAML; select an item; trigger the action bound to `"2"`;
    `image_categories[file]["class_name"] == "deep"`.
  - `test_clashing_class_key_warns_and_number_still_works`: class with `keystroke: p`; status bar text contains
    `"P"`; the `"1"` action assigns it; the `P` action is still the SAM point tool (`objectName == "prompt_point"`).
  - `test_categories_from_json_get_number_keys`: no class file, `classifications.json` with two categories →
    actions bound to `"1"` and `"2"`.
- [ ] **Step 2: Run, see them fail.**
- [ ] **Step 3: Implement.** The menu lists classes in file order, labelled `"<first key>: <name>"`.
- [ ] **Step 4: Run the file, then the whole suite.**
- [ ] **Step 5: Commit** — `feat(grid): classes on number keys; warn on clashing and ambiguous shortcuts`

---

### Task 4: Class editor dialog

**Files:**
- Create: `symsorter/ui/class_editor.py`
- Modify: `symsorter/ui/menus.py` (Classes menu: "Edit Classes…", keymap action `edit_classes`, no shortcut)
- Test: `symsorter/tests/test_class_editor.py`

**Interfaces:**
- Consumes: `ClassManager.add/rename/remove/move/save/bindings` (Task 2), `keymap.reserved` (Task 1).
- Produces: `ClassEditorDialog(manager: ClassManager, screen: str, in_use: Callable[[str], int], parent=None)`
  — a table (name, own key, colour, description), Add / Remove / Up / Down buttons, and Save. Save calls
  `manager.save(manager.class_file_path or <ask for path>)`; returns `QDialog.Accepted`.
  - Removing a class with `in_use(name) > 0` asks "Move its N items to another class, or clear them?" with the
    other classes listed; the choice is returned as `dialog.removals: dict[str, str | None]` (old name -> target
    name or `None` = clear). The caller applies them (grid: to `image_categories`; flights: audit rows, Plan 3+).
  - A key entry that clashes is refused inline with the clash named (same text as Task 2's warning).
  - After Save the grid reloads classes (`load_class_file`) and applies `removals`, marking unsaved changes.
- [ ] **Step 1: Failing tests** (drive the dialog headless, no `exec()`; call its slots and set cells directly):
  `test_add_and_save_round_trip`, `test_rename_adds_alias`, `test_clashing_key_refused` (`"p"` on `"grid"`),
  `test_remove_in_use_records_move_target`, `test_reorder_changes_number_keys`.
- [ ] **Step 2: Run, see them fail.**
- [ ] **Step 3: Implement.** Use `QMessageBox`/`QInputDialog` only through small methods the tests can monkeypatch.
- [ ] **Step 4: Run the file, then the whole suite.**
- [ ] **Step 5: Commit** — `feat(classes): class editor dialog (add, rename with alias, remove with move, reorder)`

---

### Task 5: Reviewer and per-item time in classifications.json

**Files:**
- Create: `symsorter/reviewer.py`
- Modify: `symsorter/core/folder_flow.py` (`build_coco_data` caller / `save_classifications_json`,
  `load_classifications_json`), wherever `image_categories[...]` is set when a class is assigned
- Test: `symsorter/tests/test_classifications_reviewer.py`

**Interfaces:**
- Produces:
  - `resolve_reviewer(folder: Path) -> tuple[str | None, str | None]`: `(reviewer_id, reviewer_name)` from the
    nearest `review.json` in `folder` or its parents up to 3 levels (keys `reviewer_id`, `reviewer_name`), else
    from `QSettings("SymSorter", "SymSorter")` keys `reviewer/id`, `reviewer/name`, else `(None, None)`.
  - Each `image_categories[file]` gains `"time"` (ISO 8601 UTC, set when the class is assigned or changed).
  - Saved COCO: top-level `"reviewer": {"id", "name"}` (when known) and each annotation gains `"time"` when known.
    Load accepts files without either.
- [ ] **Step 1: Failing tests:** `test_review_json_two_levels_up_is_used` (folder `reviewer-R-X-1/blind/images`
  with `review.json` in `reviewer-R-X-1`), `test_assign_records_time_and_save_writes_reviewer`,
  `test_old_classifications_load_unchanged` (a file with no `reviewer`/`time` loads and re-saves without errors).
- [ ] **Step 2–4:** run, implement, run file + suite.
- [ ] **Step 5: Commit** — `feat(labels): record reviewer and per-item time in classifications.json`

---

### Task 6: Flight lock and audit log

**Files:**
- Create: `symsorter/review/flightlock.py`, `symsorter/review/audit.py`
- Modify: `symsorter/ui/review_window.py` (take the lock when a flight opens, release on close)
- Test: `symsorter/tests/test_review_audit.py`

**Interfaces:**
- Produces:
  - `flightlock.acquire(flight_dir: Path, holder: str, screen: str) -> Lock` writes `<flight>/.symsorter.lock`
    (JSON: `holder`, `screen`, `host`, `pid`, `since`); raises `FlightLocked(info: dict)` if a lock exists.
    `Lock.release()`; `flightlock.break_lock(flight_dir) -> dict` removes it and returns the old info.
  - `AUDIT_SCHEMA = "symsorter.audit/1"`; `AuditRow(id: str, label: str | None, reviewer: str, time: str,
    how: str = "grid")`; `append_audit(flight_dir: Path, row: AuditRow) -> None` (one JSON line, flush + fsync);
    `load_audit(flight_dir: Path) -> tuple[list[AuditRow], list[str]]` (rows, problems: a bad line is skipped and
    described, never raised).
  - `current_labels(flight_dir: Path) -> dict[str, str | None]`: from `decisions.jsonl` via
    `contract.load_decisions` (each row's `labels`; a row with `undo` set removes the undone screen's labels),
    then overridden by the latest `audit.jsonl` row per id (`label: None` clears). Items in neither are absent.
  - Review window: on open, `FlightLocked` shows "Open in <screen> by <holder> on <host> since <since>" with
    "Break lock" and "Cancel"; on close, releases.
- [ ] **Step 1: Failing tests:** `test_audit_overrides_decision`, `test_audit_clear_label`,
  `test_truncated_audit_line_skipped`, `test_lock_refuses_second_open`, `test_stale_lock_can_be_broken`,
  `test_review_window_takes_and_releases_lock` (synthetic flight from the existing review-window test fixtures in
  `symsorter/tests/test_review_window.py`).
- [ ] **Step 2–4:** run, implement, run file + suite.
- [ ] **Step 5: Commit** — `feat(review): flight lock and append-only audit log for grid edits`

---

### Task 7: items.json, and exporting a flight's thumbs for the grid

**Files:**
- Create: `symsorter/items.py`, `symsorter/review/export_thumbs.py`
- Modify: `symsorter/cli.py` (command `review-export-thumbs`)
- Test: `symsorter/tests/test_items_export.py`

**Interfaces:**
- Produces:
  - `ITEMS_SCHEMA = "symsorter.items/1"`; `Item(file: str, id: str | None = None, survey: str | None = None,
    flight: str | None = None, frame_stem: str | None = None, box: tuple[float, float, float, float] | None = None,
    score: float | None = None, probs: dict[str, float] | None = None, group: str | None = None)`;
    `load_items(folder: Path) -> tuple[dict[str, Item], str | None, str]` (by file, encoder, score_kind with default
    `"detector"`); `write_items(folder: Path, items: list[Item], encoder: str | None, score_kind: str = "detector")`.
    Missing file → `({}, None, "detector")`. Unknown schema → `ContractError`.
  - `export_thumbs(flight_dir: Path, frame_path: Callable[[Candidate], Path | None]) -> int` writes
    `<flight>/thumbs/<candidate id>.jpg` (the context crop from `crops.crop_pair`), `<flight>/thumbs/items.json`
    (id, flight, frame_stem, box, score, group from `candidates.json`; `survey` from `Candidates.survey_id`), and
    `<flight>/thumbs/encoding_dinov3_000.npz` via `clip_encode.save_folder_embeddings` with the
    `contract.combined(tight, context)` rows from the flight's `embeddings.npz` (no re-encoding). Returns the
    count. Candidate ids containing `#` are written with `#` replaced by `~` in file names, and `items.json`
    keeps the real id.
  - CLI: `symsorter review-export-thumbs FLIGHT --survey-root ROOT [--survey-root ROOT ...]` uses
    `FrameResolver(roots, strict=True)` as the review session does.
- [ ] **Step 1: Failing tests:** `test_items_round_trip`, `test_missing_items_is_empty`,
  `test_export_writes_thumbs_items_and_grid_npz` (synthetic flight: 2 generated frames, 3 candidates, a fake
  embeddings.npz; assert 3 JPEGs, ids in items.json, npz filenames match the JPEGs, vectors equal `combined`).
- [ ] **Step 2–4:** run, implement, run file + suite.
- [ ] **Step 5: Commit** — `feat(items): items.json contract; review-export-thumbs for opening a flight in the grid`

---

### Task 8: Outline viewer data-loss fixes

**Files:**
- Modify: `symsorter/ui/outline_dialog.py` (`OutlineCanvas.mouseReleaseEvent` ~l.782, `set_mode` l.171,
  `OutlineViewerDialog` Backspace/Delete shortcuts ~l.1254, `_escape_or_close` l.1265, close button l.1205)
- Test: `symsorter/tests/test_outline_data_loss.py`

**Interfaces:**
- Produces: `OutlineCanvas.restore_cursor() -> None` (sets the cursor for the current mode without touching
  drawing state; `set_mode` uses it). `OutlineViewerDialog.done(result)` override that calls
  `_confirm_leave_if_dirty()` and returns without closing if it is `False`; `closeEvent` does the same.
- [ ] **Step 1: Failing tests** (headless dialog on a synthetic 200×200 image with one polygon):
  - `test_backspace_in_lasso_pops_point_not_polygon`: lasso mode, 4 click points, send Backspace through the
    dialog's shortcut → 3 lasso points, polygon count unchanged, not dirty.
  - `test_pan_release_keeps_half_drawn_lasso`: 3 lasso points, right-button press/move/release → still 3 points.
  - `test_pan_release_keeps_box_origin`: box mode, press to start a box, right-drag pan, release → box origin
    kept.
  - `test_escape_with_unsaved_edits_asks` / `test_close_button_with_unsaved_edits_asks` /
    `test_window_close_with_unsaved_edits_asks`: dirty dialog, monkeypatch `QMessageBox.question` to return
    `Cancel` → dialog still visible; returning `Discard` → closes.
  - `test_delete_with_no_lasso_still_deletes_selected_polygon` (unchanged behaviour).
- [ ] **Step 2: Run, see them fail.**
- [ ] **Step 3: Implement:** the Backspace/Delete shortcut slot pops a lasso point when
  `canvas.mode == "lasso" and canvas._lasso` (else `delete_selected`); pan release calls `restore_cursor()`
  instead of `set_mode(self.mode)`; `done`/`closeEvent` guard with `_confirm_leave_if_dirty`.
- [ ] **Step 4: Run the file, then the whole suite** (slice review and frame panel share `OutlineCanvas`; their
  tests must still pass).
- [ ] **Step 5: Commit** — `fix(outline): Backspace undoes a lasso point; panning keeps a half-drawn shape; ask before discarding edits`

---

## After the last task

- Whole-branch review (subagent-driven-development final review), then Nick decides merge/push.
- On push: board DONE with the branch, plus NOTE for marine_objects on `items.json` (`symsorter.items/1`) and
  `audit.jsonl` (`symsorter.audit/1`). GUI checks for Nick: Edit Classes…; number keys in the grid; a clashing
  class key shows a warning; the three outline fixes.
