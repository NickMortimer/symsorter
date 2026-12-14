# Marks Register (core) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A per-survey `marks_register.jsonl` that can be filled from the observer's survey marks and sorted thumbnails on open surveys, and a `marks-match` command that sorts a model's detections into known, new and missed.

**Architecture:** A new `symsorter/marks/` package of pure functions (row schema, append-only file, current-state reader, matching, sealed filter, two importers), with thin typer commands in `symsorter/commands/marks.py`. No GUI code. Everything is tested on synthetic files under `tmp_path`.

**Tech Stack:** Python, typer, pytest, PyYAML (already a dependency). Standard library only for the register itself.

**Spec:** `docs/superpowers/specs/2026-12-14-marks-register-design.md`. Read it first.

**Scope.** This is plan 1 of 3 and covers the spec's build steps 1 and 3 with two importers. Later plans: (2) the `grid_label`, `slice_tile_mark`, `slice_review`, `outline` and `review` importers and `group_id`; (3) the sealed-survey run, `marks-index`, the laptop outbox and `marks-sync`, and `marks-add` in the viewers.

## Global Constraints

- All positions are original picture pixels. No easting, northing, latitude or longitude is ever written.
- Lines in a register are only appended. No command rewrites or reorders a register.
- Schema string: `symsorter.marks_register/1`. File name: `marks_register.jsonl`, in the survey's own folder.
- Certainty values: `original`, `checked`, `settled`, `unsure`. Ranks: `settled` 3, `checked` 2, `unsure` 2, `original` 1.
- `by` is `observer` for `survey_mark` and `sorted_thumb` rows.
- Every command takes `--sealed PATH` (the sealed list, read with `symsorter.outline.survey_lists.read_id_list`) and refuses a sealed survey before opening anything in it. There is no override flag in this plan.
- No agent opens, lists or reads a sealed survey folder. Tests use made-up survey names. Tasks 9 and 10 run on open surveys only.
- Rows of mixed tables: read the flight first, drop sealed rows before reading any other field.
- Commands print counts only: never a file path inside a sealed survey, never a per-survey count for a sealed survey.
- Run tests from the worktree root with `/home/mor582/code/symsorter/.venv/bin/python -m pytest <path> -v`. Qt is not needed.
- Commit after each task. Push the branch `feat/marks-register` at the end and post DONE on the board (`/home/mor582/code/board/board.md`).

## Review Focus

1. A register whose last line is cut off (a crash during append): readers raise `RegisterError` naming the line number; nothing is silently dropped. Test in Task 2.
2. The same import run twice, or two sources imported in the other order: the current state is identical. Tests in Tasks 6 and 7.
3. A mark file that is not valid JSON, or has a label with no mapping: counted and reported, never guessed, never a crash. Test in Task 6.
4. A box with zero or negative width, or a position outside the picture: the row is rejected by validation with a clear message. Test in Task 1.
5. Detections whose frame name differs only in extension or case (`.JPG`, `.jpg`, no extension): matched by stem. Test in Task 8.

## File Structure

| File | Responsibility |
|---|---|
| `symsorter/marks/__init__.py` | package marker |
| `symsorter/marks/schema.py` | constants, `make_row`, `validate_row`, shape geometry |
| `symsorter/marks/register.py` | read a register, append rows idempotently |
| `symsorter/marks/state.py` | current call and best shape per entry |
| `symsorter/marks/matching.py` | same-spot rule, joining a new mark to entries, sorting detections |
| `symsorter/marks/sealed.py` | sealed checks for flights and for mixed-table rows |
| `symsorter/marks/labels.py` + `symsorter/marks/label_map.yaml` | source label → register label and view |
| `symsorter/marks/importers/survey_mark.py` | observer LabelMe files → rows |
| `symsorter/marks/importers/sorted_thumb.py` | sorted thumbnails → rows |
| `symsorter/commands/marks.py` | `marks-check`, `marks-import`, `marks-match` |
| `symsorter/cli.py` | register the three commands |
| `symsorter/tests/test_marks_*.py` | one test file per module |

---

### Task 1: Row schema and geometry

**Files:**
- Create: `symsorter/marks/__init__.py`, `symsorter/marks/schema.py`
- Test: `symsorter/tests/test_marks_schema.py`

**Interfaces:**
- Produces:
  - `SCHEMA = "symsorter.marks_register/1"`, `FILE_NAME = "marks_register.jsonl"`
  - `CERTAINTY_RANK = {"settled": 3, "checked": 2, "unsure": 2, "original": 1}`
  - `SHAPE_RANK = {"polygon": 3, "box": 2, "point": 1}`
  - `class RowError(ValueError)`
  - `make_row(*, survey: str, image: str, shape: str, points: list[list[float]], label: str, certainty: str, by: str, source_kind: str, source_ref: str, time: str, time_is_import: bool = False, view: str | None = None, false_positive: bool = False, detector: dict | None = None, group_id: str | None = None, note: str = "", entry_id: str | None = None, retracted: bool = False) -> dict`
  - `validate_row(row: dict, frame_wh: tuple[int, int] | None = None) -> None` (raises `RowError`)
  - `bbox_of(shape: str, points) -> list[float] | None`, `area_of(shape: str, points) -> float | None`

**Decisions:**
- `make_row` fills `row_id` with `uuid.uuid4().hex`, and computes `bbox`, `area_px`, `bbox_area_px`.
- When `entry_id` is None it is `"e-" + sha1(f"{survey}|{image}|{source_kind}|{source_ref}")[:16]`, so the same source mark always gets the same entry.
- A box is two points, stored normalised as `[[x1, y1], [x2, y2]]` with `x1 < x2`, `y1 < y2`. A point is one point. A polygon is three or more.
- `area_of` for a polygon is the shoelace area. For a point, `bbox`, `area_px` and `bbox_area_px` are None.
- `view` is only allowed when `label == "turtle"`.

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from symsorter.marks import schema as S

BASE = dict(survey="SITE_20200101T0900", image="IMG_0001", label="turtle",
            certainty="checked", by="observer", source_kind="sorted_thumb",
            source_ref="t1.jpg", time="2026-12-14T10:00:00+00:00")

def test_box_row_has_bbox_and_areas():
    r = S.make_row(shape="box", points=[[30, 40], [10, 20]], **BASE)
    assert r["points"] == [[10, 20], [30, 40]]
    assert r["bbox"] == [10, 20, 30, 40]
    assert r["area_px"] == 400 and r["bbox_area_px"] == 400

def test_polygon_area_is_shoelace_and_bbox_area_is_larger():
    r = S.make_row(shape="polygon", points=[[0, 0], [10, 0], [0, 10]], **BASE)
    assert r["area_px"] == 50 and r["bbox_area_px"] == 100

def test_point_has_no_bbox_or_area():
    r = S.make_row(shape="point", points=[[5, 6]], **BASE)
    assert r["bbox"] is None and r["area_px"] is None and r["bbox_area_px"] is None

def test_entry_id_is_stable_for_one_source_mark():
    a = S.make_row(shape="point", points=[[5, 6]], **BASE)
    b = S.make_row(shape="point", points=[[5, 6]], **BASE)
    assert a["entry_id"] == b["entry_id"] and a["row_id"] != b["row_id"]

@pytest.mark.parametrize("change", [
    dict(shape="box", points=[[10, 20], [10, 40]]),          # zero width
    dict(shape="polygon", points=[[0, 0], [1, 1]]),          # too few points
    dict(shape="point", points=[[5, 6]], certainty="sure"),  # unknown certainty
    dict(shape="point", points=[[5, 6]], label="waves", view="deep"),
    dict(shape="point", points=[[float("nan"), 6]]),
])
def test_bad_rows_are_rejected(change):
    with pytest.raises(S.RowError):
        S.validate_row(S.make_row(**{**BASE, **change}))

def test_position_outside_the_picture_is_rejected():
    r = S.make_row(shape="point", points=[[5000, 6]], **BASE)
    S.validate_row(r)                      # fine without a frame size
    with pytest.raises(S.RowError, match="outside"):
        S.validate_row(r, frame_wh=(4000, 3000))

def test_no_geographic_fields():
    r = S.make_row(shape="point", points=[[5, 6]], **BASE)
    assert not {"easting", "northing", "lat", "lon"} & set(r)
```

- [ ] **Step 2: Run to verify they fail**

Run: `/home/mor582/code/symsorter/.venv/bin/python -m pytest symsorter/tests/test_marks_schema.py -v`
Expected: FAIL, `No module named 'symsorter.marks'`

- [ ] **Step 3: Implement `schema.py`** with the names in Interfaces. `make_row` does not validate; `validate_row` checks every rule in Decisions and the parametrised cases.

- [ ] **Step 4: Run to verify they pass**

- [ ] **Step 5: Commit** (`feat(marks): row schema and shape geometry`)

---

### Task 2: The register file

**Files:**
- Create: `symsorter/marks/register.py`
- Test: `symsorter/tests/test_marks_register.py`

**Interfaces:**
- Consumes: `schema.SCHEMA`, `schema.FILE_NAME`, `schema.validate_row`
- Produces:
  - `class RegisterError(ValueError)`
  - `register_path(survey_dir: Path) -> Path`
  - `read_register(path: Path) -> tuple[dict, list[dict]]` (header, rows); a missing file returns `({"schema": SCHEMA, "survey": None}, [])`
  - `append_rows(path: Path, survey: str, rows: list[dict]) -> int` (number written)

**Decisions:**
- `append_rows` writes the header if the file does not exist, validates every row first, and skips a row whose `(source.kind, source.ref, entry_id, label, view, shape, points)` equals a row already in the file. That makes re-imports add nothing while still letting a changed decision from the same source through.
- It opens the file in append mode and writes all lines in one `write` call followed by `flush` and `os.fsync`.
- `read_register` raises `RegisterError("line N: …")` on a line that is not JSON, on a wrong schema string, and on a header whose `survey` differs from the `survey` argument of `append_rows`.

- [ ] **Step 1: Write the failing tests**

```python
import json, pytest
from symsorter.marks import register as R, schema as S

def row(ref="t1.jpg", **kw):
    base = dict(survey="SITE_A", image="IMG_1", shape="point", points=[[5, 6]],
                label="turtle", certainty="checked", by="observer",
                source_kind="sorted_thumb", source_ref=ref,
                time="2026-12-14T10:00:00+00:00")
    return S.make_row(**{**base, **kw})

def test_missing_file_reads_as_empty(tmp_path):
    header, rows = R.read_register(tmp_path / S.FILE_NAME)
    assert rows == [] and header["schema"] == S.SCHEMA

def test_append_writes_header_then_rows(tmp_path):
    p = tmp_path / S.FILE_NAME
    assert R.append_rows(p, "SITE_A", [row()]) == 1
    lines = p.read_text().splitlines()
    assert json.loads(lines[0]) == {"schema": S.SCHEMA, "survey": "SITE_A"}
    assert len(lines) == 2

def test_same_decision_twice_adds_nothing(tmp_path):
    p = tmp_path / S.FILE_NAME
    R.append_rows(p, "SITE_A", [row()])
    assert R.append_rows(p, "SITE_A", [row()]) == 0

def test_changed_decision_from_same_source_is_added(tmp_path):
    p = tmp_path / S.FILE_NAME
    R.append_rows(p, "SITE_A", [row()])
    assert R.append_rows(p, "SITE_A", [row(label="waves", false_positive=True)]) == 1

def test_earlier_lines_are_never_changed(tmp_path):
    p = tmp_path / S.FILE_NAME
    R.append_rows(p, "SITE_A", [row()])
    before = p.read_text()
    R.append_rows(p, "SITE_A", [row(ref="t2.jpg")])
    assert p.read_text().startswith(before)

def test_cut_off_last_line_is_an_error_naming_the_line(tmp_path):
    p = tmp_path / S.FILE_NAME
    R.append_rows(p, "SITE_A", [row()])
    with p.open("a") as f:
        f.write('{"row_id": "abc", "ima')
    with pytest.raises(R.RegisterError, match="line 3"):
        R.read_register(p)

def test_wrong_survey_is_refused(tmp_path):
    p = tmp_path / S.FILE_NAME
    R.append_rows(p, "SITE_A", [row()])
    with pytest.raises(R.RegisterError, match="SITE_A"):
        R.append_rows(p, "SITE_B", [row(ref="t9.jpg", survey="SITE_B")])

def test_invalid_row_writes_nothing(tmp_path):
    p = tmp_path / S.FILE_NAME
    with pytest.raises(S.RowError):
        R.append_rows(p, "SITE_A", [row(), row(ref="bad", certainty="sure")])
    assert not p.exists()
```

- [ ] **Step 2: Run to verify they fail**
- [ ] **Step 3: Implement `register.py`**
- [ ] **Step 4: Run to verify they pass**
- [ ] **Step 5: Commit** (`feat(marks): append-only register file`)

---

### Task 3: Current state of an entry

**Files:**
- Create: `symsorter/marks/state.py`
- Test: `symsorter/tests/test_marks_state.py`

**Interfaces:**
- Consumes: `schema.CERTAINTY_RANK`, `schema.SHAPE_RANK`
- Produces:
  - `@dataclass(frozen=True) class Entry`: `entry_id, image, label, view, false_positive, certainty, conflict, by, shape, points, bbox, area_px, bbox_area_px, group_id, n_rows`
  - `current_entries(rows: list[dict]) -> list[Entry]`

**Decisions (from the spec's "Reading the current state"):**
- Group rows by `entry_id`. If the row with the latest `time` among retracted rows is later than every non-retracted row, the entry is absent.
- The call comes from the highest `CERTAINTY_RANK`; within a rank the latest `time`, then the larger `row_id`.
- The shape comes from the highest `SHAPE_RANK`; within a kind the latest `time`, then the larger `row_id`.
- `conflict` is True, and `certainty` is `"unsure"`, when two rows of rank 2 with different `by` disagree on `label` or `false_positive` and no `settled` row exists.
- Output order is by `(image, entry_id)`.

- [ ] **Step 1: Write the failing tests.** One test per rule, with these names and assertions:
  - `test_checked_beats_later_original`: rows `original` at 2026 and `checked` at 2020 on one entry → `certainty == "checked"`.
  - `test_latest_wins_within_a_rank`: two `checked` rows by the same `by`, labels `turtle` then `waves` → `label == "waves"`.
  - `test_shape_is_resolved_apart_from_the_call`: an `original` point row and a `checked` polygon row, then a later `settled` point row → `certainty == "settled"` and `shape == "polygon"`.
  - `test_result_does_not_depend_on_row_order`: `current_entries(rows) == current_entries(list(reversed(rows)))` for a list of five mixed rows on two entries.
  - `test_two_reviewers_disagreeing_is_a_conflict`: `checked` by `observer` says `turtle`, `checked` by `R-AAAA` says `waves` → `conflict is True`, `certainty == "unsure"`.
  - `test_settled_row_clears_the_conflict`: add a `settled` row → `conflict is False`, label is the settled row's.
  - `test_retracted_entry_is_absent`, and `test_row_after_a_retraction_brings_it_back`.

- [ ] **Step 2: Run to verify they fail**
- [ ] **Step 3: Implement `state.py`**
- [ ] **Step 4: Run to verify they pass**
- [ ] **Step 5: Commit** (`feat(marks): current call and best shape per entry`)

---

### Task 4: Same-spot rule and joining

**Files:**
- Create: `symsorter/marks/matching.py`
- Test: `symsorter/tests/test_marks_matching.py`

**Interfaces:**
- Consumes: `state.Entry`
- Produces:
  - `MATCH_RULE = "centre-in-box/1"`
  - `POINT_MERGE_PX: float | None = None` (set in Task 10)
  - `same_spot(shape: str, points, bbox, entry: Entry, point_merge_px: float | None) -> bool`
  - `join_target(shape: str, points, bbox, image: str, entries: list[Entry], point_merge_px: float | None) -> tuple[str | None, bool]` returning `(entry_id or None, ambiguous)`

**Decisions:**
- Box or polygon against box or polygon: same spot when the centre of either `bbox` lies inside the other `bbox`. Edges count as inside.
- Point against box or polygon: the point lies inside the `bbox`.
- Point against point: distance `<= point_merge_px`; when `point_merge_px` is None, two points never join.
- `join_target` looks only at entries of the same `image`. No candidate → `(None, False)`. One → `(its id, False)`. Several → the nearest by centre distance, unless the mark would link two entries that are not the same spot as each other, in which case `(None, True)`.

- [ ] **Step 1: Write the failing tests** named: `test_box_centres_inside_each_other_match`, `test_touching_boxes_with_centres_outside_do_not_match`, `test_point_inside_box_matches`, `test_point_on_box_edge_matches`, `test_two_points_need_a_merge_distance` (None → False; 10 px apart with 15 → True; with 5 → False), `test_other_image_never_matches`, `test_nearest_of_two_candidates_is_chosen`, `test_mark_linking_two_separate_entries_is_ambiguous` (a 100 px box containing two point entries 80 px apart → `(None, True)`).

- [ ] **Step 2: Run to verify they fail**
- [ ] **Step 3: Implement `matching.py`** (the detection sorter comes in Task 8)
- [ ] **Step 4: Run to verify they pass**
- [ ] **Step 5: Commit** (`feat(marks): same-spot rule and joining`)

---

### Task 5: Sealed checks and label map

**Files:**
- Create: `symsorter/marks/sealed.py`, `symsorter/marks/labels.py`, `symsorter/marks/label_map.yaml`
- Test: `symsorter/tests/test_marks_sealed.py`, `symsorter/tests/test_marks_labels.py`

**Interfaces:**
- Consumes: `symsorter.outline.survey_lists.read_id_list`, `flights_from_ids`
- Produces:
  - `class SealedError(RuntimeError)`
  - `class Seal`: `Seal.load(path: Path) -> Seal`; `is_sealed_flight(flight: str) -> bool`; `is_sealed_stem(image_stem: str) -> bool`; `refuse(flight: str) -> None` (raises `SealedError` with a message that does not echo a path)
  - `open_rows(rows: Iterable[dict], seal: Seal, flight_key: str | None, stem_key: str | None) -> Iterator[dict]`
  - `map_label(source_label: str) -> tuple[str, str | None, bool] | None` returning `(label, view, false_positive)`, or None when unmapped
  - `LABELS: frozenset[str]`

**Decisions:**
- A flight name is `<SITE>_<YYYYMMDD>T<HHMM>`. An image stem contains `_<SITE>_<YYYYMMDD>T<HHMMSS>_`. `is_sealed_stem` is True when any sealed flight has the same site and the same date. This is deliberately wider than one flight.
- `open_rows` reads only `row[flight_key]` (or `row[stem_key]`) before deciding, and yields the row only if it is not sealed. A row with neither value is not yielded.
- `label_map.yaml` starts with: `turtle_deep → (turtle, deep, false)`, `turtle_surface → (turtle, surface, false)`, `turtle-deep → (turtle, deep, false)`, `turtle-surface → (turtle, surface, false)`; and `beach`, `benthic`, `boat`, `ocean`, `waves` → `(same name, null, true)`; and `ray`, `shark`, `dugong`, `dolphin` → `(same name, null, false)`. Other observer labels are added in Task 9 after Nick maps them.
- `LABELS` is `{"turtle", "beach", "benthic", "boat", "ocean", "waves", "ray", "shark", "dugong", "dolphin", "not_of_interest"}`.

- [ ] **Step 1: Write the failing tests**

```python
import pytest
from symsorter.marks.sealed import Seal, SealedError, open_rows
from symsorter.marks.labels import map_label

@pytest.fixture
def seal(tmp_path):
    p = tmp_path / "sealed.txt"
    p.write_text("# held out\nAU/ZZZA/ZZZA_20200101T0900\n")
    return Seal.load(p)

def test_flight_on_the_list_is_sealed(seal):
    assert seal.is_sealed_flight("ZZZA_20200101T0900")
    assert not seal.is_sealed_flight("ZZZB_20200101T0900")

def test_stem_from_the_same_site_and_day_is_sealed(seal):
    assert seal.is_sealed_stem("DJIP4_RGB_AU_ZZZA_20200101T093015_0042")
    assert not seal.is_sealed_stem("DJIP4_RGB_AU_ZZZA_20200102T093015_0042")

def test_refuse_does_not_echo_a_path(seal):
    with pytest.raises(SealedError) as e:
        seal.refuse("ZZZA_20200101T0900")
    assert "/" not in str(e.value)

def test_sealed_rows_are_dropped_reading_only_the_flight(seal):
    class Row(dict):
        def __getitem__(self, k):
            if self["flight"].startswith("ZZZA") and k != "flight":
                raise AssertionError("read a sealed field")
            return dict.__getitem__(self, k)
        get = None
    rows = [Row(flight="ZZZA_20200101T0900", x1="1"), Row(flight="ZZZB_20200101T0900", x1="2")]
    out = list(open_rows(rows, seal, flight_key="flight", stem_key=None))
    assert [dict.__getitem__(r, "x1") for r in out] == ["2"]

def test_row_without_a_flight_is_dropped(seal):
    assert list(open_rows([{"flight": ""}], seal, flight_key="flight", stem_key=None)) == []

def test_label_map():
    assert map_label("turtle_deep") == ("turtle", "deep", False)
    assert map_label("waves") == ("waves", None, True)
    assert map_label("shark") == ("shark", None, False)
    assert map_label("something_new") is None
```

- [ ] **Step 2: Run to verify they fail**
- [ ] **Step 3: Implement the three files**
- [ ] **Step 4: Run to verify they pass**
- [ ] **Step 5: Commit** (`feat(marks): sealed checks and label map`)

---

### Task 6: Import observer survey marks

**Files:**
- Create: `symsorter/marks/importers/__init__.py`, `symsorter/marks/importers/survey_mark.py`
- Test: `symsorter/tests/test_marks_import_survey.py`

**Interfaces:**
- Consumes: `schema.make_row`, `labels.map_label`, `matching.join_target`, `state.current_entries`, `register.read_register`
- Produces:
  - `@dataclass class ImportReport`: `written: int = 0, already_present: int = 0, unreadable_files: int = 0, unmapped: dict[str, int] = field(default_factory=dict), ambiguous_joins: int = 0, skipped_shapes: int = 0`
  - `survey_mark_rows(survey_dir: Path, existing_rows: list[dict], now: str, point_merge_px: float | None) -> tuple[list[dict], ImportReport]`

**Decisions:**
- Reads every `*.json` directly inside `survey_dir` that has a LabelMe `shapes` list. `marks_register.jsonl` is not a `.json` file and is not touched.
- Shape handling: `point` → point; `circle` → point at its first point; `rectangle` → box; `polygon` → polygon; anything else counts in `skipped_shapes`.
- `source.ref` is `"{stem}#{index}"` with the index in the file's `shapes` list, the same id `symsorter/blind/marks.py` uses.
- `certainty: "original"`, `by: "observer"`, `time` is `now` with `time_is_import: true`.
- A label containing `yolo` sets `detector = {"model": "yolo", "score": None}`; its mapping is looked up with `yolo` and any `_`/`-` next to it removed (`turtle_yolo` → `turtle`).
- A label with no mapping writes no row and is counted in `unmapped[label]`.
- Each new mark is offered to `join_target` against the current entries of `existing_rows` plus the rows already made in this call; a hit reuses that `entry_id`; an ambiguous hit sets `note: "ambiguous join"`.
- The function writes nothing; the command (Task 8) appends.

- [ ] **Step 1: Write the failing tests** using a helper `labelme(tmp_path, stem, shapes)` that writes `{"shapes": [...], "imagePath": stem + ".JPG"}`:
  - `test_point_circle_rectangle_polygon_become_rows`: one file with the four shape types → 4 rows with shapes `point, point, box, polygon`, all `certainty == "original"`, `by == "observer"`.
  - `test_ref_is_stem_and_shape_index`: refs are `IMG_1#0` … `IMG_1#3`.
  - `test_unmapped_label_is_counted_not_written`: label `mystery` → no row, `report.unmapped == {"mystery": 1}`.
  - `test_yolo_label_sets_detector`: label `turtle_yolo` with a mapping for `turtle` present in a monkeypatched map → row label `turtle`, `detector["model"] == "yolo"`.
  - `test_broken_json_is_counted`: a file containing `{` → `report.unreadable_files == 1`, other files still imported.
  - `test_point_inside_an_existing_box_entry_joins_it`: `existing_rows` holds a sorted-thumb box row; a point mark inside it gets the same `entry_id`.
  - `test_running_twice_gives_identical_state`: import, append, import again with the appended rows as `existing_rows`, append → second `append_rows` returns 0.

- [ ] **Step 2: Run to verify they fail**
- [ ] **Step 3: Implement `survey_mark.py`**
- [ ] **Step 4: Run to verify they pass**
- [ ] **Step 5: Commit** (`feat(marks): import observer survey marks`)

---

### Task 7: Import sorted thumbnails

**Files:**
- Create: `symsorter/marks/importers/sorted_thumb.py`
- Test: `symsorter/tests/test_marks_import_sorted.py`

**Interfaces:**
- Consumes: `sealed.Seal`, `sealed.open_rows`, `labels.map_label`, `schema.make_row`, `matching.join_target`, `ImportReport` from Task 6
- Produces:
  - `sorted_thumb_rows(flight: str, roi_csv: Path, sorted_root: Path | None, boxes: BoxLookup | None, seal: Seal, existing_rows: list[dict], now: str, point_merge_px: float | None) -> tuple[list[dict], ImportReport]`
  - `class BoxLookup(Protocol)`: `box_for(thumb_name: str) -> tuple[str, list[float]] | None` returning `(image_stem, [x1, y1, x2, y2])`
  - `parse_thumb_name(name: str) -> tuple[str, int] | None` returning `(image_stem, det_index)` from `050_<stem>_det_13_turtle_3_224px.jpg`

**Decisions:**
- **Turtle thumbnails** come from `roi_csv` (columns `view, crop_basename, flight, x1, y1, x2, y2, confidence, class_name, original_image, status`), filtered with `open_rows(…, flight_key="flight")` and then to `flight`. Each becomes a box row: `label: turtle`, `view` from the `view` column, `certainty: checked`, `by: observer`, `detector: {"model": class_name, "score": confidence}`, `source.ref: crop_basename`, image stem from `original_image`.
- **Non-turtle thumbnails** come from walking `sorted_root/<class>/` for the classes that map with `false_positive` true or to another animal. A file is considered only after `parse_thumb_name` and `seal.is_sealed_stem(stem)` say it is open and its stem belongs to `flight` (same site and date). Its box comes from `boxes.box_for(name)`; with no box the thumbnail is counted in `report.unmapped["no_box:<class>"]` and no row is written. `sorted_root=None` or `boxes=None` skips this half.
- `BoxLookup` has no real implementation in this task. Task 9 decides whether one can be built.
- Rows with `status != "ok"` are skipped and counted in `skipped_shapes`.

- [ ] **Step 1: Write the failing tests** with a synthetic `thumb_roi.csv` holding two rows for `ZZZB_20200101T0900` and one for sealed `ZZZA_20200101T0900`, and a dict-backed `BoxLookup`:
  - `test_turtle_thumbs_become_checked_box_rows`: 2 rows, `view` `deep`/`surface`, `by == "observer"`, `certainty == "checked"`, `detector["score"]` is a float.
  - `test_sealed_rows_never_appear`: no row's `image` contains `ZZZA`.
  - `test_other_flights_are_left_out`.
  - `test_parse_thumb_name`: `"050_DJIP4_RGB_AU_ZZZB_20200101T093015_0042_det_13_turtle_3_224px.jpg"` → `("DJIP4_RGB_AU_ZZZB_20200101T093015_0042", 13)`; `"notes.txt"` → None.
  - `test_waves_thumb_with_a_box_is_a_false_positive`: `false_positive is True`, `label == "waves"`.
  - `test_thumb_with_no_box_is_counted_not_written`: `report.unmapped == {"no_box:waves": 1}`.
  - `test_sealed_stem_in_sorted_folder_is_never_looked_up`: a `BoxLookup` that raises if asked about a `ZZZA` name.
  - `test_order_of_sources_does_not_change_state`: survey marks then sorted, and sorted then survey marks, give equal `current_entries`.

- [ ] **Step 2: Run to verify they fail**
- [ ] **Step 3: Implement `sorted_thumb.py`**
- [ ] **Step 4: Run to verify they pass**
- [ ] **Step 5: Commit** (`feat(marks): import sorted thumbnails`)

---

### Task 8: Commands and detection sorting

**Files:**
- Create: `symsorter/commands/marks.py`
- Modify: `symsorter/marks/matching.py` (add `sort_detections`), `symsorter/cli.py` (register commands)
- Test: `symsorter/tests/test_marks_commands.py`, additions to `symsorter/tests/test_marks_matching.py`

**Interfaces:**
- Consumes: everything above; `symsorter.review.build.read_detections` format (`{"frame": "<path or name>", "dets": [[x1, y1, x2, y2, score], …]}` per line)
- Produces:
  - `sort_detections(dets: list[tuple[str, list[float], float]], entries: list[Entry], point_merge_px) -> dict` with keys `known`, `new`, `missed`; each detection is `(image_stem, [x1, y1, x2, y2], score)`
  - CLI: `symsorter marks-check REGISTER`
  - CLI: `symsorter marks-import --source {survey_mark,sorted_thumb} --survey DIR --sealed FILE [--roi-csv FILE] [--sorted-root DIR] [--dry-run]`
  - CLI: `symsorter marks-match --detections FILE --survey DIR --sealed FILE --out DIR`

**Decisions:**
- `known`: a list of `{image, box, score, entry_id, label, view, false_positive, certainty}`. `new`: `{image, box, score}`. `missed`: current entries with `label == "turtle"` and `false_positive` false that no detection matched, as `{image, entry_id, view, certainty, shape, points}`.
- Image stems are compared after removing the extension and case-folding.
- `marks-match` writes `known.csv`, `new.csv`, `missed.csv`, `new.jsonl` (the same detections format, holding only the new ones, so the existing review build can make thumbnails from it) and `match.json` with `{"rule": MATCH_RULE, "point_merge_px": …, "counts": {...}, "register_rows": n}`.
- The survey's flight name is the name of `--survey`. Every command calls `Seal.load(sealed).refuse(flight)` before touching `--survey`.
- `marks-import` prints the `ImportReport` as counts, and with `--dry-run` appends nothing. A non-empty `unmapped` makes the exit code 2 and lists the label names.
- `marks-check` prints `ok: N rows, M entries` or the `RegisterError`/`RowError` message, exit code 1.

- [ ] **Step 1: Write the failing tests**
  - In `test_marks_matching.py`: `test_detection_on_a_rejected_entry_is_known_as_false_positive`; `test_detection_on_nothing_is_new`; `test_unmatched_turtle_entry_is_missed_but_unmatched_waves_entry_is_not`; `test_stem_match_ignores_extension_and_case` (`"img_0001.jpg"` and entry image `"IMG_0001"`).
  - In `test_marks_commands.py`, with `typer.testing.CliRunner` and a synthetic survey folder `tmp_path / "ZZZB_20200101T0900"`:
    - `test_import_then_check`: import survey marks, exit 0, then `marks-check` prints `ok: 2 rows, 2 entries`.
    - `test_dry_run_writes_nothing`: no register file afterwards.
    - `test_unmapped_labels_exit_2_and_are_listed`.
    - `test_sealed_survey_is_refused_before_it_is_opened`: `--survey` points at a folder named `ZZZA_20200101T0900` that does not exist; exit code is not 0 and the output says sealed, not "no such file".
    - `test_match_writes_five_files_and_counts`: one known, one new, one missed → the three CSVs each have one data row, `new.jsonl` has one line with one det, `match.json["counts"] == {"known": 1, "new": 1, "missed": 1}`.

- [ ] **Step 2: Run to verify they fail**
- [ ] **Step 3: Implement** `sort_detections`, `commands/marks.py`, and register the three commands in `cli.py` the way the outline commands are registered there.
- [ ] **Step 4: Run to verify they pass, then the whole suite**

Run: `/home/mor582/code/symsorter/.venv/bin/python -m pytest symsorter/tests -q`
Expected: all pass (the suite had 1140 passing before this branch)

- [ ] **Step 5: Add a "Marks register" section to `README.md`** with the three commands and one example each. **Commit** (`feat(marks): check, import and match commands`)

---

### Task 9: Probe on one open survey, then stop for Nick

This task reads real data. It touches open surveys only.

**Files:**
- Create: `docs/superpowers/plans/2026-12-14-marks-register-probe.md` (the findings)

- [ ] **Step 1: Pick the survey.** Use `LAKE_20230502T1441` (released from the seal; path in the board entry for LAKE). Confirm it is not in `~/proj/slices/sealed_surveys.txt` with `Seal.refuse`.

- [ ] **Step 2: Dry-run the survey-mark import** with `--dry-run`. Record in the findings file: rows that would be written, unreadable files, skipped shapes, and the list of unmapped label names with counts.

- [ ] **Step 3: Measure point spacing.** For the point marks of that survey, compute the nearest-neighbour distance between marks in the same image and record the 1st, 5th and 50th percentiles, and the median box size of the turtle rows for that flight in `thumb_roi.csv`. Propose `POINT_MERGE_PX` as half the 1st-percentile spacing, capped at the median box side. Record the number of point-to-point joins that value would make.

- [ ] **Step 4: Check the route from a rejected thumbnail to its box.** The sorting folder's `README.md` says per-flight folders under `yolo_finds/` hold full-frame labels. For this flight only, check whether a non-turtle thumbnail's `(image_stem, det_index)` identifies one shape in that flight's label file for the frame. Record: how many of that flight's non-turtle thumbnails resolve, and by what rule. Do not open any other flight's folder.

- [ ] **Step 5: Check `manual_turtle_finds.csv`.** Using `open_rows` on the `flight` column, count for this flight how many of its rows have the same stem and points as a LabelMe shape in the survey folder. Record both counts.

- [ ] **Step 6: Commit the findings file and STOP.** Report to Nick: the unmapped labels (he supplies the mapping), the proposed `POINT_MERGE_PX` with its join count, whether rejected thumbnails can be traced, and whether the manual-finds table is a copy of the survey marks. Do not go on to Task 10 without his answers.

---

### Task 10: Apply Nick's answers and run on open surveys

**Files:**
- Modify: `symsorter/marks/label_map.yaml`, `symsorter/marks/matching.py` (`POINT_MERGE_PX`), `symsorter/marks/importers/sorted_thumb.py` (a real `BoxLookup`, only if Task 9 found a route)
- Test: additions to `test_marks_labels.py`, `test_marks_import_sorted.py`

- [ ] **Step 1: Add the label mappings Nick gave**, with a test per mapping.
- [ ] **Step 2: Set `POINT_MERGE_PX`** to the agreed value, with a test that two points that far apart join and two points 1 px further do not.
- [ ] **Step 3: If Task 9 found a route, implement `YoloFindsBoxLookup(flight_dir: Path)`** by the rule recorded in the findings, with tests on a synthetic label file. If it did not, leave non-turtle thumbnails out and say so in the README section.
- [ ] **Step 4: Run both imports on LAKE**, then `marks-check`. Record the counts in the findings file.
- [ ] **Step 5: Run `marks-match` on LAKE** with an existing detections file for it (`~/proj/train/lake_eval/` has several) and record the known, new and missed counts. Compare `missed` with the misses the LAKE evaluation already reports for that model; they should agree to within the marks changed on review. Record any gap.
- [ ] **Step 6: Run the imports on the other open surveys**, one command per survey. The list of open surveys is every survey folder Nick confirms; do not derive it by listing the survey root.
- [ ] **Step 7: Full test suite, commit, push `feat/marks-register`, post DONE on the board** with the counts and what Nick should check.
