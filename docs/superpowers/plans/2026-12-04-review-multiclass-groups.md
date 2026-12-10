# Review session v2 (all classes, one tile per animal) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the v1 single-class review session into one session per flight that labels every class from a strip of references, shows each animal (group of sightings) once, and reports a turtle count.

**Architecture:** Qt-free core in `symsorter/review/` (contract, references, pose/projection, grouping, engine, session, simulate), a thin PySide6 window in `symsorter/ui/review_window.py`. Groups are built on deepthinker by `review-build --pose`; the laptop only reads `group` ids from candidates.json. The decision log becomes one append-only v2 file per flight and is the session's only state.

**Tech Stack:** Python 3, numpy, scipy (`linear_sum_assignment`, `rankdata`), PySide6, typer, pytest (`QT_QPA_PLATFORM=offscreen`).

**Spec:** `docs/superpowers/specs/2026-12-04-review-multiclass-groups-design.md` (builds on `2026-12-04-review-session-design.md`). Read both.

**Branch:** work on `feat/review-session` in the worktree `/home/mor582/code/symsorter-review-session` (v1 is not merged; v2 replaces its engine, session and window). Commit and push after every task (`git push origin feat/review-session`; never force-push).

## Global Constraints

- Decision log: `<flight>/decisions.jsonl`, schema `symsorter.review_decisions/2`; `summary.json` beside it. A v1 row (schema `.../1`) is refused with a message telling the reviewer to move the old `<class>/` folders aside.
- Candidates schema stays `symsorter.review_candidates/1`; new optional item field `group` and header field `grouping` are written **only when set**, so existing files keep their `candidates_version`.
- Ranking: `rank = w · score_pct + (1 − w) · sim_pct`, `w` = active library's `score_weight` (default 0.8); `score_pct` fixed over all candidates; `sim_pct` over eligible groups; stable sort, ties in candidate order.
- Range "auto" = 10th–90th percentile of detector scores of the 50 candidates most similar (cosine, combined embedding) to the reference. Default for every class except `turtle`; `turtle` default = no range.
- Grouping: one-to-one assignment photo to photo within a flight line, gate 4.0 m, max gap 1 photo; flight break > 60 s; line break on time gap > 8 s, direction reversal, or a sideways step. Two candidates from one photo never share a group. Candidates without pose: singleton groups.
- Between-line overlap radius 15 m (summary range).
- Labels: reference `label` from the manifest item, else the library's class.
- No coordinates, scores or positions on tiles, in the summary, or in printed output.
- Encoder name `dinov3:dinov2-base`; golden and candidates must match (as v1).
- Tiles at least 160 px for a new session, 120 px on resume (as v1).
- Post the board NOTE (Task 1) before any format change is pushed.

## Review Focus

1. **A group whose sightings are all ✕'d over several screens** must leave the queue when nothing undecided remains; never an empty tile or a shown id that was already decided. (Task 5 test `test_group_leaves_queue_when_all_sightings_rejected`.)
2. **Active reference with no eligible group while the queue isn't empty** must not crash or commit: `current_screen()` is empty, the window shows the message and Enter does nothing. (Task 5 `test_no_eligible_groups_for_active_ref`, Task 7 `test_enter_ignored_when_screen_empty`.)
3. **Undo and replay of a screen with carried labels, unsure and single rejects** must restore the exact group state and give the same next screen. (Task 5 `test_undo_restores_groups_exactly`, Task 6 `test_resume_replays_to_same_screen`.)
4. **Old inputs:** a candidates.json without `group` fields still verifies and every candidate becomes its own group; a v1 decisions log is refused with a clear message. (Task 1 tests.)
5. **Golden libraries changed after a session started** (new version added) must not change a resumed session: it reopens on the versions in its first row, and refuses if one is missing. (Task 6 `test_resume_uses_logged_golden_versions`.)

---

### Task 1: Contract v2 and the board NOTE

**Files:**
- Modify: `symsorter/review/contract.py`
- Test: `symsorter/tests/test_review_contract.py` (replace the v1 decision-row tests)

**Interfaces:**
- Produces:
  - `Candidate.group: Optional[str] = None` (last field); `Candidates.grouping: Optional[dict] = None` (before `version`).
  - `DECISIONS_SCHEMA = "symsorter.review_decisions/2"`.
  - `@dataclass(frozen=True) class DecisionRow`: `flight: str, candidates_version: str, golden_versions: Dict[str, str], blend: float, grid: Tuple[int, int], reviewer: str, time: str, screen: int, key: str ("Enter" | "Z"), active_ref: str, active_range: Optional[Tuple[float, float]], shown: Tuple[str, ...], labels: Dict[str, str], unsure: Tuple[str, ...], single_rejects: Tuple[str, ...], carried: Dict[str, str], seeds_added: Dict[str, str], zoom: Optional[int], undo: Optional[int] = None` with `to_dict()` / `from_dict()`.
  - `append_decision(path, row)` and `load_decisions(path) -> List[DecisionRow]` keep their names; `load_decisions` raises `ContractError` containing `"v1 review log"` for a `.../1` row.

- [ ] **Step 1: Write the failing tests**

```python
def test_candidate_group_round_trips_and_old_files_keep_their_version(tmp_path):
    old = Candidates("F", "F", "d", "w", 0.2, ENC, (Candidate("a#0", "a", (0, 0, 1, 1), 0.5),))
    v_old = write_candidates(tmp_path / "o.json", old).version
    assert v_old == candidates_version(old)           # no group key written
    assert "group" not in (tmp_path / "o.json").read_text()
    g = dataclasses.replace(old, grouping={"method": "link", "gate_m": 4.0, "max_gap": 1},
                            items=(dataclasses.replace(old.items[0], group="0/0#0"),))
    back = load_candidates(write_candidates(tmp_path / "g.json", g) and tmp_path / "g.json")
    assert back.items[0].group == "0/0#0" and back.grouping["gate_m"] == 4.0
    assert back.version != v_old

def test_decision_row_v2_round_trip(tmp_path):
    row = DecisionRow("F", "cv", {"turtle": "v3", "waves": "v2"}, 0.8, (6, 3), "nick", "t", 1, "Enter",
                      "g1", None, ("a#0", "b#0"), {"a#0": "turtle_deep"}, (), ("c#1",),
                      {"a#1": "turtle_deep", "b#1": "rejected"}, {"turtle_deep": "a#0"}, None)
    append_decision(tmp_path / "d.jsonl", row)
    assert load_decisions(tmp_path / "d.jsonl") == [row]

def test_v1_log_is_refused(tmp_path):
    (tmp_path / "d.jsonl").write_text(json.dumps({"schema": "symsorter.review_decisions/1"}) + "\n")
    with pytest.raises(ContractError, match="v1 review log"):
        load_decisions(tmp_path / "d.jsonl")
```

- [ ] **Step 2: Run and confirm failure**

Run: `PYTHONPATH=. /home/mor582/code/symsorter/.venv/bin/python -m pytest -q symsorter/tests/test_review_contract.py`
Expected: FAIL (unexpected keyword / missing fields).

- [ ] **Step 3: Implement** in `contract.py`: `_cand_dict` adds `"group"` only when not None; `_cands_dict` adds `"grouping"` only when not None; `load_candidates` reads both with `.get`. Replace `DecisionRow` with the v2 dataclass (tuples for lists, dicts as given; `active_range` stored as a 2-list or null). Keep the atomic append.

- [ ] **Step 4: Run tests** (same command). Expected: PASS. Other review tests that build v1 rows will now fail; that is expected until Tasks 5–6 replace them. Mark them `pytest.mark.skip(reason="v1, replaced in Task 5/6")` in this commit so the suite stays green, and list them in the commit message.

- [ ] **Step 5: Post the board NOTE** (append-only):

```bash
echo "$(date '+%Y-%m-%d %H:%M') [symsorter/review-session] NOTE: review contract change for marine_objects: candidates.json items may carry \"group\" (and header \"grouping\"); decisions log moves to <flight>/decisions.jsonl schema symsorter.review_decisions/2 (fields: golden_versions, active_ref, active_range, shown, labels{id:label}, unsure, single_rejects, carried{id:label|unsure|rejected}, seeds_added{label:id}). Rejected = shown - labels - unsure - single_rejects, each rejecting its whole group. Carried = never seen: count it, never train on it. Spec: docs/superpowers/specs/2026-12-04-review-multiclass-groups-design.md" >> /home/mor582/code/board/board.md
```

- [ ] **Step 6: Commit and push**

```bash
git add symsorter/review/contract.py symsorter/tests/
git commit -m "feat(review): contract v2 - candidate groups, per-flight decision log"
git push origin feat/review-session
```

---

### Task 2: References (labels and score ranges across classes)

**Files:**
- Modify: `symsorter/review/golden.py` (`Golden` gains `labels: tuple` and `score_range` parsing; `finalise` writes `label` per item)
- Create: `symsorter/review/references.py`
- Test: `symsorter/tests/test_review_references.py`

**Interfaces:**
- Consumes: `load_golden(version_dir) -> Golden` (existing).
- Produces:
  - `@dataclass(frozen=True) class Reference: id: str; cls: str; label: str; version: str; emb: np.ndarray (1-D, unit); thumb: Path; score_range: Union[None, str, Tuple[float, float]]; score_weight: float`
  - `load_references(golden_root: Path, versions: Optional[Dict[str, str]] = None) -> Tuple[List[Reference], Dict[str, str]]` — every `golden/<cls>/v<N>/` (newest, or the given version per class; missing given version → `FileNotFoundError` naming it); returns refs (classes sorted, `turtle` first; items in manifest order) and the `{cls: version}` used.
  - `resolve_range(ref: Reference, emb: np.ndarray, scores: np.ndarray, k: int = 50) -> Optional[Tuple[float, float]]` — `None` for no range, the given tuple, or "auto" per Global Constraints.
- Manifest rules: item `label` (else class); `score_range` at item or library level: `null` | `"auto"` | `[lo, hi]`; missing → `None` for class `turtle`, else `"auto"`; `score_weight` at library level (default 0.8).

- [ ] **Step 1: Write the failing tests**

```python
def test_load_references_labels_ranges_and_order(tmp_path):
    make_lib(tmp_path, "turtle", "v1", items=[{"label": "turtle_deep"}, {"label": "turtle_surface"}])
    make_lib(tmp_path, "waves", "v1", items=[{}], score_range="auto")
    make_lib(tmp_path, "waves", "v2", items=[{}, {}], score_range=[0.2, 0.4])
    refs, used = load_references(tmp_path / "golden")
    assert [r.label for r in refs] == ["turtle_deep", "turtle_surface", "waves", "waves"]
    assert used == {"turtle": "v1", "waves": "v2"}
    assert refs[0].score_range is None and refs[2].score_range == (0.2, 0.4)
    refs1, _ = load_references(tmp_path / "golden", {"turtle": "v1", "waves": "v1"})
    assert refs1[2].score_range == "auto"
    with pytest.raises(FileNotFoundError, match="v9"):
        load_references(tmp_path / "golden", {"turtle": "v9"})

def test_resolve_auto_range_is_10_90_of_50_nearest():
    rng = np.random.default_rng(0); emb = unit(rng.normal(size=(200, 8)))
    scores = np.linspace(0, 1, 200)
    ref = Reference("r", "waves", "waves", "v1", emb[0], Path("x"), "auto", 0.8)
    near = np.argsort(-(emb @ emb[0]))[:50]
    lo, hi = resolve_range(ref, emb, scores)
    assert (lo, hi) == pytest.approx(tuple(np.percentile(scores[near], [10, 90])))
```

(`make_lib` writes manifest + thumbs + embeddings like `make_flight`'s golden in `test_review_session.py`; put it in `symsorter/tests/review_fixtures.py` and reuse it in later tasks.)

- [ ] **Step 2: Run** `... pytest -q symsorter/tests/test_review_references.py` → FAIL (module missing).
- [ ] **Step 3: Implement** `references.py` and the `golden.py` changes (`finalise(..., labels: Optional[Dict[str, str]] = None)` writes `label` per picked item by thumb name).
- [ ] **Step 4: Run** → PASS; full suite green.
- [ ] **Step 5: Commit and push** (`feat(review): references across classes with labels and score ranges`).

---

### Task 3: Pose table, projection and grouping

**Files:**
- Create: `symsorter/review/pose.py`, `symsorter/review/grouping.py`
- Test: `symsorter/tests/test_review_grouping.py`

**Interfaces:**
- Produces:
  - `@dataclass(frozen=True) class Pose: stem: str; easting: float; northing: float; h: float; yaw: float; tilt: float; roll: float; fx: float; fy: float; cx: float; cy: float; k1: float; k2: float; k3: float; time: float` (time in seconds).
  - `read_pose_csv(path: Path) -> Dict[str, Pose]` — columns `image` (file name or stem), `easting, northing, h, yaw, tilt, roll, fx, fy, cx, cy, time` required (`time` ISO or seconds), `k1, k2, k3` optional (0). Projected metres; `h` is the already-corrected height above the surface.
  - `project(p: Pose, u: float, v: float) -> Tuple[float, float]` — the direct-georeferencing projection (normalise, undistort k1–k3 by Newton steps, ray (fwd, right, down) = (−y, x, 1), roll then tilt, plane at `h`, heading `yaw`): port `undistort` and `project` from `/home/mor582/proj/georef_check/fit_lake.py` and the skill's `scripts/georef.py`.
  - `@dataclass(frozen=True) class Look: id: str; stem: str; e: float; n: float; score: float`
  - `flight_lines(poses: Dict[str, Pose]) -> Dict[str, Tuple[int, int, int]]` — stem → (flight, line, photo_no) per Global Constraints (port `photo_table` from `marine-drone-superpowers/skills/grouping-drone-sightings/scripts/group_sightings.py`, no pandas).
  - `group_looks(looks: Sequence[Look], lines: Dict[str, Tuple[int, int, int]], gate: float = 4.0, max_gap: int = 1) -> Dict[str, str]` — look id → `"<flight>/<line>#<n>"`; port `link_line` (Hungarian).

- [ ] **Step 1: Write the failing tests**

```python
def test_project_nadir_centre_and_axes():
    p = Pose("a", 1000.0, 2000.0, 50.0, 0.0, 0.0, 0.0, 1000.0, 1000.0, 500.0, 400.0, 0, 0, 0, 0.0, 0.0)
    assert project(p, 500, 400) == pytest.approx((1000.0, 2000.0))
    e, n = project(p, 600, 400)                      # right of centre, heading north -> east
    assert e == pytest.approx(1005.0) and n == pytest.approx(2000.0)
    e, n = project(p, 500, 300)                      # image top faces north
    assert n == pytest.approx(2005.0)

def test_group_links_consecutive_photos_and_splits_same_photo():
    # 4 photos 14 m apart along one line; a turtle and a rock 1.5 m apart in every photo
    poses, looks = synthetic_line(n_photos=4, step=14.0, objects=[(0, 0), (1.5, 0)])
    g = group_looks(looks, flight_lines(poses))
    turtle = {g[l.id] for l in looks if l.id.endswith("#0")}
    rock = {g[l.id] for l in looks if l.id.endswith("#1")}
    assert len(turtle) == 1 and len(rock) == 1 and turtle != rock

def test_two_lines_are_never_one_group():
    poses, looks = synthetic_two_lines()             # second line flies back over the same object
    g = group_looks(looks, flight_lines(poses))
    assert len(set(g.values())) == 2
```

(`synthetic_line` / `synthetic_two_lines` go in `review_fixtures.py`: poses on a straight track at 2 s intervals, looks placed at fixed ground points via the inverse of a nadir camera.)

- [ ] **Step 2: Run** → FAIL.
- [ ] **Step 3: Implement** `pose.py`, `grouping.py`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit and push** (`feat(review): pose table, projection and photo-to-photo grouping`).

---

### Task 4: Builder writes groups

**Files:**
- Modify: `symsorter/review/build.py` (`build_flight`), `symsorter/cli.py` (`review_build`)
- Test: `symsorter/tests/test_review_build.py` (add)

**Interfaces:**
- Consumes: Task 3 (`read_pose_csv`, `project`, `flight_lines`, `group_looks`), Task 1 (`Candidate.group`, `Candidates.grouping`).
- Produces: `build_flight(..., pose: Optional[Path] = None, gate: float = 4.0, max_gap: int = 1)`; CLI `--pose PATH --gate 4 --max-gap 1`. With `--pose`: each candidate's box centre projected (`e`, `n` filled), `line` and `frame_index` filled from `flight_lines`, `group` from `group_looks`; frames without a pose row → `group = "nopose#<id>"`. `grouping = {"method": "link", "gate_m", "max_gap", "pose_sha256", "no_pose_frames": int}`. Without `--pose`: no group fields (each candidate its own group at load time).

- [ ] **Step 1: Failing test** `test_build_with_pose_writes_groups(tmp_path)`: fake flight of 3 frames with two detections each at fixed ground points (use `synthetic_line` poses written to `pose.csv`, `FakeEncoder` as existing build tests) → 2 distinct groups, each with 3 members; `grouping["no_pose_frames"] == 0`; dropping one frame's pose row → its 2 candidates get `nopose#` groups and `no_pose_frames == 1`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit and push** (`feat(review): review-build --pose writes groups`).

---

### Task 5: Group engine

**Files:**
- Rewrite: `symsorter/review/engine.py`
- Test: `symsorter/tests/test_review_engine.py` (replace v1 tests)

**Interfaces:**
- Consumes: Task 1 `DecisionRow`; `combined` embeddings (unit rows).
- Produces:
  - `BLEND = 0.8`
  - `@dataclass(frozen=True) class RefSpec: id: str; label: str; emb: np.ndarray; score_range: Optional[Tuple[float, float]]; weight: float`
  - `@dataclass(frozen=True) class ScreenResult: screen: int; active_ref: str; active_range: Optional[Tuple[float, float]]; blend: float; shown: Tuple[str, ...]; labels: Dict[str, str]; unsure: Tuple[str, ...]; single_rejects: Tuple[str, ...]; carried: Dict[str, str]; seeds_added: Dict[str, str]`
  - `class ReviewEngine(ids, scores, emb, groups: Sequence[Optional[str]], refs: Sequence[RefSpec], tiles: int, active: str)`; `groups[i] is None` → own group.
  - properties `screen_no`, `remaining` (undecided candidates), `groups_left`, `done`, `active`, `history`, `seeds: Dict[str, List[str]]`, `undo_target`
  - `set_active(ref_id)` (changes the ranking of the next screen only; the cached current screen stays)
  - `current_screen() -> List[str]` (shown sighting per group; `[]` when no group is eligible for the active range)
  - `members(id) -> List[str]` (the group of a shown sighting, undecided and decided, in candidate order)
  - `commit(labels: Mapping[str, str], unsure: Collection[str] = (), single_rejects: Collection[str] = ()) -> ScreenResult` — `labels`/`unsure` keys must be shown ids; `single_rejects` must be members of shown groups; raises `ValueError` otherwise or when the screen is empty.
  - `undo() -> Optional[int]`, `rollback()`, `apply(row: DecisionRow)` (sets `active` from the row, then checks `shown`, `carried`, `seeds_added` as v1 checks `shown`/`seed_added`).
- Rules (spec §The queue and the engine): shown sighting = highest-score undecided member (ties: candidate order); stamped → shown gets the label, other undecided members carried with it, ✕'d members rejected; unsure → shown unsure, others carried `"unsure"`, ✕'d rejected; unstamped with no ✕ in the group → shown rejected, others carried `"rejected"`; unstamped with ✕s → only ✕'d sightings rejected, the group stays; a group with no undecided member leaves the queue. sim for ranking = max(emb·R, max over seeds(label of R)); seeds per stamped label = the stamped shown sighting least similar to {refs with that label} ∪ seeds(label); unsure never seeds.

- [ ] **Step 1: Write the failing tests**

```python
def test_one_tile_per_group_highest_score_shown():
    e = engine(groups=["g1", "g1", "g1", None], scores=[0.3, 0.9, 0.5, 0.4], tiles=4)
    assert e.current_screen() == ["c1", "c3"]

def test_stamp_carries_label_reject_takes_group():
    e = engine(groups=["g1", "g1", "g2", "g2"], scores=[0.9, 0.5, 0.8, 0.4], tiles=2)
    r = e.commit({"c0": "turtle_deep"})
    assert r.labels == {"c0": "turtle_deep"}
    assert r.carried == {"c1": "turtle_deep", "c3": "rejected"}
    assert e.done

def test_single_reject_keeps_rest_of_group():
    e = engine(groups=["g1", "g1", "g1"], scores=[0.9, 0.5, 0.4], tiles=1)
    r = e.commit({}, single_rejects=["c0"])
    assert r.carried == {} and e.current_screen() == ["c1"]

def test_group_leaves_queue_when_all_sightings_rejected():
    e = engine(groups=["g1", "g1"], scores=[0.9, 0.5], tiles=1)
    e.commit({}, single_rejects=["c0"]); e.commit({}, single_rejects=["c1"])
    assert e.done and e.current_screen() == []

def test_range_filters_and_set_active_waits_for_next_screen():
    e = engine(scores=[0.9, 0.25, 0.2], refs=[ref("t", "turtle", None), ref("w", "waves", (0.1, 0.3))],
               tiles=1, active="t")
    first = e.current_screen(); e.set_active("w")
    assert e.current_screen() == first                     # screen on view unchanged
    e.commit({})
    assert e.current_screen()[0] in {"c1", "c2"}

def test_no_eligible_groups_for_active_ref():
    e = engine(scores=[0.9], refs=[ref("w", "waves", (0.1, 0.3))], tiles=1, active="w")
    assert e.current_screen() == [] and not e.done
    with pytest.raises(ValueError):
        e.commit({})

def test_seed_per_label_and_unsure_never_seeds():
    ...  # two stamped labels on one screen -> seeds_added has both labels; unsure tile not a seed

def test_undo_restores_groups_exactly():
    e = engine(groups=["g1", "g1", "g2"], scores=[0.9, 0.5, 0.8], tiles=2)
    before = e.current_screen()
    e.commit({"c0": "turtle_deep"}, single_rejects=["c1"]); e.undo()
    assert e.current_screen() == before and e.remaining == 3 and e.seeds == {}

def test_apply_replays_rows():
    ...  # commit 3 screens with mixed labels/✕/unsure on engine A, rebuild rows, apply to engine B -> same next screen
```

(`engine(...)` / `ref(...)` helpers build small random unit embeddings with a fixed seed; put them in `review_fixtures.py`.)

- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** (keep v1's snapshot/undo/rollback pattern; snapshot includes per-label seed sims, decided set and history).
- [ ] **Step 4: Run** → PASS; remove the Task 1 skips for engine tests.
- [ ] **Step 5: Commit and push** (`feat(review): group engine with labels, ranges and per-label seeds`).

---

### Task 6: Session v2 and summary

**Files:**
- Rewrite: `symsorter/review/session.py`
- Test: `symsorter/tests/test_review_session.py` (replace v1 tests; keep `make_flight` in fixtures, extended with `groups=` and golden root layout `golden/<cls>/v<N>/`)

**Interfaces:**
- Consumes: Tasks 1, 2, 5.
- Produces: `class ReviewSession(flight_dir: Path, golden_root: Path, local: LocalSettings, tiles_for=None)`:
  - attributes `candidates`, `refs: List[Reference]`, `golden_versions: Dict[str, str]`, `log_path = flight_dir / "decisions.jsonl"`, `summary_path`, `grid`, `zoom`, `engine`
  - `active_ref() -> Reference`, `set_active(ref_id)`, `current_screen() -> List[Candidate]`, `members(cid) -> List[Candidate]` (photo order: `frame_index`, then stem), `commit(labels, unsure=(), single_rejects=()) -> DecisionRow` (writes the row before advancing; rollback on write failure, as v1), `undo() -> bool`, `seed_candidates() -> Dict[str, List[Candidate]]`, `frame_path(c)`, `write_summary() -> dict`, `done`, `refresh_provisional()`, `set_grid()`
  - Resume: first row's `golden_versions` and `candidates_version` must match (else `ContractError`), active ref and zoom from the last row.
  - Default active ref: first ref of class `turtle`, else the first ref.
  - Summary: `{flight, screens, tiles_shown, groups_decided, sightings_seen, sightings_carried, by_label: {label: {groups, seen, carried}}, turtle_groups_by_line: {line: n}, turtle_groups: n, turtle_between_lines: {radius_m: 15, max_possible_repeats, range: [lo, hi]}, single_rejects, unsure_groups, no_pose_groups, seconds_per_screen}`; turtle = labels whose reference class is `turtle`; between-line range from group mean `e`,`n` (omitted with a note when positions are missing). Never coordinates.

- [ ] **Step 1: Failing tests** (names fixed; bodies use the fixture flight):
  - `test_new_session_defaults_to_first_turtle_ref_and_writes_v2_rows`
  - `test_resume_replays_to_same_screen` (mixed labels, ✕, unsure, a set_active between screens, an undo; reopen → same `current_screen`, same active ref)
  - `test_resume_uses_logged_golden_versions` (add `turtle/v4` after starting → reopen still on `v3`; delete `v3` → `FileNotFoundError` naming it)
  - `test_summary_counts_turtle_groups_by_line_and_range` (two lines, one animal near the line boundary → `range == [total - 1, total]`; no coordinate keys anywhere in the dict: assert no value is a float > 1000)
  - `test_failed_append_does_not_skip_a_screen` (port v1's)
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS; remove the remaining Task 1 skips except window tests.
- [ ] **Step 5: Commit and push** (`feat(review): per-flight session over all classes, turtle-count summary`).

---

### Task 7: Window v2

**Files:**
- Modify: `symsorter/ui/review_window.py`; `README.md` (Review session section)
- Test: `symsorter/tests/test_review_window.py` (replace T/R/class-picker tests; keep zoom, hover, box, neighbour, veil tests adapted)

**Interfaces:**
- Consumes: Task 6 `ReviewSession`.
- Produces (methods tests call; widgets stay private): `ReviewWindow.stamp(i)`, `stamp_range(i)`, `toggle_unsure(i)`, `clear_screen()`, `commit()`, `explode(i) -> _GroupPopup`, `_GroupPopup.toggle_reject(member_id)`, `select_ref(ref_id)`, `stamps() -> Dict[str, str]`, `single_rejects() -> Set[str]`, `unsure_ids()`; `open_review_session_dialog(parent, flight_dir=None)` (no class argument; golden root = `flight_dir.parent / "golden"`).
- Behaviour (spec §Keys and clicks, §The window): click stamps/unstamps/restamps with the active label; Shift-click stamps the range from the last clicked tile; right-click opens the group popup (sightings in photo order at tile size, wrapping; click toggles ✕; Esc or outside click closes); U toggles unsure on the tile under the pointer; Delete clears stamps, unsure and ✕ on the screen; Enter commits (ignored while loading or when the screen is empty); a double-click on a tile does the same, after undoing the stamp change its first click made; Z undoes. Stamp = blue veil + label in white capitals, hidden under the pointer; ✕ badge on a tile whose group has a ✕. Strip: refs grouped by class, label under each, active outlined; clicking one calls `select_ref`. Empty screen for the active ref → message "Nothing left for <label> in its score range: click another reference." Header shows screen, groups left, turtle groups so far.

- [ ] **Step 1: Failing tests:**
  - `test_click_stamps_active_label_and_restamps` (stamp tile 0 with turtle_deep; select waves ref; click tile 0 → waves; click again → unstamped)
  - `test_shift_click_stamps_range`
  - `test_enter_commits_labels_and_rejects_unstamped` (check the v2 row: labels, carried rejected)
  - `test_enter_ignored_when_screen_empty`
  - `test_double_click_commits_like_enter` (stamp tile 1; double-click tile 0 → row.labels has only tile 1; tile 0 rejected)
  - `test_explode_shows_group_and_reject_one_sighting` (popup lists all members; toggle one; Enter → row.single_rejects)
  - `test_delete_clears_stamps_unsure_and_rejects`
  - `test_stamp_text_hidden_under_pointer` (tile pixmap differs between hovered and not; label text present only when not hovered — compare to an unstamped tile render)
  - `test_strip_shows_labels_and_select_ref_changes_next_screen`
  - `test_dialog_opens_flight_without_class_question`
- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen ... pytest -q symsorter/tests/test_review_window.py` → FAIL.
- [ ] **Step 3: Implement**; update the README key table and file layout (`<flight>/decisions.jsonl`).
- [ ] **Step 4: Run** the whole suite → PASS (no skips left).
- [ ] **Step 5: Commit and push** (`feat(review): window v2 - reference strip, stamps, group popup, Enter/Delete`).

---

### Task 8: Simulate v2

**Files:**
- Rewrite: `symsorter/review/simulate.py`; Modify: `symsorter/cli.py` (`review_simulate`)
- Test: `symsorter/tests/test_review_simulate.py`

**Interfaces:**
- Produces: `simulate(engine: ReviewEngine, truth: Mapping[str, str], ref_for_label: Mapping[str, str]) -> dict` — perfect reviewer: on each screen, for every label present in the truth of shown tiles, `set_active` its reference before stamping (the active ref for the next screen = the ref of the most frequent truth label on this screen, else stays); stamps shown tiles with their truth label when that label has a reference, leaves others unstamped. Returns `{"screens", "groups": {50: n, 80: n, 95: n, 100: n}, "sightings": {...}, "carried_wrong": n}` for truth labels starting `turtle` (`carried_wrong` = carried sightings whose truth label differs). CLI: `review-simulate FLIGHT_DIR --golden-root PATH --truth labels.json --tiles 18`.

- [ ] **Step 1: Failing test** `test_simulate_reaches_all_turtle_groups_and_counts_wrong_carries` on a fixture flight with one group mixing a turtle and a rock (carried_wrong == 1).
- [ ] **Steps 2–4:** run → FAIL, implement, run → PASS.
- [ ] **Step 5: Commit and push** (`feat(review): v2 perfect-reviewer simulation`).

---

### Task 9: Day-one libraries and LAKE flights on deepthinker (data, not repo code)

Scripts go in `~/proj/review/build_v2/` (not the repo). GPU may be off the bus: encode on CPU (`CUDA_VISIBLE_DEVICES=`).

- [ ] **Step 1: LAKE pose table** `~/proj/review/build_v2/lake_pose.py` → `lake_pose.csv`: from `LAKE/location.csv` and `AU_LAKE_..._survey_area_data.csv` (the same fields `~/proj/georef_check/fit_lake.py` and `count_models.py` use): easting/northing = `ImageEasting/ImageNorthing`, `h = RelativeAltitude + per-flight GNSS→AHD offset` (as `count_models.py`; needs `pyproj` with `PROJ_NETWORK=ON`), yaw = GimbalYawDegree, tilt = GimbalPitchDegree as stored there, roll 0, calibration and k's from the same file, time from TimeStamp. Check: re-project the reviewed human marks and confirm `height_check` drift < 3% with `group_sightings.py`.
- [ ] **Step 2: Libraries.** `turtle/v3`: pick 5 deep + 5 surface train-side, non-GRAV turtle crops (view from `thumb_roi.csv` `view` column; the `build_golden.py` k-means approach per view), labels `turtle_deep` / `turtle_surface`. `waves/v2`: waves v1 items with `"score_range": "auto"` and no `score_weight`. Write a README line per library.
- [ ] **Step 3: Rebuild LAKE** (run C, floor 0.2, unchanged detections) with `review-build --pose lake_pose.csv --new-version` into `~/proj/review/LAKE_20230502T1441`, and the hybrid flight (`~/proj/review_hybrid/build_hybrid.py` re-run against the grouped candidates, keeping `group`).
- [ ] **Step 4: Simulate** both with Task 8 (truth: reviewed human marks per candidate as `turtle_deep`/`turtle_surface` for the run C flight; `october_labels.json` mapped `turtle-deep`→`turtle_deep` etc. for the hybrid). Report screens to 50/80/95/100% of turtle groups against v1 (12/40/123 for run C; 13/26/37/51 hybrid), the number of groups, and `carried_wrong`.
- [ ] **Step 5: Board DONE** with the branch, the numbers, and the GUI checklist for Nick: strip and labels, stamping and restamping, Shift-click, right-click popup and ✕, U, Delete, Enter, Z, hover hiding the stamp, resume.
