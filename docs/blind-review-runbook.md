# Blind review run-book (coordinator)

How to take the blind skill review from "tools built" to "four reviewers' answers back", using a shared folder.
For Nick. Reviewers get the separate reviewer guide (see step 3).

Design: `docs/superpowers/specs/2026-12-05-blind-skill-slices-design.md`. Stages: `docs/superpowers/plans/2026-12-05-skill-review-roadmap.md`.

## Where things stand (12 Dec 2026)

| Item | State |
|---|---|
| Frozen detector | r03c, `~/proj/models/frozen/r03c-266be6b17ab8/model.json` |
| Reviewers | Registered in `~/proj/slices/reviewers.jsonl`: R-2MZM, R-N7X8, R-377M, R-BAKN. Nick (R-DFYP) adjudicates. |
| Sealed scoring (stage 5) | 35 of 62 sealed flights scored, in `~/proj/slices/sealed_dets` (the 35 listed in `sealed_first.txt`) |
| Blind set (stage 6) | Not made |
| Review app builds | Not yet built or tried on a real Mac or Windows machine |
| Shared-folder Pull/Push | Tested only against a temp folder in pytest |

## 1. Build the review app (work machine, Monday)

From a checkout of `main`:

```bash
bash scripts/build_mac.sh            # -> dist/SymSorter-Review-<version>-<arch>.dmg
```
```powershell
.\scripts\build_windows.ps1          # -> dist\SymSorter-Review-<version>-win64.zip
```

Build the Mac app on the chip the reviewers use (Apple or Intel); the script builds for the machine it runs on.
Install each build on a machine that has never had Python or SymSorter on it and check that it opens.

## 2. Try the shared folder with LAKE (no sealed data)

Do this before the real set exists. LAKE is unsealed, so nothing here can leak.

1. Make the shared folder (OneDrive/SharePoint synced folder or a network drive). Call its path `SHARE`.
2. Copy the LAKE dot project into it, renamed so the app lists it for your id:
   ```bash
   rsync -a deepthinker:proj/slices/lake_dot_v2/review_v2/ "SHARE/reviewer-R-DFYP-lake0001/"
   ```
3. In SymSorter Review: **Settings…** → Reviewer id `R-DFYP`, Mode **Shared folder**, Location `SHARE`.
4. **Pull…** → the LAKE project is listed → pull it. It lands in `~/SymSorter Review/`.
5. **Dots / adjudication…** → do five slices → close.
6. **Push…**. Then check in `SHARE`:
   - `reviewer-R-DFYP-lake0001/review.jsonl` has your five rows;
   - `returns/R-DFYP_<time>_review.jsonl` exists (the audit copy, never overwritten).
7. Repeat steps 3 to 6 on the other operating system.

Things to watch for: OneDrive "files on demand" leaving slices as placeholders (set the folder to "always keep on
this device"); a second Push after more slices must extend the same `review.jsonl`; Pull on a machine that already
has answers must not overwrite them.

## 3. Send the reviewer guide

The guide is one HTML file with example pictures: `~/proj/slices/reviewer_guide/reviewer-guide.html` on deepthinker
(text in `guide_body.html`, pictures in `examples/`, rebuilt with `python build_guide.py`). Before it goes out:

- confirm the surface/deep rule in section 4;
- confirm or replace each example picture (they are grouped by the old sorted labels);
- remove the draft box at the top;
- put the file in `SHARE` and send reviewers the link with their id and the installer.

Examples come from open surveys only. Never add a picture from a sealed survey or from the blind set.

## 4. Finish the sealed scoring (deepthinker, needs the GPU)

```bash
cd ~/code/symsorter
.venv/bin/python scripts/blind/score_sealed.py \
  --surveys SURVEYS.txt \
  --survey-root /mnt/raid/fielddata1/Nick/turtle_stuff/surveys \
  --card ~/proj/models/frozen/r03c-266be6b17ab8/model.json \
  --dets-dir ~/proj/slices/sealed_dets
```

`SURVEYS.txt` is the full list of surveys the set is drawn from. The run resumes: flights already complete are
skipped. It prints counts only. About 15 minutes per survey.

## 5. Draw the blind set (deepthinker)

Dry run first. It prints the cells per stratum and what the budget would take, and writes nothing:

```bash
symsorter blind-slices \
  --surveys SURVEYS.txt \
  --survey-root /mnt/raid/fielddata1/Nick/turtle_stuff/surveys \
  --dets-dir ~/proj/slices/sealed_dets \
  --golden-root ~/proj/review/golden \
  --predictor-card ~/proj/models/frozen/r03c-266be6b17ab8/model.json \
  --reviewers R-2MZM,R-N7X8,R-377M,R-BAKN \
  --gpg-recipient KEYID \
  --out ~/proj/slices/blind_v1 \
  --dry-run
```

Then the same command without `--dry-run`. Defaults: 1,900 unique slices, 25% reviewed by two people, so about 600
each. The command prints counts and an effort table only. `--out` must not exist. The slice-to-frame key is
encrypted to `KEYID`; keep the private key off deepthinker's shared areas and do not decrypt it until stage 9.

Decide before the real run: which gpg key, and whether the budget stays at 1,900.

## 6. Hand out and collect

1. Copy only the four `reviewer-R-…` folders from `~/proj/slices/blind_v1` into `SHARE`. Nothing else from the set
   folder goes there: no key, no report, no manifest.
2. Each reviewer: Settings (their id, Shared folder, `SHARE`), Pull, review, Push after every session.
3. Progress: count the rows in each `SHARE/reviewer-…/review.jsonl`. Do not open the slices next to the answers
   while the review is running if you can avoid it; you adjudicate later.
4. When a reviewer is done, copy their folder's `review.jsonl` and their files under `SHARE/returns/` back to
   `~/proj/slices/blind_v1/` on deepthinker.
5. A Push that is refused with "the copy at the source has answers this machine doesn't" means two machines
   reviewed the same project. The audit copies under `returns/` hold both; do not delete anything, sort it out by
   hand.

## 7. After the review

Adjudication (`symsorter adjudication-build`, then the reviewers' subsets with `adjudication-subset` and
`adjudication-agreement`) and the analysis follow `docs/superpowers/plans/2026-12-06-adjudication.md` and
`2026-12-06-analysis.md`. The final model is scored once against the set, and that use is appended to
`benchmark_uses.jsonl`.
