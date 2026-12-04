# Brief: Human-in-the-loop review tool for turtle detection in drone imagery

**For:** brainstorming / design session
**Hardware:** local workstation with an RTX 4090 (24 GB VRAM)
**Context:** blue carbon / marine survey work. Drone flights over coastal and shallow-water sites produce roughly 3,000 thumbnails per flight. The goal is accurate counts of turtles (and later other classes such as rays), and a growing, verified training set for a YOLO detector.

---

## 1. Goal

Build a review tool and workflow where:

1. YOLO proposes candidate objects on each flight.
2. A human reviewer looks at **every thumbnail exactly once** and makes a final decision.
3. Thumbnails are **sorted by embedding similarity** so targets cluster together, which makes review fast and accurate.
4. Verified labels feed back into YOLO training (iterative self-training with a human check).
5. Each flight ends **fully labelled**, which gives real ground truth for measuring recall and precision.

## 2. Decisions already made

### Core rule
- **View once.** Every thumbnail is shown to a person once, gets a final decision, and leaves the pool. Nothing is removed from the pool without being seen.
- Reviewing ~3,000 thumbnails per flight is considered acceptable effort (about 1–2 hours).

### Thumbnails
- Thumbnails are **YOLO detection crops**, with YOLO run at a low confidence threshold (around 0.05–0.15) for high recall.
- **Two crops per detection:**
  - **Context crop** (~244 px) for **display**, so the reviewer can see surroundings (boats, beach vegetation, wave lines). Draw a centre marker or box to show which object the thumbnail is about.
  - **Tight crop** (object box plus a small margin) for **embedding**, so small turtles aren't swamped by background.
- **All crops are square**, centred on the box with the side set by the box's longer side plus a margin, so differences in box aspect ratio don't distort the object when it's resized.
- **Background is informative:** turtles are usually found on similar backgrounds, and polygons gave little gain over boxes, so including context doesn't appear to hurt. Risk: shortcut learning. Turtles on unusual backgrounds (sand, deep water, rubble) may rank low, and empty patches of typical turtle habitat may rank high. Include an unusual-background turtle in the golden set and track where such turtles rank in sort tests.
- Keep a mapping from every thumbnail to its source image and pixel/geo coordinates, for writing YOLO labels and avoiding double counts across overlapping frames.

### Review is one class at a time
- Reviewers search for **one target type per pass** (turtles, then rays, …). It's easier and more accurate.
- **Different people can own different classes.**
- A reject in a class pass means **"not this class"**, not "background". Labels are stored per class: yes / no / unreviewed.
- An image becomes a YOLO background image (empty label file) only once **every** class has been reviewed on it.

### Phases
**Phase 1: golden-negative pass (clutter first)**
- Sort the pool by similarity to **golden negatives**: waves, glint, boats, people, marker buoys, beach vegetation.
- Sort with **context-crop embeddings** (clutter is mostly texture and surroundings).
- Reviewer confirms screens of clutter using named out-of-class labels (`wave`, `boat`, `buoy`, …).
- **Exceptions flip:** the reviewer clicks anything that is *not* clutter (turtle, ray, unsure), and it goes **back into the pool**.
- Confirmed out-of-class items are **removed from every reviewer's pool** and added to the golden negatives library.

**Phase 2: class passes**
- Presort the remaining pool using about **5 golden positive thumbnails** chosen to cover variety (surface, submerged/faint, glint, small/distant, other species or angle).
- Score = **max** similarity to any golden positive (not the mean), optionally minus max similarity to golden negatives.
- Sort with **tight-crop embeddings, or tight + context combined.**
- **Screen loop:**
  1. Show one screen of the top-ranked unreviewed thumbnails.
  2. Reviewer clicks the turtles. **Everything else on the screen is rejected** for that class.
  3. All shown thumbnails leave the pool.
  4. The **last confirmed turtle** joins the seed set. Re-sort the remaining pool.
  5. Repeat until the pool is empty.
- The least-similar end of the list is reviewed last as part of the same single pass. It acts as a **completeness check**: record "N tail items checked, M turtles found".

### Key insight from manual testing
- Using the **least similar confirmed turtle** in a bundle as the next seed finds new turtle types (diversity / farthest-point sampling). Near-duplicates add little.

### Shared golden library
- Per-class golden positives and shared golden negatives, curated by experienced reviewers, reused across flights. Each flight's confirmed items can update it.

### Choosing golden thumbnails
- **Aim for coverage, not perfection:** the smallest set that sits close to every kind of turtle while staying away from non-turtles.
- **Certain examples only:** confirmed by an expert or two agreeing reviewers. A doubtful example pulls look-alikes up every sort.
- **Cover the variation:** surface / submerged / partly hidden; glint, murky water, rough sea; large / small; typical and unusual background; species or angle.
- **Choose using the embeddings:** cluster confirmed turtles from past flights (k ≈ 5–8) and take the most central turtle of each cluster, or use farthest-point sampling. An expert then checks for missing types.
- **Test on held-out flights:** turtles in the first N screens. For each golden thumbnail, count how many turtles it ranks highest (none → drop it) and how many false hits it pulls up (many → replace it).
- **Golden negatives:** cluster past false positives, especially rejects that ranked high in turtle sorts, and take the central example of each (wave crest, glint, buoy, fender, person).
- **Versioned** per class (and per site/camera if needed). Record the version used for each flight. Refresh when turtles start ranking low under new conditions.
- **Cold start:** 3–5 clear turtles picked by hand from the first flight, then rebuild the set from confirmed data.

### QA (done by someone or something other than the original reviewer, so view-once still holds)
- **Second-reviewer sample:** 5–10% of thumbnails independently re-reviewed, to measure human recall and inter-rater agreement (percent agreement / Cohen's kappa), including per reviewer.
- **YOLO cross-check:** flag thumbnails where YOLO detects a target but the reviewer rejected it (including Phase 1 "wave" confirmations).
- **Conflict queue:** the same item labelled differently by two reviewers (e.g. turtle vs ray) goes to an expert.
- **"Unsure" button** goes to expert review instead of being forced to yes/no.
- **Undo** for the last screen.
- **Audit log:** who decided what, and when.

### Evaluation
- Keep a **held-out test set** (whole flights or sites, not neighbouring tiles) that is never used for training or tuning, to report true recall and precision.
- If counts are reported, use measured recall to correct for misses.

### Model training
- Keep a **general base YOLO model** trained across surveys.
- Optionally **fine-tune a copy per survey** (few epochs, low learning rate), checked against held-out flights from that survey.
- Phase 1 rejects and look-alike class rejects are **hard negatives**. They're valuable.
- Consider giving `boat` and `person` their own YOLO classes.
- Reviewer screen-rejects are *implicit* negatives. Consider lower training weight or spot-checks.

## 3. Open questions for the session

1. **Embedding model:** DINOv2 vs CLIP / SigLIP vs others for small marine objects in aerial imagery? Which size fits comfortably on a 4090 for ~3,000 crops per flight?
2. **Ranking method:** raw max-cosine to golden sets vs a small classifier (logistic regression on tight + context embeddings) retrained after every screen. Is it fast enough to feel instant?
3. **How to combine tight and context embeddings:** concatenate, weighted sum, or learned? How to test it empirically on confirmed labels (turtles in the first N screens; waves mixed in)?
4. **UI:** web app (FastAPI + simple front end?) vs desktop app. Screen size, keyboard shortcuts, click-to-mark, confirm-screen key, undo.
5. **Multi-reviewer setup:** shared pool across people; class ownership; live removal of out-of-class items from everyone's queue; locking so two people don't get the same screen at once.
6. **Storage:** schema for thumbnails, crops, embeddings, per-class labels, reviewer, timestamps, golden library, audit log. SQLite vs Postgres; embeddings in a vector index (FAISS) or just numpy arrays per flight?
7. **Duplicates:** grouping the same turtle across overlapping frames *without* breaking view-once (show as a group? auto-link after confirmation?).
8. **Fixed objects** (moorings, buoys): use GPS to pre-flag them on later flights while still showing them once.
9. **Export:** writing per-class decisions back to YOLO-format labels on full images or tiles; handling background images.
10. **YOLO specifics:** version, `imgsz` and tiling so small turtles stay large enough in pixels; low-confidence threshold for candidate generation; retraining cadence.
11. **Reporting:** per-flight summary: counts per class, tail-check result, second-reviewer agreement, YOLO-vs-human disagreements, estimated recall.
12. **Reviewer ergonomics:** session length / break prompts (fatigue), screen size so every tile really gets looked at.

## 4. Constraints and preferences

- Runs **locally** on the 4090 box; imagery stays local.
- Reviewers focus on **one class at a time**.
- **View once** is a hard rule; any automation that would remove items unseen is out.
- Prefer simple, transparent ranking that a reviewer can understand.
- This fits a wider project building AI skill files for blue carbon work, so documented, repeatable procedures are a plus.
