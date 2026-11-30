# Dropcam window: pick the best bottom frame per station

**Status:** approved by Nick 2026-11-30.

## Intent

Nick has drop-camera surveys: a folder of full-size frames (e.g. `/Volumes/turtle_apfs/UlmeraGeoff08May2025`,
1,125 JPGs, 7296×5472). At each station the crew photographs a clipboard with the station details
written on it, then drops the camera and takes several bursts on the bottom. For **analysis**, each
station needs **one best frame, and it must be a picture of the bottom** (never the boat, the
clipboard, or murky water column).

Nick doesn't want to manage station names: the clipboard photo *is* the station label, and it stays
attached to the pick.

## What the data looks like (checked on UlmeraGeoff08May2025)

- Filenames: `DJI_20250508093908_0162_D_001.JPG`. `0162` is the **group number**; `_001`…`_009`
  are the frames in it.
- **A group is one burst of 9 near-identical frames** (125 groups × 9).
- **A station is a run of groups**: a clipboard group, then usually 3–4 bottom groups, then the next
  clipboard. E.g. 0162 clipboard "002", 0163–0165 bottom; 0166 clipboard "003", 0167–0170 …
- The boat also appears mid-station (0190 is on deck), and some groups are murky water (0207–0213).

## Workflow

1. **Sort (existing SymSorter).** Encode the folder (done: `encoding_dinov3_000.npz`), then sort
   frames into classes in the main window, using similarity. Nick's classes are his own; suggested:
   *clipboard*, *boat / out of water*, *bottom*, *water column*. Save → `classifications.json`.
2. **Pick (new Dropcam window).** File › Open Dropcam Folder… (or `symsorter-gui --dropcam DIR`).
   The window splits the frames into stations and Nick picks the best bottom frame of each.
3. **Export** a CSV and a folder of best frames for analysis.

## The Dropcam window

```
 Station 3 / 31   clipboard group 0166      status: picked ✓      [◀ prev] [next ▶]
 ┌──────────────────┐  ┌────────────────────────────────────────────────────────┐
 │  clipboard photo │  │ 0167  ▢ ▢ ▢ ▢ ★ ▢ ▢ ▢ ▢     (one row per bottom group;     │
 │  (zoomable, so   │  │ 0168  ▢ ▢ ✗ ▢ ▢ ▢ ▢ ▢ ▢      9 frames per row; ★ = pick,   │
 │  the writing is  │  │ 0169  ▢ ▢ ▢ ▢ ▢ ▢ ▢ ▢ ▢      ✗ = knocked out, dim = not     │
 │  readable)       │  │ 0170  ✗ ✗ ✗ ✗ ✗ ✗ ✗ ✗ ✗      bottom, unpickable)           │
 └──────────────────┘  └────────────────────────────────────────────────────────┘
 ┌──────────────────────────── large preview of the current frame ───────────────┐
 └────────────────────────────────────────────────────────────────────────────────┘
```

- **Two ways to choose, both supported:** click / Enter **picks** a frame (★); **X knocks out** a
  frame, **Shift+X** a whole group. When only one pickable frame is left un-knocked-out, it
  becomes the pick automatically, **only as a result of a knock-out** Nick made. A station that
  starts with a single bottom frame shows it as the suggestion, still to be confirmed. U undoes a
  knock-out (and any auto-pick it caused).
- **Only frames classed as bottom can be picked.** Other frames in the station are shown dimmed
  for context but can't be picked or knocked out.
- **Suggested pick:** the sharpest bottom frame (variance of the Laplacian on a downsampled
  greyscale image, computed in the background) is outlined as a suggestion. It is not saved as the
  pick until Nick confirms it (Enter, or click).
- **Station photo:** the sharpest frame of the clipboard group(s) is shown and exported by default;
  clicking another clipboard frame makes it the station photo (stored per station).
- **Station status:** *unreviewed*, *picked*, or *no usable frame* (key 0; e.g. every bottom shot
  is murky). The title shows how many stations are done.
- **Navigation:** arrow keys move between frames, N / PageDown next station, P / PageUp previous,
  "next unreviewed" button. Hold Space to see the preview full-window (matches existing habits
  loosely; exact keys are the builder's call where not listed here).

## How stations are formed

- **Group number** comes from a **regex** with one capture group, applied to each filename.
  Default `_(\d{4})_D_\d+\.JPG$` (case-insensitive). Set in the window's Settings and saved with
  the picks. Files the regex doesn't match are listed as ignored, with a count.
- Groups are ordered by the timestamp in the filename (the `YYYYMMDDhhmmss` before the group number, when present), then by group number, so a counter rollover or a second card keeps order. Frames within a group by filename.
- A group is a **clipboard group** if most of its frames are classed as the clipboard class.
  A **new station starts at each clipboard group** (consecutive clipboard groups merge into one
  station start). A station's **key is its first clipboard group number**. Groups before the first
  clipboard form a station keyed `none`, labelled "no clipboard".
- Settings choose **which class is the clipboard** and **which class(es) are pickable** (default:
  match class names containing "clipboard" and "bottom"; Nick confirms on first open).
- Frames with no class yet are treated as unpickable and counted in a warning ("37 frames not
  sorted").
- The `hidden` flag in `classifications.json` is **ignored** (builder's call, Nick didn't specify):
  a hidden frame classed as bottom is still pickable. Easy to change later.
- The window reads the **saved** `classifications.json` (Nick saves in the main window first). It
  reloads when the window regains focus and the file's mtime has changed, and has a Reload button.
  It can open without the main window.
- **Picks follow their frame across re-sorts.** Picks are stored with the station key *and* the
  picked filename. On reload each stored pick is re-attached to whichever station now contains its
  frame. If two picks land in one station, the station goes back to *unreviewed* with both frames
  marked as candidates. If a picked frame is no longer pickable, the station goes back to
  *unreviewed* and the old pick is shown as a flag. Picks are never silently dropped; unattachable
  ones (file gone) are listed in the window. Knock-outs are stored per filename, so they survive too.

## Storage and outputs

- **`dropcam_picks.json`** next to the images (the window's own file; `classifications.json` is
  only read, never written). Holds: settings (regex, clipboard class, pickable classes), and per
  station keyed by clipboard group: status, picked file, knocked-out files, who/when. Saved on
  every change (atomic write).
- **Sharpness cache** `dropcam_sharpness.json` next to the images (filename → score), so it is
  computed once.
- **Export** (button, and CLI `symsorter dropcam-export DIR`):
  - `dropcam_picks.csv`: station index, clipboard group, clipboard file, status, best file,
    best group, sharpness, capture time (EXIF DateTimeOriginal), station photo file.
  - optional `best_frames/` folder: a copy of each picked frame named
    `S03_g0166__<original filename>`, plus its station photo `S03_g0166__clipboard.JPG`, so the
    analyst can read the station details next to the frame.

## Approaches considered

1. **Separate Dropcam window in SymSorter (chosen by Nick).** Reuses image loading and the
   sorting already in `classifications.json`; logic can be tested headless like Slice review.
2. Grouped mode in the main thumbnail grid: one window, but changes the most fragile part of the
   app for every workflow.
3. Standalone app: independent, but loses SymSorter's sorting and similarity.

## Constraints

- Frames are 40 MP. Thumbnails must use Pillow's JPEG draft mode (decode at reduced scale) off the
  UI thread; never hold more than a few full-size frames in memory.
- Keep logic out of widgets: a pure `symsorter/dropcam/` package (station grouping, pick state,
  export) with pytest coverage; a thin Qt window in `symsorter/ui/dropcam.py`, tested headless with
  `QT_QPA_PLATFORM=offscreen`, like `ui/slice_review.py`.
- `classifications.json` format unchanged. No marine_objects contract is touched.

## Goals / non-goals / anti-goals

- **Goal:** one confirmed bottom frame (or an explicit "no usable frame") per station, exported
  with its clipboard photo, fast enough to do 30 stations in a sitting.
- **Non-goals:** reading the clipboard (OCR), station names, GPX matching, the analysis itself,
  changing classes from inside the Dropcam window (re-sort in the main window).
- **Anti-goals:** a pick that isn't a bottom frame; a pick silently changing because of the
  suggestion; losing picks when the sorting is redone.

## Left to the builder

Exact layout proportions, colours, thumbnail size, key choices not listed above, how the sharpness
score is shown, and the Settings dialog's look.

---

## Revision 2026-11-30 (evening): groups, not stations — approved by Nick

After using it, Nick dropped stations. **Each regex group number is the unit** ("each group is
the station"), and within a group he picks **one frame per class**.

- The window steps through groups (time order, regex as before), one group at a time.
- Inside a group: one row per class (pick classes first, in Settings order; other classes and
  unsorted frames dimmed, not pickable).
- One pick per (group, class). Click/Enter picks (replaces that row's pick); X knocks out; the
  last un-knocked frame of a row becomes its pick (auto, only via knock-out); 0 marks the current
  row "none usable" (second press if the row has a pick); U undoes a knock-out.
- After a pick the cursor moves to the next unresolved row of the group.
- Suggestion = sharpest frame of the row, outlined, never saved without a confirm.
- Group status: done when every pick class present has a pick or is none-usable; partial; or
  unreviewed.
- Settings: group regex + which classes are picked (default all).
- Picks are stored by file; their group and class are derived on load, so re-sorting moves them.
  Two picks landing in one (group, class) → conflict (red), neither counts; a pick whose frame is
  no longer a pick class → flagged. Nothing is silently dropped.
- Export CSV: one row per group: `group_index, group, status`, then per pick class
  `<class>_status, <class>_file, <class>_sharpness, <class>_capture_time`.
  Optional `best_frames/G<group>__<class>__<frame>`.
- Gone: stations, the clipboard class, station photo. A version-1 `dropcam_picks.json` is moved
  aside to `dropcam_picks.v1.json` (never deleted).
