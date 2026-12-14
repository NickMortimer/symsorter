# Marks register: pose probe on LAKE (plan 2, Task 5)

Run 2026-12-14 on `LAKE_20230502T1441` only. Nothing written to the survey
folder. No coordinate or height appears here.

## The table

- `survey_csv` finds one file, `AU_LAKE_20230502T1441_survey_area_data.csv`:
  2,316 rows, 93 columns.
- Image-name column: `NewName`. Stems match the picture files exactly:
  matched 2,316, table-only 0, folder-only 0.
- All of these are present and filled on every row: `Latitude`, `Longitude`,
  `LatitudeMrk`, `LongitudeMrk`, `Easting`, `Northing`, `RelativeAltitude`,
  `AbsoluteAltitude`, `GimbalYawDegree`, `GimbalPitchDegree`,
  `GimbalRollDegree`, `FlightYawDegree`, `RtkFlag`, `DewarpFlag`, `DewarpData`,
  `CalibratedFocalLength`, `CalibratedOpticalCenterX`,
  `CalibratedOpticalCenterY`, `ImageWidth`, `ImageHeight`, `DateTimeOriginal`.
- Also present: `UtmCode` (32749 on every row), `EastingMrk`, `NorthingMrk`,
  `EllipsoideHightMrk`, `UTCTimeMrk`.

## The flags

- `RtkFlag`: 16 on all 2,316 (no RTK solution).
- `DewarpFlag`: 0 on all 2,316 (uncorrected photos).
- `DewarpData` parses with `parse_dewarp` on all 2,316; one distinct value.
- exiftool on the first photo returns all nine tags asked for; its `RtkFlag`
  and `DewarpFlag` equal the table row.

## The projection

- `to_utm` gives `EPSG:32749`, the same code as the table's `UtmCode`.
- `to_utm(LatitudeMrk, LongitudeMrk)` against the table's `Easting`/`Northing`:
  largest 0.21 m, median 0.12 m. Under the 1 m stop limit.
- `to_utm` of the `Mrk` columns against `to_utm` of the plain columns: largest
  0.21 m, median 0.12 m. So the table's `Easting`/`Northing` were made from the
  plain (rounded) columns; the `Mrk` columns are the better source.

## The calibration: the photo carries two that disagree

- `DewarpData` focal length differs from `CalibratedFocalLength` by 3.8 px on
  every photo.
- `DewarpData` optical centre differs from `CalibratedOpticalCenter` by up to
  20.9 px on every photo: the `Calibrated*` centre is the exact image centre;
  `DewarpData` has an offset.
- `DewarpData` has non-zero tangential terms (p1, p2) on every photo.
  `parse_dewarp` drops them. Their effect at the image corner is given in the
  controller's ledger; radial distortion is much larger.

Consequence for Task 6: for an uncorrected photo, `photo_metadata` calibration
must come from `DewarpData` (as the plan says), never from `Calibrated*`. The
pose row should record which of the two it used.

## Decision

No stop condition met: name column is `NewName`; every required column is
present; `DewarpFlag` is 0 or 1; projection agrees within 1 m. Column names all
match Task 6's `TABLE_COLUMNS` as far as this probe covers. Go on.
