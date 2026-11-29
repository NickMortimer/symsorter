# Final fixes report

Command: `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest symsorter/tests -q --deselect symsorter/tests/test_basic.py`
Final GREEN: 275 passed, 6 deselected (baseline 252). Each item's tests were run RED before the code change (AssertionError/AttributeError/missing key), GREEN after.

1. Unreadable JSON. `draft_eligibility` returns "unreadable" (file exists, not a dict); `write_labelme_json` atomic (mkstemp + os.replace, temp cleaned on error); batch key `unreadable_json`; merge counts `skipped_has_outline`.
   Tests: test_eligibility_unreadable_json, test_write_labelme_json_atomic_no_temp_left, test_write_labelme_json_failure_keeps_original, test_unreadable_json_counted_not_drafted, test_merge_never_overwrites_corrupt_json.
   RED: 6 failed before implementation (e.g. eligibility returned "eligible", merge overwrote file).
2. SAM no-mask. Polygons with truthy `flags["fallback"]` (flag name confirmed in backends.py: "fallback": "box") not written; key `sam_no_mask` counted per polygon; thumb with none left is not drafted.
   Tests: test_sam_fallback_polygon_not_written, test_fallback_neighbour_dropped_own_kept.
3. Diagnostics. Refactored per-thumb body into `_draft_one`; `frame_error` (repr in detail) vs `window_mismatch`; `skipped.jsonl` in zip; stderr echo for frame_error/sam_failed; progress every PROGRESS_EVERY=100; abort after MAX_CONSECUTIVE_SAM_FAILURES=20 (counter resets on any non-sam_failed thumb that reaches SAM stage... in practice any non-failed skip/draft), report `aborted` always, `last_error` only when aborted, command returns 1.
   Tests: test_frame_error_vs_window_mismatch, test_skipped_jsonl_detail_null_for_plain_skips, test_sam_failed_logged_and_echoed, test_abort_after_consecutive_sam_failures, test_not_aborted_report_and_cli_exit, test_command_returns_1_when_aborted, test_progress_line_every_100, test_report_has_all_keys (updated).
4. Redo only untouched drafts. Eligibility requires every polygon unlocked, source roi_box_sam, not edited. Viewer save sets flags["edited"]=True on moved/new polygons (loaded points kept in refresh). Help text updated in cli.py.
   Tests: test_eligibility_redo_only_untouched_sam_drafts, test_eligibility (updated), test_merge_redo_skips_edited_draft, test_merge_redo_replaces_unlocked (flags updated), test_help_redo_text, test_viewer_save_marks_moved_polygon_edited, test_viewer_save_marks_new_polygon_edited.
5. Banner: "unknown" uses muted amber style (_BANNER_STYLE_NOTE); test_viewer_unknown_banner_style_muted.
6. survey_status catches KeyError; test_viewer_survey_status_missing_csv_column.
7. Merge `bad_entry` key; test_merge_bad_entry_counted_and_continues, test_merge_bad_entry_in_folder_source.
8. Comment added in frame_index.find.
9. Docstring moved above guard in sam_from_imported_boxes.
README updated (new keys, skipped.jsonl, abort, redo, bad_entry).

Note: test_viewer_survey_status_missing_csv_column was not RED before the fix in my first attempt (CSV had no status column so rows were skipped); I corrected the CSV to include status. Not independently re-verified RED after correction.
