from __future__ import annotations

import pytest

from symsorter.outline.frames import RoiIndex
from symsorter.outline.survey_lists import (
    SurveyLists,
    blocked,
    flights_from_ids,
    read_id_list,
    thumb_status,
)

ROI_HEADER = "view,crop_basename,flight,x1,y1,x2,y2,confidence,class_name,original_image,status"


def test_flights_from_ids():
    assert flights_from_ids(["AU/MANGB/MANGB_20201029T1059", " X_1/ ", ""]) == {
        "MANGB_20201029T1059", "X_1"}


def test_status_for_flight():
    lists = SurveyLists(sealed=frozenset({"S_1"}), dropped=frozenset({"D_1", "S_1"}))
    assert [lists.status_for_flight(f) for f in ("S_1", "D_1", "O_1", None)] == [
        "sealed", "dropped", "open", "unknown"]


def test_blocked():
    assert [blocked(s) for s in ("sealed", "dropped", "open", "unknown")] == [
        True, True, False, False]


def test_read_id_list_skips_comments(tmp_path):
    p = tmp_path / "ids.txt"
    p.write_text("# x\n\nAU/A/A_1\n")
    assert read_id_list(p) == {"AU/A/A_1"}


def test_read_id_list_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_id_list(tmp_path / "nope.txt")


def test_from_files_lenient_missing(tmp_path):
    lists, notes = SurveyLists.from_files(tmp_path / "nope.txt", None, strict=False)
    assert lists == SurveyLists() and len(notes) == 1


def test_from_files_lenient_empty(tmp_path):
    p = tmp_path / "empty.txt"
    p.write_text("# nothing\n")
    lists, notes = SurveyLists.from_files(None, p, strict=False)
    assert lists == SurveyLists() and len(notes) == 1


def test_from_files_strict_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        SurveyLists.from_files(tmp_path / "nope.txt", None, strict=True)


def test_from_files_reads_both(tmp_path):
    s, d = tmp_path / "s.txt", tmp_path / "d.txt"
    s.write_text("AU/A/A_1\n")
    d.write_text("AU/B/B_1\n")
    lists, notes = SurveyLists.from_files(s, d, strict=True)
    assert lists == SurveyLists(frozenset({"A_1"}), frozenset({"B_1"})) and notes == []


def test_thumb_status_uses_roi_flight(tmp_path):
    csv = tmp_path / "roi.csv"
    csv.write_text(
        ROI_HEADER + "\n"
        "surface,seal.jpg,SEAL_20240101T0900,1,1,2,2,0.5,t,/x/AU/T/SEAL/DJI_0001.JPG,ok\n"
        "surface,bad.jpg,SEAL_20240101T0900,1,1,2,2,0.5,t,/x/AU/T/SEAL/DJI_0002.JPG,fail\n")
    roi = RoiIndex.load(csv)
    lists = SurveyLists(sealed=frozenset({"SEAL_20240101T0900"}))
    assert thumb_status("seal.jpg", roi, lists) == "sealed"
    assert thumb_status("absent.jpg", roi, lists) == "unknown"
    assert thumb_status("bad.jpg", roi, lists) == "unknown"
    assert thumb_status("seal.jpg", None, lists) == "unknown"
