from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

import symsorter.outline.frame_index as frame_index_mod
from symsorter.cli import app
from symsorter.commands import outline_sam_drafts as mod
from symsorter.commands.outline_sam_drafts import run_sam_drafts
from symsorter.outline.backends import DraftPolygon
from symsorter.outline.frame_index import FrameIndex
from symsorter.outline.frames import RoiIndex, crop_window_for_row
from symsorter.outline.survey_lists import SurveyLists

HEADER = "view,crop_basename,flight,x1,y1,x2,y2,confidence,class_name,original_image,status"
KEYS = {"drafted", "polygons", "extra_turtles", "neighbour_cut", "sealed", "dropped",
        "already_outlined", "no_roi_row", "no_frame", "ambiguous_frame", "window_mismatch",
        "sam_failed", "sam_model", "unreadable_json", "sam_no_mask", "frame_error",
        "aborted"}
BOX = (290, 190, 310, 210)


def _name(flight_site: str, n: int) -> str:
    return f"050_DJIP4_RGB_AU_{flight_site}_20240101T09000{n}_000{n}_det_0_turtle_3_224px.jpg"


def _flight(site: str) -> str:
    return f"{site}_20240101T0900"


class World:
    def __init__(self, tmp_path: Path, monkeypatch, sites=("OPEN",)):
        monkeypatch.setattr(frame_index_mod, "MIN_FRAME_BYTES", 1000)
        self.tmp = tmp_path
        self.thumbs = tmp_path / "thumbs"
        self.thumbs.mkdir()
        self.frames_dir = tmp_path / "frames"
        self.frames_dir.mkdir()
        rng = np.random.default_rng(0)
        self.frame = Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8))
        self.lines = []
        self.names = {}
        self.frame_paths = []
        for i, site in enumerate(sites, start=1):
            name = _name(site, i)
            self.names[site] = name
            stem = f"DJI_20240101T09000{i}_000{i}"  # time token needed by FrameIndex
            self.lines.append(f"surface,{name},{_flight(site)},{BOX[0]},{BOX[1]},{BOX[2]},{BOX[3]},"
                              f"0.5,turtle_3,/x/AU/T/{_flight(site)}/{stem}.JPG,ok\n")
            fp = self.frames_dir / f"{stem}.JPG"
            self.frame.save(fp, "JPEG", quality=95)
            self.frame_paths.append(fp)
            self.cut(name)

    def cut(self, name):
        roi = self.roi()
        crop = crop_window_for_row(roi.get(name), (640, 480))
        self.frame.crop((crop.left, crop.top, crop.right, crop.bottom)).save(
            self.thumbs / name, "JPEG", quality=95)

    def roi(self):
        p = self.tmp / "thumb_roi.csv"
        p.write_text(HEADER + "\n" + "".join(self.lines))
        return RoiIndex.load(p)

    def frames(self):
        lst = self.tmp / "frames.txt"
        lst.write_text("\n".join(str(p) for p in self.frame_paths) + "\n")
        return FrameIndex.from_list(lst)

    def run(self, lists=SurveyLists(), **kw):
        self.roi()
        out = self.tmp / "drafts.zip"
        rep = run_sam_drafts([self.thumbs], self.tmp / "thumb_roi.csv", lists, self.frames(), out,
                             model=object(), sam_model="fake.pt", device=None, **kw)
        return rep, out


def _fake_sam(monkeypatch):
    def fake(image_path, model=None, *, bboxes=None, **kw):
        x1, y1, x2, y2 = bboxes
        return DraftPolygon([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], "sam", {})
    monkeypatch.setattr(mod, "sam_polygon", fake)


def _read(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        return {n: z.read(n) for n in z.namelist()}


def test_drafts_open_thumb_into_zip(tmp_path, monkeypatch):
    _fake_sam(monkeypatch)
    w = World(tmp_path, monkeypatch)
    rep, out = w.run()
    files = _read(out)
    stem = Path(w.names["OPEN"]).stem
    doc = json.loads(files[f"thumbs/{stem}.json"])
    [shape] = doc["shapes"]
    assert shape["label"] == "turtle" and shape["shape_type"] == "polygon"
    f = shape["flags"]
    assert f["source"] == "roi_box_sam" and f["backend"] == "sam" and f["draft"] is True
    assert f["locked"] is False and f["sam_model"] == "fake.pt" and f["det_index"] == 0
    assert len(f["prompt_box"]) == 4
    assert doc["imagePath"] == w.names["OPEN"] and doc["imageWidth"] == 224
    assert rep["drafted"] == 1 and rep["polygons"] == 1 and rep["extra_turtles"] == 0


def test_skips_sealed_dropped_outlined_unknown(tmp_path, monkeypatch):
    _fake_sam(monkeypatch)
    w = World(tmp_path, monkeypatch, sites=("SEAL", "DROP", "DONE"))
    done = w.thumbs / Path(w.names["DONE"]).with_suffix(".json")
    done.write_text(json.dumps({"shapes": [{"label": "turtle", "shape_type": "polygon",
                                            "points": [[1, 1], [9, 1], [9, 9]], "flags": {}}]}))
    unknown = "050_DJIP4_RGB_AU_NOROW_20240101T090009_0009_det_0_turtle_3_224px.jpg"
    Image.new("RGB", (224, 224)).save(w.thumbs / unknown, "JPEG")
    lists = SurveyLists(sealed=frozenset({_flight("SEAL")}), dropped=frozenset({_flight("DROP")}))
    rep, out = w.run(lists)
    assert (rep["sealed"], rep["dropped"], rep["already_outlined"], rep["no_roi_row"]) == (1, 1, 1, 1)
    assert rep["drafted"] == 0
    assert [n for n in _read(out) if "/" in n] == []


def test_window_mismatch_skipped(tmp_path, monkeypatch):
    _fake_sam(monkeypatch)
    w = World(tmp_path, monkeypatch)
    rng = np.random.default_rng(5)
    Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)).save(
        w.thumbs / w.names["OPEN"], "JPEG")
    rep, _ = w.run(check_window=True)
    assert rep["window_mismatch"] == 1 and rep["drafted"] == 0


def test_sam_failure_counted(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("cuda oom")
    monkeypatch.setattr(mod, "sam_polygon", boom)
    w = World(tmp_path, monkeypatch)
    rep, out = w.run()
    assert rep["sam_failed"] == 1 and rep["drafted"] == 0
    assert [n for n in _read(out) if "/" in n] == []


def test_report_has_all_keys(tmp_path, monkeypatch):
    _fake_sam(monkeypatch)
    w = World(tmp_path, monkeypatch)
    rep, out = w.run()
    assert set(rep) >= KEYS and rep["sam_model"] == "fake.pt"
    assert json.loads(_read(out)["report.json"]) == rep


def test_thumb_folders_untouched(tmp_path, monkeypatch):
    _fake_sam(monkeypatch)
    w = World(tmp_path, monkeypatch)

    def snap():
        return {p.name: p.read_bytes() for p in w.thumbs.rglob("*") if p.is_file()}
    before = snap()
    w.run()
    assert snap() == before


def test_extra_turtle_and_existing_shapes_kept(tmp_path, monkeypatch):
    _fake_sam(monkeypatch)
    w = World(tmp_path, monkeypatch)
    stem = "DJI_20240101T090001_0001"
    w.lines.append(f"surface,neighbour_det_3_x.jpg,{_flight('OPEN')},320,190,340,210,0.5,"
                   f"turtle_3,/x/AU/T/{_flight('OPEN')}/{stem}.JPG,ok\n")
    (w.thumbs / Path(w.names["OPEN"]).with_suffix(".json")).write_text(json.dumps({
        "shapes": [{"label": "turtle_box", "shape_type": "rectangle",
                    "points": [[1, 1], [9, 9]], "flags": {}}]}))
    rep, out = w.run()
    doc = json.loads(_read(out)[f"thumbs/{Path(w.names['OPEN']).stem}.json"])
    assert rep["extra_turtles"] == 1 and rep["polygons"] == 2
    assert [s["label"] for s in doc["shapes"]] == ["turtle_box", "turtle", "turtle"]
    assert doc["shapes"][2]["flags"]["det_index"] == 3


def test_limit_and_duplicate_folder_name(tmp_path, monkeypatch):
    _fake_sam(monkeypatch)
    w = World(tmp_path, monkeypatch, sites=("AAA", "BBB"))
    rep, _ = w.run(limit=1)
    assert rep["drafted"] == 1
    other = tmp_path / "x" / "thumbs"
    other.mkdir(parents=True)
    with pytest.raises(Exception, match="share the folder name"):
        run_sam_drafts([w.thumbs, other], tmp_path / "thumb_roi.csv", SurveyLists(), w.frames(),
                       tmp_path / "o.zip", model=object(), sam_model="m", device=None)


def test_cli_help_lists_options():
    res = CliRunner().invoke(app, ["outline-sam-drafts", "--help"])
    assert res.exit_code == 0
    assert "--frames-list" in res.output and "--dropped" in res.output


def _skipped(out):
    raw = _read(out).get("skipped.jsonl", b"").decode()
    return [json.loads(line) for line in raw.splitlines() if line]


def test_unreadable_json_counted_not_drafted(tmp_path, monkeypatch):
    _fake_sam(monkeypatch)
    w = World(tmp_path, monkeypatch)
    (w.thumbs / Path(w.names["OPEN"]).with_suffix(".json")).write_text("{corrupt")
    rep, out = w.run()
    assert rep["unreadable_json"] == 1 and rep["drafted"] == 0 and rep["already_outlined"] == 0
    assert [r["reason"] for r in _skipped(out)] == ["unreadable_json"]
    assert not any(n.endswith(".json") and n not in ("report.json",) and "/" in n
                   for n in _read(out))


def test_sam_fallback_polygon_not_written(tmp_path, monkeypatch):
    def fake(image_path, model=None, *, bboxes=None, **kw):
        return DraftPolygon([[0, 0], [200, 0], [200, 200], [0, 200]], "sam",
                            {"fallback": "box", "reason": "no_mask"})
    monkeypatch.setattr(mod, "sam_polygon", fake)
    w = World(tmp_path, monkeypatch)
    rep, out = w.run()
    assert rep["sam_no_mask"] == 1 and rep["drafted"] == 0 and rep["polygons"] == 0
    assert [n for n in _read(out) if "/" in n] == []
    assert [r["reason"] for r in _skipped(out)] == ["sam_no_mask"]


def test_fallback_neighbour_dropped_own_kept(tmp_path, monkeypatch):
    def fake(image_path, model=None, *, bboxes=None, **kw):
        x1, y1, x2, y2 = bboxes
        flags = {"fallback": "box"} if x1 > 125 else {}
        return DraftPolygon([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], "sam", flags)
    monkeypatch.setattr(mod, "sam_polygon", fake)
    w = World(tmp_path, monkeypatch)
    stem = "DJI_20240101T090001_0001"
    w.lines.append(f"surface,neighbour_det_3_x.jpg,{_flight('OPEN')},320,190,340,210,0.5,"
                   f"turtle_3,/x/AU/T/{_flight('OPEN')}/{stem}.JPG,ok\n")
    rep, out = w.run()
    assert rep["drafted"] == 1 and rep["polygons"] == 1 and rep["sam_no_mask"] == 1


def test_frame_error_vs_window_mismatch(tmp_path, monkeypatch, capsys):
    _fake_sam(monkeypatch)
    w = World(tmp_path, monkeypatch)

    def boom(*a, **k):
        raise OSError("truncated frame")
    monkeypatch.setattr(mod, "thumb_matches_frame", boom)
    rep, out = w.run(check_window=True)
    assert rep["frame_error"] == 1 and rep["window_mismatch"] == 0 and rep["drafted"] == 0
    [rec] = _skipped(out)
    assert rec["reason"] == "frame_error" and "truncated frame" in rec["detail"]
    assert rec["thumb"] == w.names["OPEN"] and rec["folder"] == "thumbs"
    assert "frame_error" in capsys.readouterr().err


def test_skipped_jsonl_detail_null_for_plain_skips(tmp_path, monkeypatch):
    _fake_sam(monkeypatch)
    w = World(tmp_path, monkeypatch)
    rng = np.random.default_rng(5)
    Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)).save(
        w.thumbs / w.names["OPEN"], "JPEG")
    _, out = w.run(check_window=True)
    assert _skipped(out) == [{"thumb": w.names["OPEN"], "folder": "thumbs",
                              "reason": "window_mismatch", "detail": None}]


def test_sam_failed_logged_and_echoed(tmp_path, monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("cuda oom")
    monkeypatch.setattr(mod, "sam_polygon", boom)
    w = World(tmp_path, monkeypatch)
    _, out = w.run()
    [rec] = _skipped(out)
    assert rec["reason"] == "sam_failed" and "cuda oom" in rec["detail"]
    assert "sam_failed" in capsys.readouterr().err


def test_abort_after_consecutive_sam_failures(tmp_path, monkeypatch):
    calls = []

    def boom(*a, **k):
        calls.append(1)
        raise RuntimeError("cuda oom")
    monkeypatch.setattr(mod, "sam_polygon", boom)
    monkeypatch.setattr(mod, "MAX_CONSECUTIVE_SAM_FAILURES", 2)
    w = World(tmp_path, monkeypatch, sites=("AAA", "BBB", "CCC", "DDD"))
    rep, out = w.run()
    assert rep["aborted"] is True and "cuda oom" in rep["last_error"]
    assert rep["sam_failed"] == 2 and len(calls) == 2
    files = _read(out)  # valid zip
    assert json.loads(files["report.json"]) == rep


def test_not_aborted_report_and_cli_exit(tmp_path, monkeypatch):
    _fake_sam(monkeypatch)
    w = World(tmp_path, monkeypatch)
    rep, _ = w.run()
    assert rep["aborted"] is False and "last_error" not in rep


def test_command_returns_1_when_aborted(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "load_sam_model", lambda **k: object())
    monkeypatch.setattr(mod, "run_sam_drafts", lambda *a, **k: {"aborted": True, "drafted": 0})
    w = World(tmp_path, monkeypatch)
    w.roi()
    (tmp_path / "deny.txt").write_text("SOMEFLIGHT\n")
    lst = tmp_path / "frames.txt"
    lst.write_text("")
    rc = mod.outline_sam_drafts_command(
        thumbs=[w.thumbs], roi_csv=tmp_path / "thumb_roi.csv", denylist=tmp_path / "deny.txt",
        dropped=None, frames_list=lst, out=tmp_path / "o.zip")
    assert rc == 1


def test_progress_line_every_100(tmp_path, monkeypatch, capsys):
    _fake_sam(monkeypatch)
    monkeypatch.setattr(mod, "PROGRESS_EVERY", 1)
    w = World(tmp_path, monkeypatch)
    w.run()
    assert "1/1 drafted=1 skipped=0" in capsys.readouterr().err


def test_cli_exit_code_1_when_aborted(tmp_path, monkeypatch):
    from typer.testing import CliRunner
    from symsorter.cli import app

    monkeypatch.setattr(mod, "load_sam_model", lambda **k: object())
    monkeypatch.setattr(mod, "run_sam_drafts", lambda *a, **k: {"aborted": True, "drafted": 0})
    w = World(tmp_path, monkeypatch)
    w.roi()
    (tmp_path / "deny.txt").write_text("SOMEFLIGHT\n")
    lst = tmp_path / "frames.txt"
    lst.write_text("")
    result = CliRunner().invoke(app, [
        "outline-sam-drafts", "--thumbs", str(w.thumbs), "--roi-csv", str(tmp_path / "thumb_roi.csv"),
        "--denylist", str(tmp_path / "deny.txt"), "--frames-list", str(lst), "--out", str(tmp_path / "o.zip")])
    assert result.exit_code == 1


def test_pre_sam_skips_do_not_reset_failure_count(tmp_path, monkeypatch):
    """SAM failures interleaved with skips that never reach SAM must still abort."""
    seq = iter([("sam_failed", "boom"), ("no_roi_row", None)] * mod.MAX_CONSECUTIVE_SAM_FAILURES)
    monkeypatch.setattr(mod, "_draft_one", lambda *a, **k: next(seq))
    w = World(tmp_path, monkeypatch)
    for i in range(2 * mod.MAX_CONSECUTIVE_SAM_FAILURES):
        (w.thumbs / f"x{i:03d}_224px.jpg").write_bytes(b"")  # _draft_one is faked
    report, _ = w.run()
    assert report["aborted"] is True


def test_window_check_off_by_default(tmp_path, monkeypatch):
    """Without --check-window the thumb is not compared with the frame."""
    _fake_sam(monkeypatch)
    w = World(tmp_path, monkeypatch)
    rng = np.random.default_rng(5)
    Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)).save(
        w.thumbs / w.names["OPEN"], "JPEG")

    def never(*a, **k):
        raise AssertionError("window check ran")
    monkeypatch.setattr(mod, "thumb_matches_frame", never)
    rep, _ = w.run()
    assert rep["drafted"] == 1 and rep["window_mismatch"] == 0
    assert rep["check_window"] is False


def test_report_records_check_window(tmp_path, monkeypatch):
    _fake_sam(monkeypatch)
    w = World(tmp_path, monkeypatch)
    rep, _ = w.run(check_window=True)
    assert rep["check_window"] is True and rep["drafted"] == 1


def test_cli_help_lists_check_window():
    from typer.testing import CliRunner
    from symsorter.cli import app
    out = CliRunner().invoke(app, ["outline-sam-drafts", "--help"]).output
    assert "--check-window" in out
