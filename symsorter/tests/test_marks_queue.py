import json
import random

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from symsorter.cli import app
from symsorter.marks import schema
from symsorter.marks.queue import (
    QUEUE_CLASSES, QueueError, build_queue, entries_to_judge, read_queue,
    thumb_rect)
from symsorter.marks.register import append_rows
from symsorter.marks.sealed import Seal
from symsorter.marks.state import current_entries

runner = CliRunner()
OPEN = "ZZZB_20200101T0900"
SEALED = "ZZZA_20200101T0900"
STEM = "DJIP4_RGB_AU_ZZZB_20200101T093015_0042"
NOW = "2026-12-14T00:00:00+00:00"


class FakeEncoder:
    name = "fake"

    def __init__(self, *a, **k):
        pass

    def __call__(self, images):
        return np.ones((len(images), 4), np.float32)


def _survey(tmp_path):
    d = tmp_path / OPEN
    d.mkdir()
    img = Image.new("RGB", (600, 400), (200, 50, 50))
    img.save(d / (STEM + ".jpg"))
    return d


def _row(i, image=STEM, shape="point", points=None, label="turtle",
         certainty="original", by="observer", kind="survey_mark", **kw):
    if points is None:
        points = [[100 + i, 100 + i]] if shape == "point" else \
            [[100, 100], [150, 150]]
    return schema.make_row(
        survey=OPEN, image=image, shape=shape, points=points, label=label,
        certainty=certainty, by=by, source_kind=kind, source_ref="r%d" % i,
        time="2026-06-01T00:00:00+00:00", **kw)


def _seal(tmp_path):
    return Seal([SEALED])


def _build(tmp_path, rows, out=None, seed=1, reviewer="R-AAAA"):
    survey = tmp_path / OPEN
    out = out or tmp_path / "out"
    rep = build_queue(survey, OPEN, rows, reviewer, out, _seal(tmp_path),
                      FakeEncoder(), NOW, random.Random(seed))
    return rep, out


def test_thumb_rect_is_centred():
    assert thumb_rect(300, 200) == (188, 88, 412, 312)
    assert thumb_rect(5, 5) == (-107, -107, 117, 117)


def test_entries_to_judge_skips_what_the_reviewer_has_judged():
    a, b = _row(1), _row(2)
    c = _row(1, certainty="checked", by="R-AAAA", entry_id=a["entry_id"])
    rows = [a, b, c]
    ents, n = entries_to_judge(rows, "R-AAAA")
    assert [e.entry_id for e in ents] == [b["entry_id"]] and n == 1
    ents, n = entries_to_judge(rows, "R-BBBB")
    assert len(ents) == 2 and n == 0


def test_queue_writes_the_grid_layout(tmp_path):
    _survey(tmp_path)
    rows = [_row(1), _row(2)]
    rep, out = _build(tmp_path, rows)
    assert rep.queued == 2
    jpgs = sorted(out.glob("q_*.jpg"))
    assert len(jpgs) == 2
    assert all(Image.open(p).size == (224, 224) for p in jpgs)
    npz = np.load(out / "encoding_dinov3_000.npz", allow_pickle=True)
    table = json.loads((out / "marks_queue.json").read_text())
    assert list(npz["filenames"]) == [i["file"] for i in table["items"]]
    import yaml
    cls = yaml.safe_load((out / "classes.yaml").read_text())["classes"]
    assert [c["name"] for c in cls] == list(QUEUE_CLASSES)
    assert [c["class_id"] for c in cls] == list(range(1, len(cls) + 1))
    assert json.loads((out / "review.json").read_text()) == {
        "reviewer_id": "R-AAAA"}
    assert table["schema"] == "symsorter.marks_queue/1"
    assert table["survey"] == OPEN and table["reviewer"] == "R-AAAA"
    assert {i["entry_id"] for i in table["items"]} == \
        {r["entry_id"] for r in rows}
    assert read_queue(out)["survey"] == OPEN


def test_read_queue_missing_raises(tmp_path):
    with pytest.raises(QueueError):
        read_queue(tmp_path)


def test_file_names_and_table_show_no_label_or_source(tmp_path):
    _survey(tmp_path)
    rows = [_row(1, label="turtle", certainty="checked", kind="sorted_thumb"),
            _row(2, label="waves", false_positive=True)]
    _, out = _build(tmp_path, rows)
    names = " ".join(p.name for p in out.iterdir())
    text = (out / "marks_queue.json").read_text()
    table = json.loads(text)
    values = " ".join(str(v) for i in table["items"] for v in i.values())
    for bad in ("turtle", "waves", "checked", "original", "sorted_thumb",
                "survey_mark", "observer"):
        assert bad not in names
        assert bad not in values
        assert bad not in table["survey"] + table["reviewer"]


def test_order_is_shuffled_and_repeatable_with_a_seed(tmp_path):
    _survey(tmp_path)
    rows = [_row(i) for i in range(20)]
    _, o1 = _build(tmp_path, rows, out=tmp_path / "o1", seed=1)
    _, o2 = _build(tmp_path, rows, out=tmp_path / "o2", seed=1)
    ids1 = [i["entry_id"] for i in read_queue(o1)["items"]]
    ids2 = [i["entry_id"] for i in read_queue(o2)["items"]]
    assert ids1 == ids2
    ents = current_entries(rows)
    assert ids1 != [e.entry_id for e in ents]


def test_mark_at_the_frame_corner_is_centred_with_black_padding(tmp_path):
    _survey(tmp_path)
    _, out = _build(tmp_path, [_row(0, points=[[0, 0]])])
    item = read_queue(out)["items"][0]
    im = Image.open(out / item["file"]).convert("RGB")
    assert max(im.getpixel((10, 10))) <= 12
    px = im.getpixel((112, 112))
    for got, want in zip(px, (200, 50, 50)):
        assert abs(got - want) <= 12
    assert item["crop_left_top"] == [-112, -112]


def test_missing_and_unreadable_pictures_are_counted(tmp_path):
    d = _survey(tmp_path)
    bad = "DJIP4_RGB_AU_ZZZB_20200101T093016_0043"
    (d / (bad + ".jpg")).write_text("not a picture")
    rows = [_row(1), _row(2, image=bad),
            _row(3, image="DJIP4_RGB_AU_ZZZB_20200101T093017_0044")]
    rep, out = _build(tmp_path, rows)
    assert (rep.queued, rep.no_image, rep.unreadable_image) == (1, 1, 1)


def test_sealed_stem_is_never_opened(tmp_path):
    d = _survey(tmp_path)
    sealed_stem = "DJIP4_RGB_AU_ZZZA_20200101T093015_0042"
    Image.new("RGB", (50, 50)).save(d / (sealed_stem + ".jpg"))
    rep, out = _build(tmp_path, [_row(1, image=sealed_stem), _row(2)])
    assert rep.not_this_survey == 1 and rep.queued == 1


def test_box_wider_than_the_thumb_is_cut_and_counted(tmp_path):
    _survey(tmp_path)
    rows = [_row(1, shape="box", points=[[100, 100], [400, 200]])]
    rep, _ = _build(tmp_path, rows)
    assert rep.queued == 1 and rep.wider_than_thumb == 1


def _cli_setup(tmp_path, rows, monkeypatch):
    survey = _survey(tmp_path)
    from symsorter.marks.register import register_path
    append_rows(register_path(survey), OPEN, rows)
    sealed = tmp_path / "sealed.txt"
    sealed.write_text(SEALED + "\n")
    monkeypatch.setattr("symsorter.review.encode.DinoEncoder", FakeEncoder)
    return survey, sealed


def _cli(survey, sealed, out, reviewer="R-AAAA", *extra):
    return runner.invoke(app, [
        "marks-queue", "--survey", str(survey), "--sealed", str(sealed),
        "--reviewer", reviewer, "--out", str(out), *extra])


def test_cli_queue_counts(tmp_path, monkeypatch):
    survey, sealed = _cli_setup(tmp_path, [_row(1), _row(2)], monkeypatch)
    r = _cli(survey, sealed, tmp_path / "out", "R-AAAA", "--seed", "3")
    assert r.exit_code == 0, r.output
    assert "queued: 2" in r.output and "already_judged: 0" in r.output
    assert "classes.yaml" in r.output


def test_cli_refuses_a_sealed_survey_before_opening_it(tmp_path, monkeypatch):
    sealed = tmp_path / "sealed.txt"
    sealed.write_text(SEALED + "\n")
    r = _cli(tmp_path / SEALED, sealed, tmp_path / "out")
    assert r.exit_code == 1
    assert "sealed" in r.output and "not found" not in r.output


def test_cli_refuses_observer_as_reviewer(tmp_path, monkeypatch):
    survey, sealed = _cli_setup(tmp_path, [_row(1)], monkeypatch)
    r = _cli(survey, sealed, tmp_path / "out", "observer")
    assert r.exit_code == 1


def test_cli_refuses_out_that_already_holds_a_queue(tmp_path, monkeypatch):
    survey, sealed = _cli_setup(tmp_path, [_row(1), _row(2)], monkeypatch)
    out = tmp_path / "out"
    assert _cli(survey, sealed, out).exit_code == 0
    before = (out / "marks_queue.json").read_bytes()
    r = _cli(survey, sealed, out)
    assert r.exit_code == 1
    assert (out / "marks_queue.json").read_bytes() == before


def test_cli_refuses_out_inside_the_survey(tmp_path, monkeypatch):
    survey, sealed = _cli_setup(tmp_path, [_row(1)], monkeypatch)
    r = _cli(survey, sealed, survey / "q")
    assert r.exit_code == 1 and not (survey / "q").exists()


def test_cli_refuses_out_inside_a_sealed_folder(tmp_path, monkeypatch):
    survey, sealed = _cli_setup(tmp_path, [_row(1)], monkeypatch)
    r = _cli(survey, sealed, tmp_path / SEALED / "q")
    assert r.exit_code == 1 and "sealed" in r.output


def test_cli_nothing_to_queue_creates_no_folder(tmp_path, monkeypatch):
    a = _row(1)
    j = _row(1, certainty="checked", by="R-AAAA", kind="review",
              entry_id=a["entry_id"])
    survey, sealed = _cli_setup(tmp_path, [a, j], monkeypatch)
    out = tmp_path / "out"
    r = _cli(survey, sealed, out)
    assert r.exit_code == 0, r.output
    assert "queued: 0" in r.output and not out.exists()


def test_read_queue_refuses_duplicate_files_or_entries(tmp_path):
    import json
    from symsorter.marks.queue import QueueError, read_queue
    for second in ({"file": "b.jpg", "entry_id": "e-1"},
                   {"file": "a.jpg", "entry_id": "e-2"}):
        item = {"file": "a.jpg", "entry_id": "e-1", "image": "I"}
        (tmp_path / "marks_queue.json").write_text(json.dumps({
            "schema": "symsorter.marks_queue/1",
            "items": [item, dict(item, **second)]}), encoding="utf-8")
        with pytest.raises(QueueError, match="not a validation queue"):
            read_queue(tmp_path)


def test_thumbnail_carries_no_source_metadata(tmp_path):
    import io
    from PIL import ImageCms
    d = tmp_path / OPEN
    d.mkdir()
    exif = Image.Exif()
    gps = exif.get_ifd(0x8825)
    gps[1], gps[2] = "S", (31.0, 57.0, 12.345)
    exif[0x010E] = "ZZMARK_EXIF"
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    buf = io.BytesIO()
    Image.new("RGB", (600, 400), (200, 50, 50)).save(
        buf, "JPEG", exif=exif, icc_profile=icc, comment=b"ZZMARK_COM")
    raw = buf.getvalue()
    xmp = (b"http://ns.adobe.com/xap/1.0/\x00<x:xmpmeta>ZZMARK_XMP"
           b"</x:xmpmeta>")
    seg = b"\xff\xe1" + (len(xmp) + 2).to_bytes(2, "big") + xmp
    (d / (STEM + ".jpg")).write_bytes(raw[:2] + seg + raw[2:])
    src = (d / (STEM + ".jpg")).read_bytes()
    assert b"ZZMARK_XMP" in src and b"ZZMARK_COM" in src
    _, out = _build(tmp_path, [_row(0)])
    item = read_queue(out)["items"][0]
    data = (out / item["file"]).read_bytes()
    for bad in (b"ZZMARK_EXIF", b"ZZMARK_XMP", b"ZZMARK_COM", b"Exif\x00\x00",
                b"http://ns.adobe.com/xap", b"\xff\xfe", b"ICC_PROFILE"):
        assert bad not in data
    with Image.open(out / item["file"]) as im:
        assert im.size == (224, 224)
        for key in ("comment", "exif", "xmp", "icc_profile"):
            assert key not in im.info
