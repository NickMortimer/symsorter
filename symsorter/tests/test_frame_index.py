import gzip
from pathlib import Path

import pytest
from PIL import Image

from symsorter.outline import frame_index
from symsorter.outline.frame_index import FrameIndex, FrameLookup

STEM = "DJIP4_RGB_AU_NEDS_20190527T095415_0442"


@pytest.fixture(autouse=True)
def small_threshold(monkeypatch):
    monkeypatch.setattr(frame_index, "MIN_FRAME_BYTES", 100)


def make_jpg(path: Path, size=(640, 480), color=(10, 20, 30), noise=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color)
    if noise:  # vary the byte size between "different pictures"
        for i in range(noise):
            img.putpixel((i % size[0], i // size[0]), (i * 7 % 256, i * 13 % 256, 99))
    img.save(path, "JPEG")
    return path


def index_of(tmp_path, *paths):
    lst = tmp_path / "list.txt"
    lst.write_text("\n".join(str(p) for p in paths) + "\n")
    return FrameIndex.from_list(lst)


def test_exact_stem_found(tmp_path):
    p = make_jpg(tmp_path / "a" / f"{STEM}.JPG")
    r = index_of(tmp_path, p).find(STEM)
    assert r == FrameLookup(p, "ok")


def test_renamed_copy_found_by_time(tmp_path):
    p = make_jpg(tmp_path / "neds_20190527T095415_0999.jpg")
    r = index_of(tmp_path, p).find(STEM)
    assert r == FrameLookup(p, "ok")


def test_same_second_different_pictures_ambiguous(tmp_path):
    a = make_jpg(tmp_path / "neds_20190527T095415_0999.jpg", noise=2000)
    b = make_jpg(tmp_path / "mbay_20190527T095415_1000.jpg", noise=50)
    assert a.stat().st_size != b.stat().st_size
    r = index_of(tmp_path, a, b).find(STEM)
    assert r == FrameLookup(None, "ambiguous_frame")


def test_duplicate_copies_same_size_ok_first_sorted(tmp_path):
    a = make_jpg(tmp_path / "b" / f"{STEM}.JPG")
    b = make_jpg(tmp_path / "a" / f"{STEM}.JPG")
    r = index_of(tmp_path, a, b).find(STEM)
    assert r == FrameLookup(b, "ok")


def test_exact_stem_beats_time_clash(tmp_path):
    exact = make_jpg(tmp_path / f"{STEM}.JPG", noise=50)
    other = make_jpg(tmp_path / "neds_20190527T095415_0999.jpg", noise=2000)
    r = index_of(tmp_path, exact, other).find(STEM)
    assert r == FrameLookup(exact, "ok")


def test_small_and_crop_copies_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(frame_index, "MIN_FRAME_BYTES", 5000)
    crop = make_jpg(
        tmp_path / f"705-{STEM}_512_1024_1152_1664_016990.JPG", size=(8, 8)
    )
    assert crop.stat().st_size < 5000
    good = make_jpg(tmp_path / "neds_20190527T095415_0999.jpg", noise=3000)
    full = good.read_bytes()
    assert len(full) > 5000
    truncated = tmp_path / f"{STEM}.JPG"
    truncated.write_bytes(full[: len(full) // 2])
    r = index_of(tmp_path, crop, truncated, good).find(STEM)
    assert r == FrameLookup(good, "ok")


def test_truncated_only_is_no_frame(tmp_path):
    good = make_jpg(tmp_path / f"{STEM}.JPG", noise=3000)
    good.write_bytes(good.read_bytes()[:300])
    assert index_of(tmp_path, good).find(STEM) == FrameLookup(None, "no_frame")


def test_gz_list_and_size(tmp_path):
    p = make_jpg(tmp_path / f"{STEM}.jpeg")
    junk = tmp_path / "._" f"{STEM}.jpg"
    junk.write_bytes(b"x" * 500)
    txt = tmp_path / "notes.png"
    lst = tmp_path / "list.txt.gz"
    with gzip.open(lst, "wt") as f:
        f.write(f"{p}\n{junk}\n{txt}\n\n")
    idx = FrameIndex.from_list(lst)
    assert idx.find(STEM) == FrameLookup(p, "ok")
    assert idx.size(p) == (640, 480)


def test_missing_frame(tmp_path):
    p = make_jpg(tmp_path / "unrelated_20200101T000000_0001.jpg")
    assert index_of(tmp_path, p).find(STEM) == FrameLookup(None, "no_frame")


def test_stem_without_time_is_no_frame(tmp_path):
    p = make_jpg(tmp_path / "foo.jpg")
    assert index_of(tmp_path, p).find("foo_bar") == FrameLookup(None, "no_frame")


def test_no_verify_skips_full_decode(tmp_path, monkeypatch):
    """verify=False reads only the header and the end marker, never Image.verify()."""
    p = make_jpg(tmp_path / f"{STEM}.jpg")
    lst = tmp_path / "list.txt"
    lst.write_text(f"{p}\n")

    def boom(self):
        raise AssertionError("verify called")
    from PIL import ImageFile
    monkeypatch.setattr(ImageFile.ImageFile, "verify", boom)
    assert FrameIndex.from_list(lst, verify=False).find(STEM) == FrameLookup(p, "ok")
    assert FrameIndex.from_list(lst).find(STEM).status == "no_frame"  # default still verifies


def test_no_verify_still_rejects_truncated(tmp_path):
    p = make_jpg(tmp_path / f"{STEM}.jpg")
    data = p.read_bytes()
    p.write_bytes(data[: len(data) // 2])
    lst = tmp_path / "list.txt"
    lst.write_text(f"{p}\n")
    assert FrameIndex.from_list(lst, verify=False).find(STEM).status == "no_frame"
