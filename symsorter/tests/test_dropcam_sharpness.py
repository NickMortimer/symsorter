import os

import numpy as np
from PIL import Image, ImageFilter

from symsorter.dropcam.sharpness import SHARPNESS_FILE, SharpnessCache, load_thumbnail, sharpness


def noise_jpeg(path, size=(400, 300), blur=0):
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    im.save(path, quality=90)
    return path


def test_sharp_image_scores_higher_than_blurred(tmp_path):
    sharp = sharpness(noise_jpeg(tmp_path / "a.jpg"))
    soft = sharpness(noise_jpeg(tmp_path / "b.jpg", blur=4))
    assert sharp is not None and soft is not None and sharp > soft * 5


def test_corrupt_jpeg_scores_none(tmp_path):
    good = noise_jpeg(tmp_path / "a.jpg")
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(good.read_bytes()[:200])
    assert sharpness(bad) is None
    assert sharpness(tmp_path / "missing.jpg") is None


def test_cache_roundtrip_and_mtime_invalidation(tmp_path):
    a = noise_jpeg(tmp_path / "a.jpg")
    noise_jpeg(tmp_path / "b.jpg")
    cache = SharpnessCache.load(tmp_path)
    assert cache.missing(["a.jpg", "b.jpg"]) == ["a.jpg", "b.jpg"]
    cache.set("a.jpg", 12.5)
    cache.set("b.jpg", None)
    cache.save()
    assert (tmp_path / SHARPNESS_FILE).exists()
    again = SharpnessCache.load(tmp_path)
    assert again.scores == {"a.jpg": 12.5, "b.jpg": None}
    assert again.missing(["a.jpg", "b.jpg"]) == []
    st = a.stat()
    os.utime(a, (st.st_atime, st.st_mtime + 10))
    assert SharpnessCache.load(tmp_path).missing(["a.jpg", "b.jpg"]) == ["a.jpg"]


def test_cache_ignores_unreadable_file(tmp_path):
    (tmp_path / SHARPNESS_FILE).write_text("{")
    assert SharpnessCache.load(tmp_path).scores == {}


def test_load_thumbnail_size_and_corrupt_none(tmp_path):
    im = load_thumbnail(noise_jpeg(tmp_path / "a.jpg", size=(800, 600)), 200)
    assert im is not None and max(im.size) == 200 and im.mode == "RGB"
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not a jpeg")
    assert load_thumbnail(bad, 200) is None
