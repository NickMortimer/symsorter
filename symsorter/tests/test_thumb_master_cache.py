"""Master-thumbnail cache: decode each frame once to a <=336 px master, derive every grid size
from it, and keep the whole cache inside a byte budget."""
import numpy as np
from PIL import Image
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QImage, QPixmap

from symsorter.core.cache_manager import CacheManager, Master
from symsorter.core.image_worker import MASTER_SIZE, ImageLoadWorker, build_master, icon_from_master


def jpeg(path, size=(1200, 900)):
    rng = np.random.default_rng(1)
    Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8)).save(path)
    return path


def master_of(w, h):
    img = QImage(w, h, QImage.Format_RGB32)
    img.fill(Qt.red)
    return Master(img, w, h, None)


def icon(px=8):
    pm = QPixmap(px, px)
    pm.fill(Qt.blue)
    return QIcon(pm)


def test_byte_budget_evicts_least_recently_used(qapp):
    one = 336 * 252 * 4
    c = CacheManager(max_bytes=int(one * 2.5))
    for name in ("a", "b", "c"):
        c.put_master(name, None, master_of(336, 252))
    assert c.get_master("a", None) is None          # oldest evicted
    assert c.get_master("b", None) is not None and c.get_master("c", None) is not None
    assert c.bytes_used <= c.max_bytes


def test_get_refreshes_recency(qapp):
    one = 336 * 252 * 4
    c = CacheManager(max_bytes=int(one * 2.5))
    c.put_master("a", None, master_of(336, 252))
    c.put_master("b", None, master_of(336, 252))
    c.get_master("a", None)                          # a is now most recent
    c.put_master("c", None, master_of(336, 252))
    assert c.get_master("b", None) is None and c.get_master("a", None) is not None


def test_icons_count_toward_budget_and_clear_icons_keeps_masters(qapp):
    c = CacheManager()
    c.put_master("a.jpg", None, master_of(336, 252))
    c.cache_icon("a.jpg", 128, None, icon(), nbytes=1000)
    used = c.bytes_used
    c.clear_icons()
    assert c.get_cached_icon("a.jpg", 128, None) is None
    assert c.get_master("a.jpg", None) is not None
    assert c.bytes_used == used - 1000


def test_drop_file_icons_and_clear(qapp):
    c = CacheManager()
    c.put_master("a.jpg", None, master_of(10, 10))
    c.cache_icon("a.jpg", 128, None, icon())
    c.cache_icon("a.jpg", 96, None, icon(), variant="outline")
    c.cache_icon("b.jpg", 128, None, icon())
    c.drop_file_icons("a.jpg")
    assert c.get_cached_icon("a.jpg", 128, None) is None
    assert c.get_cached_icon("a.jpg", 96, None, variant="outline") is None
    assert c.get_cached_icon("b.jpg", 128, None) is not None
    c.clear()
    assert c.bytes_used == 0 and c.get_master("a.jpg", None) is None


def test_build_master_large_frame_is_downscaled_to_master_size(qapp, tmp_path):
    m = build_master(jpeg(tmp_path / "f.jpg", (1200, 900)), None)
    assert (m.source_w, m.source_h) == (1200, 900)
    assert max(m.image.width(), m.image.height()) == MASTER_SIZE
    assert m.crop_xyxy is None


def test_build_master_small_thumb_kept_at_native_size(qapp, tmp_path):
    m = build_master(jpeg(tmp_path / "t.jpg", (224, 224)), None)
    assert (m.image.width(), m.image.height()) == (224, 224)


def test_build_master_centre_crop_in_source_pixels(qapp, tmp_path):
    m = build_master(jpeg(tmp_path / "t.jpg", (224, 224)), 128)
    assert m.crop_xyxy == (48, 48, 176, 176)
    assert (m.image.width(), m.image.height()) == (128, 128)


def test_build_master_unreadable_returns_none(qapp, tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"nope")
    assert build_master(bad, None) is None


def test_icon_from_master_scales_to_icon_size(qapp, tmp_path):
    m = master_of(336, 252)
    ic = icon_from_master(m, 96, str(tmp_path / "x.jpg"), overlay=False)
    assert max(ic.availableSizes()[0].width(), ic.availableSizes()[0].height()) == 96


class _Sink:
    def __init__(self):
        self.got = []

    def __call__(self, i, ic):
        self.got.append((i, ic))


def _run(path, size, cache):
    w = ImageLoadWorker(0, str(path), size, None, cache_manager=cache)
    sink = _Sink()
    w.signals.imageLoaded.connect(sink)
    errors = []
    w.signals.error.connect(errors.append)
    w.run()
    return sink.got, errors


def test_size_change_is_served_from_master_without_disk(qapp, tmp_path):
    path = jpeg(tmp_path / "f.jpg", (1200, 900))
    cache = CacheManager()
    got, err = _run(path, 128, cache)
    assert got and not err
    path.unlink()                                   # no disk from here on
    cache.clear_icons()                              # what a size change does
    got, err = _run(path, 96, cache)
    assert got and not err, err
    sizes = got[0][1].availableSizes()
    assert max(sizes[0].width(), sizes[0].height()) == 96
