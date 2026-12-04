import numpy as np
import pytest
from PIL import Image

from symsorter.review.crops import crop_pair, context_rect, tight_rect, zoom_rect
from symsorter.review.encode import encode_frames_chunked


def test_tight_rect_uses_margin_and_minimum():
    assert tight_rect((100, 100, 140, 120)) == (95, 85, 145, 135)
    assert tight_rect((100, 100, 110, 110)) == (89, 89, 121, 121)


def test_context_rect_is_244_centred():
    assert context_rect((100, 100, 140, 120)) == (-2, -12, 242, 232)


def test_zoom_rect_levels():
    assert zoom_rect(None) == (0, 0, 244, 244)
    assert zoom_rect(64) == (90, 90, 154, 154)
    assert zoom_rect(192) == (26, 26, 218, 218)


def test_crop_pair_sizes_and_black_padding():
    img = Image.new("RGB", (300, 200), "white")
    tight, ctx = crop_pair(img, (5, 5, 25, 25))
    assert tight.size == (32, 32) and ctx.size == (244, 244) and ctx.mode == "RGB"
    a = np.asarray(ctx)
    assert (a[0, 0] == 0).all()          # outside the frame -> black
    assert (a[122, 122] == 255).all()    # centre inside the frame


class FakeEncoder:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def __call__(self, images):
        self.calls += 1
        x = np.array([[np.asarray(i).mean(), i.width, 1.0] for i in images], np.float32)
        return x / np.linalg.norm(x, axis=1, keepdims=True)


def _groups(tmp_path):
    groups = []
    for n, shade in enumerate((50, 120, 200)):
        p = tmp_path / f"f{n}.png"
        Image.new("RGB", (300, 300), (shade,) * 3).save(p)
        groups.append((p, [(f"f{n}#0", (100, 100, 140, 140)), (f"f{n}#1", (50, 50, 60, 60))]))
    return groups


def test_encode_frames_chunked_resumes(tmp_path):
    groups, work = _groups(tmp_path), tmp_path / "work"
    enc = FakeEncoder()
    ids, t, c = encode_frames_chunked(groups, enc, work, chunk_frames=2)
    assert sorted(p.name for p in work.glob("chunk_*.npz")) == ["chunk_0000.npz", "chunk_0001.npz"]
    assert ids == [i for _, items in groups for i, _ in items]
    assert t.shape == (6, 3) and c.shape == (6, 3) and enc.calls == 4
    (work / "chunk_0001.npz").unlink()
    enc2 = FakeEncoder()
    ids2, t2, c2 = encode_frames_chunked(groups, enc2, work, chunk_frames=2)
    assert enc2.calls == 2
    assert ids2 == ids and np.array_equal(t, t2) and np.array_equal(c, c2)


def test_encode_frames_chunked_missing_frame_names_it(tmp_path):
    groups = _groups(tmp_path)
    groups[1][0].unlink()
    with pytest.raises(FileNotFoundError, match="f1.png"):
        encode_frames_chunked(groups, FakeEncoder(), tmp_path / "work")
