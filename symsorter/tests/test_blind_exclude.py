"""Land/beach/boat exclusion: golden-kind bank and kNN."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from symsorter.blind.exclude import (
    LAND_KINDS,
    PROBE_PX,
    check_encoder,
    embed_looks,
    kind_from_reason,
    land_like,
    load_bank,
    probe_box,
)
from symsorter.review.contract import GOLDEN_SCHEMA, combined, save_embeddings

ENC = "test-enc"
GOLDEN = Path.home() / "proj" / "review" / "golden"


def _units(seed: int, n: int, d: int = 6) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, d)).astype(np.float32)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def _write_version(root: Path, cls: str, version: str, ids: list[str], reasons: list[str],
                   tight: np.ndarray, context: np.ndarray, encoder: str = ENC) -> None:
    vdir = root / cls / version
    vdir.mkdir(parents=True)
    save_embeddings(vdir / "embeddings.npz", ids, tight, context, encoder)
    items = [{"id": i, "thumb": f"thumbs/{i}.jpg", "reason": reason, "flight": "G",
              "frame_stem": i, "box": [0, 0, 8, 8], "view": "surface"}
             for i, reason in zip(ids, reasons)]
    manifest = {"schema": GOLDEN_SCHEMA, "version": version, "class": cls, "encoder": encoder,
                "items": items}
    (vdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _library(root: Path) -> dict:
    """reject v1+v2 (one shared id), a reject v3 that must be ignored, turtle v1+v2."""
    data = {
        "v2": (_units(1, 2), _units(2, 2)),
        "v1": (_units(3, 2), _units(4, 2)),
        "v3": (_units(5, 1), _units(6, 1)),
        "t1": (_units(7, 1), _units(8, 1)),
        "t2": (_units(9, 1), _units(10, 1)),
    }
    _write_version(root, "reject", "v2", ["shared", "only-v2"],
                   ["beach: sand", "waves (v4): foam"], *data["v2"])
    _write_version(root, "reject", "v1", ["shared", "only-v1"],
                   ["boat: old hull", "ocean: blue"], *data["v1"])
    _write_version(root, "reject", "v3", ["only-v3"], ["beach: future"], *data["v3"])
    _write_version(root, "turtle", "v1", ["turtle-old"], ["dugong: old"], *data["t1"])
    _write_version(root, "turtle", "v2", ["turtle-new"], ["boat (v2): still an animal"], *data["t2"])
    return data


def _row(tight: np.ndarray, context: np.ndarray, i: int) -> np.ndarray:
    return combined(tight[i:i + 1], context[i:i + 1])[0]


class _FakeEncoder:
    def __init__(self, name: str = "fake"):
        self.name = name
        self.calls = 0
        self.batches: list[list[Image.Image]] = []

    def __call__(self, images):
        self.calls += 1
        self.batches.append([im.copy() for im in images])
        x = np.array([[im.size[0], im.size[1], float(np.asarray(im).mean()), 1.0]
                      for im in images], np.float32)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def test_kind_from_reason():
    assert kind_from_reason("waves (v4): small cap / foam streak") == "waves"
    assert kind_from_reason("beach: sand") == "beach"
    assert kind_from_reason("boat (v12): hull") == "boat"
    assert kind_from_reason("  benthic (v2) : reef") == "benthic"
    assert kind_from_reason("ocean: flat water") == "ocean"


def test_load_bank_v1_and_v2_dedup(tmp_path):
    data = _library(tmp_path)
    emb, kinds, encoder = load_bank(tmp_path)
    assert encoder == ENC
    assert kinds == ["beach", "waves", "ocean", "animal"]
    assert "boat" not in kinds  # v1's copy of the shared id, and the turtle reason, are not kinds
    expect = np.stack([
        _row(*data["v2"], 0),   # shared, v2 wins
        _row(*data["v2"], 1),   # only-v2
        _row(*data["v1"], 1),   # only-v1
        _row(*data["t2"], 0),   # newest turtle version
    ])
    assert emb.shape == expect.shape
    assert np.allclose(emb, expect)
    dropped = [_row(*data["v1"], 0), _row(*data["v3"], 0), _row(*data["t1"], 0)]
    for row in dropped:
        assert not any(np.allclose(got, row) for got in emb)


def _cosine_row(cos: float, slot: int, d: int = 8) -> np.ndarray:
    v = np.zeros(d, np.float64)
    v[0] = cos
    v[slot] = np.sqrt(1.0 - cos * cos)
    return v


def test_land_like_majority():
    assert LAND_KINDS == ("beach", "boat")
    query = np.zeros((1, 8), np.float64)
    query[0, 0] = 1.0
    # 3 of the top 5 are beach/boat; a closer non-land must not be required, and the 6th
    # (also land) must not be counted — otherwise this would be 4.
    bank_yes = np.stack([
        _cosine_row(0.99, 1),  # beach
        _cosine_row(0.90, 2),  # boat
        _cosine_row(0.80, 3),  # beach
        _cosine_row(0.70, 4),  # waves
        _cosine_row(0.60, 5),  # ocean
        _cosine_row(0.50, 6),  # beach, outside k
    ])
    kinds_yes = ["beach", "boat", "beach", "waves", "ocean", "beach"]
    assert land_like(query, bank_yes, kinds_yes).tolist() == [True]
    # Only 2 of the top 5 are land. The 6th is beach, so taking more than 5 would flip this.
    bank_no = np.stack([
        _cosine_row(0.99, 1),  # beach
        _cosine_row(0.90, 2),  # boat
        _cosine_row(0.80, 3),  # waves
        _cosine_row(0.70, 4),  # ocean
        _cosine_row(0.60, 5),  # benthic
        _cosine_row(0.50, 6),  # beach, outside k
    ])
    kinds_no = ["beach", "boat", "waves", "ocean", "benthic", "beach"]
    assert land_like(query, bank_no, kinds_no).tolist() == [False]


def test_encoder_mismatch_raises(tmp_path):
    _library(tmp_path)
    _, _, bank_encoder = load_bank(tmp_path)

    class Other:
        name = "other-enc"

        def __call__(self, images):
            raise AssertionError("encoder ran")

    with pytest.raises(ValueError, match="other-enc"):
        check_encoder(bank_encoder, Other())
    with pytest.raises(ValueError, match="other-enc"):
        embed_looks([], {}, Other(), bank_encoder=bank_encoder)


def _encode_like(images) -> np.ndarray:
    x = np.array([[im.size[0], im.size[1], float(np.asarray(im).mean()), 1.0]
                  for im in images], np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def test_probe_box_and_embed_looks(tmp_path):
    from symsorter.review.crops import crop_pair

    assert PROBE_PX == 96
    look = SimpleNamespace(frame="f0", u=200.0, v=150.0)
    assert probe_box(look) == (152.0, 102.0, 248.0, 198.0)
    path = tmp_path / "f0.jpg"
    Image.new("RGB", (400, 300), (10, 20, 30)).save(path)
    enc = _FakeEncoder()
    out = embed_looks([look], {"f0": path}, enc)
    with Image.open(path) as im:
        tight, ctx = crop_pair(im, probe_box(look))
    assert enc.calls == 2
    assert np.array_equal(np.asarray(enc.batches[0][0]), np.asarray(tight))
    assert np.array_equal(np.asarray(enc.batches[1][0]), np.asarray(ctx))
    expected = combined(_encode_like([tight]), _encode_like([ctx]))
    assert out.shape == expected.shape and np.allclose(out, expected)


def test_real_bank_loads():
    if not GOLDEN.is_dir():
        pytest.skip("golden library not on this machine")
    emb, kinds, encoder = load_bank(GOLDEN)
    assert set(kinds) >= {"waves", "benthic", "ocean", "beach", "boat", "animal"}
    assert emb.shape[0] == len(kinds) and emb.ndim == 2
    assert encoder == "dinov3:dinov2-base"


def test_embed_looks_decodes_each_frame_once(tmp_path, monkeypatch):
    """Looks are grouped by frame: one decode per frame, results in the caller's order."""
    import symsorter.blind.exclude as ex

    paths = {}
    for i, shade in enumerate((10, 200)):
        paths[f"f{i}"] = tmp_path / f"f{i}.jpg"
        Image.new("RGB", (400, 300), (shade, shade, shade)).save(paths[f"f{i}"])
    looks = [SimpleNamespace(frame=f, u=200.0, v=150.0) for f in ("f0", "f1", "f0", "f1", "f0")]
    opened = []
    real_open = ex.Image.open
    monkeypatch.setattr(ex.Image, "open", lambda p, *a, **k: (opened.append(Path(p).stem), real_open(p, *a, **k))[1])
    enc = _FakeEncoder()
    out = embed_looks(looks, paths, enc)
    assert sorted(opened) == ["f0", "f1"]
    # caller order kept: rows for f0 equal each other and differ from f1
    assert np.allclose(out[0], out[2]) and np.allclose(out[0], out[4])
    assert np.allclose(out[1], out[3]) and not np.allclose(out[0], out[1])
