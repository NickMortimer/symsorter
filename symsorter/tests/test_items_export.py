"""items.json sidecar and review-export-thumbs (context crops for the grid)."""
import json

import numpy as np
import pytest
from PIL import Image

from symsorter.clip_encode import load_existing_embeddings
from symsorter.items import ITEMS_SCHEMA, Item, load_items, write_items
from symsorter.review.contract import (
    Candidate,
    Candidates,
    combined,
    make_id,
    save_embeddings,
    write_candidates,
)
from symsorter.review.crops import CONTEXT_PX
from symsorter.review.export_thumbs import export_thumbs

ENCODER = "dinov3:dinov2-base"


def test_items_round_trip(tmp_path):
    items = [
        Item(
            "a~0.jpg",
            id="a#0",
            survey="AU/X/F1",
            flight="F1",
            frame_stem="a",
            box=(1.0, 2.0, 3.5, 4.0),
            score=0.5,
            probs={"surface": 0.25, "deep": 0.75},
            group="g1",
        ),
        Item("plain.jpg"),
    ]
    write_items(tmp_path, items, ENCODER, score_kind="sharpness")
    loaded, encoder, score_kind = load_items(tmp_path)
    assert ITEMS_SCHEMA == "symsorter.items/1"
    assert encoder == ENCODER
    assert score_kind == "sharpness"
    assert list(loaded) == ["a~0.jpg", "plain.jpg"]
    assert loaded["a~0.jpg"] == items[0]
    assert loaded["plain.jpg"] == items[1]
    raw = json.loads((tmp_path / "items.json").read_text(encoding="utf-8"))
    assert raw["schema"] == "symsorter.items/1"
    del raw["score_kind"]
    raw["encoder"] = None
    (tmp_path / "items.json").write_text(json.dumps(raw), encoding="utf-8")
    reloaded, encoder2, kind2 = load_items(tmp_path)
    assert reloaded == loaded
    assert encoder2 is None
    assert kind2 == "detector"


def test_missing_items_is_empty(tmp_path):
    assert load_items(tmp_path) == ({}, None, "detector")


def test_unknown_items_schema(tmp_path):
    from symsorter.review.contract import ContractError

    (tmp_path / "items.json").write_text(
        json.dumps({"schema": "nope/1", "items": []}), encoding="utf-8"
    )
    with pytest.raises(ContractError, match="schema"):
        load_items(tmp_path)


def _assert_context_crop(path, color):
    """Context crop is 244 px. JPEG chroma can move a pure channel by 1."""
    with Image.open(path) as im:
        assert im.size == (CONTEXT_PX, CONTEXT_PX)
        pixel = im.getpixel((10, 10))
        for channel, expected in zip(pixel, color):
            assert abs(channel - expected) <= 8


def _save_frame(folder, stem, color):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.jpg"
    Image.new("RGB", (400, 400), color).save(path)
    return path


def _write_flight(flight, candidates, emb_ids, tight, context):
    write_candidates(
        flight / "candidates.json",
        Candidates(
            "FLIGHT1", "SURVEY1", "det", "w.pt", 0.2, ENCODER, tuple(candidates)
        ),
    )
    save_embeddings(flight / "embeddings.npz", emb_ids, tight, context, ENCODER)


def test_export_writes_thumbs_items_and_grid_npz(tmp_path):
    frames = tmp_path / "frames"
    red = _save_frame(frames, "fr0", (255, 0, 0))
    green = _save_frame(frames, "fr1", (0, 255, 0))
    cands = (
        Candidate(
            make_id("fr0", 0), "fr0", (180, 180, 220, 220), 0.5, group="sight-1"
        ),
        Candidate(
            make_id("fr0", 1), "fr0", (200, 200, 260, 250), None, group="sight-1"
        ),
        Candidate(make_id("fr1", 0), "fr1", (150, 150, 190, 190), 0.25),
    )
    # Row order differs from candidates so export must join on id.
    emb_ids = [cands[2].id, cands[0].id, cands[1].id]
    rng = np.random.default_rng(0)
    tight = rng.normal(size=(3, 5)).astype(np.float32)
    context = rng.normal(size=(3, 7)).astype(np.float32)
    flight = tmp_path / "flight"
    flight.mkdir()
    _write_flight(flight, cands, emb_ids, tight, context)

    n = export_thumbs(flight, lambda c: {"fr0": red, "fr1": green}[c.frame_stem])
    assert n == 3
    thumbs = flight / "thumbs"
    jpgs = sorted(p.name for p in thumbs.glob("*.jpg"))
    assert jpgs == ["fr0~0.jpg", "fr0~1.jpg", "fr1~0.jpg"]
    _assert_context_crop(thumbs / "fr0~0.jpg", (255, 0, 0))
    _assert_context_crop(thumbs / "fr1~0.jpg", (0, 255, 0))

    loaded, encoder, score_kind = load_items(thumbs)
    assert encoder == ENCODER
    assert score_kind == "detector"
    assert [it.id for it in loaded.values()] == [c.id for c in cands]
    assert loaded["fr0~0.jpg"].id == "fr0#0"
    assert loaded["fr0~0.jpg"].file == "fr0~0.jpg"
    assert loaded["fr0~0.jpg"].survey == "SURVEY1"
    assert loaded["fr0~0.jpg"].flight == "FLIGHT1"
    assert loaded["fr0~0.jpg"].frame_stem == "fr0"
    assert loaded["fr0~0.jpg"].box == (180.0, 180.0, 220.0, 220.0)
    assert loaded["fr0~0.jpg"].score == 0.5
    assert loaded["fr0~0.jpg"].group == "sight-1"
    assert loaded["fr0~1.jpg"].score is None
    assert loaded["fr1~0.jpg"].group is None

    assert {p.name for p in thumbs.glob("*.npz")} == {"encoding_dinov3_000.npz"}
    emb, _, meta = load_existing_embeddings(thumbs / "encoding_dinov3_000.npz")
    assert set(emb) == set(jpgs)
    assert meta.get("model_type") == "dinov3"
    expect = combined(tight, context)
    by_id = {i: expect[k] for k, i in enumerate(emb_ids)}
    for name, vec in emb.items():
        assert np.allclose(vec, by_id[loaded[name].id])


def test_export_skips_missing_frame(tmp_path):
    img = _save_frame(tmp_path / "frames", "fr0", (0, 0, 255))
    gone = Candidate(make_id("gone", 0), "gone", (180, 180, 220, 220), 0.5, group="g")
    keep = Candidate(make_id("fr0", 0), "fr0", (180, 180, 220, 220), 0.25, group="g")
    rng = np.random.default_rng(2)
    tight = rng.normal(size=(2, 4)).astype(np.float32)
    context = rng.normal(size=(2, 4)).astype(np.float32)
    flight = tmp_path / "flight"
    flight.mkdir()
    _write_flight(flight, (gone, keep), [gone.id, keep.id], tight, context)

    n = export_thumbs(flight, lambda c: img if c.frame_stem == "fr0" else None)
    assert n == 1
    thumbs = flight / "thumbs"
    assert sorted(p.name for p in thumbs.glob("*.jpg")) == ["fr0~0.jpg"]
    loaded, _, _ = load_items(thumbs)
    assert list(loaded) == ["fr0~0.jpg"]
    assert loaded["fr0~0.jpg"].id == keep.id
    expect = combined(tight, context)
    emb, _, _ = load_existing_embeddings(thumbs / "encoding_dinov3_000.npz")
    assert set(emb) == {"fr0~0.jpg"}
    assert np.allclose(emb["fr0~0.jpg"], expect[1])


def test_cli_prints_skipped_frames(tmp_path):
    from typer.testing import CliRunner

    from symsorter.cli import app

    survey = tmp_path / "survey"
    _save_frame(survey / "FLIGHT1", "fr0", (10, 20, 30))
    keep = Candidate(make_id("fr0", 0), "fr0", (180, 180, 220, 220), 0.5)
    gone = Candidate(make_id("gone", 0), "gone", (180, 180, 220, 220), 0.25)
    rng = np.random.default_rng(1)
    tight = rng.normal(size=(2, 4)).astype(np.float32)
    context = rng.normal(size=(2, 4)).astype(np.float32)
    flight = tmp_path / "flight"
    flight.mkdir()
    _write_flight(flight, (keep, gone), [keep.id, gone.id], tight, context)

    res = CliRunner().invoke(
        app,
        ["review-export-thumbs", str(flight), "--survey-root", str(survey)],
    )
    assert res.exit_code == 0, res.output
    assert "1 candidates skipped (frame not found)" in res.output
    assert (flight / "thumbs" / "fr0~0.jpg").is_file()
    assert not (flight / "thumbs" / "gone~0.jpg").exists()
    assert (
        "Labels made in the grid on this export are saved to "
        "thumbs/classifications.json and are not yet written to the "
        "flight's audit.jsonl."
    ) in res.output


def test_items_docstring_states_box_score_kind_and_filenames():
    import symsorter.items as items

    for text in (items.__doc__ or "", items.Item.__doc__ or ""):
        folded = text.lower()
        assert "source-frame" in folded
        assert "[x1, y1, x2, y2]" in folded
        assert "candidates.json" in text
        assert "null" in folded and "omit" in folded
        assert "score_kind" in text
        assert "#" in text and "~" in text


def test_reexport_removes_previous_jpg_items_and_encoding(tmp_path):
    frames = tmp_path / "frames"
    red = _save_frame(frames, "fr0", (255, 0, 0))
    green = _save_frame(frames, "fr1", (0, 255, 0))
    keep = Candidate(make_id("fr0", 0), "fr0", (180, 180, 220, 220), 0.5)
    drop = Candidate(make_id("fr1", 0), "fr1", (180, 180, 220, 220), 0.25)
    rng = np.random.default_rng(3)
    tight = rng.normal(size=(2, 4)).astype(np.float32)
    context = rng.normal(size=(2, 4)).astype(np.float32)
    flight = tmp_path / "flight"
    flight.mkdir()
    _write_flight(flight, (keep, drop), [keep.id, drop.id], tight, context)

    assert export_thumbs(flight, lambda c: {"fr0": red, "fr1": green}[c.frame_stem]) == 2
    thumbs = flight / "thumbs"
    (thumbs / "stale.jpg").write_bytes(b"old")
    (thumbs / "encoding_dinov3_009.npz").write_bytes(b"old-encoding")
    (thumbs / "encoding_notes.txt").write_text("keep", encoding="utf-8")
    (thumbs / "notes.txt").write_text("keep", encoding="utf-8")
    (thumbs / "classifications.json").write_text('{"keep": true}', encoding="utf-8")

    n = export_thumbs(flight, lambda c: red if c.frame_stem == "fr0" else None)
    assert n == 1
    names = {p.name for p in thumbs.iterdir() if p.is_file()}
    assert "stale.jpg" not in names
    assert "fr1~0.jpg" not in names
    assert "encoding_dinov3_009.npz" not in names
    assert "fr0~0.jpg" in names
    assert "items.json" in names
    assert "encoding_dinov3_000.npz" in names
    assert "notes.txt" in names
    assert "encoding_notes.txt" in names
    assert (thumbs / "classifications.json").read_text(encoding="utf-8") == '{"keep": true}'
    loaded, _, _ = load_items(thumbs)
    assert list(loaded) == ["fr0~0.jpg"]
    assert loaded["fr0~0.jpg"].id == keep.id
