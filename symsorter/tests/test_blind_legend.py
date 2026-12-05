"""Legend thumbs drawn from the newest golden version, skipping sliced flights."""
import json
from pathlib import Path

from PIL import Image

from symsorter.blind.dots import DOT_CLASSES
from symsorter.blind.legend import build_legend, legend_record

_SECRET = b"SECRET-SURVEY-TOKEN"


def _mean(path: Path) -> tuple[float, float, float]:
    with Image.open(path) as image:
        pixels = list(image.convert("RGB").getdata())
    count = len(pixels)
    return tuple(sum(pixel[channel] for pixel in pixels) / count for channel in range(3))


def _thumb(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (30, 18), color)
    exif = image.getexif()
    exif[270] = _SECRET.decode("ascii")
    image.save(path, format="JPEG", quality=90, exif=exif, icc_profile=b"FAKEICC")


def _version(root: Path, cls: str, version: str, items: list[dict]) -> None:
    vdir = root / cls / version
    payload = []
    for item in items:
        name = f"{item['id']}.jpg"
        _thumb(vdir / "thumbs" / name, item["color"])
        entry = {"id": item["id"], "thumb": f"thumbs/{name}"}
        if "label" in item:
            entry["label"] = item["label"]
        if "survey_id" in item:
            entry["survey_id"] = item["survey_id"]
        payload.append(entry)
    manifest = {
        "schema": "symsorter.review_golden/1",
        "version": version,
        "class": cls,
        "encoder": "test",
        "items": payload,
    }
    (vdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _tree(root: Path) -> None:
    # v10 is newest numerically; a lexical sort would keep v2.
    _version(root, "turtle", "v2", [
        {"id": "old-surface", "label": "turtle_surface",
         "survey_id": "AU/OLD/KEEPME", "color": (10, 180, 20)},
    ])
    _version(root, "turtle", "v10", [
        {"id": "skip-surface", "label": "turtle_surface",
         "survey_id": "AU/SITE/SKIPME", "color": (220, 10, 10)},
        {"id": "keep-surface", "label": "turtle_surface",
         "survey_id": "AU/SITE/KEEPME", "color": (10, 10, 220)},
        {"id": "deep", "label": "turtle_deep",
         "survey_id": "AU/SITE/KEEPME", "color": (10, 180, 20)},
        {"id": "deep-later", "label": "turtle_deep", "color": (240, 240, 10)},
    ])
    _version(root, "turtle", "shortlist_v3", [
        {"id": "not-a-version", "label": "turtle_surface", "color": (240, 240, 240)},
    ])
    _version(root, "dugong", "v1", [
        {"id": "d-old", "color": (1, 1, 1)},
    ])
    _version(root, "dugong", "v4", [
        {"id": "d-skip", "survey_id": "SKIPME", "color": (220, 10, 10)},
        {"id": "d-keep", "survey_id": "OTHER/KEEPME", "color": (10, 10, 220)},
    ])
    _version(root, "shark", "v2", [
        {"id": "s-all", "survey_id": "X/SKIPME", "color": (220, 10, 10)},
    ])
    _version(root, "other_animal", "v9", [
        {"id": "should-ignore", "color": (255, 0, 0)},
    ])


def test_build_legend_newest_skip_excluded_and_plain_classes(tmp_path):
    root = tmp_path / "golden"
    _tree(root)
    source = root / "turtle" / "v10" / "thumbs" / "keep-surface.jpg"
    assert _SECRET in source.read_bytes()
    out = tmp_path / "legend"
    result = build_legend(root, out, {"SKIPME"})
    assert list(result) == list(DOT_CLASSES)
    assert result["turtle_surface"] == "legend/turtle_surface.jpg"
    assert result["turtle_deep"] == "legend/turtle_deep.jpg"
    assert result["dugong"] == "legend/dugong.jpg"
    assert result["ray"] is None
    assert result["shark"] is None
    assert result["other_animal"] is None
    assert result["unsure"] is None
    assert not (out / "ray.jpg").exists()
    assert not (out / "shark.jpg").exists()
    assert not (out / "other_animal.jpg").exists()
    assert not (out / "unsure.jpg").exists()

    red, green, blue = _mean(out / "turtle_surface.jpg")
    assert blue > red and blue > green
    red, green, blue = _mean(out / "turtle_deep.jpg")
    assert green > red and green > blue
    red, _green, blue = _mean(out / "dugong.jpg")
    assert blue > 100 and red < 80

    with Image.open(out / "turtle_surface.jpg") as image:
        assert image.size == (96, 96)
        assert len(image.getexif()) == 0
        assert "exif" not in image.info
        assert "icc_profile" not in image.info
        assert "xmp" not in image.info
    raw = (out / "turtle_surface.jpg").read_bytes()
    assert _SECRET not in raw
    assert b"SKIPME" not in raw
    assert b"KEEPME" not in raw
    assert b"FAKEICC" not in raw


def test_legend_record_names_version_and_item(tmp_path):
    root = tmp_path / "golden"
    _tree(root)
    record = legend_record(root, {"SKIPME"})
    assert record["turtle_surface"] == {"version": "v10", "id": "keep-surface"}
    assert record["turtle_deep"] == {"version": "v10", "id": "deep"}
    assert record["dugong"] == {"version": "v4", "id": "d-keep"}
    assert record["ray"] is None
    assert record["shark"] is None
    assert record["other_animal"] is None
    assert record["unsure"] is None


def test_class_with_no_source_is_none(tmp_path):
    out = tmp_path / "legend"
    result = build_legend(tmp_path / "missing", out, set())
    assert result == {name: None for name in DOT_CLASSES}
    assert out.is_dir()
    assert list(out.iterdir()) == []
