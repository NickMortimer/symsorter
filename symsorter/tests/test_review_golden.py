import csv
import json

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from symsorter.review.contract import ContractError, GOLDEN_SCHEMA
from symsorter.review.golden import finalise, load_golden, shortlist
from symsorter.tests.test_review_crops import FakeEncoder

HEADER = ["view", "crop_basename", "flight", "x1", "y1", "x2", "y2", "confidence",
          "class_name", "original_image", "status"]
FLIGHTS = {
    "MANGB_20211018T1141": "AU/MANGB/MANGB_20211018T1141",  # train
    "GRAV_20211020T0900": "AU/GRAV/GRAV_20211020T0900",      # train, excluded site
    "LAKE_20220101T0800": "AU/LAKE/LAKE_20220101T0800",      # val
    "SEAL_20220202T0800": "AU/SEAL/SEAL_20220202T0800",      # train but sealed
}


def _world(tmp_path, missing_frame=False):
    roots = tmp_path / "roots"
    rows = []
    for fi, flight in enumerate(FLIGHTS):
        (roots / flight / "images").mkdir(parents=True)
        for n in range(2):
            stem = f"{flight}_{n:03d}"
            if not (missing_frame and flight.startswith("MANGB") and n == 1):
                Image.new("RGB", (400, 300), (40 * fi + 30 * n + 20,) * 3).save(
                    roots / flight / "images" / f"{stem}.jpg")
            for j, view in enumerate(("surface", "deep")):
                x = 60 + 80 * j + 10 * n
                rows.append([view, f"{stem}_{j}.jpg", flight, x, 80, x + 30 + 8 * n + 5 * fi, 120 + 10 * j,
                             0.9, "turtle", f"/mnt/x/{stem}.jpg", "ok"])
    rows.append(["surface", "bad.jpg", "MANGB_20211018T1141", 1, 1, 30, 30, 0.9, "turtle",
                 "/mnt/x/MANGB_20211018T1141_000.jpg", "rejected"])
    csv_path = tmp_path / "thumb_roi.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(rows)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({
        "train": [FLIGHTS["MANGB_20211018T1141"], FLIGHTS["GRAV_20211020T0900"], FLIGHTS["SEAL_20220202T0800"]],
        "val": [FLIGHTS["LAKE_20220101T0800"]], "locked": []}))
    sealed = tmp_path / "sealed.txt"
    sealed.write_text(FLIGHTS["SEAL_20220202T0800"] + "\n")
    return csv_path, split, sealed, roots


def _run(tmp_path, **kw):
    csv_path, split, sealed, roots = _world(tmp_path, kw.pop("missing_frame", False))
    out = tmp_path / "sl"
    counts = shortlist(csv_path, split, sealed, [roots], out, FakeEncoder(), **kw)
    return counts, out


def _items(out):
    return json.loads((out / "shortlist.json").read_text())["items"]


def test_shortlist_uses_train_side_only_and_skips_sealed(tmp_path):
    counts, out = _run(tmp_path, k=3, exclude_sites=())
    # MANGB (4 rows) + GRAV (4 rows); LAKE is val, SEAL sealed, rejected row skipped
    assert counts["used"] == 8 and counts["frame_missing"] == 0
    flights = {i["flight"] for i in _items(out)}
    assert flights <= {"MANGB_20211018T1141", "GRAV_20211020T0900"}
    assert counts["selected"] == len(_items(out))
    for it in _items(out):
        assert (out / it["thumb"]).exists()
    assert "golden" in (out / "classes.yaml").read_text()
    assert (out / "embeddings.npz").exists()


def test_shortlist_excludes_grav_by_default(tmp_path):
    counts, out = _run(tmp_path, k=3)
    assert counts["used"] == 4
    assert all(not i["flight"].startswith("GRAV") for i in _items(out))
    (tmp_path / "b").mkdir()
    counts2, _ = _run(tmp_path / "b", k=3, exclude_sites=())
    assert counts2["used"] == 8


def test_shortlist_coverage_adds_missing_groups(tmp_path):
    counts, out = _run(tmp_path, k=1)
    items = _items(out)
    assert {"surface", "deep"} <= {i["view"] for i in items}
    assert any(i["reason"].startswith("coverage") for i in items)
    assert items[0]["id"].count("#g") == 1


def test_shortlist_counts_missing_frames(tmp_path):
    counts, out = _run(tmp_path, k=2, missing_frame=True)
    assert counts["frame_missing"] == 2 and counts["used"] == 2
    assert counts["rows"] == 17


def test_shortlist_never_walks_survey_roots(tmp_path):
    csv_path, split, sealed, roots = _world(tmp_path, missing_frame=True)
    stray = roots / "stray" / "deep" / "MANGB_20211018T1141_001.jpg"
    stray.parent.mkdir(parents=True)
    Image.new("RGB", (400, 300)).save(stray)
    counts = shortlist(csv_path, split, sealed, [roots], tmp_path / "sl", FakeEncoder(), k=2)
    assert counts["frame_missing"] == 2


def _pick(sl, names, tmp_path_file=None):
    files = [it["thumb"] for it in _items(sl)]
    chosen = [files[n] for n in names]
    images = [{"id": n, "file_name": f} for n, f in enumerate(files)]
    anns = [{"id": n, "image_id": files.index(f), "category_id": 1} for n, f in enumerate(chosen)]
    (sl / "classifications.json").write_text(json.dumps({
        "categories": [{"id": 1, "name": "golden"}], "images": images, "annotations": anns}))
    return [it["id"] for it in _items(sl) if it["thumb"] in chosen]


def test_finalise_writes_next_version_and_load_golden_round_trips(tmp_path):
    _, sl = _run(tmp_path, k=3)
    assert len(_items(sl)) >= 2
    ids = _pick(sl, [0, 1])
    with pytest.warns(UserWarning, match="6-10"):
        v1 = finalise(sl, tmp_path / "lib")
    assert v1 == tmp_path / "lib" / "turtle" / "v1"
    with pytest.warns(UserWarning):
        v2 = finalise(sl, tmp_path / "lib")
    assert v2.name == "v2"
    g = load_golden(v1)
    assert list(g.ids) == ids and g.version == "v1" and g.cls == "turtle"
    assert g.encoder == "fake"
    assert np.allclose(np.linalg.norm(g.emb, axis=1), 1.0, atol=1e-5)
    assert all(p.exists() for p in g.thumbs) and len(g.thumbs) == 2
    m = json.loads((v1 / "manifest.json").read_text())
    assert m["schema"] == GOLDEN_SCHEMA


def test_load_golden_rejects_bad_schema_and_id_mismatch(tmp_path):
    _, sl = _run(tmp_path, k=3)
    _pick(sl, [0, 1])
    with pytest.warns(UserWarning):
        v1 = finalise(sl, tmp_path / "lib")
    m = json.loads((v1 / "manifest.json").read_text())
    (v1 / "manifest.json").write_text(json.dumps({**m, "schema": "nope"}))
    with pytest.raises(ContractError):
        load_golden(v1)
    m["items"] = m["items"][::-1]
    (v1 / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ContractError):
        load_golden(v1)


def test_finalise_refuses_no_picks(tmp_path):
    _, sl = _run(tmp_path, k=3)
    (sl / "classifications.json").write_text(json.dumps({
        "categories": [{"id": 1, "name": "golden"}],
        "images": [{"id": 0, "file_name": _items(sl)[0]["thumb"]}], "annotations": []}))
    with pytest.raises(ValueError):
        finalise(sl, tmp_path / "lib")


def test_grid_npz_loads_in_grid_format(tmp_path):
    from symsorter.clip_encode import load_existing_embeddings
    _, sl = _run(tmp_path, k=3)
    emb, _, meta = load_existing_embeddings(sl / "grid.npz")
    assert set(emb) == {it["thumb"] for it in _items(sl)}
    assert all((sl / f).exists() for f in emb)
    assert meta["model_type"] == "dinov3"


def test_finalise_reads_grid_written_classifications(tmp_path):
    from symsorter.clip_encode import load_existing_embeddings
    from symsorter.io.classifications import build_coco_data
    _, sl = _run(tmp_path, k=3)
    emb, _, _ = load_existing_embeddings(sl / "grid.npz")
    names = sorted(emb)[:2]
    coco = build_coco_data(
        sl, emb, {}, ["golden"], {0: "1"}, {}, {n: {"class_id": 1, "class_name": "golden"} for n in names},
        class_ids={0: 1})
    assert len(coco["annotations"]) == 2
    (sl / "classifications.json").write_text(json.dumps(coco))
    with pytest.warns(UserWarning):
        v = finalise(sl, tmp_path / "lib")
    assert sorted(f"thumbs/{p.name}" for p in load_golden(v).thumbs) == names


def test_finalise_writes_label_per_picked_item(tmp_path):
    _, sl = _run(tmp_path, k=3)
    _pick(sl, [0, 1])
    first = Path(_items(sl)[0]["thumb"]).name
    with pytest.warns(UserWarning):
        v = finalise(sl, tmp_path / "lib", labels={first: "turtle_deep"})
    g = load_golden(v)
    assert g.labels == ("turtle_deep", "turtle")
