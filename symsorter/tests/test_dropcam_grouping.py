import json

from symsorter.dropcam.grouping import (
    DEFAULT_GROUP_REGEX,
    group_frames,
    read_frame_classes,
    validate_group_regex,
)


def names(key, stamp="20250508093908", n=9, ext="JPG"):
    return [f"DJI_{stamp}_{key}_D_{i:03d}.{ext}" for i in range(1, n + 1)]


def test_default_regex_groups_bursts():
    files = names("0163") + names("0162") + ["Current.gpx"]
    groups, ignored = group_frames(files, DEFAULT_GROUP_REGEX)
    assert [g.key for g in groups] == ["0162", "0163"]
    assert all(len(g.files) == 9 for g in groups)
    assert groups[0].files[0].endswith("_0162_D_001.JPG")
    assert ignored == ["Current.gpx"]


def test_regex_is_case_insensitive():
    groups, ignored = group_frames(names("0162", ext="jpg"), DEFAULT_GROUP_REGEX)
    assert [g.key for g in groups] == ["0162"] and ignored == []


def test_order_by_stamp_then_number():
    files = names("0001", stamp="20250509080000", n=1) + names("9999", stamp="20250508080000", n=1)
    groups, _ = group_frames(files, DEFAULT_GROUP_REGEX)
    assert [g.key for g in groups] == ["9999", "0001"]


def test_validate_group_regex():
    assert validate_group_regex(DEFAULT_GROUP_REGEX) is None
    assert validate_group_regex("(")
    assert validate_group_regex(r"_\d{4}_")
    assert validate_group_regex(r"(\d)(\d)")


def test_read_frame_classes(tmp_path):
    coco = {
        "categories": [{"id": 0, "name": "clipboard"}, {"id": 1, "name": "bottom"}],
        "images": [
            {"id": 0, "file_name": "a.JPG"},
            {"id": 1, "file_name": "b.JPG", "hidden": True},
            {"id": 2, "file_name": "c.JPG"},
        ],
        "annotations": [
            {"id": 0, "image_id": 0, "category_id": 0},
            {"id": 1, "image_id": 1, "category_id": 1},
        ],
    }
    p = tmp_path / "classifications.json"
    p.write_text(json.dumps(coco))
    class_names, classes = read_frame_classes(p)
    assert class_names == ["clipboard", "bottom"]
    assert classes == {"a.JPG": "clipboard", "b.JPG": "bottom"}


def _bursts(spec):
    """spec: list of (key, [class per frame]) -> groups and class map."""
    files, classes = [], {}
    for key, cl in spec:
        for i, c in enumerate(cl, start=1):
            f = f"DJI_20250508093908_{key}_D_{i:03d}.JPG"
            files.append(f)
            if c:
                classes[f] = c
    groups, _ = group_frames(files, DEFAULT_GROUP_REGEX)
    return groups, classes


def test_group_stations_starts_at_clipboard_bursts():
    from symsorter.dropcam.grouping import group_stations
    groups, classes = _bursts([("0001", ["clip"] * 3), ("0002", ["bottom"] * 3), ("0003", ["bottom"] * 3),
                               ("0004", ["clip"] * 3), ("0005", ["clip"] * 3), ("0006", ["bottom"] * 3)])
    st = group_stations(groups, classes, "clip")
    assert [(k, [b.key for b in bs]) for k, bs in st] == [
        ("0001", ["0001", "0002", "0003"]), ("0004", ["0004", "0005", "0006"])]


def test_group_stations_leading_bursts_and_majority():
    from symsorter.dropcam.grouping import group_stations
    groups, classes = _bursts([("0001", ["bottom"] * 3), ("0002", ["clip", "bottom", "bottom"]),
                               ("0003", ["clip"] * 3), ("0004", ["bottom"] * 3)])
    st = group_stations(groups, classes, "clip")
    assert [(k, [b.key for b in bs]) for k, bs in st] == [
        ("none", ["0001", "0002"]), ("0003", ["0003", "0004"])]


def test_group_stations_duplicate_keys_suffixed_and_missing_class():
    from symsorter.dropcam.grouping import group_stations
    files = [f"DJI_2025050808000{s}_0001_D_00{i}.JPG" for s in (0, 2) for i in (1, 2)] + \
            [f"DJI_20250508080001_0002_D_00{i}.JPG" for i in (1, 2)]
    groups, _ = group_frames(files, DEFAULT_GROUP_REGEX)
    classes = {f: ("bottom" if "_0002_" in f else "clip") for f in files}
    assert [k for k, _ in group_stations(groups, classes, "clip")] == ["0001", "0001-2"]
    assert [k for k, _ in group_stations(groups, classes, "slate")] == ["none"]
