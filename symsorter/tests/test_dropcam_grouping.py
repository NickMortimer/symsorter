import json

from symsorter.dropcam.grouping import (
    DEFAULT_GROUP_REGEX,
    Group,
    build_stations,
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


def _setup(spec):
    """spec: list of (key, class) -> groups (3 files each, same stamp) and class map."""
    files, classes = [], {}
    for key, cls in spec:
        for f in names(key, n=3):
            files.append(f)
            classes[f] = cls
    groups, _ = group_frames(files, DEFAULT_GROUP_REGEX)
    return groups, classes


def test_build_stations_splits_at_clipboard():
    groups, classes = _setup([("0001", "clip"), ("0002", "bottom"), ("0003", "bottom"),
                              ("0004", "clip"), ("0005", "clip"), ("0006", "bottom"),
                              ("0007", "boat")])
    st = build_stations(groups, classes, "clip", {"bottom"})
    assert [s.key for s in st] == ["0001", "0004"]
    assert [s.index for s in st] == [1, 2]
    assert len(st[0].clipboard_files) == 3 and len(st[1].clipboard_files) == 6
    assert [g.key for g in st[0].groups] == ["0002", "0003"]
    assert [g.key for g in st[1].groups] == ["0006", "0007"]
    assert len(st[1].pickable) == 3 and all("_0006_" in f for f in st[1].pickable)


def test_leading_groups_form_none_station():
    groups, classes = _setup([("0001", "bottom"), ("0002", "clip"), ("0003", "bottom")])
    st = build_stations(groups, classes, "clip", {"bottom"})
    assert [s.key for s in st] == ["none", "0002"]
    assert [s.index for s in st] == [1, 2]
    assert st[0].clipboard_files == ()


def test_clipboard_needs_majority():
    groups, classes = _setup([("0001", "bottom"), ("0002", "bottom")])
    classes[groups[1].files[0]] = "clip"
    st = build_stations(groups, classes, "clip", {"bottom"})
    assert [s.key for s in st] == ["none"]
    assert len(st[0].groups) == 2


def test_duplicate_station_keys_suffixed():
    files = names("0001", stamp="20250508080000", n=3) + names("0002", stamp="20250508080001", n=3) \
        + names("0001", stamp="20250509080000", n=3)
    classes = {f: ("bottom" if "_0002_" in f else "clip") for f in files}
    # Group key is the regex capture, so both 0001 bursts share one Group unless stamps split them.
    groups, _ = group_frames(files, DEFAULT_GROUP_REGEX)
    st = build_stations(groups, classes, "clip", {"bottom"})
    assert [s.key for s in st] == ["0001", "0001-2"]


def test_missing_clipboard_class_gives_single_none_station():
    groups, classes = _setup([("0001", "clip"), ("0002", "bottom")])
    st = build_stations(groups, classes, "clipboard", {"bottom"})
    assert [s.key for s in st] == ["none"]
    assert len(st[0].groups) == 2
