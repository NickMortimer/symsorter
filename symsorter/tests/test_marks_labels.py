from symsorter.marks.labels import LABELS, map_label


def test_label_map():
    assert map_label("turtle_deep") == ("turtle", "deep", False)
    assert map_label("turtle-surface") == ("turtle", "surface", False)
    assert map_label("waves") == ("waves", None, True)
    assert map_label("shark") == ("shark", None, False)
    assert map_label("something_new") is None


def test_strip_but_no_case_folding():
    assert map_label("  shark ") == ("shark", None, False)
    assert map_label("Shark") is None


def test_every_mapped_label_is_known():
    import yaml
    from pathlib import Path
    from symsorter.marks import labels
    raw = yaml.safe_load(
        Path(labels.__file__).with_name("label_map.yaml").read_text(encoding="utf-8"))
    assert raw
    from symsorter.marks.schema import VIEWS
    for name in raw:
        assert map_label(name)[0] in LABELS
        assert map_label(name)[1] is None or map_label(name)[1] in VIEWS
    assert "not_of_interest" in LABELS


def test_turtle_blob_is_deep():
    assert map_label("turtle_blob") == ("turtle", "deep", False)


def test_turtle_jbs_is_just_below():
    assert map_label("turtle_jbs") == ("turtle", "just_below", False)


def test_every_queue_class_but_unsure_maps():
    from symsorter.marks.queue import QUEUE_CLASSES
    for c in QUEUE_CLASSES:
        if c != "unsure":
            assert map_label(c) is not None, c
    assert map_label("turtle_just_below") == ("turtle", "just_below", False)
    assert map_label("not_of_interest") == ("not_of_interest", None, True)
