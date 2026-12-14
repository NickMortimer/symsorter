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
    for name in ["turtle_deep", "beach", "benthic", "boat", "ocean", "waves",
                 "ray", "shark", "dugong", "dolphin"]:
        assert map_label(name)[0] in LABELS
    assert "not_of_interest" in LABELS
