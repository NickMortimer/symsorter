"""Class number keys, own keys, aliases, and save."""
import os
import stat
import subprocess
import sys

import pytest
import yaml

from symsorter import keymap
from symsorter.core.class_manager import ClassManager


def load_yaml(tmp_path, entries):
    path = tmp_path / "classes.yaml"
    path.write_text(
        yaml.safe_dump({"classes": entries}, sort_keys=False),
        encoding="utf-8",
    )
    cm = ClassManager()
    assert cm.load(path)
    return cm


def test_normalise_key_is_public():
    """Class keys fold with the keymap helper, which must not need Qt."""
    assert keymap.normalise_key("k") == "K"
    assert keymap.normalise_key("p") == "P"
    assert keymap.normalise_key("del") == "Delete"
    assert keymap.normalise_key("shift+ctrl+q") == "Ctrl+Shift+Q"


def test_numbers_follow_file_order(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "surface"}, {"name": "deep"}])
    keys, warnings = cm.bindings("grid")
    assert keys[0][0] == "1" and keys[1][0] == "2" and warnings == []


def test_clashing_own_key_ignored_with_warning(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "plastic", "keystroke": "p"}])  # P is a grid tool
    keys, warnings = cm.bindings("grid")
    assert keys[0] == ("1",)
    assert any("plastic" in w and "P" in w and "prompt_point" in w for w in warnings)


def test_free_own_key_kept_as_extra(tmp_path):
    # The brief used "k". Grid reserves K for hold_lock_outlines, so a free
    # letter is Q. The stored "q" still comes back canonical upper-case.
    cm = load_yaml(tmp_path, [{"name": "kelp", "keystroke": "q"}])
    assert cm.bindings("grid")[0][0] == ("1", "Q")


def test_grid_k_is_reserved_not_a_free_class_key(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "kelp", "keystroke": "k"}])
    keys, warnings = cm.bindings("grid")
    assert keys[0] == ("1",)
    assert any(
        "kelp" in w and "K" in w and "hold_lock_outlines" in w for w in warnings
    )


def test_tenth_class_has_no_number(tmp_path):
    cm = load_yaml(tmp_path, [{"name": f"c{i}"} for i in range(10)])
    assert cm.bindings("grid")[0][9] == ()


def test_tenth_class_keeps_free_own_key(tmp_path):
    entries = [{"name": f"c{i}"} for i in range(9)]
    entries.append({"name": "extra", "keystroke": "q"})
    cm = load_yaml(tmp_path, entries)
    keys, warnings = cm.bindings("grid")
    assert keys[9] == ("Q",)
    assert warnings == []


def test_duplicate_own_keys_both_dropped(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "a", "keystroke": "k"}, {"name": "b", "keystroke": "k"}])
    keys, warnings = cm.bindings("grid")
    assert keys[0] == ("1",) and keys[1] == ("2",) and len(warnings) == 2


def test_duplicate_free_own_keys_both_dropped(tmp_path):
    """Same own key on two classes: neither keeps it, even when the key is free."""
    cm = load_yaml(
        tmp_path,
        [
            {"name": "alpha", "keystroke": "q"},
            {"name": "bravo", "keystroke": "Q"},
        ],
    )
    keys, warnings = cm.bindings("grid")
    assert keys[0] == ("1",) and keys[1] == ("2",)
    assert len(warnings) == 2
    assert any("alpha" in w and "Q" in w and "bravo" in w for w in warnings)
    assert any("bravo" in w and "Q" in w and "alpha" in w for w in warnings)


def test_own_number_key_dropped_with_warning(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "beach", "keystroke": "2"}])
    keys, warnings = cm.bindings("grid")
    assert keys[0] == ("1",)
    assert len(warnings) == 1
    assert "beach" in warnings[0] and "2" in warnings[0]


def test_own_key_clash_depends_on_screen(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "onward", "keystroke": "n"}])
    assert cm.bindings("grid")[0][0] == ("1", "N")
    keys, warnings = cm.bindings("outline")
    assert keys[0] == ("1",)
    assert any("onward" in w and "N" in w and "save_and_next" in w for w in warnings)


def test_own_key_chord_is_canonical_and_can_clash(tmp_path):
    free = load_yaml(tmp_path, [{"name": "kelp", "keystroke": "shift+q"}])
    assert free.bindings("grid")[0][0] == ("1", "Shift+Q")
    clash = load_yaml(tmp_path, [{"name": "plastic", "keystroke": "ctrl+s"}])
    keys, warnings = clash.bindings("grid")
    assert keys[0] == ("1",)
    assert any("plastic" in w and "Ctrl+S" in w and "save" in w for w in warnings)


def test_invalid_own_key_is_skipped_with_warning(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "plastic", "keystroke": "Foo+q"}])
    keys, warnings = cm.bindings("grid")
    assert keys[0] == ("1",)
    assert warnings == [
        "plastic: key 'Foo+q' is not a valid key (unknown modifier 'Foo' in 'Foo+q')"
    ]


def test_rename_keeps_old_name_as_alias_and_round_trips(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "turtle_deep", "class_id": 7}])
    cm.rename(0, "deep")
    assert cm.classes == ["deep"]
    assert cm.aliases[0] == ["turtle_deep"]
    assert cm.resolve("turtle_deep") == 0
    assert cm.class_ids[0] == 7
    cm.save(tmp_path / "out.yaml")
    cm2 = ClassManager()
    cm2.load(tmp_path / "out.yaml")
    assert cm2.classes == ["deep"] and cm2.resolve("turtle_deep") == 0 and cm2.class_ids[0] == 7
    assert cm2.aliases[0] == ["turtle_deep"]


def test_second_rename_appends_alias(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "turtle_deep", "class_id": 7}])
    cm.rename(0, "deep")
    cm.rename(0, "deeper")
    assert cm.classes == ["deeper"]
    assert cm.aliases[0] == ["turtle_deep", "deep"]
    assert cm.resolve("turtle_deep") == 0
    assert cm.resolve("deep") == 0
    assert cm.resolve("deeper") == 0


def test_rename_to_existing_name_refused(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "a", "aliases": ["old"]}, {"name": "b"}])
    with pytest.raises(ValueError):
        cm.rename(1, "a")
    with pytest.raises(ValueError):
        cm.rename(1, "old")
    assert cm.classes == ["a", "b"]
    assert cm.resolve("old") == 0
    assert cm.aliases[0] == ["old"]


def test_resolve_current_name_alias_and_unknown(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "surface", "aliases": ["old-surface"]}])
    assert cm.resolve("surface") == 0
    assert cm.resolve("old-surface") == 0
    assert cm.resolve("missing") is None


def test_add_assigns_next_class_id_and_round_trips(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "surface", "class_id": 7, "colour": "#abc"}])
    assert cm.colours == {0: "#abc"}
    cid = cm.add("kelp", keystroke="q", description="a plant", colour="#fff")
    assert cid == 8
    assert cm.classes == ["surface", "kelp"]
    assert cm.class_ids[1] == 8
    assert cm.id_to_index[8] == 1
    assert cm.class_keystrokes[1] == "q"
    assert cm.class_descriptions[1] == "a plant"
    assert cm.colours[1] == "#fff"
    assert cm.bindings("grid")[0][1] == ("2", "Q")
    cm.save(tmp_path / "out.yaml")
    cm2 = ClassManager()
    assert cm2.load(tmp_path / "out.yaml")
    assert cm2.classes == ["surface", "kelp"]
    assert cm2.class_ids == {0: 7, 1: 8}
    assert cm2.class_keystrokes[1] == "q"
    assert cm2.class_descriptions[1] == "a plant"
    assert cm2.colours == {0: "#abc", 1: "#fff"}
    assert cm2.bindings("grid")[0][1] == ("2", "Q")


def test_add_on_empty_starts_at_zero():
    cm = ClassManager()
    assert cm.add("surface") == 0
    assert cm.classes == ["surface"]
    assert cm.class_ids == {0: 0}
    assert cm.id_to_index == {0: 0}


def test_add_and_rename_refuse_blank_or_taken_name(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "surface", "aliases": ["old-surface"]}])
    with pytest.raises(ValueError):
        cm.add("surface")
    with pytest.raises(ValueError):
        cm.add("old-surface")
    with pytest.raises(ValueError):
        cm.add("  ")
    with pytest.raises(ValueError):
        cm.rename(0, "")
    assert cm.classes == ["surface"]
    assert cm.aliases[0] == ["old-surface"]


def test_remove_reindexes_later_classes(tmp_path):
    cm = load_yaml(
        tmp_path,
        [
            {"name": "gone", "class_id": 1, "aliases": ["old-gone"], "colour": "#111"},
            {"name": "stay", "class_id": 2, "colour": "#222"},
            {
                "name": "keep",
                "class_id": 5,
                "aliases": ["old-keep"],
                "keystroke": "q",
                "description": "kept",
            },
        ],
    )
    cm.remove(0)
    assert cm.classes == ["stay", "keep"]
    assert cm.resolve("gone") is None
    assert cm.resolve("old-gone") is None
    assert cm.resolve("old-keep") == 1
    assert cm.class_ids == {0: 2, 1: 5}
    assert cm.id_to_index == {2: 0, 5: 1}
    assert cm.colours == {0: "#222"}
    assert cm.class_descriptions == {1: "kept"}
    assert cm.bindings("grid")[0][0] == ("1",)
    assert cm.bindings("grid")[0][1] == ("2", "Q")


def test_move_changes_number_keys(tmp_path):
    cm = load_yaml(
        tmp_path,
        [
            {"name": "surface", "class_id": 3},
            {"name": "deep", "class_id": 7, "colour": "#123456", "aliases": ["old-deep"]},
        ],
    )
    cm.move(1, 0)
    assert cm.classes == ["deep", "surface"]
    assert cm.class_ids == {0: 7, 1: 3}
    assert cm.id_to_index == {7: 0, 3: 1}
    assert cm.colours == {0: "#123456"}
    assert cm.resolve("old-deep") == 0
    assert cm.resolve("deep") == 0
    assert cm.resolve("surface") == 1
    keys, warnings = cm.bindings("grid")
    assert keys[0] == ("1",) and keys[1] == ("2",) and warnings == []


def test_save_omits_unset_fields(tmp_path):
    cm = ClassManager()
    cm.add("only")
    path = tmp_path / "out.yaml"
    cm.save(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data == {"classes": [{"name": "only", "class_id": 0}]}


def test_failed_save_leaves_original_file_unchanged(tmp_path, monkeypatch):
    """A failure after the temp file exists must not replace or leave that temp."""
    cm = ClassManager()
    cm.add("keep")
    path = tmp_path / "classes.yaml"
    cm.save(path)
    original = path.read_bytes()
    cm.add("extra")

    def boom(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="disk full"):
        cm.save(path)
    assert path.read_bytes() == original
    assert [p.name for p in tmp_path.iterdir()] == ["classes.yaml"]


def test_save_keeps_mode_of_existing_file(tmp_path):
    cm = ClassManager()
    cm.add("surface")
    path = tmp_path / "classes.yaml"
    path.write_text("placeholder\n", encoding="utf-8")
    os.chmod(path, 0o644)
    before = stat.S_IMODE(path.stat().st_mode)
    assert before == 0o644
    # 0o077 would create a new file as 0o600, which is also mkstemp's mode.
    # Staying at 0o644 means save copied this file's mode, not the umask.
    previous = os.umask(0o077)
    try:
        cm.save(path)
    finally:
        os.umask(previous)
    assert stat.S_IMODE(path.stat().st_mode) == before
    assert b"surface" in path.read_bytes()


def test_save_new_file_uses_umask_mode(tmp_path):
    cm = ClassManager()
    cm.add("surface")
    path = tmp_path / "classes.yaml"
    assert not path.exists()
    # 0o027 -> 0o640, which is neither mkstemp's 0o600 nor a hardcoded 0o644.
    previous = os.umask(0o027)
    try:
        cm.save(path)
        mode = stat.S_IMODE(path.stat().st_mode)
    finally:
        os.umask(previous)
    assert mode == (0o666 & ~0o027)
    assert b"surface" in path.read_bytes()


def test_reload_clears_aliases_and_colours(tmp_path):
    cm = load_yaml(tmp_path, [{"name": "surface", "aliases": ["old"], "colour": "#fff"}])
    assert cm.aliases == {0: ["old"]}
    assert cm.colours == {0: "#fff"}
    (tmp_path / "classes.yaml").write_text(
        "classes:\n- name: deep\n",
        encoding="utf-8",
    )
    assert cm.load(tmp_path / "classes.yaml")
    assert cm.classes == ["deep"]
    assert cm.aliases == {}
    assert cm.colours == {}


def test_old_files_still_load(tmp_path):
    """Letter keystrokes, no aliases, and the plain-text format."""
    yaml_path = tmp_path / "classes.yaml"
    yaml_path.write_text(
        "classes:\n"
        "  - name: kelp\n"
        "    keystroke: q\n"
        "  - name: plastic\n"
        "    keystroke: p\n",
        encoding="utf-8",
    )
    cm = ClassManager()
    assert cm.load(yaml_path) is True
    assert cm.classes == ["kelp", "plastic"]
    assert cm.aliases == {}
    assert cm.colours == {}
    assert cm.class_keystrokes[0] == "q"
    keys, warnings = cm.bindings("grid")
    assert keys[0] == ("1", "Q")
    assert keys[1] == ("2",)
    assert any("plastic" in w and "P" in w for w in warnings)

    text_path = tmp_path / "classes.txt"
    text_path.write_text("# comment\n\nturtle\nwaves:s\n", encoding="utf-8")
    cm2 = ClassManager()
    assert cm2.load(text_path) is True
    assert cm2.classes == ["turtle", "waves"]
    assert cm2.class_keystrokes == {1: "s"}
    assert cm2.aliases == {}
    assert cm2.class_ids == {0: 0, 1: 1}
    keys2, warnings2 = cm2.bindings("grid")
    assert keys2[0] == ("1",)
    assert keys2[1] == ("2", "S")
    assert warnings2 == []

    string_yaml = tmp_path / "strings.yaml"
    string_yaml.write_text("classes:\n- turtle\n- waves\n", encoding="utf-8")
    cm3 = ClassManager()
    assert cm3.load(string_yaml) is True
    assert cm3.classes == ["turtle", "waves"]
    assert cm3.bindings("grid")[0][0] == ("1",)
    assert cm3.bindings("grid")[0][1] == ("2",)


def test_bindings_do_not_need_qapplication():
    code = """
from PySide6.QtWidgets import QApplication
from symsorter.core.class_manager import ClassManager
cm = ClassManager()
cm.add("kelp", keystroke="q")
keys, warnings = cm.bindings("grid")
assert keys[0] == ("1", "Q") and warnings == []
assert QApplication.instance() is None
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
