"""Shared keymap: one binding list per screen, and the grid menus read it."""
import pytest
from PySide6.QtGui import QAction, QKeySequence

from symsorter import keymap
from symsorter.image_browser import ImageBrowser


def test_no_duplicate_bindings_on_any_screen():
    for screen in keymap.SCREENS:
        assert keymap.duplicates(screen) == {}, screen


def test_numbers_are_never_tool_keys():
    for screen in keymap.SCREENS:
        assert not (keymap.reserved(screen) & set(keymap.CLASS_NUMBER_KEYS)), screen


def test_grid_keys_match_todays_menu():
    assert keymap.keys_for("grid", "reset_order") == ("R",)
    assert keymap.keys_for("grid", "show_labels") == ("L",)
    assert keymap.keys_for("grid", "outline_overlays") == ("Shift+O",)
    assert keymap.keys_for("grid", "save") == ("Ctrl+S",)


def test_help_text_lists_every_action():
    text = keymap.help_text("grid")
    lines = text.splitlines()
    assert len(lines) == len(keymap.SCREENS["grid"])
    for b in keymap.SCREENS["grid"]:
        assert f"{' / '.join(b.keys)} — {b.help}" in lines
    outline = keymap.help_text("outline").splitlines()
    assert (
        "N / Ctrl+Return / Ctrl+Enter — "
        "Save and open the next image that needs work"
    ) in outline


def test_unknown_screen_and_action_raise():
    with pytest.raises(KeyError):
        keymap.keys_for("no-such-screen", "save")
    with pytest.raises(KeyError):
        keymap.keys_for("grid", "no-such-action")


def test_menus_use_keymap(qapp):
    """Every grid binding is a menu QAction whose shortcuts match the keymap."""
    window = ImageBrowser()
    try:
        by_name = {
            act.objectName(): act
            for act in window.findChildren(QAction)
            if act.objectName()
        }
        for binding in keymap.SCREENS["grid"]:
            action = by_name[binding.action]
            got = tuple(
                sc.toString(QKeySequence.PortableText) for sc in action.shortcuts()
            )
            assert got == keymap.keys_for("grid", binding.action)
    finally:
        window.close()


def test_screens_are_the_six_labelled_views():
    assert set(keymap.SCREENS) == {
        "grid",
        "outline",
        "slice",
        "review",
        "dot",
        "dropcam",
    }
    assert keymap.CLASS_NUMBER_KEYS == tuple("123456789")
