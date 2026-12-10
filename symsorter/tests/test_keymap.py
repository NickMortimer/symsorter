"""Shared keymap: one binding list per screen, and the grid menus read it."""
import subprocess
import sys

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
    """Menu-backed grid bindings are QActions whose shortcuts match the keymap.

    Filter bindings (``menu`` false) are not QActions; ``reserved`` still
    sees them.
    """
    window = ImageBrowser()
    try:
        by_name = {
            act.objectName(): act
            for act in window.findChildren(QAction)
            if act.objectName()
        }
        menu_bindings = [b for b in keymap.SCREENS["grid"] if b.menu]
        assert menu_bindings
        assert any(not b.menu for b in keymap.SCREENS["grid"])
        for binding in menu_bindings:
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


def test_grid_reserves_outline_prompt_keys():
    """Keys GridOutlinePromptFilter binds are reserved, menu or not."""
    assert {"K", "Delete", "Backspace", "Shift+Delete"} <= keymap.reserved("grid")


def test_reserved_and_duplicates_do_not_create_qapplication():
    """A headless import must not leave a QApplication behind."""
    code = """
from PySide6.QtWidgets import QApplication
from symsorter import keymap
for screen in list(keymap.SCREENS):
    keymap.reserved(screen)
    keymap.duplicates(screen)
assert QApplication.instance() is None
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_normalised_keys_share_one_spelling_and_modifier_order(monkeypatch):
    """Ctrl, Alt, Shift, Meta; Delete not Del; no Qt app required to fold aliases."""
    monkeypatch.setitem(
        keymap.SCREENS,
        "_norm",
        (
            keymap.Binding("one", ("del",), "one"),
            keymap.Binding("two", ("Delete",), "two"),
            keymap.Binding(
                "chord",
                (
                    "shift+ctrl+alt+meta+k",
                    "Shift+Delete",
                    "ctrl++",
                    "escape",
                    "PageUp",
                ),
                "chord",
            ),
        ),
    )
    assert keymap.reserved("_norm") == {
        "Delete",
        "Shift+Delete",
        "Ctrl+Alt+Shift+Meta+K",
        "Ctrl++",
        "Esc",
        "PgUp",
    }
    assert keymap.duplicates("_norm") == {"Delete": ["one", "two"]}
