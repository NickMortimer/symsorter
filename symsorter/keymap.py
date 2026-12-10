"""Shared key bindings for every labelling screen.

Number keys 1–9 are classes (``CLASS_NUMBER_KEYS``), not tool bindings.
The dot viewer’s 1–6 and ``U`` are class keys (``symsorter.blind.dots.KEYS``)
and are left out. Adjudication is not its own screen.

``reserved`` and ``duplicates`` fold key strings in pure Python. Modifiers
are ordered Ctrl, Alt, Shift, Meta and joined with ``+``. A single letter
is upper-cased. Named keys use one spelling (``Delete`` not ``Del``,
``Esc``, ``PgUp``, ``PgDown``), the same words ``QKeySequence`` portable
text uses except for that Delete choice. This module does not create a
``QApplication``.
"""
from __future__ import annotations

from typing import NamedTuple


class Binding(NamedTuple):
    action: str
    keys: tuple[str, ...]
    help: str
    # Grid only. False when GridOutlinePromptFilter binds the key and there
    # is no menu QAction. Other screens leave the default.
    menu: bool = True


CLASS_NUMBER_KEYS = tuple("123456789")

# Click-lasso Backspace on the canvas pops a point. It is not listed: the
# outline shortcut and the slice key table both bind Backspace to deleting
# the selected polygon, and one key cannot name two actions.
_OUTLINE: tuple[Binding, ...] = (
    Binding("tool_edit", ("E",), "Edit vertices"),
    Binding("tool_add", ("A",), "Add a vertex"),
    Binding("tool_lasso", ("L",), "Lasso: remove vertices inside a region"),
    Binding("tool_eraser", ("R",), "Erase nearby vertices"),
    Binding("tool_point", ("P",), "Add a polygon from a SAM point"),
    Binding("tool_box", ("B",), "Add a polygon from a SAM box"),
    Binding(
        "rectangle_replace",
        ("Shift+B",),
        "Replace the selected polygon with a dragged rectangle",
    ),
    Binding("tool_delete", ("D",), "Click a polygon to delete it"),
    Binding("tool_pan", ("H",), "Pan the view"),
    Binding("lock_selected", ("K",), "Lock the selected polygon"),
    Binding("unlock_selected", ("Shift+K",), "Unlock the selected polygon"),
    Binding("sam_from_boxes", ("S",), "Run SAM on imported boxes"),
    Binding("fit_view", ("F",), "Fit the view to the polygons"),
    Binding(
        "toggle_frame_panel",
        ("Shift+F",),
        "Show or hide the original-frame panel",
    ),
    Binding("show_prev", ("Left",), "Previous image"),
    Binding("show_next", ("Right",), "Next image"),
    Binding("save", ("Ctrl+S",), "Save polygons"),
    Binding(
        "save_and_next",
        ("N", "Ctrl+Return", "Ctrl+Enter"),
        "Save and open the next image that needs work",
    ),
    Binding("delete_selected", ("Delete", "Backspace"), "Delete the selected polygon"),
    Binding("finish_lasso", ("Return", "Enter"), "Finish a click-lasso"),
    Binding("escape", ("Esc",), "Cancel a lasso, or close"),
    Binding("hide_overlays", ("Space",), "Hold to hide overlays"),
)

_SLICE: tuple[Binding, ...] = (
    Binding("next_tile", ("Tab",), "Next grid tile"),
    Binding("prev_tile", ("Shift+Tab",), "Previous grid tile"),
    Binding("toggle_overview", ("G",), "Toggle the whole slice and the current tile"),
    Binding("complete", ("C", "N"), "Save the slice as complete and open the next"),
    Binding("hide_overlays", ("Space",), "Hold to hide outlines and the grid"),
    Binding("reject", ("X",), "Reject the slice"),
    Binding("skip", ("Shift+Space",), "Skip the slice"),
    Binding("next_slice", ("Right",), "Next unreviewed slice"),
    Binding("prev_slice", ("Left",), "Previous slice"),
    Binding("recentre", ("Shift+R",), "Re-centre the slice on its outlines"),
    Binding("adopt_neighbours", ("Shift+A",), "Adopt neighbour outlines"),
    Binding("tool_edit", ("E",), "Edit vertices"),
    Binding("tool_add", ("A",), "Add a vertex"),
    Binding("tool_lasso", ("L",), "Lasso: remove vertices inside a region"),
    Binding("tool_eraser", ("R",), "Erase nearby vertices"),
    Binding("tool_point", ("P",), "Add a polygon from a SAM point"),
    Binding("tool_box", ("B",), "Add a polygon from a SAM box"),
    Binding("tool_delete", ("D",), "Click a polygon to delete it"),
    Binding("tool_pan", ("H",), "Pan the view"),
    Binding("fit_view", ("F",), "Fit the view"),
    Binding("delete_selected", ("Delete", "Backspace"), "Delete the selected polygon"),
    Binding("finish_lasso", ("Return", "Enter"), "Finish a click-lasso"),
    Binding("escape", ("Esc",), "Cancel a lasso, or close"),
)

# Zoom also runs for other Shift/Ctrl combinations of these key codes.
# These are the codes the handler names, plus the README chords.
_REVIEW: tuple[Binding, ...] = (
    Binding("fill_uncovered", ("A",), "Fill every unmarked tile with the brush"),
    Binding("hold_reject", ("C",), "Hold so clicks mark reject"),
    Binding("unsure", ("U",), "Mark the tile under the pointer unsure"),
    Binding("hold_swap", ("X",), "Hold to stamp the other brush"),
    Binding("undo", ("Z",), "Undo the last screen"),
    Binding("show_box", ("Space",), "Hold to show the detection box"),
    Binding("commit", ("Return", "Enter"), "Commit the screen"),
    Binding(
        "clear_screen",
        ("Delete", "Backspace"),
        "Clear stamps, rejects, unsure marks and crosses on the screen",
    ),
    Binding("close_popup", ("Esc",), "Close the group or reference popup"),
    Binding(
        "zoom_in",
        ("+", "=", "Ctrl++", "Ctrl+=", "Ctrl+Shift+="),
        "Zoom the tiles in",
    ),
    Binding(
        "zoom_out",
        ("-", "_", "Ctrl+-", "Ctrl+Shift+-"),
        "Zoom the tiles out",
    ),
)

_DOT: tuple[Binding, ...] = (
    Binding("next_tile", ("Tab",), "Next grid tile"),
    Binding("prev_tile", ("Shift+Tab",), "Previous grid tile"),
    Binding("fit_view", ("F",), "Fit the slice in the view"),
    Binding("toggle_overview", ("G",), "Toggle the whole slice and the current tile"),
    Binding("prev_slice", ("Left",), "Previous slice"),
    Binding("next_slice", ("Right",), "Next slice that is not done"),
    Binding("swap_class", ("X",), "Hold to swap the current and previous class"),
    Binding("undo", ("Z",), "Undo the last dot edit"),
    Binding("save", ("D",), "Save this slice and advance"),
    Binding("escape", ("Esc",), "Close the class popup, or the window"),
)

_DROPCAM: tuple[Binding, ...] = (
    Binding("preview", ("Space",), "Hold for a big preview"),
    Binding("pick", ("Return", "Enter"), "Pick the best frame of this burst"),
    Binding("knock_frame", ("X",), "Knock out the current frame"),
    Binding("knock_burst", ("Shift+X",), "Knock out the whole burst"),
    Binding("undo_knock", ("U",), "Undo the last knockout"),
    Binding("none_usable", ("0",), "Mark this burst none usable"),
    Binding("next_station", ("N", "PgDown"), "Next station"),
    Binding("prev_station", ("P", "PgUp"), "Previous station"),
    Binding("reload", ("R",), "Reload stations"),
    Binding("move_left", ("Left",), "Previous frame"),
    Binding("move_right", ("Right",), "Next frame"),
    Binding("move_up", ("Up",), "Previous burst"),
    Binding("move_down", ("Down",), "Next burst"),
    Binding("zoom", ("Z",), "Open a zoomed view of the current frame"),
    Binding("close", ("Esc",), "Close the window"),
)

SCREENS: dict[str, tuple[Binding, ...]] = {
    "grid": (
        Binding("load_embeddings", ("Ctrl+O",), "Load embeddings from NPZ file"),
        Binding("load_class_file", ("Ctrl+Shift+O",), "Load YOLO class names file"),
        Binding("edit_classes", (), "Edit classes…", menu=True),
        Binding("save", ("Ctrl+S",), "Save classifications and hidden flags"),
        Binding(
            "export_json",
            ("Ctrl+J",),
            "Export classifications as COCO-style JSON",
        ),
        Binding(
            "import_json",
            ("Ctrl+Shift+J",),
            "Import classifications from COCO-style JSON",
        ),
        Binding(
            "export_yolo",
            ("Ctrl+E",),
            "Export classifications as YOLO annotations",
        ),
        Binding("reset_order", ("R",), "Reset images to original order"),
        Binding(
            "show_labels",
            ("L",),
            "Toggle classification labels below thumbnails",
        ),
        Binding("sort_by_class", ("Shift+C",), "Sort images by classification"),
        Binding(
            "sort_by_outline_needs_work",
            ("Shift+W",),
            "Unlocked or missing polygons first; quality-locked last",
        ),
        Binding(
            "show_classified",
            ("Ctrl+Shift+C",),
            "Show all classified images",
        ),
        Binding(
            "outline_viewer",
            ("O",),
            "Show LabelMe polygons on the selected thumbs",
        ),
        Binding(
            "outline_overlays",
            ("Shift+O",),
            "Draw sibling LabelMe polygons on grid thumbnails",
        ),
        Binding("prompt_off", ("Shift+P",), "Turn in-grid SAM prompting off"),
        Binding(
            "prompt_point",
            ("P",),
            "Click a grid thumb to add a SAM polygon",
        ),
        Binding("prompt_box", ("B",), "Drag a box on a grid thumb to prompt SAM"),
        Binding(
            "prompt_delete",
            ("D",),
            "Click a polygon on a grid thumb to delete it",
        ),
        Binding("increase_thumbnail_size", ("Ctrl+=",), "Increase thumbnail size"),
        Binding("decrease_thumbnail_size", ("Ctrl+-",), "Decrease thumbnail size"),
        Binding("increase_crop_zoom", ("Ctrl+Shift+=",), "Increase crop zoom"),
        Binding("decrease_crop_zoom", ("Ctrl+Shift+-",), "Decrease crop zoom"),
        # GridOutlinePromptFilter, not menu QActions. K is a hold (Shift on
        # the click unlocks). Shift+Backspace clears, same as Shift+Delete.
        Binding(
            "hold_lock_outlines",
            ("K",),
            "Hold and click a thumb to lock its outlines; Shift+click unlocks",
            menu=False,
        ),
        Binding(
            "delete_last_outline",
            ("Delete", "Backspace"),
            "Delete the last polygon on the selected thumb",
            menu=False,
        ),
        Binding(
            "clear_outlines",
            ("Shift+Delete", "Shift+Backspace"),
            "Clear every polygon on the selected thumb",
            menu=False,
        ),
    ),
    "outline": _OUTLINE,
    "slice": _SLICE,
    "review": _REVIEW,
    "dot": _DOT,
    "dropcam": _DROPCAM,
}

# Canonical modifier order. Qt portable text puts Meta first; this list does not.
_MODIFIER_ORDER = ("Ctrl", "Alt", "Shift", "Meta")
_MODIFIERS = {name.lower(): name for name in _MODIFIER_ORDER}

# One spelling per named key. ``Delete`` is chosen over Qt's ``Del``.
_NAMED_KEYS = {
    "del": "Delete",
    "delete": "Delete",
    "esc": "Esc",
    "escape": "Esc",
    "backspace": "Backspace",
    "return": "Return",
    "enter": "Enter",
    "space": "Space",
    "tab": "Tab",
    "left": "Left",
    "right": "Right",
    "up": "Up",
    "down": "Down",
    "pgup": "PgUp",
    "pageup": "PgUp",
    "pgdown": "PgDown",
    "pagedown": "PgDown",
}


def normalise_key(key: str) -> str:
    """Fold ``key`` to the canonical ``+``-joined form. No Qt objects."""
    text = key.strip()
    if text == "+":
        return "+"
    parts = text.split("+")
    # "Ctrl++" splits to ["Ctrl", "", ""] — the key is plus.
    if len(parts) >= 2 and parts[-1] == "" and parts[-2] == "":
        key_token = "+"
        mod_tokens = parts[:-2]
    else:
        key_token = parts[-1]
        mod_tokens = parts[:-1]
    modifiers = []
    for token in mod_tokens:
        canon = _MODIFIERS.get(token.lower())
        if canon is None:
            raise ValueError(f"unknown modifier {token!r} in {key!r}")
        modifiers.append(canon)
    modifiers.sort(key=_MODIFIER_ORDER.index)
    named = _NAMED_KEYS.get(key_token.lower())
    if named is not None:
        canonical = named
    elif len(key_token) == 1 and key_token.isalpha():
        canonical = key_token.upper()
    else:
        canonical = key_token
    if modifiers:
        return "+".join((*modifiers, canonical))
    return canonical


def keys_for(screen: str, action: str) -> tuple[str, ...]:
    """Keys for one action. KeyError if the screen or action is unknown."""
    for binding in SCREENS[screen]:
        if binding.action == action:
            return binding.keys
    raise KeyError(action)


def reserved(screen: str) -> set[str]:
    """Every key on the screen, in canonical form."""
    return {
        normalise_key(key)
        for binding in SCREENS[screen]
        for key in binding.keys
    }


def duplicates(screen: str) -> dict[str, list[str]]:
    """Canonical key -> actions, only where two or more actions share it."""
    found: dict[str, list[str]] = {}
    for binding in SCREENS[screen]:
        for key in binding.keys:
            found.setdefault(normalise_key(key), []).append(binding.action)
    return {key: actions for key, actions in found.items() if len(actions) > 1}


def help_text(screen: str) -> str:
    """One line per binding: ``<keys joined by ' / '> — <help>``."""
    lines = []
    for binding in SCREENS[screen]:
        shown = " / ".join(binding.keys)
        lines.append(f"{shown} — {binding.help}")
    return "\n".join(lines)
