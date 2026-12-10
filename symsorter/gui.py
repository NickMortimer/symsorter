"""
GUI launcher for SymSorter
"""
import argparse
import sys
from pathlib import Path
from PySide6.QtWidgets import QApplication
from .image_browser import ImageBrowser

def parse_args(argv):
    """(known args, remaining Qt args) for the GUI launcher."""
    parser = argparse.ArgumentParser(prog="symsorter-gui", add_help=False)
    parser.add_argument("--slice-project", type=Path, default=None)
    # Repeatable; with --slice-project these replace the project's saved survey roots.
    parser.add_argument("--survey-root", type=Path, action="append", default=[])
    parser.add_argument("--dropcam", type=Path, default=None)
    parser.add_argument("--selftest", action="store_true")
    return parser.parse_known_args(argv)


def version_text():
    """Package version and the commit this build was made from.

    ``symsorter._build_info`` is written at package time. Without it, the
    installed package version and ``dev`` are shown.
    """
    try:
        import symsorter._build_info as info
    except ImportError:
        info = None
    if info is not None:
        return f"{info.VERSION} ({info.COMMIT})"
    version = "0.1.0"
    try:
        from importlib.metadata import PackageNotFoundError, version as pkg_version

        version = pkg_version("symsorter")
    except PackageNotFoundError:
        pass
    return f"{version} (dev)"


def _show_build_identity(browser):
    """Keep version and commit on the window title across later title updates."""
    original = getattr(browser, "update_window_title", None)
    if not callable(original):
        return
    suffix = f" — {version_text()}"

    def wrapped():
        original()
        title = browser.windowTitle()
        if not title.endswith(suffix):
            browser.setWindowTitle(title + suffix)

    browser.update_window_title = wrapped
    wrapped()


def _run_selftest(program, qt_args):
    """Build the browser offscreen, import encode and outline code, print ok.

    ``open_clip.list_models()`` must be non-empty so a frozen build that missed
    OpenCLIP's model configs fails here. This does not download weights.
    """
    try:
        QApplication.instance() or QApplication([program, *qt_args])
        browser = ImageBrowser()
        _show_build_identity(browser)
        browser.show()
        import symsorter.clip_encode  # noqa: F401
        import symsorter.outline.backends  # noqa: F401
    except ImportError as exc:
        print(f"selftest import failed: {exc}", file=sys.stderr)
        sys.exit(1)
    _check_open_clip()
    print("ok", flush=True)
    sys.exit(0)


def _check_open_clip():
    """Require OpenCLIP's packaged model list.

    A frozen build always imports ``open_clip`` and requires
    ``list_models()`` to be non-empty, so missing configs fail the smoke
    test. An unpackaged checkout where the module is not installed continues
    after the encode and outline imports; when the module is installed, the
    same non-empty check runs.
    """
    frozen = getattr(sys, "frozen", False)
    try:
        import open_clip
    except ImportError as exc:
        if frozen:
            print(f"selftest import failed: {exc}", file=sys.stderr)
            sys.exit(1)
        return
    models = open_clip.list_models()
    if not models:
        print("error: open_clip.list_models() is empty", file=sys.stderr)
        sys.exit(1)


def _install_stack_dump():
    """`kill -USR1 <pid>` writes every thread's Python stack to <tmp>/symsorter-stacks-<pid>.txt
    (for diagnosing a stuck GUI; costs nothing until the signal arrives)."""
    try:
        import faulthandler
        import os
        import signal
        import tempfile
        path = os.path.join(tempfile.gettempdir(), f"symsorter-stacks-{os.getpid()}.txt")
        faulthandler.register(signal.SIGUSR1, file=open(path, "w"), all_threads=True)
        print(f"symsorter: stack dump on SIGUSR1 -> {path}")
    except Exception:  # noqa: BLE001 - diagnostics must never stop the app
        pass


def main():
    """Main entry point for SymSorter GUI"""
    _install_stack_dump()
    try:
        args, qt_args = parse_args(sys.argv[1:])
        if args.selftest:
            _run_selftest(sys.argv[0], qt_args)
        app = QApplication.instance() or QApplication([sys.argv[0], *qt_args])
        browser = ImageBrowser()
        _show_build_identity(browser)
        browser.show()
        if args.slice_project is not None:
            roots = [r.expanduser() for r in args.survey_root] or None
            browser.open_slice_project(args.slice_project, roots)
        if args.dropcam is not None:
            browser.open_dropcam(args.dropcam.expanduser())
        sys.exit(app.exec())
    except ImportError as e:
        print("❌ GUI dependencies missing. Install with: pip install 'PySide6'")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error launching GUI: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
