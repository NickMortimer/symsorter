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
    return parser.parse_known_args(argv)


def main():
    """Main entry point for SymSorter GUI"""
    try:
        args, qt_args = parse_args(sys.argv[1:])
        app = QApplication.instance() or QApplication([sys.argv[0], *qt_args])
        browser = ImageBrowser()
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
