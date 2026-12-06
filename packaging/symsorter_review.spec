# -*- mode: python ; coding: utf-8 -*-
"""One-folder, windowed build of SymSorter Review.

``BUNDLE`` is macOS-only. PyInstaller runs this spec on the build machine, so
the bundle target is created there and skipped on Linux and Windows.
"""
import sys
from pathlib import Path

root = Path(SPECPATH).resolve().parent

a = Analysis(
    [str(root / "packaging" / "review_app_entry.py")],
    pathex=[str(root)],
    binaries=[],
    datas=[],
    hiddenimports=["symsorter._build_info"],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "torch",
        "torchvision",
        "transformers",
        "open_clip",
        "timm",
        "sklearn",
        "pandas",
        "ultralytics",
        "matplotlib",
        "tkinter",
        # Imported only on Windows inside PySide6/__init__.py (SSL PATH setup).
        # The review app does not use it, and the QtNetwork hook imports the
        # module in a helper process that fails under conda's kerberos libs.
        "PySide6.QtNetwork",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SymSorter Review",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="SymSorter Review",
)
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="SymSorter Review.app",
        icon=None,
        bundle_identifier="au.csiro.symsorter.review",
    )
