# -*- mode: python ; coding: utf-8 -*-
"""One-folder, windowed build of SymSorter.

``BUNDLE`` is macOS-only. PyInstaller runs this spec on the build machine, so
the bundle target is created there and skipped on Linux and Windows.

Model weights are not collected. CLIP and DINO download on first use; SAM
weights stay where the app already looks for them.
"""
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs

root = Path(SPECPATH).resolve().parent

datas = []
binaries = []
hiddenimports = ["symsorter._build_info"]

datas += collect_data_files("open_clip")
datas += collect_data_files("timm")
# transformers imports kernels, which reads this JSON via Path(__file__).
datas += collect_data_files("kernels")
# torchvision loads _C_stable.so by path. The filename does not match
# collect_dynamic_libs' default lib*.so pattern, so the frozen import dies
# with "operator torchvision::nms does not exist" unless we collect *.so.
binaries += collect_dynamic_libs("torchvision", search_patterns=["*.so"])
ultra_datas, ultra_binaries, ultra_hidden = collect_all("ultralytics")
datas += ultra_datas
binaries += ultra_binaries
hiddenimports += ultra_hidden

a = Analysis(
    [str(root / "packaging" / "full_app_entry.py")],
    pathex=[str(root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib.tests",
        "torch.utils.tensorboard",
        # Not imported by SymSorter (grep QtNetwork under symsorter is empty).
        # Imported only on Windows inside PySide6/__init__.py for SSL PATH setup,
        # and the QtNetwork hook imports the module in a helper process that
        # fails under conda's kerberos libs.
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
    name="SymSorter",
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
    name="SymSorter",
)
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="SymSorter.app",
        icon=None,
        bundle_identifier="au.csiro.symsorter",
    )
