# Build SymSorter Review (min, the default) or SymSorter (full) on Windows:
# one-folder app, a zip, and a min installer when iscc is on PATH.
# The full build installs torch and torchvision from the CPU wheel index.
param(
    [Parameter(Position = 0)]
    [string]$Variant = "min",
    [switch]$PrintPlan
)

$ErrorActionPreference = "Stop"

if ($Variant -notin @("min", "full")) {
    [Console]::Error.WriteLine("usage: build_windows.ps1 [-Variant min|full]")
    exit 2
}

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if ($Variant -eq "full") {
    $spec = Join-Path $root "packaging\symsorter_full.spec"
    $venv = Join-Path $root "build\venv-full"
    $distName = "SymSorter"
    $zipPrefix = "SymSorter"
} else {
    $spec = Join-Path $root "packaging\symsorter_review.spec"
    $venv = Join-Path $root "build\venv"
    $distName = "SymSorter Review"
    $zipPrefix = "SymSorter-Review"
}

if ($PrintPlan) {
    Write-Output "variant $Variant"
    Write-Output "spec $spec"
    Write-Output "venv $venv"
    exit 0
}

if (-not (Test-Path $spec)) {
    Write-Error "$spec is missing"
}

if (Test-Path $venv) {
    Remove-Item -Recurse -Force $venv
}
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)"
if ($LASTEXITCODE -ne 0) { throw "needs Python 3.11 or newer on PATH (python.org installer, tick 'Add to PATH')" }
python -m venv $venv
if ($LASTEXITCODE -ne 0) { throw "python -m venv failed" }
$py = Join-Path $venv "Scripts\python.exe"
if ($Variant -eq "full") {
    $env:SYMSORTER_CPU_TORCH = "1"
    & $py -c @'
import os
import subprocess
import sys
import tomllib
from pathlib import Path

CPU = "https://download.pytorch.org/whl/cpu"
cpu_torch = os.environ.get("SYMSORTER_CPU_TORCH") == "1"


def project_name(req: str) -> str:
    name = req.split("[", 1)[0]
    for sep in ("=", ">", "<", "!", "~", " ", ";"):
        name = name.split(sep, 1)[0]
    return name.strip().lower().replace("_", "-")


deps = tomllib.load(open("pyproject.toml", "rb"))["project"]["dependencies"]
torch_deps = [d for d in deps if project_name(d) in {"torch", "torchvision"}]
rest = [d for d in deps if d not in torch_deps]
rest += ["ultralytics", "pyinstaller"]
if cpu_torch:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", *torch_deps, "--index-url", CPU]
    )
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    pins = [
        line.strip()
        for line in freeze.splitlines()
        if "==" in line and project_name(line) in {"torch", "torchvision"}
    ]
    constraint = Path("build/torch-cpu-constraints.txt")
    constraint.parent.mkdir(parents=True, exist_ok=True)
    constraint.write_text("\n".join(pins) + "\n", encoding="utf-8")
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-c",
            str(constraint),
            "--extra-index-url",
            CPU,
            *rest,
        ]
    )
else:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", *deps, "ultralytics", "pyinstaller"]
    )
'@
    if ($LASTEXITCODE -ne 0) { throw "full dependency install failed" }
} else {
    & $py -m pip install PySide6 numpy Pillow scipy PyYAML pyinstaller
    if ($LASTEXITCODE -ne 0) { throw "step failed: pip install PySide6 numpy Pillow scipy PyYAML pyinstaller" }
}
& $py -m pip install --no-deps .
if ($LASTEXITCODE -ne 0) { throw "step failed: pip install --no-deps ." }
& $py (Join-Path $root "packaging\write_build_info.py")
if ($LASTEXITCODE -ne 0) { throw "step failed: write_build_info.py" }
& (Join-Path $venv "Scripts\pyinstaller.exe") --noconfirm $spec
if ($LASTEXITCODE -ne 0) { throw "pyinstaller failed" }

$version = & $py -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])"
$dist = Join-Path $root "dist"
$zip = Join-Path $dist "$zipPrefix-$version-win64.zip"
if (Test-Path $zip) {
    Remove-Item -Force $zip
}
Compress-Archive -Path (Join-Path $dist $distName) -DestinationPath $zip

if ($Variant -eq "min") {
    $iscc = Get-Command iscc -ErrorAction SilentlyContinue
    if ($iscc) {
        & $iscc.Source "/DAppVersion=$version" (Join-Path $root "packaging\symsorter_review.iss")
    }
}
