# Build SymSorter Review on Windows: one-folder app, a zip, and an installer when iscc is on PATH.
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$spec = Join-Path $root "packaging\symsorter_review.spec"
if (-not (Test-Path $spec)) {
    Write-Error "packaging\symsorter_review.spec is missing"
}

$venv = Join-Path $root "build\venv"
if (Test-Path $venv) {
    Remove-Item -Recurse -Force $venv
}
python -m venv $venv
$py = Join-Path $venv "Scripts\python.exe"
& $py -m pip install PySide6 numpy Pillow scipy PyYAML pyinstaller
& $py -m pip install --no-deps .
& $py (Join-Path $root "packaging\write_build_info.py")
& (Join-Path $venv "Scripts\pyinstaller.exe") --noconfirm $spec

$version = & $py -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])"
$dist = Join-Path $root "dist"
$zip = Join-Path $dist "SymSorter-Review-$version-win64.zip"
if (Test-Path $zip) {
    Remove-Item -Force $zip
}
Compress-Archive -Path (Join-Path $dist "SymSorter Review") -DestinationPath $zip

$iscc = Get-Command iscc -ErrorAction SilentlyContinue
if ($iscc) {
    & $iscc.Source "/DAppVersion=$version" (Join-Path $root "packaging\symsorter_review.iss")
}
