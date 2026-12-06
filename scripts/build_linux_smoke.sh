#!/usr/bin/env bash
# Linux smoke build of SymSorter Review. Same PyInstaller spec as Mac and Windows,
# then the bundled binary must start offscreen and print ok.
set -euo pipefail

src="${BASH_SOURCE[0]}"
while [ -L "$src" ]; do
  dir="$(cd -P "$(dirname "$src")" && pwd)"
  src="$(readlink "$src")"
  [[ "$src" != /* ]] && src="$dir/$src"
done
repo="$(cd -P "$(dirname "$src")/.." && pwd)"
cd "$repo"

spec="packaging/symsorter_review.spec"
if [[ ! -f "$spec" ]]; then
  echo "error: $spec is missing" >&2
  exit 1
fi

echo "creating venv"
rm -rf build/venv
python3 -m venv build/venv
# shellcheck disable=SC1091
source build/venv/bin/activate
echo "installing runtime"
python -m pip install PySide6 numpy Pillow scipy PyYAML pyinstaller
echo "installing symsorter"
python -m pip install --no-deps .
echo "writing build info"
python packaging/write_build_info.py
echo "running pyinstaller"
pyinstaller --noconfirm "$spec"

bin="dist/SymSorter Review/SymSorter Review"
if [[ ! -x "$bin" ]]; then
  echo "error: bundled binary not found at $bin" >&2
  exit 1
fi
out="$(QT_QPA_PLATFORM=offscreen timeout 120 "$bin" --selftest 2>&1)"
printf '%s\n' "$out"
case "$out" in
  *ok*) ;;
  *)
    echo "error: selftest did not print ok" >&2
    exit 1
    ;;
esac
