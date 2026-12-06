#!/usr/bin/env bash
# Build SymSorter Review on macOS and wrap the app in a dmg for this machine's arch.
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

if command -v python3 >/dev/null 2>&1; then
  base_py=python3
else
  base_py=python
fi

if ! "$base_py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
  echo "error: needs Python 3.11 or newer (found $("$base_py" --version 2>&1)). Install one from python.org or 'brew install python@3.12'." >&2
  exit 1
fi

rm -rf build/venv
"$base_py" -m venv build/venv
# shellcheck disable=SC1091
source build/venv/bin/activate
python -m pip install PySide6 numpy Pillow scipy PyYAML pyinstaller
python -m pip install --no-deps .
python packaging/write_build_info.py
pyinstaller --noconfirm "$spec"

version="$(python -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")"
arch="$(uname -m)"
hdiutil create -volname "SymSorter Review" \
  -srcfolder "dist/SymSorter Review.app" \
  -ov -format UDZO \
  "dist/SymSorter-Review-${version}-${arch}.dmg"
