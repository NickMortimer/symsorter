#!/usr/bin/env bash
# Build SymSorter Review (min, the default) or SymSorter (full) on macOS and
# wrap the app in a dmg for this machine's arch.
# Full uses the default PyTorch wheels (MPS). Min stays the light review app.
set -euo pipefail

usage() {
  echo "usage: build_mac.sh [min|full]" >&2
  exit 2
}

src="${BASH_SOURCE[0]}"
while [ -L "$src" ]; do
  dir="$(cd -P "$(dirname "$src")" && pwd)"
  src="$(readlink "$src")"
  [[ "$src" != /* ]] && src="$dir/$src"
done
repo="$(cd -P "$(dirname "$src")/.." && pwd)"
cd "$repo"

variant=""
print_plan=0
for arg in "$@"; do
  case "$arg" in
    --print-plan) print_plan=1 ;;
    min|full)
      if [[ -n "$variant" ]]; then
        usage
      fi
      variant="$arg"
      ;;
    *) usage ;;
  esac
done
variant="${variant:-min}"

if [[ "$variant" == "full" ]]; then
  spec="packaging/symsorter_full.spec"
  venv="build/venv-full"
  app_name="SymSorter"
  dmg_prefix="SymSorter"
else
  spec="packaging/symsorter_review.spec"
  venv="build/venv"
  app_name="SymSorter Review"
  dmg_prefix="SymSorter-Review"
fi

if [[ "$print_plan" -eq 1 ]]; then
  printf 'variant %s\n' "$variant"
  printf 'spec %s\n' "$spec"
  printf 'venv %s\n' "$repo/$venv"
  exit 0
fi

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

rm -rf "$venv"
"$base_py" -m venv "$venv"
# shellcheck disable=SC1091
source "$venv/bin/activate"
if [[ "$variant" == "full" ]]; then
  # Default wheels (MPS on Apple Silicon), not the CPU index.
  python - <<'PY'
import subprocess
import sys
import tomllib

deps = tomllib.load(open("pyproject.toml", "rb"))["project"]["dependencies"]
subprocess.check_call(
    [sys.executable, "-m", "pip", "install", *deps, "ultralytics", "pyinstaller"]
)
PY
else
  python -m pip install PySide6 numpy Pillow scipy PyYAML pyinstaller
fi
python -m pip install --no-deps .
python packaging/write_build_info.py
pyinstaller --noconfirm "$spec"

version="$(python -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")"
arch="$(uname -m)"
hdiutil create -volname "$app_name" \
  -srcfolder "dist/${app_name}.app" \
  -ov -format UDZO \
  "dist/${dmg_prefix}-${version}-${arch}.dmg"
