#!/usr/bin/env bash
# Dev start for SymSorter Review: use the checkout's .venv (create a light one if missing) and run the app
# from source. Extra arguments go to the app, e.g. a folder to open, or --selftest.
#
#   bash scripts/review-dev.sh
#   bash scripts/review-dev.sh "$HOME/SymSorter Review/adjudicate-R-DFYP-b794aa25"
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo"

if [[ ! -x .venv/bin/python ]]; then
  base_py="${PYTHON:-python3}"
  if ! "$base_py" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    echo "error: needs Python 3.10 or newer (found $("$base_py" --version 2>&1)); set PYTHON=/path/to/python3.12" >&2
    exit 1
  fi
  echo "creating .venv (light: only what the review app needs)"
  if ! "$base_py" -m venv .venv; then
    rm -rf .venv
    echo "error: could not create .venv with $base_py (on Debian/Ubuntu: install python3-venv, or set PYTHON to another python)" >&2
    exit 1
  fi
  .venv/bin/python -m pip install -q --upgrade pip
  .venv/bin/python -m pip install -q PySide6 numpy Pillow scipy PyYAML
  .venv/bin/python -m pip install -q --no-deps -e .
fi

# shellcheck disable=SC1091
source .venv/bin/activate
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
exec python -m symsorter.review_app "$@"
