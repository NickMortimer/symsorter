#!/usr/bin/env bash
# Linux smoke build of SymSorter Review (min, the default) or SymSorter (full).
# Same PyInstaller spec as Mac and Windows. The bundled binary must start
# offscreen and print ok. The full build installs CPU torch wheels and fails
# if CUDA libraries land in dist/SymSorter.
set -euo pipefail

usage() {
  echo "usage: build_linux_smoke.sh [min|full]" >&2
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
  bin="dist/SymSorter/SymSorter"
  selftest_timeout=300
else
  spec="packaging/symsorter_review.spec"
  venv="build/venv"
  bin="dist/SymSorter Review/SymSorter Review"
  selftest_timeout=120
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

echo "creating venv"
rm -rf "$venv"
python3 -m venv "$venv"
# shellcheck disable=SC1091
source "$venv/bin/activate"
if [[ "$variant" == "full" ]]; then
  echo "installing CPU torch and runtime"
  SYMSORTER_CPU_TORCH=1 python - <<'PY'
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
PY
else
  echo "installing runtime"
  python -m pip install PySide6 numpy Pillow scipy PyYAML pyinstaller
fi
echo "installing symsorter"
python -m pip install --no-deps .
echo "writing build info"
python packaging/write_build_info.py
echo "running pyinstaller"
pyinstaller --noconfirm "$spec"

if [[ ! -x "$bin" ]]; then
  echo "error: bundled binary not found at $bin" >&2
  exit 1
fi
if [[ "$variant" == "full" ]]; then
  cuda="$(find "dist/SymSorter" \( -name 'libcudnn*' -o -name 'libcublas*' -o -name 'cudnn*.dll' \) -print)"
  if [[ -n "$cuda" ]]; then
    echo "error: CUDA libraries in dist/SymSorter:" >&2
    printf '%s\n' "$cuda" >&2
    exit 1
  fi
  du -sh dist/SymSorter
fi
out="$(QT_QPA_PLATFORM=offscreen timeout "$selftest_timeout" "$bin" --selftest 2>&1)" || {
  printf '%s\n' "$out"
  echo "error: selftest failed" >&2
  exit 1
}
printf '%s\n' "$out"
case "$out" in
  *ok*) ;;
  *)
    echo "error: selftest did not print ok" >&2
    exit 1
    ;;
esac
