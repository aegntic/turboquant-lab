#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/env.sh"

cd "$LAB_ROOT/third_party/QJL/qjl_kernel"
rm -rf build ./*.so
"$VENV_PY" setup.py build_ext --inplace
