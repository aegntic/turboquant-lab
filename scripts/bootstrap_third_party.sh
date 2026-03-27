#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LAB_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

mkdir -p "$LAB_ROOT/third_party"

if [ ! -d "$LAB_ROOT/third_party/QJL/.git" ]; then
  git clone --depth 1 https://github.com/amirzandieh/QJL.git "$LAB_ROOT/third_party/QJL"
fi

if [ ! -d "$LAB_ROOT/third_party/LLMTest_NeedleInAHaystack/.git" ]; then
  git clone --depth 1 https://github.com/gkamradt/LLMTest_NeedleInAHaystack.git "$LAB_ROOT/third_party/LLMTest_NeedleInAHaystack"
fi
