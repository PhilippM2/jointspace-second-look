#!/usr/bin/env bash
# Build the offline TRAINING bundle (with internet, at home): Python 3.11 + every wheel of the tested training env.
#   bash scripts/build_offline_train.sh [OUT]       default OUT=bundle/second-look-train-offline
# Contents: python/ (relocatable CPython 3.11), wheels-train/, requirements-train.txt (pinned from the tested
# .venv-train), install_train.sh, SHA256SUMS. The backbone weights are in usb_payload/hf_home
# (scripts/make_usb_payload.sh), not here. No sudo; nothing outside OUT is changed.
set -Eeuo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$REPO/bundle/second-look-train-offline}"
unset PYTHONPATH
command -v uv >/dev/null || { echo "uv is required to build the bundle (https://docs.astral.sh/uv/)"; exit 1; }
rm -rf "$OUT"; mkdir -p "$OUT/wheels-train"
echo "== Python 3.11 (python-build-standalone, relocatable)"
uv python install 3.11 --install-dir "$OUT/python" --no-bin >/dev/null
PY="$(ls -d "$OUT"/python/cpython-3.11*/bin/python3.11 | head -1)"
"$PY" -c 'import sys; print("  ", sys.version.split()[0])'
cp "$REPO/scripts/offline/requirements-train.txt" "$OUT/requirements-train.txt"
printf 'setuptools>=68\nwheel\npip\n' > "$OUT/requirements-build.txt"
echo "== Wheels ($(grep -c '==' "$OUT/requirements-train.txt") pins; torch CPU from download.pytorch.org)"
BUILD_VENV="$(mktemp -d)/venv"
"$PY" -m venv "$BUILD_VENV"
"$BUILD_VENV/bin/python" -m pip install -q --upgrade pip
"$BUILD_VENV/bin/python" -m pip wheel -q --wheel-dir "$OUT/wheels-train" -r "$OUT/requirements-build.txt"
"$BUILD_VENV/bin/python" -m pip wheel -q --no-deps --wheel-dir "$OUT/wheels-train" \
  --extra-index-url https://download.pytorch.org/whl/cpu -r "$OUT/requirements-train.txt"
rm -rf "$(dirname "$BUILD_VENV")"
echo "   $(ls "$OUT/wheels-train" | wc -l) wheels, $(du -sh "$OUT/wheels-train" | cut -f1)"
cp "$REPO/scripts/offline/install_train.sh" "$OUT/install_train.sh"; chmod +x "$OUT/install_train.sh"
(cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
echo "== Done: $OUT ($(du -sh "$OUT" | cut -f1))"
