#!/usr/bin/env bash
# Build an offline install bundle for Ubuntu 24.04 x86_64 (run with internet, on any Linux x86_64 machine).
#
#   bash scripts/build_offline_bundle.sh [OUT_DIR]        # default: bundle/second-look-offline
#
# The folder contains a relocatable CPython 3.12 (python-build-standalone, via uv), pinned requirement files,
# every wheel needed (sdists are built into wheels here), a snapshot of this repo (git HEAD) and install.sh.
# Copy the folder to a USB stick; on the event laptop:  bash install.sh [TARGET_DIR]   (no network needed)
set -Eeuo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-$REPO/bundle/second-look-offline}"
PYVER="${PYVER:-3.12}"
PLATFORM="x86_64-manylinux_2_28"
unset PYTHONPATH
command -v uv >/dev/null || { echo "uv is required to build the bundle (https://docs.astral.sh/uv/)"; exit 1; }
[[ -z "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]] \
  || echo "WARNING: uncommitted changes are NOT in the bundle (it packs git HEAD)"

rm -rf "$OUT"; mkdir -p "$OUT/wheels"
echo "== Python $PYVER (python-build-standalone, relocatable)"
uv python install "$PYVER" --install-dir "$OUT/python" --no-bin >/dev/null   # --no-bin: never touch ~/.local/bin
PY="$(ls -d "$OUT"/python/cpython-"$PYVER"*/bin/python"$PYVER" | head -1)"
"$PY" -c 'import sys, ssl, sqlite3; print("  ", sys.version.split()[0], sys.executable)'

echo "== Pinned requirements for Python $PYVER on $PLATFORM"
cd "$REPO"
uv pip compile -q pyproject.toml --extra sim --extra dev --python-version "$PYVER" \
  --python-platform "$PLATFORM" -o "$OUT/requirements-runtime.txt"
uv pip compile -q pyproject.toml --extra robot --extra sim --extra dev --python-version "$PYVER" \
  --python-platform "$PLATFORM" -o "$OUT/requirements-robot.txt"
printf 'setuptools>=68\nwheel\npip\n' > "$OUT/requirements-build.txt"
echo "   runtime $(grep -c '==' "$OUT/requirements-runtime.txt") pins, robot $(grep -c '==' "$OUT/requirements-robot.txt") pins"

echo "== Wheels (binary wheels downloaded, sdists built here)"
BUILD_VENV="$(mktemp -d)/venv"
"$PY" -m venv "$BUILD_VENV"
"$BUILD_VENV/bin/python" -m pip install -q --upgrade pip
for r in build runtime robot; do
  "$BUILD_VENV/bin/python" -m pip wheel -q --wheel-dir "$OUT/wheels" -r "$OUT/requirements-$r.txt"
done
rm -rf "$(dirname "$BUILD_VENV")"
echo "   $(ls "$OUT/wheels" | wc -l) wheels, $(du -sh "$OUT/wheels" | cut -f1)"

echo "== Repo snapshot (git HEAD $(git -C "$REPO" rev-parse --short HEAD))"
git -C "$REPO" archive --format=tar.gz -o "$OUT/second-look-src.tar.gz" HEAD
git -C "$REPO" rev-parse HEAD > "$OUT/SOURCE_COMMIT"

cp "$REPO/scripts/offline/install.sh" "$OUT/install.sh"
chmod +x "$OUT/install.sh"
cp "$REPO/scripts/offline/README.txt" "$OUT/README.txt"
(cd "$OUT" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
echo "== Done: $OUT ($(du -sh "$OUT" | cut -f1)). Copy the whole folder to USB."
