#!/usr/bin/env bash
# Second Look offline installer (no network). Run from the bundle folder (e.g. on the USB stick):
#
#   bash install.sh [TARGET_DIR]          # default: ~/second-look
#
# Creates TARGET_DIR/python (bundled CPython 3.12), TARGET_DIR/second-look (code snapshot) with two venvs:
#   .venv        runtime env  (mock/sim robot loop, inspection, dashboard, tools; extras sim,dev)
#   .venv-robot  robot env    (the same + the real SO-101 driver; extras robot,sim,dev)
# Everything comes from this folder: pip runs with --no-index. Nothing on the system is changed.
set -Eeuo pipefail
B="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
T="${1:-$HOME/second-look}"
unset PYTHONPATH PIP_INDEX_URL PIP_EXTRA_INDEX_URL
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1

echo "== Checking the bundle"
(cd "$B" && sha256sum --quiet -c SHA256SUMS) || { echo "bundle is corrupt (checksum mismatch): copy it again"; exit 1; }
[[ "$(uname -m)" == "x86_64" ]] || { echo "this bundle is for x86_64"; exit 1; }

echo "== Python -> $T/python"
mkdir -p "$T"
if [[ ! -d "$T/python" ]]; then cp -a "$B/python" "$T/python"; fi
PY="$(ls -d "$T"/python/cpython-3.12*/bin/python3.12 | head -1)"
"$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12); print("  ", sys.version.split()[0])'

echo "== Code -> $T/second-look (commit $(cat "$B/SOURCE_COMMIT" | cut -c1-8))"
if [[ -e "$T/second-look/pyproject.toml" ]]; then
  echo "   $T/second-look already exists: keeping it (remove it first for a clean install)"
else
  mkdir -p "$T/second-look" && tar -xzf "$B/second-look-src.tar.gz" -C "$T/second-look"
fi

make_env() {   # name requirements-file
  local env="$T/second-look/$1" req="$B/$2"
  echo "== $1 from $2"
  [[ -x "$env/bin/python" ]] || "$PY" -m venv "$env"
  "$env/bin/python" -m pip install -q --no-index --find-links "$B/wheels" -r "$B/requirements-build.txt"
  "$env/bin/python" -m pip install -q --no-index --find-links "$B/wheels" -r "$req"
  "$env/bin/python" -m pip install -q --no-index --no-build-isolation --no-deps -e "$T/second-look"
  "$env/bin/python" -c 'import secondlook, numpy, cv2, openvino, zmq, fastapi, mujoco; print("   imports ok")'
}
make_env .venv requirements-runtime.txt
make_env .venv-robot requirements-robot.txt
"$T/second-look/.venv-robot/bin/python" -c 'from physicalai_so101_plugin import SO101; print("   SO-101 driver ok")'

echo "== Doctor (runtime env)"
(cd "$T/second-look" && .venv/bin/python -m secondlook doctor --no-compile | tail -1) || true
cat <<EOF

Installed. Next:
  cd $T/second-look
  .venv/bin/python -m secondlook run --arm mock --bricks 20                     # quick check
  SECONDLOOK_PY=.venv-robot/bin/python scripts/start.sh doctor --arm real       # real arm env
  docs/RUNBOOK.md, step 1 onwards
EOF
