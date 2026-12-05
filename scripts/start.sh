#!/usr/bin/env bash
# Run secondlook with a clean environment: no foreign PYTHONPATH (ROS etc.), repo root as cwd.
#   scripts/start.sh up --arm real
#   SECONDLOOK_PY=/path/to/python scripts/start.sh doctor --arm real
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
unset PYTHONPATH
PY="${SECONDLOOK_PY:-$REPO/.venv/bin/python}"
[[ -x "$PY" ]] || { echo "no python at $PY (create .venv per README, or set SECONDLOOK_PY)"; exit 1; }
exec "$PY" -m secondlook "$@"
