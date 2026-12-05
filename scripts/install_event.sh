#!/usr/bin/env bash
# Install Second Look into the event laptop's existing environment WITHOUT changing anything already there.
#
#   bash scripts/install_event.sh                      # uses conda env intel_dev_env
#   bash scripts/install_event.sh --python /path/to/python
#   bash scripts/install_event.sh --env other_env --yes
#
# Steps: find the env's python -> list which runtime packages it lacks -> ask -> pip dry-run with a
# report -> refuse if pip would upgrade or downgrade ANY installed package -> install only the missing
# ones -> install secondlook itself with --no-deps (editable).
set -Eeuo pipefail
ENV_NAME="intel_dev_env"; PY=""; YES=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --env) ENV_NAME="$2"; shift 2 ;;
    --python) PY="$2"; shift 2 ;;
    --yes) YES=1; shift ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown option $1"; exit 1 ;;
  esac
done
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
unset PYTHONPATH   # ROS or other stacks on PYTHONPATH must not leak into this check

if [[ -z "$PY" ]]; then
  command -v conda >/dev/null || { echo "conda not found; pass --python /path/to/python"; exit 1; }
  PY="$(conda run -n "$ENV_NAME" python -c 'import sys; print(sys.executable)')" \
    || { echo "conda env $ENV_NAME not found (conda env list)"; exit 1; }
fi
echo "Python: $PY ($("$PY" -c 'import sys; print(sys.version.split()[0])'))"
if "$PY" -m pip --version >/dev/null 2>&1; then PIP=("$PY" -m pip)
elif command -v uv >/dev/null; then PIP=(uv pip --python "$PY"); echo "(no pip in this env; using uv pip)"
else echo "this Python has no pip and uv is not installed"; exit 1; fi

# import name -> pip requirement (version pins only where the project needs them)
REQS=(
  "numpy|numpy"
  "cv2|opencv-python-headless"
  "openvino|openvino"
  "yaml|pyyaml"
  "zmq|pyzmq"
  "fastapi|fastapi"
  "uvicorn|uvicorn"
  "websockets|websockets"
  "matplotlib|matplotlib"
  "mujoco|mujoco==3.17.0"
)
MISSING=()
for r in "${REQS[@]}"; do
  mod="${r%%|*}"; req="${r#*|}"
  if ver=$("$PY" -c "import importlib, sys; m = importlib.import_module('$mod'); print(getattr(m, '__version__', 'installed'))" 2>/dev/null); then
    printf "  have    %-12s %s\n" "$mod" "$ver"
  else
    printf "  MISSING %-12s -> %s\n" "$mod" "$req"; MISSING+=("$req")
  fi
done
"$PY" -c "import physicalai" 2>/dev/null && echo "  have    physicalai" || echo "  note    physicalai not importable (needed for --arm sim/real)"
"$PY" -c "import physicalai_so101_plugin" 2>/dev/null && echo "  have    physicalai_so101_plugin" \
  || echo "  note    physicalai_so101_plugin not importable (needed for --arm real; it needs Python >= 3.12)"

if [[ ${#MISSING[@]} -gt 0 ]]; then
  echo; echo "Would install: ${MISSING[*]}"
  REPORT="$(mktemp)"
  if [[ "${PIP[0]}" == "uv" ]]; then
    "$PY" -c "import json; json.dump({'install': []}, open('$REPORT', 'w'))"
    DRY="$("${PIP[@]}" install --dry-run "${MISSING[@]}" 2>&1)"
    echo "$DRY" | grep -E '^\s*[-+] ' | sed 's/^/  dry-run: /'
    if echo "$DRY" | grep -qE '^\s*- '; then echo "REFUSING: uv would replace installed packages (lines with -)"; exit 2; fi
  else
    "${PIP[@]}" install --dry-run --quiet --report "$REPORT" "${MISSING[@]}"
  fi
  CHANGES=$("$PY" - "$REPORT" <<'PYEOF'
import json, sys, importlib.metadata as md
rep = json.load(open(sys.argv[1]))
bad = []
for item in rep.get("install", []):
    name = item["metadata"]["name"]; new = item["metadata"]["version"]
    try:
        old = md.version(name)
    except md.PackageNotFoundError:
        continue
    if old != new:
        bad.append(f"{name} {old} -> {new}")
print("\n".join(bad))
PYEOF
)
  rm -f "$REPORT"
  if [[ -n "$CHANGES" ]]; then
    echo "REFUSING: pip would change packages that are already installed:"; echo "$CHANGES" | sed 's/^/  /'
    echo "Install those manually only after checking with the team (see docs/TROUBLESHOOTING.md)."; exit 2
  fi
  if [[ $YES -ne 1 ]]; then read -r -p "Install only these into $PY? [y/N] " a; [[ "$a" == "y" ]] || exit 1; fi
  "${PIP[@]}" install "${MISSING[@]}"
else
  echo "Nothing missing."
fi
echo "Installing secondlook (editable, --no-deps: never touches other packages)"
"${PIP[@]}" install --no-deps -e "$REPO"
"$PY" -m secondlook doctor --no-compile || true
echo "Done. Next: docs/RUNBOOK.md step 3."
