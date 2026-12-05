#!/usr/bin/env bash
# Offline install of the training env (Anomalib 2.6.0, CPU torch, OpenVINO, NNCF). No network, no sudo.
#   bash install_train.sh <REPO>            creates <REPO>/.venv-train from this folder only
# Then training works offline with the backbone weights from the USB payload:
#   export HF_HOME=<usb>/usb_payload/hf_home HF_HUB_OFFLINE=1
#   scripts/start.sh inspect all --view side
set -Eeuo pipefail
B="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${1:?usage: install_train.sh <repo dir>}" && pwd)"
unset PYTHONPATH PIP_INDEX_URL PIP_EXTRA_INDEX_URL
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
(cd "$B" && sha256sum --quiet -c SHA256SUMS) || { echo "bundle is corrupt (checksum mismatch): copy it again"; exit 1; }
PYDIR="$REPO/.python311"
[[ -d "$PYDIR" ]] || cp -a "$B/python" "$PYDIR"
PY="$(ls -d "$PYDIR"/cpython-3.11*/bin/python3.11 | head -1)"
ENV="$REPO/.venv-train"
[[ -x "$ENV/bin/python" ]] || "$PY" -m venv "$ENV"
"$ENV/bin/python" -m pip install -q --no-index --find-links "$B/wheels-train" -r "$B/requirements-build.txt"
"$ENV/bin/python" -m pip install -q --no-index --find-links "$B/wheels-train" -r "$B/requirements-train.txt"
"$ENV/bin/python" -c 'import anomalib, torch, openvino, nncf, cv2, yaml; print("   training env ok: anomalib", anomalib.__version__, "torch", torch.__version__, "openvino", openvino.__version__)'
echo "Installed $ENV (secondlook itself is found through PYTHONPATH by the training worker)."
