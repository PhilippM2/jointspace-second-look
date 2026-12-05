#!/usr/bin/env bash
# Build usb_payload/ (outside git): everything a fresh clone lacks that the event laptop needs offline.
#   bash scripts/make_usb_payload.sh [OUT]          default OUT=usb_payload
# Contents (each optional piece is skipped with a note when it does not exist here):
#   bundle/second-look-offline   offline install of the runtime and robot envs (scripts/build_offline_bundle.sh)
#   bundle/second-look-train-offline  offline install of the training env (scripts/build_offline_train.sh)
#   models/<view>/               deployable inspection models only (IR, INT8 IR, metadata, presence reference)
#   hf_home/hub/                 backbone weights Anomalib downloads on first training (Hugging Face cache layout)
#   torch_home/hub/checkpoints/  torchvision weights (ResNet-18, used by ACT policy training)
#   data/                        captured inspection images (train/val/test crops are rebuilt from these)
#   MANIFEST.tsv                 path, bytes, sha256 of every file;  README.txt  where each piece goes
# Nothing outside OUT is changed. No sudo.
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-usb_payload}"
mkdir -p "$OUT"
note() { echo "  $*"; }

echo "== offline install bundle"
if [[ -d bundle/second-look-offline ]]; then
  mkdir -p "$OUT/bundle"; rsync -a --delete bundle/second-look-offline/ "$OUT/bundle/second-look-offline/"
else note "bundle/second-look-offline missing: run scripts/build_offline_bundle.sh first"; fi
if [[ -d bundle/second-look-train-offline ]]; then
  mkdir -p "$OUT/bundle"; rsync -a --delete bundle/second-look-train-offline/ "$OUT/bundle/second-look-train-offline/"
else note "bundle/second-look-train-offline missing: run scripts/build_offline_train.sh first"; fi

echo "== inspection models (deployable files only)"
for d in models/*/; do
  v=$(basename "$d"); mkdir -p "$OUT/models/$v"
  rsync -a --delete --include='*.xml' --include='*.bin' --include='*.json' --include='*.png' --include='*.npy' \
        --exclude='engine/' --exclude='export/' --exclude='*.ckpt' --exclude='*' "$d" "$OUT/models/$v/"
done

echo "== backbone weights (Hugging Face cache, symlinks resolved so any USB filesystem works)"
HF="${HF_HOME:-$HOME/.cache/huggingface}/hub"
for m in models--timm--wide_resnet50_2.racm_in1k models--timm--vit_small_patch14_dinov2.lvd142m \
         models--timm--resnet18.a1_in1k; do
  if [[ -d "$HF/$m" ]]; then
    mkdir -p "$OUT/hf_home/hub/$m"
    rsync -a "$HF/$m/refs" "$OUT/hf_home/hub/$m/"
    rsync -aL "$HF/$m/snapshots" "$OUT/hf_home/hub/$m/"
  else note "$m not in $HF (train once with internet to fetch it)"; fi
done

echo "== torchvision weights"
TH="${TORCH_HOME:-$HOME/.cache/torch}/hub/checkpoints"
if ls "$TH"/*.pth >/dev/null 2>&1; then
  mkdir -p "$OUT/torch_home/hub/checkpoints"; rsync -a "$TH"/*.pth "$OUT/torch_home/hub/checkpoints/"
else note "no torchvision weights in $TH"; fi

echo "== captured images"
[[ -d data ]] && rsync -a --delete data/ "$OUT/data/" || note "no data/"

cat > "$OUT/README.txt" <<'EOF'
Second Look: USB payload (built by scripts/make_usb_payload.sh; not in git)

On the event laptop, from the repo root (no internet, no sudo):
  1. Install:  follow bundle/second-look-offline/README.txt (runtime and robot envs), then
               bash bundle/second-look-train-offline/install_train.sh <repo>   (training env, .venv-train)
  2. Models:   cp -r <usb>/usb_payload/models/* models/
  3. Weights:  export HF_HOME=<usb>/usb_payload/hf_home TORCH_HOME=<usb>/usb_payload/torch_home HF_HUB_OFFLINE=1
               (or copy hf_home/hub/* to ~/.cache/huggingface/hub/ and torch_home/hub/* to ~/.cache/torch/hub/)
               PatchCore needs wide_resnet50_2.racm_in1k, AnomalyDINO vit_small_patch14_dinov2.lvd142m,
               ACT training torchvision resnet18.
  4. Images:   cp -r <usb>/usb_payload/data .   (only if retraining with the captures made at home)
Check: sha256sum on any file against MANIFEST.tsv.
EOF

echo "== manifest"
( cd "$OUT" && find . -type f ! -name MANIFEST.tsv -print0 | sort -z | \
  xargs -0 -I{} sh -c 'printf "%s\t%s\t%s\n" "{}" "$(stat -c %s "{}")" "$(sha256sum "{}" | cut -d" " -f1)"' ) > "$OUT/MANIFEST.tsv"
du -sh "$OUT"/* | sed 's/^/  /'
echo "Done: $OUT ($(du -sh "$OUT" | cut -f1)), $(wc -l < "$OUT/MANIFEST.tsv") files in MANIFEST.tsv"
