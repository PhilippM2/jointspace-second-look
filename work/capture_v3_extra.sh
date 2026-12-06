#!/usr/bin/env bash
# Extra GOOD training bricks for the side view (adds to data_v3, session tr3).
# Goal: every colour/shape that appears in val/test/demo must also be seen as GOOD in training,
# otherwise the model flags "new colour/shape" instead of real defects.
# Nothing moves (no --arm). Run from the repo root:  bash work/capture_v3_extra.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATA=data_v3
VIEW=side
SESS=tr3
NPF=6   # images per side (3 rounds x 2)

have() {  # have <glob> -> number of existing train/good images
  local d="$DATA/$VIEW/train/good"
  if [[ -d "$d" ]]; then find "$d" -maxdepth 1 -name "$1" | wc -l; else echo 0; fi
}

cap() {  # cap <prompt> <capture-args...>
  local prompt="$1"; shift
  echo
  read -r -p ">>> $prompt  [Enter = go, s = skip] " ans
  if [[ "$ans" == "s" ]]; then echo "   skipped"; return 0; fi
  until scripts/start.sh capture --view "$VIEW" --data "$DATA" "$@"; do
    read -r -p "!!! Capture failed. Retry? [Enter = yes, s = skip] " ans
    [[ "$ans" == "s" ]] && return 0
  done
}

side() {  # side <brick-id> <face> <description>
  local id="$1" face="$2" desc="$3"
  local got; got=$(have "${SESS}_*_${id}_${face}.jpg")
  if (( got >= NPF )); then echo "   $id $face: already $got images, skipping"; return 0; fi
  local R=$(( (NPF - got + 1) / 2 )) k
  echo; echo "=== Place $id ($desc) on the tape square, side '$face' facing the camera."
  for k in $(seq 1 "$R"); do
    cap "Round $k/$R ($id, $face): shift/turn the brick slightly (keep it on the tape, same side to the camera), take your hand out completely, then press Enter." \
        --split train --label good -n 2 --interval 0.3 --session "$SESS" --brick-id "$id" --face "$face" --notes "extra good: $desc"
  done
}

cat <<'EOF'
== Second Look: EXTRA clean (good) bricks for training, into data_v3/ ==
Why: the model flags unfamiliar colours/shapes as defects (the red good brick G5 was
rejected because no red brick was in training). Every colour/shape used in val/test/demo
must also be seen as GOOD in training.

 - Bricks must be COMPLETELY CLEAN (no pen marks, no tape).
 - Do NOT use D1-D6, G5 or G6 themselves (they must stay unseen for validation/test).
 - If a type is not available, a similar colour/shape is better than nothing.
 - Long bricks (2x6): lay them flat if they get cut off at the top.
 - Keep the naming sheet outside the camera view, never write on bricks,
   do not touch tripod/camera/lights, 's' + Enter skips a step.
 - Each brick: 4 sides (front, back, jawL, jawR) x 3 rounds x 2 images.
Already in training (G1-G12): white 2x2, yellow 2x2, lime 2x2, white 2x4, red 2x2, salmon 2x2,
blue 2x2, pink long, white curved, beige curved.
Still missing: a MINT / light-green curved brick (like G6) - G6 itself is the test brick, use another one.
EOF

TYPES=("mint / light-green curved brick (like G6, but NOT G6 itself)" \
       "a second curved brick in another colour (green, mint, white...)")
# next free brick number after the existing train/good bricks (G13, G14, ...)
n=$(( $(find "$DATA/$VIEW/train/good" -maxdepth 1 -name '*.jpg' 2>/dev/null | sed -nE 's/.*_G([0-9]+)_.*/\1/p' | sort -n | tail -1) + 1 ))
(( n >= 7 )) || n=7
read -r -p "First new brick name will be G$n. Enter = OK, or type a number to resume an interrupted brick (e.g. 13): " sn
if [[ "$sn" =~ ^[0-9]+$ ]]; then n=$sn; fi
IDS=(); DESCS=()
for t in "${TYPES[@]}"; do
  read -r -p "Do you have a clean brick: $t ? [y/N] " a
  if [[ "$a" == [yYjJ]* ]]; then IDS+=("G$n"); DESCS+=("$t"); echo "   -> name it G$n"; n=$((n+1)); fi
done
while true; do
  read -r -p "Any other colour/shape used in the demo? Describe it (empty = no more): " t
  [[ -z "$t" ]] && break
  IDS+=("G$n"); DESCS+=("$t"); echo "   -> name it G$n"; n=$((n+1))
done
(( ${#IDS[@]} > 0 )) || { echo "no bricks selected"; exit 0; }
echo; echo "Capturing: "; for i in "${!IDS[@]}"; do echo "  ${IDS[$i]} = ${DESCS[$i]}"; done

for i in "${!IDS[@]}"; do
  for f in front back jawL jawR; do
    side "${IDS[$i]}" "$f" "${DESCS[$i]}"
  done
done

echo; echo "===== Done. Images per folder ====="
for d in "$DATA"/"$VIEW"/*/*/; do
  [[ -d "$d" ]] && printf "%-35s %s\n" "$d" "$(find "$d" -maxdepth 1 -name '*.jpg' | wc -l)"
done
echo "Tell Claude it is done -> check images and retrain."
