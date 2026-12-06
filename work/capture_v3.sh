#!/usr/bin/env bash
# Interactive capture for the side view (side camera), new data into data_v3/.
# Nothing moves (no --arm). Run from the repo root:  bash work/capture_v3.sh
# Resumable: steps that already have enough images in data_v3 are skipped automatically.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATA=data_v3
VIEW=side

have() {  # have <split> <label> <glob>  -> number of existing images
  local d="$DATA/$VIEW/$1/$2"
  if [[ -d "$d" ]]; then find "$d" -maxdepth 1 -name "$3" | wc -l; else echo 0; fi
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

empty() {  # empty <split> <session> <n>
  local got; got=$(have "$1" empty "$2_*.jpg")
  if (( got >= $3 )); then echo "   [$1] empty: already $got images, skipping"; return 0; fi
  cap "[$1] EMPTY the tape square (no brick, no hands in view). $3 images." \
      --split "$1" --label empty -n "$3" --interval 0.3 --session "$2" --notes "empty station"
}

rounds() {  # rounds <split> <session> <label> <brick> <face> <n> <intro> <notes>
  local split="$1" sess="$2" label="$3" brick="$4" face="$5" n="$6" intro="$7" notes="$8"
  local got; got=$(have "$split" "$label" "${sess}_*_${brick}_${face}.jpg")
  if (( got >= n )); then echo "   [$split] $brick $face: already $got images, skipping"; return 0; fi
  local R=$(( (n - got + 1) / 2 )) k
  echo; echo "=== [$split] $intro"
  for k in $(seq 1 "$R"); do
    cap "Round $k/$R ($brick, $face): shift/turn the brick slightly (keep it on the tape, same side to the camera), take your hand out completely, then press Enter." \
        --split "$split" --label "$label" -n 2 --interval 0.3 --session "$sess" --brick-id "$brick" --face "$face" \
        ${notes:+--notes "$notes"}
  done
}

good() {   # good <split> <session> <brick> <face> <n>
  rounds "$1" "$2" good "$3" "$4" "$5" "Place $3 on the tape square, side '$4' facing the camera." ""
}

defect() { # defect <split> <session> <brick> <n> <notes>
  rounds "$1" "$2" defect "$3" front "$4" "Defective brick $3: place it on the tape square, PAINTED spot facing the camera." "$5"
}

cat <<'EOF'
== Second Look: side-view capture into data_v3/ ==
 - Bricks are named G1..Gn (clean/good) and D1..Dn (defective), L1 = lightly painted.
   Keep them on a naming sheet OUTSIDE the camera view. Never write on the bricks.
 - Do not touch the tripod, the camera or the lights during the whole capture.
 - Empty = tape square completely empty, no hands in view.
 - Sides: front, back, jawL (left), jawR (right).
 - Each brick side is captured in short rounds of 2 images. Between rounds, shift/turn
   the brick slightly, take your hand out, then press Enter.
 - 's' + Enter skips a step. Steps already captured are skipped automatically.
EOF
read -r -p "How many clean GOOD bricks? [6] " NG
NG="${NG:-6}"
if ! [[ "$NG" =~ ^[0-9]+$ ]] || (( NG < 2 )); then echo "need at least 2 good bricks"; exit 1; fi
if (( NG >= 3 )); then
  NPF=6; NTRAIN=$((NG - 2)); VALG=("G$((NG - 1))"); TESTG=("G$NG")
  echo "Train: G1..G$NTRAIN   Val good: ${VALG[*]}   Test good: ${TESTG[*]}"
else
  # only 2 good bricks: both in train; val/test reuse them in their own sessions
  NPF=8; NTRAIN=2; VALG=(G1 G2); TESTG=(G1 G2)
  echo "Only 2 good bricks: train G1+G2 (all sides), val G1+G2 (front/back), test G1+G2 (jawL/jawR)."
  echo "Note: val/test goods are then not unseen bricks. More clean bricks = better validation."
fi
read -r -p "How many DEFECTIVE bricks (D1..Dn)? [6] " ND
ND="${ND:-6}"
if ! [[ "$ND" =~ ^[0-9]+$ ]] || (( ND < 2 )); then echo "need at least 2 defective bricks"; exit 1; fi
read -r -p "Is there a LIGHTLY painted brick L1? [y/N] " HASL
NDV=$(( (ND + 1) / 2 ))
VALD=(); TESTD=()
for i in $(seq 1 "$ND"); do if (( i <= NDV )); then VALD+=("D$i"); else TESTD+=("D$i"); fi; done
echo "Defective val: ${VALD[*]}   Defective test: ${TESTD[*]}$([[ "$HASL" == [yYjJ]* ]] && echo ' + L1')"

# ---------- TRAIN (session tr3) ----------
echo; echo "===== TRAIN ====="
empty train tr3 20
for i in $(seq 1 "$NTRAIN"); do
  for f in front back jawL jawR; do
    good train tr3 "G$i" "$f" "$NPF"
  done
done

# ---------- VAL (session va3) ----------
echo; echo "===== VAL ====="
empty val va3 5
for g in "${VALG[@]}"; do for f in front back; do good val va3 "$g" "$f" 4; done; done
for d in "${VALD[@]}"; do defect val va3 "$d" 6 "defect side to camera"; done

# ---------- TEST (session te3) ----------
echo; echo "===== TEST ====="
empty test te3 5
for g in "${TESTG[@]}"; do for f in jawL jawR; do good test te3 "$g" "$f" 4; done; done
for d in "${TESTD[@]}"; do defect test te3 "$d" 6 "defect side to camera"; done
if [[ "$HASL" == [yYjJ]* ]]; then defect test te3 L1 6 "light defect"; fi

echo; echo "===== Done. Images per folder ====="
for d in "$DATA"/"$VIEW"/*/*/; do
  [[ -d "$d" ]] && printf "%-35s %s\n" "$d" "$(find "$d" -maxdepth 1 -name '*.jpg' | wc -l)"
done
