#!/usr/bin/env bash
# Labels the deals for generation 1 (rheged-project/blood-cards#23), in parts.
#
#   trial/label-gen1.sh LABEL OUT known|short NET [JUDGE]
#
# LABEL is the built cards.label.main, OUT the folder for the files. `known`
# puts what the taken cards settle in place of the net's guess; `short` leaves
# the guess. Use a new OUT for another net, judge or word: a part
# that is already there is skipped, so after a stop (ctrl-C, a restart) the
# same command goes on from the first part not finished. PART and TRAIN change
# the size of a part and of the training set, for a trial run.
set -euo pipefail
[ $# -eq 4 ] || [ $# -eq 5 ] || { echo "usage: $0 LABEL OUT known|short NET [JUDGE]" >&2; exit 2; }
label=$1 out=$2 look=$3; shift 3
part=${PART:-10000} train=${TRAIN:-160000} small=${SMALL:-2000}
[ $((train % part)) -eq 0 ] || { echo "TRAIN must be a multiple of PART" >&2; exit 2; }
[ "$look" = known ] || [ "$look" = short ] || { echo "say known or short, not $look" >&2; exit 2; }
mkdir -p "$out"

# name, first deal, deals, simulations a card
one() {
  if [ -e "$out/$1.facts.safetensors" ]; then echo "$1: already done"; return; fi
  echo "$1: $3 deals from $2, $4 simulations a card, started $(date +%H:%M)"
  "$label" "$out/$1" "$2" "$3" 1001 "$look:$4" "${nets[@]}"
}
nets=("$@")

one val 800000 "$small" 40
one test 900000 "$small" 200
n=$((train / part))
for ((i = 0; i < n; i++)); do
  one "train$i" $((160000 + i * part)) "$part" 40
done
echo "all $((n + 2)) parts are in $out"
