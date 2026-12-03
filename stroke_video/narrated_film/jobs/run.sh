#!/bin/bash
# Runs every *.list in this folder in name order.
# Each line: <primary output, relative to film-cuts><TAB><shell command>.
# A command writes into $TMP and moves its results into place; a line is skipped once its primary output exists.
# Stops starting new lines after $BUDGET seconds, so it can be called again and again until nothing is left.
set -u
SRC="${STROKE_CLIPS:-$HOME/clips}"
CUTS="$SRC/film-cuts"
TMP="$HOME/tmp"; mkdir -p "$TMP"
export SRC CUTS TMP
T0=$(date +%s); BUDGET=${BUDGET:-135}
made=0; left=0; fail=0
for list in "$CUTS"/jobs/*.list; do
  while IFS=$'\t' read -r out cmd <&3; do
    [ -z "${out:-}" ] && continue
    [ -s "$CUTS/$out" ] && continue
    now=$(date +%s)
    if [ $((now-T0)) -gt "$BUDGET" ]; then left=$((left+1)); continue; fi
    mkdir -p "$(dirname "$CUTS/$out")"
    if bash -c "$cmd" < /dev/null; then made=$((made+1)); else fail=$((fail+1)); echo "FAIL $out"; fi
  done 3< "$list"
done
echo "made $made failed $fail left $left in $(( $(date +%s) - T0 )) s"
