#!/bin/bash
# Pure pursuit's fastest clean speed per track, then the full test at it.
# x1.0, x1.1, x1.2 of the planned speeds (1 attempt of 3 laps each) until one crashes; x0.9 and x0.8 if x1.0 crashed.
# The fastest clean setting then runs 3 attempts of 10 laps. If that crashes, rerun the next slower setting by hand.
#
#   PY=... bash sweep_pp.sh icra_2026 iros_2026 practice
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=${OUT:-$HERE/results}
for T in "$@"; do
  best=""
  for sc in 1.0 1.1 1.2; do
    TAG=sweep_${T}_x$sc bash "$HERE/run_autodrive.sh" pp $sc $T 1 3 | sed "s/^/$T x$sc: /"
    grep -q "^best: 3 clean" "$OUT/sweep_${T}_x$sc.log" && best=$sc || break
  done
  if [ -z "$best" ]; then
    for sc in 0.9 0.8; do
      TAG=sweep_${T}_x$sc bash "$HERE/run_autodrive.sh" pp $sc $T 1 3 | sed "s/^/$T x$sc: /"
      grep -q "^best: 3 clean" "$OUT/sweep_${T}_x$sc.log" && { best=$sc; break; }
    done
  fi
  if [ -n "$best" ]; then bash "$HERE/run_autodrive.sh" pp $best $T 3 10 | sed "s/^/$T final x$best: /"
  else echo "$T: no clean setting"; fi
done
