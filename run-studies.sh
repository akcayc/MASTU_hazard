#!/usr/bin/env bash
#
# run-study.sh once per primary |n|, in order, for a batch job.
#
#   ./run-studies.sh <base-folder> <gate> [run-study.sh options ...]
#
# EXAMPLE:
#   ./run-studies.sh 47000_55000 0.8 --env study.env
#
# Writes <base-folder>/n1, <base-folder>/n2, ... (PRIMARIES, default "1 2").
# The first folder runs the detector; every later one links the first one's
# rm_ladder_g<gate>_n*.csv, since the ladders do not depend on PRIMARY_N, and
# run-study.sh skips step 1 for a ladder that exists.  Stops at the first
# failing run.
#
# Env: PRIMARIES  the PRIMARY_N values, in order   (default "1 2")
#      N_DETECT   the |n| whose ladders are linked  (default "1 2 3"; a value
#                 in --env overrides it inside run-study.sh, so keep them equal)
#
set -euo pipefail

if [[ $# -lt 2 ]]; then
  awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"
  exit 1
fi
base=$1; gate=$2; shift 2
PRIMARIES=${PRIMARIES:-"1 2"}
N_DETECT=${N_DETECT:-"1 2 3"}

cd "$(dirname "$0")"
echo "run-studies: $(date)  host $(hostname)  in $PWD"

first=""
for p in $PRIMARIES; do
  f="$base/n$p"
  mkdir -p "$f"
  if [[ -n $first ]]; then
    for n in $N_DETECT; do
      lad="rm_ladder_g${gate}_n$n.csv"
      # relative to the link's own folder: <base>/n$p -> <base>/n$first
      if [[ -f $base/n$first/$lad ]]; then
        ln -sf "../n$first/$lad" "$f/$lad"
      fi
    done
  fi
  echo
  echo "=== PRIMARY_N=$p -> $f   ($(date)) ==="
  PRIMARY_N=$p ./run-study.sh "$f" "$gate" "$@"
  first=${first:-$p}
done
echo
echo "run-studies: done $(date)"
