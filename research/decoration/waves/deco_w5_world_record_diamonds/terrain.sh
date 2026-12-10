#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
prefix=$1
ids=()
for i in 0 1 2; do
  name="$prefix.$i"
  if [[ -s ".build/$name.in" ]]; then
    (MC_THREADS=4 MC_HEAP=1900m ./game.sh TerrainProbe < ".build/$name.in" > ".build/$name.blocks.tmp" 2> ".build/$name.stderr" &&
     mv ".build/$name.blocks.tmp" ".build/$name.blocks" &&
     cut -d' ' -f1 ".build/$name.in" > ".build/$name.finished") &
    ids+=($!)
  fi
done
for pid in "${ids[@]}"; do wait "$pid"; done
