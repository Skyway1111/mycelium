#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make .build/legendary_miner
mkdir -p results
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
for f in cactus dungeon fossil cactuswild; do
  case $f in
    cactus) shards=('0 400000000 6');;
    dungeon) shards=('0 600000000 3');;
    fossil) shards=('0 2400000000 22');;
    cactuswild) shards=('400000000 3600000000 7' '4000000000 12000000000 7');;
  esac
  : > "results/$f.log"
  for i in "${!shards[@]}"; do
    read -r first count cutoff <<< "${shards[$i]}"
    .build/legendary_miner "$f" mine "$first" "$count" "$cutoff" > ".build/$f.$i" 2>>"results/$f.log"
  done
  { head -1 ".build/$f.0"; for i in "${!shards[@]}"; do tail -n+2 ".build/$f.$i"; done | LC_ALL=C sort -k3,3nr -k1,1; } > "results/${f}_rolls.tsv"
  tail -n+2 "results/${f}_rolls.tsv" | cut -f1 > "results/${f}_targets.txt"
done
if [[ -f results/terrain.tsv ]]; then python3 include_worlds.py; fi
