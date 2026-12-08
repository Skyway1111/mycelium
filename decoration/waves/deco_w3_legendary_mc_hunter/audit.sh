#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
features=(cactus cactuswild dungeon fossil)
for f in "${features[@]}"; do awk -F '\t' 'NR>1 {print $2,$8}' "results/${f}_rolls.tsv"; done |
    .build/legendary_miner raw | ./game.sh Oracle "${features[@]}"
