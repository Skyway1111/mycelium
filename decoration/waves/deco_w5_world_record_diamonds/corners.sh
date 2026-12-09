#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make -j4 .build/corner_miner .build/score
.build/corner_miner 0 1000000000 > .build/corner-smoke.bin 2> results/corner-smoke.log
for shard in 0 1 2 3 4 5; do
  start=$((1000000000+shard*1000000000000))
  .build/corner_miner "$start" 1000000000000 > ".build/corner$shard.bin" 2> "results/corner$shard.log"
  .build/score seeds < ".build/corner$shard.bin" > ".build/corner$shard.full.tsv"
done
python3 targets.py
