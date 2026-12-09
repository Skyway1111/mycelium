#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for shard in 0 1 2 3; do
  start=$((83005000000000+shard*2000000000000))
  .build/near_miner "$start" 2000000000000 65 > ".build/near$shard.in" 2> "results/near$shard.log"
  .build/score edge < ".build/near$shard.in" > ".build/near$shard.tsv"
done
for ((shard=4;shard<16;shard++)); do
  start=$((200100000000000+(shard-4)*2000000000000))
  mode=origin
  if ((shard<10)); then mode=origin-pair; fi
  .build/near_miner "$start" 2000000000000 155 "$mode" > ".build/near$shard.in" 2> "results/near$shard.log"
  OMP_NUM_THREADS=8 .build/score edge < ".build/near$shard.in" > ".build/near$shard.tsv.tmp"
  mv ".build/near$shard.tsv.tmp" ".build/near$shard.tsv"
done
