#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for ((shard=1;shard<=12;shard++)); do
  name=$(printf 'direct%02d' "$shard")
  start=$((574000025000000000+(shard-1)*2000000000000))
  mode=mixedR128
  if ((shard<5)); then mode=large
  elif ((shard==5)); then mode=largeR256
  fi
  .build/two_large "$start" 2000000000000 -6891848762888992262 "$mode" > ".build/$name.in" 2> "results/$name.log"
  OMP_NUM_THREADS=8 .build/score worlds < ".build/$name.in" > ".build/$name.tsv.tmp"
  mv ".build/$name.tsv.tmp" ".build/$name.tsv"
done

for shard in 13 14 15 16 17 18; do
  if ((shard<16)); then
    target=1403213307165593138
    count=1800000000000
    start=$((975000000000000000+(shard-13)*count))
  else
    target=-261991911752049190
    count=2000000000000
    start=$((650000000000000000+(shard-16)*count))
  fi
  .build/two_large "$start" "$count" "$target" mixed > ".build/direct$shard.in" 2> "results/direct$shard.log"
  .build/score worlds < ".build/direct$shard.in" > ".build/direct$shard.tsv"
done
