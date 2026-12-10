#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for ((shard=0;shard<64;shard++)); do
  name=$(printf 'depth%02d' "$shard")
  start=$((893000000536870912 + shard*64424509440))
  targets=results/targets.txt
  mode=full
  if ((shard<20)); then targets=results/targets_initial.txt; fi
  if ((shard<15)); then mode=legacy128
  elif ((shard<17)); then mode=legacy256
  elif ((shard<22)); then mode=solid65
  fi
  .build/fused_hunter "$targets" "$start" 64424509440 1874998 151 65 "$mode" > ".build/$name.hot" 2> "results/$name.log"
  cut -f1-4 ".build/$name.hot" | OMP_NUM_THREADS=8 .build/score worlds > ".build/$name.tsv.tmp"
  mv ".build/$name.tsv.tmp" ".build/$name.tsv"
done
