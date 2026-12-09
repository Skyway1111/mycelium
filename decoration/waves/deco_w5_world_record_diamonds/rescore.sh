#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}
if [[ ${1:-all} != far ]]; then
  for shard in {0..15}; do
    name=".build/near$shard"
    .build/score edge < "$name.in" | awk 'NR==1 || $5>=42 || $6>=40 || $7>=45' > "$name.tsv.new"
    mv "$name.tsv.new" "$name.tsv"
  done
fi
if [[ ${1:-all} != near ]]; then
  for name in .build/depth??.hot .build/direct00.hot .build/pilot.hot; do
    cut -f1-4 "$name" | .build/score worlds > "${name%.hot}.tsv.new"
    mv "${name%.hot}.tsv.new" "${name%.hot}.tsv"
  done
  for name in .build/direct??.in; do
    .build/score worlds < "$name" > "${name%.in}.tsv.new"
    mv "${name%.in}.tsv.new" "${name%.in}.tsv"
  done
fi
