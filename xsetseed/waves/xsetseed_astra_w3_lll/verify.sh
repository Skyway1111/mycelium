#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for family in regular singular; do
  for n in 12 16 20 24 28; do
    k=$(( (30*n+32)/64/4 )); (( k > 0 )) || k=1
    ./solver "$n" "$k" "$n" 123 "$family"
    CLEAR_WINDOWS=1 ./solver "$n" "$k" "$n" 123 "$family"
  done
done > domains.jsonl
for family in regular singular; do
  for k in 4 5 6 7 8 9 10; do
    ./solver 64 "$k" 24 812 "$family"
    CLEAR_WINDOWS=1 ./solver 64 "$k" 24 812 "$family"
  done
done > slices.jsonl
for n in 12 20 64; do
  p=$((n<24?n:24))
  ./solver "$n" 2 "$p" 99 overlap
done > overlap.jsonl

