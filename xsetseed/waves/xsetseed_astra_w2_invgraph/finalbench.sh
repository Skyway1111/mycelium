#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=8
for s in 123 812 9542321; do
    timeout 30 ./gpu warp55 36 "$s" 512 8 11 0 0
done > sustained36.jsonl
timeout 15 nvidia-smi --query-gpu=timestamp,clocks.sm,utilization.gpu,power.draw,temperature.gpu --format=csv -lms 100 > clocks.csv &
monitor=$!
for s in 123 812 9542321; do
    timeout 20 ./gpu warp55 40 "$s" 512 8 5 0 0
done > sustained40.jsonl
kill "$monitor" 2>/dev/null || true
wait "$monitor" 2>/dev/null || true
for s in 123 812 9542321; do
    timeout 45 ./gpu warp55 32 "$s" 512 8 1 1 0
done > verify32.jsonl
for d in 1 2 4; do
    timeout 30 ./gpu warp55 36 123 512 8 5 0 "$d"
    timeout 30 ./gpu warp55 30 812 512 8 1 1 "$d"
done > deficient.jsonl
for m in gray1 gray2 gray4 top32 general; do
    timeout 30 ./gpu "$m" 30 812 128 16 1 1 0
done > verify_variants.jsonl
