#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export TMPDIR="$PWD/tmp" OMP_NUM_THREADS=8
mkdir -p "$TMPDIR"
timeout 60 ./build.sh
./prune 12 1 12 123 >/dev/null
./gpu --audit > audit.json
for s in 123 812; do
    for n in 12 16 20 24 28; do timeout 30 ./prune "$n" 1 "$n" "$s"; done
    for k in 1 2 3 4 5; do timeout 30 ./prune 64 "$k" 24 "$s"; done
done > prune.jsonl
for n in 12 16 20 24 28; do timeout 30 ./join "$n" 1 "$n" 123 dense; done > join.jsonl
for k in 1 2 3 4 5; do
    for f in dense identity; do timeout 30 ./join 64 "$k" 24 123 "$f"; done
done >> join.jsonl
timeout 30 ./partial > partial.jsonl
./vcoset > vcoset.jsonl
python bounds.py > bounds.json
for s in 123 812 9542321; do timeout 30 ./gpu warp5m 32 "$s" 512 8 1 1 0; done > survivor32.jsonl
timeout 15 ./gpu warp5m 40 123 512 8 1 0 0 > survivor40.jsonl
python scan_check.py > scan_check.jsonl
timeout 120 ./finalbench.sh
g++ -std=c++20 -O3 make_input.cpp -o make_input
timeout 35 python wall.py > wall.jsonl
/usr/local/cuda/bin/cuobjdump -sass gpu > gpu.sass
python sass.py > sass.jsonl
