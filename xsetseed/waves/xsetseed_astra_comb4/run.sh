#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
for program in bitmap audit bench; do
    g++ -std=c++20 -O3 -march=native "$program.cpp" -o "$program"
done
./bitmap 12 > /dev/null
./audit splices 12 > /dev/null
./audit fine 12 > /dev/null
for n in {12..24}; do ./bitmap "$n"; done > bitmap_toy.jsonl
/usr/bin/time -f '%e seconds %M KiB' -o bitmap64.time ./bitmap 64 D > bitmap64.json
python3 support.py
for n in {12..24} 64; do ./audit edges "$n"; done > edges.jsonl
for n in 64 12 16 20 24 13 14 15 17 18 19 21 22 23; do ./audit products "$n"; done > products.jsonl
for n in {12..24} 64; do ./audit matrix "$n"; done > instances.jsonl
for n in {12..24} 64; do ./audit splices "$n"; done > splices.jsonl
for n in {12..24} 64; do ./audit graph "$n"; done > graph.jsonl
for n in {12..24} 64; do ./audit smallfaces "$n"; done > smallfaces.jsonl
for n in {12..24}; do ./audit fine "$n"; done > fine.jsonl
for n in {12..24}; do ./audit fibers "$n" > "members$n.txt"; done
python3 fibers.py {12..24} > coarse.jsonl
./audit coarse64 64 > coarse64.jsonl
./audit neutral 64 > neutral.jsonl
for n in 12 16 20 24 64; do ./audit lastcarry "$n"; done > lastcarry.jsonl
for n in 12 16 20 24 64; do ./audit physical "$n"; done > physical.jsonl
./bench 14 > /dev/null
./bench 26 > bench.jsonl
python3 -B verify.py > verification.json
python3 summarize.py > summary.json
