#!/bin/bash
set -eu
export OMP_NUM_THREADS=8
./gpu --audit > audit.jsonl
for seed in 123 812 9542321; do ./gpu C6645 32 "$seed" 512 32 1 1 0; done > verify32.jsonl
for d in 1 2 4; do ./gpu C6645 32 812 512 32 1 1 "$d"; done > deficient.jsonl
python scan_check.py > edge.jsonl
./gpu M6645 40 123 512 32 1 0 0 > survivors.jsonl
