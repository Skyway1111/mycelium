#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-smoke}
case "$mode" in smoke|full) ;; *) echo 'Use smoke or full.' >&2; exit 2;; esac
mkdir -p .build
export UV_CACHE_DIR="$PWD/.build/uv-cache" UV_LINK_MODE=copy
export MPLCONFIGDIR="$PWD/.build/matplotlib" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
py=$(uv python find 3.12)
uv pip install --quiet --python "$py" --target .build/cms pycryptosat==5.18.1
export PYTHONPATH="$PWD/.build/cms"
for src in spectrum heavy exhaustive32 order faces rotation lane; do
    g++ -std=c++20 -O3 -march=native -fopenmp "$src.cpp" -o ".build/$src"
done
widths=(12 16 20 24 32 64)
.build/faces matrix "${widths[@]}" > matrix.txt
"$py" -c 'import proofs; proofs.selftest()'
"$py" verify.py
.build/exhaustive32 degrees 16
.build/exhaustive32 row 16
.build/heavy 12 0
.build/order 12 2 4 exhaustive
.build/faces lists 12
.build/rotation 12 1
.build/lane smoke > .build/lane-smoke.txt
"$py" hybrid.py 12 --free 4 --budget 2048
if [[ "$mode" == smoke ]]; then exit 0; fi
{
    .build/spectrum low "${widths[@]}"
    .build/spectrum low4 "${widths[@]}"
    .build/spectrum nibbleanf "${widths[@]}"
    .build/spectrum full 12 16 20 24
    .build/spectrum diagonal 12 16 20 24
    .build/spectrum global 10 12 14 16
    .build/spectrum pair 20
    for n in 16 20 24; do .build/heavy "$n" 0; done
    .build/heavy 16 1
    .build/exhaustive32 degrees 32
    .build/exhaustive32 row 32
    for k in 2 3 4; do
        for n in 12 16; do .build/order "$n" "$k" 4 exhaustive; done
    done
    for n in 20 24 32 64; do
        for k in 2 3; do .build/order "$n" "$k" 4; done
    done
    for n in 20 24 32 64; do .build/order "$n" 4 4; done
    "$py" algebra.py "${widths[@]}"
    "$py" proofs.py
    "$py" lifting.py
    "$py" adjacent_rotation.py "${widths[@]}"
    .build/faces face "${widths[@]}"
    .build/faces lists "${widths[@]}"
    .build/faces trails 12 16 20 24 64 32
    for n in 12 16 20 24 32; do .build/rotation "$n" 1; done
    .build/rotation 64 15
    .build/rotation periodic "${widths[@]}"
    cat .build/lane-smoke.txt
    for n in 12 16 20 24 32; do .build/lane "$n" 1; done
    .build/lane 27 2 3
    .build/lane 64 1 2 3 4 5 6 7
} > .build/results.txt
"$py" verify.py --paired .build/results.txt > .build/paired-stats.txt
cat .build/paired-stats.txt >> .build/results.txt
"$py" hybrid.py "${widths[@]}" --free 4 8 12 --budget 2048 --repeat 3 > .build/hybrid.csv
"$py" verify.py .build
mv .build/results.txt results.txt
mv .build/hybrid.csv hybrid.csv
uv pip install --quiet --python "$py" --target .build/plot matplotlib==3.10.8
PYTHONPATH="$PWD/.build/plot" "$py" figure.py
