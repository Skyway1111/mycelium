#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR"
for exe in prune join partial vcoset; do
    g++ -O3 -march=native -std=c++20 "$exe.cpp" -o "$exe"
done
/usr/local/cuda/bin/nvcc -O3 -std=c++20 -arch=sm_120 -allow-unsupported-compiler -Xcompiler=-march=native,-fopenmp -Xptxas=-v gpu.cu -o gpu 2>build.log
