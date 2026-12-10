#!/bin/bash
set -eu
cd "$(dirname "$0")"
export TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR"
/usr/local/cuda/bin/nvcc -O3 -std=c++20 -arch=sm_120 -allow-unsupported-compiler -Xcompiler=-march=native,-fopenmp -Xptxas=-v "$1" -o "$2" 2>"$2-build.log"
