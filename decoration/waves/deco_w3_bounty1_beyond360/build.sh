#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p build/tmp logs
export TMPDIR="$PWD/build/tmp" CUDA_CACHE_PATH="$PWD/build/jit"
src=${1:-solver_v3}
nvcc=/usr/local/cuda/bin/nvcc
"$nvcc" -O3 -std=c++17 -arch=sm_120 -allow-unsupported-compiler --ptxas-options=-v "$src.cu" -o "build/$src" 2>"logs/$src.ptxas"
/usr/local/cuda/bin/cuobjdump -sass "build/$src" > "logs/$src.sass"
