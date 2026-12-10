#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p build/tmp logs
export TMPDIR="$PWD/build/tmp" CUDA_CACHE_PATH="$PWD/build/jit"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
flags=(-O3 -std=c++17 -use_fast_math -allow-unsupported-compiler -Xptxas=-v)
case "${1:-all}" in
  all|baseline)
    for arch in 86 120; do
      "$nvcc" "${flags[@]}" -arch=sm_$arch ../../ref/decorationreverse.cu -o build/ref$arch 2>logs/ptxas-ref$arch.txt
      "$nvcc" "${flags[@]}" -arch=sm_$arch refbench.cu -o build/refbench$arch 2>logs/ptxas-refbench$arch.txt
    done
    g++ -std=c++20 -O2 -fwrapv ../../ref/worldtodecoration.cpp -o build/forward
    ;;
esac
case "${1:-all}" in
  all|solver) "$nvcc" "${flags[@]}" -arch=sm_120 solver.cu -o build/solver.next 2>logs/ptxas-solver.txt && mv build/solver.next build/solver ;;
esac
case "${1:-all}" in
  all|audit) "$nvcc" "${flags[@]}" -arch=sm_120 audit.cu -o build/audit 2>logs/ptxas-audit.txt ;;
esac
