#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
mkdir -p build/tmp logs
export TMPDIR="$PWD/build/tmp" CUDA_CACHE_PATH="$PWD/build/jit"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
if [[ ${1:-solver} == refs ]]; then
  "$nvcc" -O3 -std=c++17 -arch=sm_120 -use_fast_math -allow-unsupported-compiler ../deco_w1_gpu_crusher/refbench.cu -o build/native
  "$nvcc" -O3 -std=c++17 -arch=sm_120 -use_fast_math -allow-unsupported-compiler ../../ref/decorationreverse.cu -o build/native-cli
  g++ -O2 -std=c++20 -fwrapv ../../ref/worldtodecoration.cpp -o build/forward
  "$nvcc" -O3 -std=c++17 -arch=sm_120 -use_fast_math -allow-unsupported-compiler ../deco_w1_gpu_crusher/solver.cu -o build/wave1
else
  "$nvcc" -O3 -std=c++17 -arch=sm_120 -use_fast_math -allow-unsupported-compiler -Xptxas=-v "${1:-solver}.cu" -o "build/${1:-solver}.next" 2>"logs/${1:-solver}.ptxas" && mv "build/${1:-solver}.next" "build/${1:-solver}"
fi
