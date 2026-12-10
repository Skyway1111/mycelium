#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="/usr/local/cuda/bin:$PATH"
ARCH="${CUDA_ARCH:-sm_120}"
mkdir -p tmp
[ -f carry11.bin ] || python3 gen_carry.py
TMPDIR="$PWD/tmp" nvcc -O3 -std=c++20 -arch="$ARCH" -allow-unsupported-compiler \
  -Xcompiler=-march=native,-fopenmp -Xptxas=-v stream_fast.cu -o stream_fast 2>stream_fast_build.log
g++ -O3 -std=c++20 make_input.cpp -o make_input
echo "Built stream_fast ($ARCH) and make_input."
awk '/cut7SmemKernel|streamFastOptKernelILi3ELi1/{f=4} f{print; f--}' stream_fast_build.log
