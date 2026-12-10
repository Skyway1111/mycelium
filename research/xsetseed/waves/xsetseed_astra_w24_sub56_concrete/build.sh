#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
export TMPDIR="$PWD/build" CUDA_CACHE_PATH="$PWD/build/cuda-cache" PYTHONDONTWRITEBYTECODE=1
sed '/^int main(int argc/,$d' ../xsetseed_astra_w23_concrete_and_stride/wrapped.cpp > build/distribution.hpp
g++ -O3 -std=c++20 -march=native -fopenmp -I../xsetseed_astra_w23_concrete_and_stride palette.cpp -o build/palette
for src in features spatial torus support_sample feature_audit digest_audit triple_envelope; do
    g++ -O3 -std=c++20 -march=native -fopenmp "$src.cpp" -o "build/$src"
done
g++ -O3 -std=c++20 -march=native -I../xsetseed_astra_w23_concrete_and_stride law_audit.cpp -o build/law_audit
python make_tuned.py
for src in gpu concurrency instruction_probe; do
    /usr/local/cuda/bin/nvcc -O3 -std=c++20 -arch=sm_120 -allow-unsupported-compiler -I../../gpu -Xcompiler=-O3,-march=native,-fopenmp -Xptxas=-v "$src.cu" -o "build/$src" 2>"build/$src-ptxas.log"
done
