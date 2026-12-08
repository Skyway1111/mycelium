#!/bin/bash
set -eu
way=$(realpath ../xsetseed_astra_way1)
py="$HOME/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu"
link=(-L"$py/lib" -Wl,-rpath,"$py/lib" -lpython3.12)
for name in cms native; do
  g++ -O3 -std=c++20 -I"$way/cms_headers" "$name.cpp" "$way"/satdeps/pycryptosat.cpython-312-*.so "${link[@]}" -o "$name"
done
g++ -O3 -std=c++20 ipasir.cpp "$way"/satdeps/pysolvers.cpython-312-*.so "${link[@]}" -o ipasir
for name in oracle wordcut light stern hull check_gauss check_automaton; do
  g++ -O3 -march=native -std=c++20 "$name.cpp" -o "$name"
done
if [[ ${1:-} == gpu ]]; then
  /usr/local/cuda/bin/nvcc -std=c++20 -O3 -arch=sm_120 -allow-unsupported-compiler dense_gpu.cu -o dense_gpu
fi
