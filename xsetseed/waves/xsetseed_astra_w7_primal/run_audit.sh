#!/bin/bash
set -eu
g++ -std=c++20 -O3 -march=native audit.cpp -o audit
./audit 12 primal regular 12 >/dev/null
{
for n in $(seq 12 24); do
    graph=regular
    if ((n%3==1)); then graph=singular; fi
    if ((n%3==2)); then graph=overlap; fi
    for mode in primal negative rational linear; do ./audit "$n" "$mode" "$graph" "$n"; done
done
./audit 64 primal singular 20
./audit 64 primal overlap 18
for mode in rational negative linear; do ./audit 64 "$mode" overlap 18; done
for mode in rational negative linear; do ./audit 64 "$mode" singular 20 uniform 7; done
for n in $(seq 12 24); do ./audit "$n" primal singular "$n" uniform; done
./audit 12 primal overlap 12 zero_all
./audit 12 primal overlap 12 zero_empty
for n in 16 20 24; do ./audit "$n" denominator regular "$n"; done
./audit 64 denominator singular 16
for n in 12 16 20 24; do
    b=$(((27*n+32)/64))
    k=$((n-2*b+1))
    ./audit "$n" primal singular "$((2*k+3))" planted "$k"
done
./audit 64 primal overlap 18 planted 11
} > audit.jsonl
