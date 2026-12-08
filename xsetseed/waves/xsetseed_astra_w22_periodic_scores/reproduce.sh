#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-python}
mkdir -p tmp
"$py" -B build.py
"$py" -B proofs.py --literal 9
"$py" -B audit.py prices
"$py" -B zero_census.py 7 > tmp/check-zero7.csv
"$py" -B zero_census.py 8 > tmp/check-zero8.csv
"$py" -B zero_census.py 9 --period > tmp/check-zero9.csv
cmp zero7.csv tmp/check-zero7.csv
cmp zero8.csv tmp/check-zero8.csv
cmp zero9-period.csv tmp/check-zero9.csv
for w in 8 9 10 11 12; do
    expected=3
    if (( w < 10 )); then expected=79; fi
    file=periodic-duals${w}.csv
    if (( w == 8 )); then file=periodic-duals.csv; fi
    "$py" -B periodic_census.py "$w" --expect "$expected" --output "tmp/check-periodic$w.csv"
    cmp "$file" "tmp/check-periodic$w.csv"
done
"$py" -B triangular.py --memory 2 > tmp/check-triangular.csv
cmp triangular.csv tmp/check-triangular.csv
"$py" -B high_window.py > tmp/check-high.txt
cmp high-window.txt tmp/check-high.txt
"$py" -B audit.py coverage
"$py" -B planner.py > tmp/patterns.txt
TMPDIR="$PWD/tmp" g++ -std=c++20 -O3 renewal.cpp -o tmp/renewal
TMPDIR="$PWD/tmp" g++ -std=c++20 -O3 price_ceiling.cpp -o tmp/ceiling
"$py" -B check_dp.py
tmp/renewal 8192 150000 5 < tmp/patterns.txt > tmp/check-renewal.csv
tmp/ceiling 256 < tmp/patterns.txt > tmp/check-ceiling.csv
cmp renewal.csv tmp/check-renewal.csv
cmp ceiling.csv tmp/check-ceiling.csv
"$py" -B audit.py rates
"$py" -B verify.py > tmp/check-main.csv
cmp verification.csv tmp/check-main.csv
"$py" -B verify_fold.py > tmp/check-fold.csv
cmp folded-verification.csv tmp/check-fold.csv
"$py" -B extra_verify.py > tmp/check-extra.csv
cmp extra-verification.csv tmp/check-extra.csv
"$py" -B verify.py --public
"$py" -B verify_fold.py --public
"$py" -B extra_verify.py --public
pids=()
for i in 0 1 2 3; do
    "$py" -B verify.py --all-models --shard "$i" 4 > "tmp/models-$i.csv" &
    pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$py" -B audit.py models
