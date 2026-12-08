#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for prog in classes group_solver walsh; do
    g++ -O3 -std=c++20 -march=native "$prog.cpp" -o "$prog"
done
./group_solver < tiny.in
python count.py
./group_solver < checks.in > group_checks.jsonl
python validate_classes.py
python universality.py
python splits.py --deep {12..24} 64
python extra.py
python spectra.py dc {12..24}
python spectra.py spec 12 14 16 20 24 64
python lat.py {12..16}
python exact_spectra.py 64 12
python spectral_cert.py
python thin.py
python holdout.py
python overlap.py
python filter_bench.py
python verify.py
