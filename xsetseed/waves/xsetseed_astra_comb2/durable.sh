#!/bin/bash
set -eu
cd "$(dirname "$0")"
trial=$1
export XSETSEED_PROGRESS="$PWD/width24_trial${trial}.progress.json"
python3 experiment.py 24 "$trial" --backend checkpoint --cap 520 --out "$PWD/width24_trial${trial}.result.json"
