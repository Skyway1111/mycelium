#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
make -j4 all >results/build.log 2>&1
python3 -B controls.py
exec python3 -B sweep.py "$@"
