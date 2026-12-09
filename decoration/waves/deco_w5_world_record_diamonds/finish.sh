#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
for f in .build/{depth63,direct12,direct15,direct18,near15}.tsv; do test -s "$f"; done
./rescore.sh far
python3 audit_search.py > results/search_audit.log
python3 finalists.py final --max-regions 100
./terrain.sh final
python3 manifest.py
python3 ledger.py > .build/totals.txt
python3 publish.py prepare > .build/rankings.txt
./game.sh TerrainProbe < .build/centered.in > .build/centered.blocks
python3 publish.py verify > results/replay.log
./verify.sh --blocks .build/centered.blocks > results/connectivity.log
./verify.sh > results/independent_replay.log
python3 report.py
