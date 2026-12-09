#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
while [[ ! -e .build/scan.done ]]; do sleep 1; done
for f in .build/hits-*.tsv; do
    score=${f/hits-/scores-}
    while [[ ! -e "$score" ]]; do sleep 1; done
done
python3 -B ledger.py >logs/ledger.log 2>&1 &
ledger=$!
REPLAY_JOBS=4 python3 -B terrain.py final 40
python3 -B terrain.py publish
python3 -B reproduce.py winners
wait "$ledger"
python3 -B report.py
