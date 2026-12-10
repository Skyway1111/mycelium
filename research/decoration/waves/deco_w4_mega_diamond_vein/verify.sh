#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .build/audits
python3 check_archive.py
make -j4
./game.sh compile
./game.sh Registry > .build/registry.tsv
# Registry map iteration order varies between JVMs. Compare decoded JSON.
python3 - <<'PY'
import csv,json
def rows(p):
    with open(p) as f:
        return {r['feature']:(r['step'],r['index'],r['biomes'],json.loads(r['placed']),json.loads(r['configured'])) for r in csv.DictReader(f,delimiter='\t')}
assert rows('.build/registry.tsv')==rows('results/registry.tsv')
PY
./game.sh Templates > .build/templates.txt
cmp .build/templates.txt results/templates.txt
./game.sh TerrainProbe -3434411227861452784 0 0 .build/audit.trace > .build/audit.blocks
./game.sh Oracle .build/audit.trace -3434411227861452784
.build/oracle < .build/audit.trace
.build/diamond_miner audit .build/audit.trace
python3 replay.py prepare
./game.sh TerrainProbe < .build/replay.worlds > .build/replay.blocks
python3 replay.py check
