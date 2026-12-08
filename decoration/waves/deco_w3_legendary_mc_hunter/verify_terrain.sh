#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make all
./game.sh compile
tail -n+2 results/terrain.tsv | cut -f1-5 > .build/worlds
./game.sh TerrainProbe < .build/worlds > .build/replay
python3 publish.py .build/replay
