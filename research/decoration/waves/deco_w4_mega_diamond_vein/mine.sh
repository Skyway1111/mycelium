#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
make -j4
./game.sh compile
./game.sh Templates > .build/templates.txt
cmp results/templates.txt .build/templates.txt
./game.sh TerrainProbe -3434411227861452784 0 0 .build/audit.trace > .build/audit.blocks
./game.sh Oracle .build/audit.trace -3434411227861452784
.build/oracle < .build/audit.trace
.build/diamond_miner audit .build/audit.trace
.build/diamond_miner 0 16777216 > .build/pilot.bin
.build/score seeds 22 < .build/pilot.bin > .build/pilot.scores
mine(){
    local name=$1 start=$2 count=$3 cutoff=$4
    shift 4
    .build/diamond_miner "$start" "$count" "$@" > ".build/$name.bin"
    .build/score seeds "$cutoff" < ".build/$name.bin" > ".build/$name.tsv"
}
mine stage1 0 24000000000 25
mine focus 24000000000 320000000000 30 focused
mine spine 344000000000 64000000000 20 spine
mine near 0 1073741824 30 near
finder=../deco_w2_crazy_mc_hunter/.build/lattice_finder_v2
if [[ ! -x "$finder" ]]; then
    TMPDIR="$PWD/.build" /usr/local/cuda/bin/nvcc -std=c++20 -arch=sm_120 -O3 -I../deco_w1_free_chunk_lattice ../deco_w2_crazy_mc_hunter/lattice_finder_v2.cu -o .build/lattice_finder_v2
    finder=.build/lattice_finder_v2
fi
lattice(){
    local name=$1 targets=$2 start=$3 count=$4 cutoff=$5
    "$finder" find "@results/$targets.txt" 1874998 "$start" "$count" --non-origin > ".build/$name.hits"
    .build/score worlds "$cutoff" < ".build/$name.hits" > ".build/$name.replay.tsv"
}
for list in corner_targets focus_corners; do
    awk '{print $1,$1,0,0}' "results/$list.txt" | .build/score worlds 27 > ".build/$list.replay.tsv"
done
lattice lattice lattice_targets 0 16777216 34
lattice focus focus_targets 16777216 33554432 40
lattice amplify amplify_targets 50331648 2147483648 42
lattice spine spine_targets 50331648 1073741824 29
lattice final final_targets 2197815296 17179869184 48
"$finder" find @results/near_targets.txt 8 0 4194304 --non-origin > .build/near.hits
for spec in 'lattice 32' 'amplify 42' 'final 49'; do
    read -r name cutoff <<< "$spec"
    .build/score worlds "$cutoff" faces < ".build/$name.hits" > ".build/$name.faces.tsv"
done
.build/score seeds 30 faces < .build/stage1.bin > .build/singleface1.tsv
.build/score seeds 30 faces < .build/focus.bin > .build/singleface2.tsv
lattice face-single face_targets 0 16777216 28
.build/score worlds 25 < .build/near.hits > .build/near2.tsv
