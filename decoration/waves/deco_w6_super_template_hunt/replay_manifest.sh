#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
manifest=$1
name=$(basename "$manifest" .tsv)
cut -f3-5 "$manifest" | tail -n +2 | awk '!seen[$0]++' >".build/$name.in"
if [[ ! -s ".build/$name.in" ]]; then
    : >".build/$name.blocks"
    : >"results/$name-replay.log"
    exit
fi
threads=${REPLAY_JOBS:-2}
if ((threads == 1)); then
    ./replay.sh <".build/$name.in" >".build/$name.blocks" 2>"results/$name-replay.log"
    exit
fi
pids=()
parts=()
errors=()
for ((i=0;i<threads;i++)); do
    awk -v lane="$i" -v lanes="$threads" '(NR-1)%lanes==lane' ".build/$name.in" >".build/$name.$i.in"
    if [[ -s .build/$name.$i.in ]]; then
        ./replay.sh <".build/$name.$i.in" >".build/$name.$i.blocks" 2>".build/$name.$i.stderr" &
        pids+=($!)
        parts+=(".build/$name.$i.blocks")
        errors+=(".build/$name.$i.stderr")
    fi
done
for pid in "${pids[@]}"; do wait "$pid"; done
cat "${parts[@]}" >".build/$name.blocks"
cat "${errors[@]}" >"results/$name-replay.log"
