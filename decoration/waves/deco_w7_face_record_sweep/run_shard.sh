#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ../deco_w6_super_template_hunt/env.sh
start=$1
count=$2
mode=$3
file=.build/hits-$start
test ! -e "$file.tsv"
.build/sweep "$start" "$count" "$mode" > "$file.tmp" 2> "$file.log"
mv "$file.tmp" "$file.tsv"
cat "$file.log"
