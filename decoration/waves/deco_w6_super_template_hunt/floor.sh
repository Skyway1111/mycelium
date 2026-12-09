#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
d=$1
cache=$(realpath ../deco_w2_crazy_mc_hunter/.build)
jdk="$cache/jdk/bin"
cp="$PWD/.build/classes:$cache/1.21/named.jar:$(find "$cache/1.21/META-INF/libraries" -name '*.jar' | paste -sd:)"
"$jdk/javac" -proc:none -cp "$cp" -d .build/classes Bedrock.java
python3 -B - "$d" <<'PY' >.build/floor.points
import subprocess,struct,sys
sys.path.insert(0,'../deco_w4_mega_diamond_vein')
from measure import components,face
raw=subprocess.check_output(['.build/score','pure','blocks'],input=struct.pack('<q',int(sys.argv[1]))).decode().splitlines()
points=[tuple(map(int,r.split()[1:4])) for r in raw]
for p in max(components(points,face),key=len):
    if p[1]<-59:print(*p)
PY
.build/realize "$d" pure 320 | "$jdk/java" -XX:-UsePerfData -Dlog4j2.configurationFile="$PWD/../deco_w2_crazy_mc_hunter/log4j.xml" -cp "$cp" Bedrock .build/floor.points >.build/floor.matches
awk 'BEGIN{OFS="\t";print "decoration","mode","world","cx","cz"} NR<=8{print $1,"pure",$2,$3,$4}' .build/floor.matches >results/floor.tsv
./replay_manifest.sh results/floor.tsv
