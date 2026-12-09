#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
cache=$(realpath ../deco_w2_crazy_mc_hunter/.build)
jdk="$cache/jdk/bin"
mkdir -p .build/classes .build/tmp
cp="$PWD/.build/classes:$cache/art.jar:$cache/1.21/named.jar:$(find "$cache/1.21/META-INF/libraries" -name '*.jar' | paste -sd:)"
exec 9>.build/trace.lock
flock 9
if [[ ! -f .build/trace.jar || ../deco_w4_mega_diamond_vein/Trace.java -nt .build/trace.jar || ../deco_w4_mega_diamond_vein/TerrainProbe.java -nt .build/trace.jar ]]; then
    "$jdk/javac" -proc:none -cp "$cp" -d .build/classes ../deco_w4_mega_diamond_vein/{TerrainProbe,Trace}.java
    echo 'Premain-Class: Trace' >.build/trace.mf
    (cd .build/classes && "$jdk/jar" cfm ../trace-next.jar ../trace.mf Trace*.class)
    mv .build/trace-next.jar .build/trace.jar
fi
flock -u 9
exec 9>&-
exec "$jdk/java" -XX:-UsePerfData -XX:ActiveProcessorCount=4 -Xmx1900m -Djava.io.tmpdir="$PWD/.build/tmp" -Dlog4j2.configurationFile="$PWD/../deco_w2_crazy_mc_hunter/log4j.xml" -javaagent:.build/trace.jar -cp "$cp" TerrainProbe "$@"
