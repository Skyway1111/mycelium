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
options=(-javaagent:.build/trace.jar)
if [[ ${1:-} == --plain ]]; then
    shift
    mkdir -p .build/plain
    probe=../deco_w4_mega_diamond_vein/TerrainProbe.java
    if [[ ! -f .build/plain/TerrainProbe.class || "$probe" -nt .build/plain/TerrainProbe.class || "$0" -nt .build/plain/TerrainProbe.class ]]; then
        python3 -B - "$probe" <<'PLAIN'
import sys
from pathlib import Path
source=Path(sys.argv[1]).read_text()
line='if(src==null)throw new AssertionError("missing provenance "+p);'
replacement=r'''if(src==null){
                    var biome=level.getBiome(p).unwrapKey().orElseThrow().location().getPath();
                    System.out.printf("%d\t%d\t%d\t%s\t%s\t%s%n",seed,cx,cz,coord(spawn),coord(p),biome);
                    continue;
                }'''
assert source.count(line)==1
Path('.build/plain/TerrainProbe.java').write_text(source.replace(line,replacement))
PLAIN
        "$jdk/javac" -proc:none -cp "$cp" -d .build/plain .build/plain/TerrainProbe.java
    fi
    cp="$PWD/.build/plain:$cp"
    options=()
fi
flock -u 9
exec 9>&-
exec "$jdk/java" -XX:-UsePerfData -XX:ActiveProcessorCount=4 -Xmx1900m -Djava.io.tmpdir="$PWD/.build/tmp" -Dlog4j2.configurationFile="$PWD/../deco_w2_crazy_mc_hunter/log4j.xml" "${options[@]}" -cp "$cp" TerrainProbe "$@"
