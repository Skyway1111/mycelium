#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
wave2="$here/../deco_w2_crazy_mc_hunter"
cache=${MC_CACHE:-"$wave2/.build"}
jdk=${JAVA_HOME:-"$wave2/.build/jdk"}
if [[ ! -x "$jdk/bin/javac" ]]; then jdk=$(dirname "$(dirname "$(readlink -f "$(command -v javac)")")"); fi
if [[ ! -f "$cache/1.21/named.jar" ]]; then
  bootstrap="$here/.build/bootstrap"
  cache="$bootstrap/.build"
  if [[ ! -f "$cache/1.21/named.jar" ]]; then
    mkdir -p "$bootstrap"
    cp "$wave2"/{game.sh,VanillaRolls.java,log4j.xml} "$bootstrap/"
    JAVA_HOME="$jdk" bash "$bootstrap/game.sh" 1.21 VanillaRolls /dev/null 0 0
  fi
fi
mkdir -p .build/classes .build/tmp
cp="$here/.build/classes:$cache/art.jar:$cache/1.21/named.jar:$(find "$cache/1.21/META-INF/libraries" -name '*.jar' | paste -sd:)"
if [[ $1 == compile ]]; then
  "$jdk/bin/javac" -proc:none -cp "$cp" -d .build/classes *.java
  if [[ -f Trace.java ]]; then
    echo 'Premain-Class: Trace' > .build/trace.mf
    (cd .build/classes && "$jdk/bin/jar" cfm ../trace.jar ../trace.mf Trace*.class)
  fi
  exit
fi
agent=()
if [[ $1 == Screen ]]; then shift; set -- net.minecraft.world.level.levelgen.Screen "$@"; fi
if [[ $1 == TerrainProbe ]]; then agent=(-javaagent:"$here/.build/trace.jar"); fi
exec "$jdk/bin/java" "${agent[@]}" -XX:-UsePerfData -XX:ActiveProcessorCount=${MC_THREADS:-4} -Xmx${MC_HEAP:-2300m} -Djava.io.tmpdir="$here/.build/tmp" -Dlog4j2.configurationFile="$here/../deco_w2_crazy_mc_hunter/log4j.xml" -cp "$cp" "$@"
