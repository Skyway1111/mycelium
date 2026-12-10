#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
version=$1
shift
case $version in
  1.18) jar=3cf24a8694aca6267883b17d934efacc5e44440d; map=a8fe854e35a69df7289d3f03fc0821f6363f2238 ;;
  1.19) jar=e00c4052dac1d59a1188b2aa9d5a87113aaf1122; map=1c1cea17d5cd63d68356df2ef31e724dd09f8c26 ;;
  1.20) jar=15c777e2cfe0556eef19aab534b186c0c6f277e1; map=15e61168fd24c7950b22cd3b9e771a7ce4035b41 ;;
  1.21) jar=450698d1863ab5180c25d7c804ef0fe6369dd1ba; map=31c77994d96f05ba25a870ada70f47f315330437 ;;
  *) exit 2 ;;
esac
jdk=${JAVA_HOME:+$JAVA_HOME/bin/}
if [[ -x .build/jdk/bin/javac && -z "$jdk" ]]; then jdk="$root/.build/jdk/bin/"; fi
mkdir -p ".build/$version" .build/tmp
cd ".build/$version"
fetch() {
  if [[ ! -f $2 ]]; then curl --fail --location --silent --show-error --retry 2 "$1" -o "$2"; fi
  echo "$3  $2" | sha1sum -c --status
}
if [[ ! -f named.jar ]]; then
  fetch "https://piston-data.mojang.com/v1/objects/$jar/server.jar" bundle.jar "$jar"
  fetch "https://piston-data.mojang.com/v1/objects/$map/server.txt" mappings.txt "$map"
  fetch "https://maven.neoforged.net/releases/net/neoforged/AutoRenamingTool/2.0.18/AutoRenamingTool-2.0.18-all.jar" ../art.jar 59bd788e0a1bd339256711dee40015a62cdf3cd2
  unzip -oq bundle.jar 'META-INF/versions/*' 'META-INF/libraries/*'
  "${jdk}java" -jar ../art.jar --input META-INF/versions/"$version"/*.jar --output remapped.jar --map mappings.txt --reverse --threads 4 > remap.log
  zip -dq remapped.jar 'META-INF/*.SF' 'META-INF/*.RSA'
  mv remapped.jar named.jar
fi
cp="$PWD:$PWD/../art.jar:$PWD/named.jar:$(find "$PWD/META-INF/libraries" -name '*.jar' -print | paste -sd:)"
class=$1
shift
agent=()
if [[ $class == TerrainProbe ]]; then
  if [[ ! -f trace.jar || "$root/PlacementTrace.java" -nt trace.jar ]]; then
    "${jdk}javac" -proc:none -cp "$cp" -d . "$root/PlacementTrace.java"
    echo "Premain-Class: PlacementTrace" > trace.mf
    "${jdk}jar" cfm trace.jar trace.mf PlacementTrace*.class
  fi
  agent=("-javaagent:$PWD/trace.jar")
fi
if [[ ! -e "$class.class" || "$root/$class.java" -nt "$class.class" ]]; then
  "${jdk}javac" -proc:none -cp "$cp" -d . "$root/$class.java"
fi
cd "$root"
exec "${jdk}java" "${agent[@]}" -XX:-UsePerfData -XX:ActiveProcessorCount=4 -Xmx2500m -Djava.io.tmpdir="$root/.build/tmp" -Dlog4j2.configurationFile="$root/log4j.xml" -cp "$cp" "$class" "$@"
