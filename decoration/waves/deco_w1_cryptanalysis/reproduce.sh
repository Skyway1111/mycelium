#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
build=$(mktemp -d "$PWD/.verify.XXXXXXXX")
trap 'rm -r "$build"' EXIT
export TMPDIR="$build"
cxx=${CXX:-g++}
opts=(-std=c++20 -O3 -pipe -march=native -fwrapv -Wall -Wextra)
"$cxx" "${opts[@]}" ../../ref/worldtodecoration.cpp -o "$build/reference"
"$cxx" "${opts[@]}" native.cpp -o "$build/native"
"$cxx" "${opts[@]}" cuts.cpp -o "$build/cuts"
"$build/native" check
python3 audit.py "$build/reference"
"$build/native" prefix 26
"$build/cuts"
"$build/cuts" lists
"$build/cuts" quad
"$build/cuts" shatter
"$build/native" bench
"$build/cuts" distinguish 32
