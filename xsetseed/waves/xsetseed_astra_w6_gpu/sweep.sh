#!/bin/bash
set -eu
for g in 55 66 77 67 76 86 88; do
 for n in 2 3; do for t in a b c d; do
  ./gpu "$t$g${n}5" 36 123 256 32 2 0 0
 done; done
done
for m in e6635 w6635 n6635 r6635 a6634 j6635 C6635; do ./gpu "$m" 37 123 256 32 2 0 0; done
