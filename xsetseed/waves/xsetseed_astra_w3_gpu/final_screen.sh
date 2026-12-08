set -eu
for m in B6635 C6635 C6645 n6635; do for b in 128 256 512; do ./gpu "$m" 38 123 "$b" 32 3 0 0; done; done
