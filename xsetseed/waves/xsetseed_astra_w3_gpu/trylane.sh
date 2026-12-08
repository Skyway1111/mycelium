set -eu
for t in l n o v; do for k in 6635 6645 7735 7745; do ./gpu "$t$k" 34 123 256 16 3 0 0; done; done
