set -eu
for t in a d e h j u; do for k in 6635 7735 7745 8835; do ./gpu "$t$k" 34 123 256 16 3 0 0; done; done
