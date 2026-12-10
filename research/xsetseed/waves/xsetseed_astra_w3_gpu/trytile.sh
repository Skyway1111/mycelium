set -eu
for t in f r b t x; do for k in 5535 6635 6645 7735 7745 8825; do ./gpu "$t$k" 34 123 256 16 3 0 0; done; done
