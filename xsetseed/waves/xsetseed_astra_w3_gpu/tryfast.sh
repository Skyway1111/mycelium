set -eu
for t in E F G H I J; do for k in 6635 6645; do ./gpu "$t$k" 38 123 256 32 3 0 0; done; done
