set -eu
for t in A B C D; do for k in 5535 6635 6645 7745; do ./gpu "$t$k" 37 123 256 32 3 0 0; done; done
for m in n6635 b6635 b6645 a6635 j7735; do ./gpu "$m" 37 123 256 32 3 0 0; done
