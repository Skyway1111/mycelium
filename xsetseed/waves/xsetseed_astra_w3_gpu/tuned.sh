set -eu
for m in n6635 b6635 b6645 a6635 j7735 x6635; do
 for block in 64 128 256 512; do ./gpu "$m" 37 123 "$block" 32 3 0 0; done
done
