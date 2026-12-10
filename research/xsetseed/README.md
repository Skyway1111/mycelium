# `xSetSeed` Arbitrary Linear-Observation Reversal (Waves 0–24 & RTX 5080 CUDA Solver)

Complete theoretical research archive (Waves 0–24) and verified RTX 5080 (`sm_120`) CUDA solver for Minecraft@Home Bounty Problem 2: reversing all 64-bit seeds $u$ satisfying arbitrary $\mathbb{F}_2$-linear equations $M'_L F(u) \oplus M'_H F(u+G) = t$.

- **Mathematical synthesis & wave-by-wave chronicle:** [MATH_AND_WAVES.md](MATH_AND_WAVES.md)
- **Production CUDA solver (`S7735`: `9.490 T/s` sustained $2^{40}$ / `22.50 days` worst-case, `20.41×` `glory` + adaptive `--solve` front-end):** [gpu/](gpu/) ([gpu/REPORT.md](gpu/REPORT.md))
- **Full wave-by-wave research archive (80 tracks):** [waves/](waves/)

## Quick Start (Build & Run on CUDA)

```bash
cd research/xsetseed/gpu
./build.sh                                    # defaults to CUDA_ARCH=sm_120 (override e.g. CUDA_ARCH=sm_89)
./stream_fast --audit                         # 8.39M plantings + 67.1M scalar masks + P6635 & S7735 stress tests
./stream_fast S7735 32 123 128 48 1 1 0       # 2^32 slice verified against OpenMP CPU brute force
./stream_fast S7735 40 123 128 48 5 0 0       # 5 x 2^40 sustained throughput benchmark (~9.49 T/s)
./stream_fast --solve matrix.txt              # adaptive solver: arbitrary row count, low-rank projection, or S7735
./stream_fast --solve matrix.txt --minecraft  # public A_31-unfolded masks -> signed 64-bit Minecraft world seeds
./stream_fast --scan input_dense.txt 0 36     # scan an aligned slice of a 64-row hex matrix file (uses S7735)
```

### Matrix Input Format
Each line is `<M_L_hex> <M_H_hex> <rhs_bit>` (`0` or `1`).
- With `--minecraft`, pass masks directly on the public `nextLong()` / `A_31(F(u))` outputs (the solver folds `A_31` automatically and prints signed 64-bit Minecraft world seeds).
- Without `--minecraft`, pass masks with trailing `A_31` already folded (prints hexadecimal internal seeds `u`).
- `--solve` accepts **any** number of rows ($m \ge 1$) and automatically routes inconsistent systems (`0` hits), low-rank halves (CPU/GPU exact $2^{\min(\mathrm{rk} M_L, \mathrm{rk} M_H)}$ projection in ms–minutes), overdetermined dense systems, and full-rank dense $64\times 128$ matrices (`S7735` at `9.49 T/s`).
- Use `./make_input <seed> <deficiency> <out.txt>` to generate arbitrary regular (`d=0`) or doubly-singular (`d>0`) 64-row test instances with known planted seeds.
