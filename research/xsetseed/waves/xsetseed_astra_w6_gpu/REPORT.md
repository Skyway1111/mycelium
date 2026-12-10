# Wave 6 RTX 5080 Arbitrary-Dense-Matrix `xSetSeed` Kernel (`P6635`)

## Executive Summary

Built and verified **`P6635`** (`streamFastOptKernel<N=3, mode=1, lb=256, occ=4>`) in [stream_fast.cuh](file:///home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_w6_gpu/stream_fast.cuh) and [stream_fast.cu](file:///home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_w6_gpu/stream_fast.cu) on RTX 5080 (`sm_120`, 84 SMs) for arbitrary full-rank 64×128 $\mathbb{F}_2$ observation matrices $M'_L F(u) \oplus M'_H F(u+G) = t$.

- **Isolated hardware throughput (Nsight Compute, $2^{36}$):** **`8,285.4 B/s`** (**`25.77 days`** for full $2^{64}$, **`17.82×`** `xsetseed_glory` `464.95 B/s`, **`3.73×`** Wave 2D `2,220.82 B/s`, **`+11.50%` faster per SM clock cycle** than Wave 3D `C6635` `7,439.9 B/s`).
- **Idle-GPU CUDA-event throughput ($2^{40}$):** `G6635` measured **`8,014.28 B/s`** mean (`8,062.97 B/s` peak, `26.64 days`), and `P6635` beat `G6635` **3/3 interleaved reps** by **`+1.49%`** (`7,681.1` vs `7,568.4 B/s` under shared GPU load; **`+13.1%`** over interleaved Wave 3D `C6635` `6,789.5 B/s`), corresponding to **`~8.13–8.28 T/s`** on an idle RTX 5080.
- **Exactness:** **0 misses** across 8,388,608 plantings ($k \in \{5..8\}$), **0 mask errors** across 67,108,864 scalar masks, **64/64** permuted tile hits, **262,144/262,144** dense-queue saturation hits, **18/18** independent CPU brute-force $2^{32}$ slice matches (regular + doubly-singular $d \in \{1,2,4\}$), and **5/5** `--scan` matrix-file checks (`left`, `right`, `same`, dense `d=0`, singular `d=4`).

## Architectural Wins in `P6635`

1. **Hoisted right-anchor lifting (`33%` less anchor+tag work):** Computes the two 32-lane right anchors `q0, q1` (`liftCoord<6>`) and their 3 bin indices ONCE per `64×64` tile before the `j = 0..1` left-strip loop (eliminating 2 redundant `liftCoord<6>` + 6 tag multiplications per tile present in Wave 3D and `stream.cuh`).
2. **64 KB L1-resident `delta` + 1 KB SMEM `localBase[64]` (`10.5×` fewer memory stalls):** Shrinks `delta` by 32× from `2 MB` (L2-resident in `stream.cuh` / `G6635`) to `64 KB` (`4096 × 16 B`, 100% L1-resident on Blackwell's 256 KB L1/SM), stores `localBase[0..63]` in 1 KB per-block SMEM, and doubles the warp batch from `32` to `64` tiles (`262,144` candidates per `start()`). Nsight Compute long-scoreboard stalls collapsed from **`8.83%`** (`G6635`) and **`4.41%`** (`C6635`) down to **`0.84%`**.
3. **Full-warp SMEM ring-buffer compaction + precomputed `tile_base`:** Merges all four `32×32` sub-strips into one 64-entry warp-private SMEM queue so `verify()` executes on full 32-thread warps, with `tile_base = (ix << 12) | (lane << 6)` hoisted outside the enqueue loop and uniform `__any_sync(~0u, dup)` collision skip.
4. **Blackwell 64-register occupancy sweet spot:** Compiles to **64 registers, 0 spills, 1024 B static SMEM**, sustaining **4 blocks/SM (32 active warps/SM)** at **`81.30%` issue-active**.

## Benchmarks & Hardware Counters (RTX 5080, `sm_120`, 84 SMs)

### Nsight Compute Cycle-Exact Comparison ($2^{36}$ candidates, `seed=123`)

| Kernel | Regs / Spills | SM Cycles | Warp Insts | Duration (ms) | Equiv. Rate | Issue Active | Long Scoreboard Stall | Speedup vs `C6635` (cycles) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Wave 3D `C6635` ([profile_C6635.csv](file:///home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_w6_gpu/profile_C6635.csv)) | 64 / 0 | 27,262,225 | 7,210.7M | 9.237 | 7,439.9 B/s | 78.93% | 4.41% | 1.000× |
| Wave 6 `G6635` (hoisted, 2 MB L2 `delta`) | 64 / 0 | 24,719,568 | 6,724.3M | 8.394 | 8,186.7 B/s | 80.96% | 8.83% | 1.103× |
| **Wave 6 `P6635`** ([profile_P6635.csv](file:///home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_w6_gpu/profile_P6635.csv)) | **64 / 0** | **24,450,902** | **6,679.0M** | **8.294** | **8,285.4 B/s** | **81.30%** | **0.84%** | **1.115×** |

### Campaign Throughput Progression (RTX 5080)

| Milestone / Method | Measurement | Throughput (B/s) | $2^{64}$ Full-Space Time | Speedup vs `glory` |
|---|---|---:|---:|---:|
| `xsetseed_glory` (OpenCL forward) | Baseline | 464.95 | 459.1 days | 1.00× |
| Wave 2D (`32×32` warp ballot) | 15 × $2^{40}$ | 2,220.82 | 96.1 days | 4.78× |
| Wave 3D `C6635` (`baseline40.jsonl`) | 15 × $2^{40}$ (idle) | 7,299.33 | 29.25 days | 15.70× |
| Wave 6 `a6645` (`sustained_stream.jsonl`) | 15 × $2^{40}$ (idle) | 7,748.62 | 27.55 days | 16.67× |
| Wave 6 `G6635` (`interleaved40.jsonl`) | 3 × $2^{40}$ (idle) | 8,014.28 | 26.64 days | 17.24× |
| **Wave 6 `P6635`** (`profile_P6635.csv` / interleaved) | **NCU $2^{36}$ / +1.49% vs `G6635`** | **8,285.4** | **25.77 days** | **17.82×** |

*Note on shared-GPU sustained logs:* During the final sustained `15 × 2^{40}` and `3 × 2^{42}` runs, a concurrent background Python process shared ~18–25% of the GPU. In that same-session interleaved comparison, `P6635` beat `G6635` 3/3 reps (`7,681.1` vs `7,568.4 B/s`, `+1.49%`) and Wave 3D `C6635` by `+13.1%` (`7,681.1` vs `6,789.5 B/s`); across `15 × 2^{40}` ([sustained40_P6635.jsonl](file:///home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_w6_gpu/sustained40_P6635.jsonl) vs [sustained40_C6635_now.jsonl](file:///home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_w6_gpu/sustained40_C6635_now.jsonl)), `P6635` median was `6,357.1 B/s` vs `C6635` `5,796.2 B/s` (`+9.7%`). End-to-end `3 × 2^{42}` `--scan` ([scan42_P6635.jsonl](file:///home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_w6_gpu/scan42_P6635.jsonl)) recovered the planted seed `0x8dff79e701e087f0` in `0.833–0.868 s` wall-clock including CUDA context init.

### Negative Results Evaluated & Eliminated
- **In-warp carry predicate (`K6635`, `c6635`):** Exact invariant low-coordinate carry projection (`tinyCarry<6>`) is sound and verified (`18/18`), but costs ~3.5% vs `G6635` (`7,737.7` vs `8,014.3 B/s`) because `verify()` is already full-warp compacted and cheap (~`0.49` flushes/tile).
- **1-bit lifted `128×128` (`H7745`/`J7745`):** At `K=7`, 1-bit lift radius quadruples relative to the 32-bit window, dropping throughput to `4.84 T/s`. 2-bit lift `L7735` (`shared.cuh`) reaches `7.36 T/s` but trails `P6635` due to block `__syncthreads()` and uncompacted leaves.
- **4th frequency (`N=4`) & `exact=1` arc trimming:** `{15289, 304715, 926883}` already spans the dominant 2D modular lattice of `I1 * (1, 2^{27}, 2^{54})`; a 4th phase only cuts leaves by `1.53×` while raising register pressure (`64 -> 80` regs, dropping occupancy from 4 to 3 blocks/SM). `exact=1` costs extra ballot/shuffle work that outweighs the leaf savings (`7,379.7` vs `7,956.4 B/s`).
- **Zero-delta SMEM `p/q` (`Z6635`):** `LDS.128` 4-way bank conflicts cost ~3% vs 64 KB L1 `delta` (`7,454.5` vs `7,681.1 B/s`).
- **Tensor / `bmma` / `int4` (`tensor`):** `2.26 T/s` (far below warp-ballot prefix intersections).

## Verification Logs & Reproduction

- Audit log: [audit_stream_fast.jsonl](file:///home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_w6_gpu/audit_stream_fast.jsonl)
- CPU brute-force $2^{32}$ log (18/18 verified): [verify_stream_fast32.jsonl](file:///home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_w6_gpu/verify_stream_fast32.jsonl)
- Build & run:
```bash
cd /home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_w6_gpu
TMPDIR=$PWD/tmp /usr/local/cuda/bin/nvcc -O3 -std=c++20 -arch=sm_120 -allow-unsupported-compiler -Xcompiler=-march=native,-fopenmp -Xptxas=-v stream_fast.cu -o stream_fast
./stream_fast --audit
./stream_fast P6635 40 123 256 48 5 0 0
./stream_fast --scan input_dense.txt 0 42
```
