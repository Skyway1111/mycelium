# mycelium (`ulb` branch)

Dedicated **ULB (Unbounded Large Biomes)** Mushroom Island white-whale hunter for Minecraft 1.18–26.3+ (target: beating the **211,308,216 blocks²** ULB world record across the full `±347M` `331×331` CRT super-tile).

Zero external crates — pure Rust + AVX-512 + dynamically loaded multi-GPU OpenCL (`libOpenCL.so.1`).

## Architecture: 12-Kernel All-GPU Meet-in-the-Middle + Mod-331 CRT

Unlike `COMMISSION` (which brute-forces `331×331 = 109,561` tiles in `gradvecs_2` and drops ~26% of large islands via single-layer `z0` pre-gating), `mycelium-ulb` runs the entire 5-octave A + 5-octave B filter on GPU with **both-layer** `T=63` 8-bit carry-free SWAR scanning and teleports across all `331×331` unbounded tiles algebraically via Mod-331 CRT ($6^{-1} \equiv 276 \pmod{331}$):

1. **Stage 0 (`filter_seeds_ulb`)**: GOLDEN-stride (`1 mix64/seed`, `NSEED=64`) + raw xoroshiro fork + 2-lane 12-bit SWAR pre-gate on `0A & 1A` + exact ULB-fitted quadratic phase gate (`257.3·d₀² + 47.4·d₁² + 7.5·d₂² < 1.50` across A & B -> `1 in 5,167` LB seeds, **40/40** on all official ULB WRs).
2. **Stage 1–2 (`init_01a_ulb` -> `scan_0_ulb(0A)`)**: Bank-conflict-free transposed smem Fisher-Yates + **256-thread (83.3% occupancy) both-layer `T=63` 8-bit carry-free SWAR** (`8 z-rows/uint4`, 2-col pipelined `LDS.128`, persistent `__local float2 sk2`, lazy `dnx=1,4` 8-term score). Zero single-layer recall loss.
3. **Stage 3–4 (`filter_01_ulb(A01)` -> `init_a24_ulb` -> `filter_a04_ulb`)**: L1-cached `NodeTab` with X-face reuse + center-128 early exit, lazy `2A..4A` init, full 5-octave `A(0..4) < -0.525` + 1-step centroid re-centering, and lock-free `atomic_max` best-`A04` tracking.
4. **Stage 5 (`init_01b_ulb` -> `scan_0_ulb(0B)` -> `filter_01_ulb(B01)` -> `init_b24_ulb` -> `filter_b04_ulb`)**: Scans ONE single `256×256` tile of Stack B for `A04` survivors, filters `B01 -> B04` with adaptive `best_A04 + B04 >= min_ab_sum` on GPU (**~1.6% total GPU time!**), emitting only ~2,300 elite seeds/s across PCIe.
5. **Stage 6 (`src/crt.rs` + `src/verifier.rs`)**: Non-blocking AVX-512 Mod-331 CRT + 10-octave 16×16 collision scoring + async 3-tier exact 1:4 ULB flood-fill verifier (`0.014–0.021%` parity with official spreadsheet `Size (Calc)`).

## Verified Performance & Recall (RTX 5080, 84 SMs)

- **Sustained Live Hunt (`whale` preset, `q_max=1.50`, `batch=2^30`)**: **79.5 B raw seeds/s** per RTX 5080 (97.5% GPU utilization, 0 overflows, 0 CPU stall).
- **Live GPU+CRT Recall on all 40 official ULB WRs (`ulb_records.tsv`)**:
  - `whale` preset (default): **6/6 (100%)** on all 200M+ WRs (#1–#6), **19/20 (95%)** on Top 20, **31/40** on All 40.
  - `wide` preset: **40/40 (100%)** across the entire ULB leaderboard.

| Stage | Share | ms / 2³⁰ batch | Pass Rate |
|---|---:|---:|---|
| `filter_seeds` | 52.9% | 6.982 | 1 in 5,167 |
| `init_01a` | 2.1% | 0.273 | — |
| `scan_0a` (both layers, 8-bit SWAR) | 32.5% | 4.291 | 3.43 / seed |
| `filter_a01` | 9.3% | 1.222 | 1 in 171 |
| `init_a24` + `filter_a04` | 1.6% | 0.206 | 1 in 2.7 |
| **Entire Stack B (`0B..4B` + adaptive sum)** | **1.6%** | **0.206** | **~2,290 pairs/s** |

## Usage

```bash
cargo build --release

# Hunt ULB white whales across all GPUs (default: whale preset, >=175M reported to ulb_hits.log)
./target/release/mycelium hunt --gpus all --min-size 175000000 --out ulb_hits.log

# Verify all 40 official ULB WRs live through GPU + CRT + exact 1:4 verifier (top 3 exact)
./target/release/mycelium verify --preset whale --exact-top 3
./target/release/mycelium verify --preset wide --exact-top 0

# Hardware-timed per-kernel GPU profile
./target/release/mycelium profile --secs 4

# Exact 1:4 ULB area measurement of any seed/coordinate
./target/release/mycelium measure -3904773828109030901 -191015000 326093000

# Print 40-record ULB anatomy table
./target/release/mycelium audit ulb_records.tsv
```
