# mycelium

Analytical Minecraft **1.18–26.3+** All-Biome seed-cracker & world-record hunter in Rust + AVX-512 SIMD + zero-dependency OpenCL GPU + embedded `MC-Measure` 26.3 exact verifier (all **56 Overworld** + **4 Nether** biomes, Small Biomes & Large Biomes, full-world `±30M` / `331×331` CRT & `(0, 0)` origin hunting).

## Verified World Records (Minecraft 26.3)

All discovered seeds are confirmed cell-for-cell with the canonical [`ImAchievers/MC-Measure`](https://github.com/ImAchievers/MC-Measure) verifier against the [Minecraft Large Biomes Spreadsheet](https://docs.google.com/spreadsheets/d/1uiC9-eObIh16oEemAKQoRGp2elyv5nlDcnu_c5lxOtM):

- **[`RECORDS_SB.md`](RECORDS_SB.md)** — **15** Overworld (Default / Small Biomes) WRs (beating both `Overworld` and `AI Assisted`)
- **[`RECORDS_LB.md`](RECORDS_LB.md)** — **38** Overworld Large Biomes WRs + **9** Overworld Large Biomes at `(0, 0)` WRs

## Architecture: Unified 7-Channel GPU Engine (`mycelium fleet`)

Every Overworld biome is hunted directly on GPU with lock-free per-channel batch cursors (zero duplicate work across 1–16+ GPUs), dynamic ratchet exact `MC-Measure 26.3` verification, terminal leaderboard, and live HTTP dashboard (`--http`):

1. **5 Dual-Sign GPU-CRT Channels (`C_EXT`, `T_EXT`, `E_EXT`, `H_EXT`, `W_EXT` — `src/crt_dual.cl`)**:
   - Stage 0 gates **2 octaves (`Oct 0 + Oct 1`)** `yo ≈ 0.5` (`0.75·d₀² + 0.25·d₁² < q_max`) with a packed 3-byte integer gate at **2–4 B raw seeds/s per GPU**.
   - `init_0ab_dual` initializes `Oct 0A, 0B, 1A, 1B` in bank-conflict-free shared memory.
   - `scan_crt_0ab_dual` scans **both `+` and `-` signs in one pass** using exact `yo`-aware 3-knot `I2` + free ring-buffer `I4`, 8×8-deduplicated basins, bounded Mod-331 CRT (`CRT_RAD = 4`, $6^{-1} \equiv 276 \pmod{331}$), and 4-octave `AB01` 4×4 plateau-volume rescoring, emitting direct `(seed, x, z)` collisions to CPU `coarse_multi`.
2. **Flat-Weirdness River Channel (`W_FLAT` — `src/crt_dual.cl`)**:
   - Gates `Oct 0 + Oct 1` Weirdness near `0 mod 1` (`q_w01 < 0.0068`) at **~3.5 B raw seeds/s** on 1 RTX 5080, then runs GPU-CRT on `Continentalness+` to locate giant inland river plains (`river`, `frozen_river`).
3. **Zero-`q` GPU Origin & Lattice Channel (`LATTICE`: `GPU_ORIG` + `GPU_LAT` — `src/lattice.cl`)**:
   - `scan_origin_gpu` (`GPU_ORIG`, ~70M raw seeds/s): zero phase gate; evaluates 2-octave `T, C, H, E` on 9 points (`0`, `±R1`, `±2.5·R1`) at `(0, 0)` with centered + edge-offset quadrant scoring.
   - `scan_lattice_wg_gpu` (`GPU_LAT`, ~2.4B lattice sites/s): 1 workgroup/seed scanning the `2^19` (SB) / `2^20` (LB) multi-noise lattice with precomputed `A` residue classes and 3 orthogonal winner buckets (Extreme, Ocean, Mid-Band Flat).
4. **Dedicated Mushroom Fields Fast Path (`mycelium hunt --biome mushroom_fields`)**:
   - **86–88 B raw seeds/s** SB (`~112 B/s` LB) on RTX 5080 with 100% CPU+GPU recall on official Mushroom WRs.

## Usage

```bash
cargo build --release

# Launch native desktop GUI (zero Electron, OpenGL/eframe, deduplicated session history & 2D biome map)
./target/release/mycelium gui

# Headless zero-dependency CLI build (for RunPod / cloud Linux servers without display libs)
cargo build --release --no-default-features

# List all 56 Overworld + 4 Nether 26.3 biomes & spreadsheet WR targets
./target/release/mycelium list-biomes

# Verify Mushroom CPU+GPU CRT recall & 0.0000% MC-Measure 26.3 multi-biome parity
./target/release/mycelium verify

# Live GPU Proof-of-Work across all 7 unified GPU channels (6 CRT + GPU_ORIG + GPU_LAT)
./target/release/mycelium proof --secs 1.0

# Test spreadsheet WR seeds (`slug seed x z` on stdin) directly through the live GPU kernels
./target/release/mycelium verify-records < wrs_sb.txt
./target/release/mycelium verify-records --large < wrs_lb.txt

# Exact MC-Measure 26.3 1:4 flood-fill (with official river bridging)
./target/release/mycelium measure 8939618315013941613 12581663 12582241

# Multi-GPU All-56-Biomes Fleet (zero duplicate work, +/-30M bounded, live dashboard & durable log)
./target/release/mycelium fleet --gpus all --slice 15 --http 0.0.0.0:8080 --out fleet_sb.log
./target/release/mycelium fleet --gpus all --large --slice 15 --http 0.0.0.0:8080 --out fleet_lb.log

# Single-biome or origin (0, 0) hunts (Overworld biomes run the fleet's sniper / origin channels;
# Mushroom Fields keeps its dedicated engine, Nether biomes a CPU site hunt)
./target/release/mycelium hunt --biome mushroom_fields --large --out mush_lb.txt
./target/release/mycelium hunt --biome desert --large
./target/release/mycelium hunt --biome all --at-origin --out origin_sb.txt
```
