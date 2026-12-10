# Mycelium Architecture

Go-to technical reference for the `mycelium` codebase: repository layout, engine pipelines, OpenCL/C/Rust boundaries, desktop & web frontends, CLI surface, and build profiles.

> For Minecraft worldgen, PRNG, noise, CRT, and cryptanalysis terminology, see [GLOSSARY.md](GLOSSARY.md).  
> For theoretical math, wave archives, and standalone CUDA solvers, see [research/README.md](../research/README.md).

---

## 1. Repository Layout

```text
mycelium/
├── Cargo.toml, build.rs         # Single Rust crate + static C build (`libmcmeasure.a`)
├── src/                         # Headless Rust engine, CLI, HTTP adapter & OpenCL kernels
│   ├── main.rs                  # CLI entrypoint (14 subcommands) & `#[path]` GUI wire
│   ├── kernels/                 # OpenCL device code (prepended with `common.cl` at compile)
│   └── *.rs                     # Core math, GPU/CPU engines, FFI verifiers, HTTP server
├── frontend/                    # All user interfaces (desktop GUI + web dashboards)
│   ├── gui/                     # Native `eframe`/`egui` app (gated by `--features gui`)
│   └── web/                     # Single-file HTML/CSS/JS live dashboards (`include_str!`)
├── csrc/                        # Exact MC 26.3 C bridges & vendored `MC-Measure` library
│   ├── mc_bridge.c              # 5D-LUT biome lookup, coarse/exact flood-fill & river bridge
│   ├── connectivity.inc         # 8-connected site scorer (`#include`d by `mc_bridge.c`)
│   ├── lava_bridge.c            # Vanilla 1.18–26.3 underground density & 3D lava flood-fill
│   └── mc_measure/              # Vendored Cubiomes / MC-Measure 26.3 C library
├── docs/                        # Go-to docs, glossary, and verified world-record tables
│   ├── ARCHITECTURE.md          # This document
│   ├── GLOSSARY.md              # Minecraft worldgen / PRNG / CRT / cryptanalysis glossary
│   └── records/                 # `RECORDS_SB.md`, `RECORDS_LB.md`, `ulb_records.tsv`
├── research/                    # Math synthesis, wave archives & standalone CUDA tools
│   ├── README.md                # Topic index & campaign scoreboard
│   ├── biome-crt/               # Analytical biome, ULB & lava CRT theory (math behind `src/`)
│   ├── seed-reconstruction/     # Climate/biome noise -> exact 64-bit world seed pipeline
│   ├── xsetseed/                # Bounty 2 (`xSetSeed` reversal, Waves 0–24 + `S7735` CUDA)
│   ├── decoration/              # Bounty 1 (`decorationSeed`), Waves 1–8 ore/feature hunters
│   └── xoroshiro/               # `Xoroshiro128++` 2-`nextLong` & 4-truncated reversal synthesis
└── scripts/
    └── verify_spreadsheet.py    # Offline `.xlsx` parity & GPU recall verifier
```

---

## 2. System Overview

```mermaid
flowchart TB
    CLI["CLI (src/main.rs)"]
    GUI["Desktop GUI (frontend/gui/)"]
    WEB["Web Dashboards (frontend/web/*.html)"]
    HTTP["HTTP Server (src/web_ui.rs)"]

    CTRL["Control & Telemetry Plane (src/engine_control.rs)"]

    subgraph ENGINES["Hunting Engines"]
        FLEET["All-Biome Fleet (src/fleet.rs + gpu_crt.rs)"]
        MUSH["Mushroom Fields (src/gpu_mushroom.rs + cpu_engine.rs)"]
        ULB["ULB Mushroom White-Whale (src/gpu_ulb.rs + ulb_crt.rs)"]
        LAVA["Underground Lava Sea (src/gpu_lava.rs)"]
    end

    subgraph CORE["Shared Core & OpenCL Runtime"]
        RNG["RNG & Stage-0 LUTs (src/rng.rs)"]
        NOISE["Exact Perlin & Climate (src/noise.rs)"]
        CRT["CPU Mod-331 CRT (src/crt.rs + kernels.rs)"]
        CL["OpenCL 1.2 Loader + Kernels (src/cl.rs + src/kernels/*.cl)"]
        CAT["Biome & Sniper Catalog (src/biomes.rs + sniper.rs + wr_sync.rs)"]
    end

    subgraph VERIFY["Exact Verification Layer"]
        RUSTV["Pure-Rust Mushroom / 3-Tier ULB (src/verifier.rs)"]
        MCFFI["MC-Measure 26.3 C Bridge (src/mc_verify.rs + csrc/mc_bridge.c)"]
        LAVAFFI["Lava Density C Bridge (src/lava_verify.rs + csrc/lava_bridge.c)"]
    end

    CLI --> FLEET & MUSH & ULB & LAVA & HTTP
    GUI --> CTRL
    CTRL <--> FLEET & ULB & LAVA & HTTP
    HTTP --> WEB
    FLEET & MUSH & ULB & LAVA --> RNG & CL
    FLEET --> CAT & MCFFI
    MUSH & ULB --> CRT & NOISE & RUSTV
    LAVA --> LAVAFFI
```

---

## 3. Core Subsystems (`src/`)

### 3.1 Shared Primitives
| Module | Responsibility |
|---|---|
| `src/rng.rs` | `SplitMix64` (`mix64`), `Xoroshiro128++` (`Xrsr`), canonical MD5 `ForkHash` constants (all climate noises, `cave_cheese`, `cave_layer`, `HASH_OCTAVE[-12..0]`), `step_fork_state`, direct `yo` extraction, multi-octave 8 KiB Stage-0 bit-LUT builder (`build_stage0_lut_n`), correlated pass-rate estimator, and AVX-512 Mushroom L2 filter. |
| `src/noise.rs` | Exact MC 1.21 `ImprovedNoise` (AVX-512 8-corner & fixed-YZ 16-wide row evaluators), `make_cont_specs`, and `ExactClimate` (9-octave Continentalness + 3-octave Shift with Bernstein tail bounds and 4×4 macro-tile certificates). |
| `src/cl.rs` | Zero-dependency RAII OpenCL 1.2 runtime (`dlopen` on `libOpenCL.so.1` / `libOpenCL.so` / `libnvidia-opencl.so.1`), `Device`, `Context`, `Program`, `Kernel`, `Buffer<T>`, `Pinned<T>`, `Queue`, `Event`, and `NoisePod` (272-byte device `ImprovedNoise`). Automatically prepends `src/kernels/common.cl` to every compiled program. |
| `src/biomes.rs` | Canonical registry of all **56 Overworld + 4 Nether** MC 26.3 biomes (`ALL_BIOMES`), noise routing (`NoiseKind`, `GateMode`), compiled SB/SB@(0,0)/LB/LB@(0,0) WR targets, and lock-free runtime `WR_OVERRIDES`. |
| `src/sniper.rs` | Per-biome 2-octave `(T, C, H, E, W)` climate envelopes (`SniperClimate`) and empirically WR-calibrated `SNIPER_LB` / `SNIPER_SB` single-biome channel profiles. |
| `src/engine_control.rs` | Shared command/snapshot/coverage plane (`SearchControl`, `LiveSearchSnapshot`, `ChannelIntervalCursor`, `SearchScope`, `BiomeRule`, `ChannelTuning`, FNV fingerprinting) consumed by `fleet`, `gpu_ulb`, `gpu_lava`, `web_ui`, and `frontend/gui`. |
| `src/wr_sync.rs` | Zero-dep WR target syncer supporting Google Sheets URLs (`curl`), `.xlsx` (`unzip -p` + XML parser), `.csv`/`.tsv`, and `RECORDS_*.md`; persists overrides to `.mycelium_wrs.tsv`. |
| `src/crt.rs` & `src/kernels.rs` | Unified CPU Meet-in-the-Middle Mod-331 CRT engine (`pair_basins_crt`, `eval_01_grid`, `finish_half_basin_from_01`, `eval_10oct_grid`) and 6×6×2 gradient-likelihood tables + AVX-512BW `u8` SWAR 256×256 tile scanner. |
| `src/connectivity.rs` | Rust wrapper over `csrc/connectivity.inc` (`mc_site_biome`, `mc_component_score`), multi-plane `Scout`, and CPU site hunter `run_site_hunt` (used by `hunt` for Nether biomes). |

### 3.2 OpenCL Device Kernels (`src/kernels/`)
All `.cl` files are embedded at compile time via `include_str!` and prefixed with `common.cl`:

| Kernel File | Compiled By | Role |
|---|---|---|
| `src/kernels/common.cl` | `src/cl.rs` (all programs) | Shared prelude: `ImprovedNoise` struct, `mix64`/`mix64_ptx`, `lut_shift_in_ptx`, `xrsr_*`, `yo_mod1_direct`, `smoothstep_f`, `grad_dot_xor`, `init_noise_smem`, `init_noise_local`, `eval_p_smem_y`, `center_mod_331_i`, `DEFINE_STAGE0_LUT_IDX_PTX` macro, and warp/workgroup prefix scans. |
| `src/kernels/crt_dual.cl` | `src/gpu_crt.rs` | Dual-sign I2+I4 Mod-331 CRT channels (`C/T/E/H/W_EXT`, `W_FLAT`): `filter_q1_dual` -> `init_0ab_dual` -> `scan_crt_0ab_dual` (8×8 dedup basins, optional secondary climate filter, bounded Mod-331 CRT, 4-oct `AB01` rescore). |
| `src/kernels/fused5.cl` | `src/gpu_crt.rs` | Multi-noise Stage-0 prefilters: `filter_q1_fused5` (`ALL_EXT` & multi-biome `ORIG_TURBO` sharing one `mix64` + root Xoroshiro across 5 noises) and `filter_q1_single` (single-biome `ORIG_TURBO` & W slots). |
| `src/kernels/lattice.cl` | `src/gpu_crt.rs` | Zero-`q` 5-noise scanners: `scan_origin_gpu` / `scan_origin_survivors_gpu` (`ORIG_EXACT`, `ORIG_TURBO`, `LATTICE` origin pass) and `scan_lattice_wg_gpu` (`2^19` SB / `2^20` LB multi-noise lattice with `-DSNIPER_LAT=1` specialization). |
| `src/kernels/mushroom.cl` | `src/gpu_mushroom.rs` | Legacy 4-stage dedicated Mushroom Fields pipeline (`filter_seeds_l2` -> `init_01a` -> `scan_0a` -> `filter_a01`) for `hunt --biome mushroom_fields`, `verify`, and `bench`. |
| `src/kernels/ulb.cl` | `src/gpu_ulb.rs` | 12-kernel all-GPU Unbounded Large Biomes Mushroom White-Whale pipeline (`filter_seeds_ulb` -> `0A` -> `A01` -> `A04` -> `0B` -> `B01` -> `B04`), emitting only ~20–80 confirmed `(A04+B04)` pair seeds/s to CPU Stage-6 CRT. |
| `src/kernels/lava.cl` | `src/gpu_lava.rs` | 3-kernel Underground Lava Sea pipeline (`lava_filter_q` 6-phase Neyman-Pearson LUT -> `lava_init_01` -> `lava_scan_crt` vertex-monopole sieve + Mod-331 CRT + 16×16 @ 96b bitboard flood-fill). MD5 cave hashes injected via `-D` from `rng.rs`. |

---

## 4. The Four Hunting Pipelines

1. **Unified All-56-Biome Fleet (`mycelium fleet`, `src/fleet.rs` + `src/gpu_crt.rs`)**
   - Schedules 7 GPU channels across 1–16+ GPUs with lock-free disjoint batch cursors (`ChannelIntervalCursor`) and WR-progress-weighted time slicing:
     - 5 dual-sign CRT channels: `C_EXT`, `T_EXT`, `E_EXT`, `H_EXT`, `W_EXT`
     - 1 flat-weirdness river channel: `W_FLAT`
     - 1 zero-`q` Origin + Lattice channel: `LATTICE` (`GPU_ORIG` + `GPU_LAT`)
     - Plus specialized single-scope modes: `ORIG_TURBO` (fused Stage-0 -> `scan_origin_survivors_gpu`), `ORIG_EXACT` (zero-`q` origin scan), and `--sniper` single-biome calibrated gates (`src/sniper.rs`).
   - Double-buffered `GpuWorker` feeds a multi-threaded CPU verification pool (`coarse_multi` -> dynamic-ratchet `measure_exact` via `csrc/mc_bridge.c`), updating a durable append-only log (`mycelium_fleet_best.log`), live terminal leaderboard, and `LiveSearchSnapshot`.

2. **Dedicated Mushroom Fields (`mycelium hunt --biome mushroom_fields`, `src/gpu_mushroom.rs` / `src/cpu_engine.rs`)**
   - Fast-path SB/LB/USB Mushroom Island hunter using 3-octave L2 `yo` gating, `KERNEL_0A`/`KERNEL_0B` gradient-likelihood convolution, CPU Mod-331 CRT (`src/crt.rs`), and pure-Rust Bernstein-bounded verification (`src/verifier.rs::verify_and_log_mushroom_candidates`).
   - Supports `--backend cpu` (pure AVX-512 fallback when no OpenCL GPU is present) and powers `mycelium verify` and `mycelium bench`.

3. **ULB Mushroom White-Whale (`mycelium ulb hunt`, `src/gpu_ulb.rs` + `src/ulb_crt.rs` + `src/ulb_audit.rs`)**
   - Unbounded Large Biomes specialist (`wr`, `whale`, `wide` presets calibrated against the 40 records in `docs/records/ulb_records.tsv`).
   - Runs 12 OpenCL kernels end-to-end on GPU, hands surviving `(A04+B04)` pair seeds to `ulb_crt::process_ulb_pair_seed` (which delegates Phase-Lattice Mod-331 CRT to `crt::pair_basins_crt`), and verifies with the zero-alloc 3-tier 4×4 macro-tile certificate verifier (`src/verifier.rs::verify_ulb_3tier`).

4. **Underground Lava Sea (`mycelium lava hunt`, `src/gpu_lava.rs` + `src/lava_verify.rs`)**
   - Hunts Overworld underground lava seas (`Y = -63..-55`) across the 4 official categories defined once in `src/lava_verify.rs::LAVA_CATEGORIES` (**Volume**, **Open Lava**, **Length**, **≥80% Square**).
   - 3-stage OpenCL pipeline on `cave_cheese` + `cave_layer` -> CPU coarse check (`lava_coarse_check`) -> exact 3D 6-connected density flood-fill (`lava_measure_exact`) across up to 9 periodic `21,692,416`-block world-border copies (`measure_exact_all_copies`).

---

## 5. Exact Verification & C FFI Layer (`csrc/` + `build.rs`)

`build.rs` compiles `csrc/mc_measure/*.c`, `csrc/mc_bridge.c` (which `#include`s `csrc/connectivity.inc`), and `csrc/lava_bridge.c` via `gcc -O3 -march=native -fno-fast-math -std=gnu11 -fwrapv` into static `libmcmeasure.a` (zero runtime shared-library deps).

- **`csrc/mc_bridge.c` (`src/mc_verify.rs`)**:
  - Thread-local `Generator` cache (`MC_26_3`) + exact 5D-LUT biome lookup (`btree263.h`).
  - Single river-bridging rule helper (`mc_bridge_rules` / `mc_is_bridge_biome`) shared across `connectivity.inc`, `mc_coarse_area`, `mc_coarse_multi`, and `mc_measure_exact`.
  - Exact 1:4 flood-fill uses 64×64 paged bitsets (`PageSet`, 512 B/page) for cell-for-cell parity with `ImAchievers/MC-Measure`.
- **`csrc/lava_bridge.c` (`src/lava_verify.rs`)**:
  - Evaluates exact vanilla 1.18–26.3 `TerrainNoise` density on the 4×8×4 cell grid, performs 3D 6-connected flood-fill (`Y = -63..-55`), open-lava ceiling test (`Y = -54`), monotone-chain convex-hull diameter, and largest ≥80% open square.
- **`src/verifier.rs`**:
  - Pure-Rust exact 1:4 Mushroom Fields verifier (faster than 6D cubiomes because Mushroom Fields depends only on Continentalness + Shift) and 3-tier ULB verifier with exact 4×4 macro-tile Lipschitz/Bernstein certificates.

---

## 6. Frontend Layer (`frontend/` + `src/web_ui.rs`)

See [frontend/README.md](../frontend/README.md) for UI-specific details.

- **Native Desktop GUI (`frontend/gui/`, gated by `feature = "gui"`)**:
  - Wired into `src/main.rs` via `#[cfg(feature = "gui")] #[path = "../frontend/gui/mod.rs"] mod gui;`.
  - Runs `eframe`/`egui` directly in-process over `SearchControl` / `LiveSearchSnapshot` — launches `Fleet`, `UlbMushroom`, and `LavaSea` background threads, manages persistent deduplicated search coverage (`mycelium_gui_history.json`), multi-biome schedules, WR record comparisons, and a live 2D biome/lava map inspector.
  - Headless cloud builds (`cargo build --release --no-default-features`) completely exclude `frontend/gui/` and all `eframe`/`serde` dependencies.
- **Web Dashboards (`frontend/web/*.html` + `src/web_ui.rs`)**:
  - `src/web_ui.rs` is a zero-dependency `TcpListener` server compiled into **both** GUI and headless builds, serving:
    - `frontend/web/dashboard.html` for `fleet --http`, `lava hunt --http`, and standalone `mycelium dashboard` (multi-pod + offline `.log` aggregator).
    - `frontend/web/ulb_dashboard.html` for `ulb hunt --http` (multi-pod peer merger + partition-disjointness audit).
  - HTTP API contract: `GET /` (HTML), `GET /api/catalog` (biome or lava category metadata + WR targets), `GET /api/config` (dashboard sources), `GET /api/status` (live `LiveSearchSnapshot` JSON), `GET /api/log` (raw verified finds log), `GET /health`.

---

## 7. CLI Reference (`src/main.rs`)

| Command | Engine / Module | Purpose |
|---|---|---|
| `mycelium gui` | `frontend/gui/mod.rs` | Launch native desktop GUI (requires default `gui` feature) |
| `mycelium fleet [opts]` | `src/fleet.rs` | Multi-GPU unified 7-channel all-56-biomes hunter (`--large`, `--sniper`, `--origin-turbo`, `--origin-exact`, `--http`) |
| `mycelium hunt [opts]` | `src/fleet.rs` / `gpu_mushroom.rs` / `cpu_engine.rs` / `connectivity.rs` | Single-biome or `(0,0)` hunt (routes Mushroom to dedicated engine, Nether to CPU site hunt, all other Overworld biomes to `fleet --sniper`) |
| `mycelium ulb <hunt\|verify\|profile\|measure\|audit>` | `src/gpu_ulb.rs`, `ulb_audit.rs` | Specialized ULB Mushroom Island white-whale suite |
| `mycelium lava <hunt\|verify\|profile\|measure>` | `src/gpu_lava.rs`, `lava_verify.rs` | Underground Lava Sea WR hunter & exact 3D verifier |
| `mycelium dashboard [opts]` | `src/web_ui.rs` | Standalone multi-pod & local-log web dashboard (`127.0.0.1:8088`) |
| `mycelium list-biomes` | `src/biomes.rs` | Print all 56 Overworld + 4 Nether biomes & active WR targets |
| `mycelium sync-wrs [url\|file]` | `src/wr_sync.rs` | Sync WR targets from Google Sheets / `.xlsx` / `.csv` / `.tsv` / `RECORDS_*.md` into `.mycelium_wrs.tsv` |
| `mycelium measure <seed> <x> <z>` | `src/mc_verify.rs` | Exact `MC-Measure 26.3` 1:4 flood-fill with river bridging |
| `mycelium verify` | `src/main.rs`, `gpu_mushroom.rs`, `verifier.rs` | Verify Mushroom CPU+GPU CRT recall & `MC-Measure 26.3` parity |
| `mycelium proof` | `src/gpu_crt.rs` | Live GPU proof-of-work across all unified channels |
| `mycelium verify-records` | `src/gpu_crt.rs` | Replay stdin `slug seed x z` WR seeds through live GPU kernels |
| `mycelium audit-sites` | `src/connectivity.rs` | Replay local site connectivity on stdin rows |
| `mycelium bench` | `src/cpu_engine.rs`, `gpu_mushroom.rs` | Benchmark AVX-512 CPU vs OpenCL GPU Mushroom Fields engines |

---

## 8. Build Profiles & Runtime Files

### Build Commands
```bash
# Full desktop build (CLI + native eframe GUI + embedded web dashboards)
cargo build --release

# Headless zero-dependency Linux/cloud build (no X11/Wayland/OpenGL/serde deps)
cargo build --release --no-default-features
```
Standalone CUDA research solvers (`research/xsetseed/gpu/`, `research/decoration/waves/`, `research/seed-reconstruction/`) build independently via their own `build.sh` / `Makefile` (`CUDA_ARCH=sm_120` by default).

### Runtime State Files (CWD-Relative, Gitignored)
| File / Dir | Owner | Role |
|---|---|---|
| `.mycelium_wrs.tsv` | `src/wr_sync.rs` | Persisted synced WR overrides & spreadsheet metadata |
| `mycelium_gui_history.json` | `frontend/gui/history.rs` | GUI session history, presets, and seed-coverage ledger |
| `logs/session_<id>.log` | `frontend/gui/mod.rs` | Per-session verified finds written by GUI runs |
| `mycelium_fleet_best.log`, `ulb_hits.log`, `lava_hits.log` | CLI default `--out` | Durable append-only verified finds logs |
