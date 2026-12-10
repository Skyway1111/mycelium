# mycelium

Analytical Minecraft **1.18–26.3+** All-Biome & Underground Lava Sea world-record hunter, desktop/web workbench, and Minecraft PRNG/worldgen cryptanalysis research hub (Rust + AVX-512 + zero-dependency OpenCL GPU + embedded `MC-Measure` 26.3 C verifier + RTX 5080 CUDA solvers).

## Start Here

- **[Architecture (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)** — Go-to guide to the repository layout, hunting pipelines, OpenCL kernels, C bridges, CLI subcommands, desktop/web frontends, and build profiles.
- **[Glossary (`docs/GLOSSARY.md`)](docs/GLOSSARY.md)** — Minecraft worldgen, Perlin noise, octaves, `337/331` Mod-331 CRT, PRNG (`SplitMix64` / `Xoroshiro128++`), decoration, and cryptanalysis terms.
- **[Frontend (`frontend/`)](frontend/README.md)** — Native `eframe` desktop GUI (`frontend/gui/`) and embedded HTML live dashboards (`frontend/web/`).
- **[Research (`research/`)](research/README.md)** — Decomposed math, wave archives, and standalone CUDA solvers:
  - [seed-reconstruction](research/seed-reconstruction/README.md) — Climate/biome noise → exact 64-bit world seed reconstruction
  - [biome-crt](research/biome-crt/README.md) — Analytical biome, ULB & Underground Lava Sea CRT theory
  - [xsetseed](research/xsetseed/README.md) — Bounty Problem 2 (`xSetSeed` linear-observation reversal, Waves 0–24 + `9.49 T/s` RTX 5080 solver)
  - [xoroshiro](research/xoroshiro/README.md) — `Xoroshiro128++` 2-`nextLong` (`0.27 s` GPU, `386×`) & 4-truncated reversal
  - [decoration](research/decoration/README.md) — Bounty Problem 1 (`decorationSeed`), 2D Gauss lattice & vanilla 1.21 ore/feature WR hunting (Waves 1–8)
- **[Verified Records (`docs/records/`)](docs/records/)** — [`RECORDS_SB.md`](docs/records/RECORDS_SB.md) (15 Default WRs), [`RECORDS_LB.md`](docs/records/RECORDS_LB.md) (38 Large Biomes + 9 `(0, 0)` WRs), and [`ulb_records.tsv`](docs/records/ulb_records.tsv) (40 ULB Mushroom records), verified cell-for-cell with [`ImAchievers/MC-Measure`](https://github.com/ImAchievers/MC-Measure) against the [Minecraft Large Biomes Spreadsheet](https://docs.google.com/spreadsheets/d/1uiC9-eObIh16oEemAKQoRGp2elyv5nlDcnu_c5lxOtM).

## Quick Start

```bash
# Full desktop build (CLI + native eframe GUI + embedded web dashboards)
cargo build --release

# Headless zero-dependency CLI build (for RunPod / cloud Linux servers)
cargo build --release --no-default-features

# Launch native desktop GUI
./target/release/mycelium gui

# Multi-GPU All-56-Biomes Fleet (bounded +/-30M, live HTTP dashboard & durable log)
./target/release/mycelium fleet --gpus all --large --slice 15 --http 0.0.0.0:8080 --out fleet_lb.log

# Specialized engines: Mushroom Fields, ULB Mushroom White-Whale, Underground Lava Sea
./target/release/mycelium hunt --biome mushroom_fields --large --out mush_lb.txt
./target/release/mycelium ulb hunt --gpus all --preset whale --http 0.0.0.0:8080
./target/release/mycelium lava hunt --gpus all --http 0.0.0.0:8080

# Exact verification, GPU proof-of-work & biome catalog
./target/release/mycelium list-biomes
./target/release/mycelium verify
./target/release/mycelium proof --secs 1.0
./target/release/mycelium measure 8939618315013941613 12581663 12582241
```
