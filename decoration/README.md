# `decoration/` — Minecraft 1.18+ Decoration Seed & Xoroshiro128++ Reversal Campaign

Exact mathematics, GPU solvers, and live Minecraft 1.21 world-finding tools for:
1. **Bounty Problem 1** (`decorationSeed -> worldSeed` at fixed chunk coordinates `(cx, cz)`, baseline `2^59`).
2. **Free-Chunk & Near-Spawn Crazy-Feature Hunting** (exact 2D Gauss lattice reduction turning extreme `featureSeed`/`decorationSeed` rolls into playable Minecraft 1.21 worlds).
3. **`Xoroshiro128++` 2-`nextLong` & 4-Truncated `(a, b)` Reversal** (breaking `from2nextlongs.cu`'s `2^40` wall).

## Wave 1–2 Headline Results

| Track | Result | Report |
|---|---|---|
| **Wave 1A** (`deco_w1_cryptanalysis`) | Sharp `2^(59-v)` prefix bound (`v = min(v₂(cx), v₂(cz))`), 27-bit raw cut-32 obstruction, and double-multiply-free compensated SplitMix64 tile (`25.6×` fewer wide multiplies at `b=6`). | [REPORT.md](waves/deco_w1_cryptanalysis/REPORT.md) |
| **Wave 1B** (`deco_w1_free_chunk_lattice`) | Exact 2D Gauss lattice solver: origin `(0,0)` instant (`worldSeed = D`), world-border **318k hits/s** (0.231 ms first hit) on CPU, `R=625` hit in **32.37 s** CPU; 84,845 verified tuples. | [REPORT.md](waves/deco_w1_free_chunk_lattice/REPORT.md) |
| **Wave 1C** (`deco_w1_gpu_crusher`) | RTX 5080 fixed-coord `(5, 7)`: **286.20 G/s** (`9.16 T world-seeds/s`, `23.31 d`, `1.632×` native, score `58.294`). | [REPORT.md](waves/deco_w1_gpu_crusher/REPORT.md) |
| **Wave 1D** (`deco_w1_xoro_bridge`) | 2 chunks `(x,z)` & `(2x,2z)` invert in **6 shift-XOR rounds**; 3 independent parity chunks lift in 60 steps; reordered 2-`nextLong` hit `2^38.53`. | [REPORT.md](waves/deco_w1_xoro_bridge/REPORT.md) |
| **Wave 2A** (`deco_w2_gpu_tile_crusher`) | RTX 5080 fixed-coord `(5, 7)`: **359.78 G/s** (**11.51 T world-seeds/s**, **18.55 d**, **2.063×** native, local score **57.955**) via outputs `0 & 2` high-word screen + **352.23 G/s** double-multiply-free `b=7` compensated tile (`544.28 G/s` on `(17, 0)`). | [REPORT.md](waves/deco_w2_gpu_tile_crusher/REPORT.md) |
| **Wave 2B** (`deco_w2_crazy_mc_hunter`) | End-to-end Mojang 1.18–1.21 verified crazy-geode pipeline: **1.76 B feature seeds/s** CPU + **745.1 B compatible pairs/s** on RTX 5080 (**6 verified near-spawn worlds in 4.05 s**, `177.8 ms` first hit; `worldSeed 1634706484054640` places a max-point crackless high geode **10.63 blocks from vanilla 1.21 spawn**). | [REPORT.md](waves/deco_w2_crazy_mc_hunter/REPORT.md) |
| **Wave 2C** (`deco_w2_axis_sub59_attack`) | First provably **sub-`2^59`** complete carry-aware join on `(1, 0)` and 2 odd-det chunks: `2^56.525` worst-case group queries, **`2^51.045`** mean checks, `2^58.935` worst-case combined, and `O*(2^(0.977869 n))` growing-width bound. | [REPORT.md](waves/deco_w2_axis_sub59_attack/REPORT.md) |
| **Wave 2D** (`deco_w2_xoro_sub38_crusher`) | **Exhaustive 2-`nextLong` inversion on CPU in 156.14 s** (`2^35.885` compiled straight-line = `-4.12 bits` below `2^40`); adaptive affine tree averages **`2^30.840` visited nodes** (`-9.16 bits` / `~570×` below `2^40`); 4-truncated `(a, b)` dropped `65 -> 58` bits static (`2^48.67` adaptive). | [REPORT.md](waves/deco_w2_xoro_sub38_crusher/REPORT.md) |
