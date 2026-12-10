# Analytical Biome, ULB & Underground Lava Sea CRT Theory

Mathematical foundations powering the production Rust/OpenCL engine in [`src/`](../../src/) and [`src/kernels/`](../../src/kernels/).

> For definitions of Minecraft terms (octaves, `DoublePerlinNoise`, `337/331`, `yo` phase, river bridging, etc.), see [docs/GLOSSARY.md](../../docs/GLOSSARY.md).  
> For code structure and CLI flags, see [docs/ARCHITECTURE.md](../../docs/ARCHITECTURE.md).

---

## 1. Stage-0 `yo`-Phase Gating & Multi-Octave 8 KiB Bit-LUTs

Every Minecraft 1.18+ surface climate noise (`T, H, C, E, W`) evaluates `ImprovedNoise` octaves at `y = 0`, meaning each octave samples constant plane `y = yo`.
- **Extremal mode (`C/T/E/H/W_EXT`)**: Perlin variance and extreme amplitude peak sharply at `yo mod 1 = 0.5` (`smooth5(0.5) = 0.5`), because both integer `y`-slices (`⌊yo⌋` and `⌊yo⌋+1`) contribute equally with maximum vertical gradient leverage.
- **Flat mode (`W_FLAT`, `cave_layer`)**: Setting `yo mod 1 ≈ 0` collapses `smooth5(0) = 0` and zeroes vertical gradients, creating wide quiet plateaus (giant inland `river`/`frozen_river` plains or uninterrupted lava ceilings).

Mycelium defines a weighted quadratic phase error across dominant octaves:
$$q = \sum_{k} w_k \, d_{\mathbb{T}}(yo_k, \text{target}_k)^2 < q_{\max}.$$

### Exact Correlated 8 KiB Shared-Memory Bit-LUT (`src/rng.rs`, `src/kernels/common.cl`)
Instead of evaluating floating-point `yo` for every seed, `build_stage0_lut_n` precomputes a **`64 × 32 × 32`-bit (`8 KiB`)** shared-memory lookup table indexed directly by 16 high-order bits of the stepped noise fork `(L_hi, H_lo)` (`DEFINE_STAGE0_LUT_IDX_PTX` in `src/kernels/common.cl`).
- Folding up to 4 octaves (`Oct 0..3`) into a single 8 KiB bit-table costs **zero extra GPU instructions** while accounting for the exact bit-level correlation across octaves derived from the same fork.
- Rejects >99.9% of seeds at **2–4 B raw seeds/s per GPU** (all-biome channels) and **86–112 B/s** (dedicated Mushroom Fields) before ever executing a Fisher-Yates shuffle.

---

## 2. `337/331` Meet-in-the-Middle Mod-331 CRT

Every `DoublePerlinNoise` sums two independent `OctaveNoise` stacks: `octA` (period $T_A = 256 \cdot 2^{-\text{firstOctave}}$) and `octB` (scaled by `INPUT_FACTOR_B = 337/331`, period $T_B = \frac{331}{337} T_A$).

Suppose `octA` has a deep basin at $(x_A, z_A) \in [0, T_A)^2$ and `octB` has a deep basin at $(x_B, z_B) \in [0, T_B)^2$. Their tiles collide at world coordinate $x = x_A + t \cdot T_A$ when:
$$x_A + t \cdot T_A \equiv x_B \pmod{T_B} \iff 6 t \equiv k \pmod{331}, \qquad k \approx \frac{337(x_B - x_A)}{T_A}.$$
Because $6 \cdot 276 = 1656 \equiv 1 \pmod{331}$, the unique centered tile index is:
$$t \equiv 276\,k \pmod{331}, \qquad t \in [-165, 165].$$
Enumerating integer offsets $k$ within the exact phase radius $\lceil 337(r_A + r_B + \text{halo}) / T_A \rceil$ (with `halo = 10` quarts from the Bernstein shift bound) locates **every** physical basin collision across the entire `331 × 331` beat torus in $O(1)$ arithmetic—avoiding brute-force spatial scanning completely.

- **Bounded vs Unbounded**:
  - **SB / LB (`±30M` blocks)**: Restricts `t` to the small subset of tiles inside `±30M` (`CRT_RAD = 4` in `src/kernels/crt_dual.cl`).
  - **ULB (Unbounded Large Biomes)**: Searches all `331 × 331 = 109,561` alignments (`src/crt.rs::pair_basins_crt`), giving ~`100×` more rare `A×B` overlap opportunities per seed.

---

## 3. Dual-Sign I2+I4 Basin Scanning & Multi-Noise Lattice

- **Dual-Sign CRT (`src/kernels/crt_dual.cl`)**: Scans both `+` and `−` extreme signs of a climate noise in one pass using exact `yo`-aware 3-knot `I2` + free ring-buffer `I4`, 8×8 basin deduplication, optional secondary-climate filtering, Mod-331 CRT pairing, and 4-octave `AB01` 4×4 plateau-volume rescoring.
- **Zero-`q` Origin & Lattice (`src/kernels/lattice.cl`)**: Biomes living in mid-band climate regions (e.g., `plains`, `forest`, `ocean`, `birch_forest`, `savanna`, `taiga`) do not benefit from extreme `yo = 0.5` gating. `scan_origin_gpu` and `scan_lattice_wg_gpu` evaluate all 5 climate noises with zero `q`-gate across `(0, 0)` and the `2^19` (SB) / `2^20` (LB) multi-noise lattice using 3 orthogonal winner buckets (Extreme, Ocean, Mid-Band Flat) plus `-DSNIPER_LAT=1` single-biome early-exit specialization.

---

## 4. Exact Verification: Bernstein Bounds & 4×4 Tile Certificates (`src/noise.rs`, `src/verifier.rs`)

For Mushroom Fields (`C < -1.05`), exact 1:4 flood-fill does not need full 6D cubiomes—only 9-octave Continentalness + 3-octave Biome Shift:
- Each `ImprovedNoise` octave satisfies the exact Bernstein bound $|P(x, y, z)| < 1.036354$.
- Precomputed tail bounds (`TAIL_BOUND_5_8`) bound octaves `5..8` analytically, and `classify_4x4_tile` certifies an entire `4×4`-quart macro-tile as strictly inside or strictly outside Mushroom Fields from a single center evaluation plus exact Lipschitz margin—giving **0.0000% false-negative/positive parity** with `ImAchievers/MC-Measure` at a fraction of the cost.

---

## 5. ULB Mushroom White-Whale Anatomy (`src/gpu_ulb.rs`, `src/ulb_audit.rs`)

Grounded in all 40 official ULB Mushroom Island world records (`docs/records/ulb_records.tsv`), `mycelium ulb audit` profiles 19 stage metrics (`q_xu`, 4/8/12-term `0A`/`0B` kernel scores, `A01`, `A02`, `A04`, `B01`, `B04`, joint `01`, 10-octave CRT). The 12-kernel `src/kernels/ulb.cl` pipeline pushes every stage through `B04` onto GPU so CPU Stage-6 (`src/ulb_crt.rs` → `src/crt.rs::pair_basins_crt`) handles only ~20–80 confirmed `(A04+B04)` pair seeds/s.

---

## 6. Underground Lava Sea Phase Geometry (`src/gpu_lava.rs`, `src/kernels/lava.cl`)

Underground lava seas occupy open `final_density < 0` cavities at `Y = -63..-55` (ceiling check at `Y = -54`):
- **`cave_cheese`** (`firstOctave = -8`, `y_scale = 2/3` → `y_cc(-56) = -37.3333`):
  - `Oct 0` (`-8`, lac `1/256`): optimal `yo` target `0.5 + 7/48 = 0.645833` (76% of 512b basin-mean variance; weight `w_cc0 = 2.6`).
  - `Oct 1` (`-7`, lac `1/128`): optimal `yo` target `0.5 + 7/24 = 0.791667` (24% of variance; weight `w_cc1 = 1.0`).
  - `Oct 2` (`-6`, lac `1/64`): algebraically locked out of `[0.4, 0.7)` whenever `Oct 0, 1 ≈ 0.5`, hence `w_cc2 = 0` in the exact filter (folded lightly into the Stage-0 LUT at `0.12`).
- **`cave_layer`** (`firstOctave = -8`, `y_scale = 8.0`): targeted near quiet phase `ya(-56) = -0.10` (`ya(-48) = +0.15`, weight `w_cl = 0.5`) to keep both lava bed and ceiling uninterrupted.
- **9-Copy Periodic Optimization**: Because `cave_cheese` beats every `256 × 256 × 331 = 21,692,416` blocks, up to 9 periodic copies of a basin fall inside `±30M`; `src/lava_verify.rs::measure_exact_all_copies` checks all in-border copies to capture the best terrain/noodle realization.
