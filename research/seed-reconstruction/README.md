# Climate / Biome Noise Seed Reconstruction

End-to-end attack recovering the **exact 64-bit Minecraft 1.21 world seed** from an observed `1024×1024`-quart (`4096×4096`-block) Overworld Continentalness field `C(x, z)` or surface biome map (`y = 64`).

## Core Insight

In Minecraft 1.18+, all 9 octaves (`octave_-9 .. octave_-1`) of Continentalness `octA` (and independently `octB`) are forked from a single 128-bit `Xoroshiro128++` state `forkA` (or `forkB`) via fixed MD5 salts `HASH_OCT[-12..0]`. For every octave, the first three `nextLong()` outputs directly expose `(xo, yo, zo)` fractional phases:
$$\mathrm{frac}(\text{offset}) = \frac{(r \gg 11) \bmod 2^{45}}{2^{45}}, \qquad r = \operatorname{rotl}_{64}(l + h, 17) + l.$$
Because `Xoroshiro128++`'s state transition is purely $\mathbb{F}_2$-linear, recovering the top `W` bits of `(xo, zo)` (and optionally `yo`) across multiple octaves leaks linear bit equations on `forkA` (with bounded 3-addend arithmetic carries), collapsing the 128-bit fork state into a tiny GF(2) affine subspace that an RTX 5080 exhaustively verifies in seconds—after which two `xoro2_gpu` calls and `SplitMix64` `unmix64` recover the exact 64-bit world seed.

---

## 4-Stage Pipeline

```mermaid
flowchart LR
    OBS["Observed 4096×4096 Map (C or Biomes)"]
    S1["Stage 1: Blind VP-PCG Phase Fit (blind_xz_gpu.cu)"]
    S2["Stage 2: Circular-Interval GF(2) Lifter (lifter.cpp)"]
    S3["Stage 3: RTX 5080 Subspace + Perm Verify (verify_gpu.cu)"]
    S4["Stage 4: Double xoro2_gpu + SplitMix64 Unmix (back_half.py)"]
    SEED["Exact 64-bit World Seed"]

    OBS --> S1 --> S2 --> S3 --> S4 --> SEED
```

### Stage 0 — Ground-Truth & Feasibility Tooling
- **`dump_world.c`**: Generates `1024×1024`-quart (`[-512, 512)`) dumps (`world_biomes.bin`, `world_c.bin` shifted, `world_c0.bin` unshifted, `world_sx.bin`, `world_sz.bin`) for `MC_1_21_WD` at `y = 16` quarts and prints ground-truth `octA`/`octB` `(lac, amp, xo, yo, zo)` and biome-shift RMS.
- **`crlb_test.c`**: Extracts exact surface Continentalness bounds `[c_min, c_max]` from `csrc/mc_measure/tables/btree21wd.h`, identifies adjacent biome threshold crossings (`-1.05, -0.455, -0.19, -0.11, 0.03, 0.30`), computes analytical partials $(\partial P/\partial x_o, \partial P/\partial y_o, \partial P/\partial z_o)$ across all 18 octaves (54 parameters), and inverts the `54×54` Fisher Information Matrix (FIM) to report Cramér–Rao Lower Bound (CRLB) precision in bits (`-log2(2σ)`).
- **`biome_box_test.cpp`**: Evaluates pure biome-map box-hinge feasibility (`0.5·hinge(y, c_lo, c_hi)² + 0.5·λ‖Δy‖²`, 600 Nesterov proximal-gradient iterations on `256×256`, `λ = 0.2`) to reconstruct continuous `Ĉ` purely from discrete biome labels.

### Stage 1 — 100% Blind Multi-Octave `(xo, zo)` Acquisition (`blind_xz.cpp`, `blind_xz_gpu.cu`)
- **Zero ground truth**: Progressive coarse-to-fine Variable Projection (`step = 8 → 4 → 2 → 1`, octaves `k = 3..6` on CPU, `k = 3..8` all 9 A+B octaves on GPU).
- **Inner loop**: Solves ridge-regularized linear least squares $(A^\top A + \lambda I)p = A^\top y$ for per-vertex Perlin parameters $(g_x, g_z, c)$ via Jacobi-preconditioned Conjugate Gradient (PCG).
- **Outer loop**: Cosine-decayed Adam on `(xo, zo)` with circular wrapping and 4-quadrant screening per stage to escape antipodal saddles.
- **GPU optimizations (`blind_xz_gpu.cu`)**: Zero-atomic block-reduce adjoint (`k_adjoint_block`) for coarse octaves (`1/(lac·step) > 16`), `atomicAdd` scatter adjoint for fine octaves, and exact mod-256 periodic wrapping on octaves `7 & 8` (`4×` SNR boost on oct 8). Tracks both full-period error and `mod 0.5` error (accounting for the `smooth5''(0.5) = 0` half-cell alias).

### Stage 2 — Exact Padded Circular-Interval GF(2) Lifter (`lifter.cpp`)
- Reads octave phase specs: `oct_idx xo_hat ex yo_hat ey zo_hat ez flags` (`flags & 1` = `mirror_y` allowing `yo` or `1 − yo`; `flags & 2` = `alias_xz` allowing `+0.5` cell alias).
- Exploits the exact 3-window dependence of the top `W` bits of `frac = r[55:11]` on `l[55:56-W]`, `l[38:39-W]`, `h[38:39-W]` XORed with `HASH_OCT[oct]` (stepped linearly 0/1/2 times via `LV[0..2]` for `xo, yo, zo`).
- Lifts `(Wx, Wy, Wz)` independently LSB-to-MSB with exact 3-addend carry padding (`{base, base+1, base+2}`), supporting `Wy = 0` when `yo` is unobserved; extracts `3W − 2` linear equations per window and intersects all 3 windows via 128-bit GF(2) Gaussian elimination (`solve_gf2_asym`).
- Outputs a compact binary affine subspace (`<out.bin>`: `free_bits` nullspace basis + `n_bases` affine base forks `n_bases × 2^free_bits`).

### Stage 3 — RTX 5080 Subspace & Permutation Verifier (`verify_gpu.cu`)
- Enumerates `n_bases × 2^free_bits` candidates via Gray-code (`INNER_BITS = 8`, 256 steps/thread, zero-overflow chunks of `2^25 = 33.55M` candidates):
  - **Pass 1 (`k_filter_offsets`)**: Exact 45-bit circular interval filtering on `(xo, yo, zo)` across all `L` octaves (honoring `mirror_y` and `alias_xz`).
  - **Pass 2 (Permutation Check in SMEM, `128 × 256 B = 32 KiB`, zero divergence)**:
    - Vertex mode (`k_check_perm_vtx`): verifies fitted `(a, b, c)` vertex gradients (`vtx_check.txt`).
    - Direct correlation mode (`--corr`, `k_check_perm_corr`): **zero-fit Pearson correlation** against up to 128 raw/bandpassed terrain or biome samples (`dot > 0 && dot² > thresh² · sv²`).
- Emits surviving 128-bit Continentalness forks (`HIT <lo> <hi>`).

### Stage 4 — Fork-to-World-Seed Back Half (`back_half.py`)
- Takes `(fork_lo, fork_hi)` (passing `--b` steps back 2 `Xoroshiro128++` transitions for `forkB`).
- Invokes [`xoro2_gpu`](../xoroshiro/README.md) (`../decoration/waves/deco_w3_xoro_gpu_crusher/xoro2_gpu`) twice:
  1. Invert `(forkA_lo, forkA_hi)` → noise-factory state `(nl, nh)`.
  2. XOR `HASH_CONT = (0x83886c9d0ae3a662, 0xafa638a61b42e8ad)` → invert `(nl ⊕ H_lo, nh ⊕ H_hi)` → root state `(rl, rh)`.
- Runs closed-form SplitMix64 `unmix64(rl)`, verifies `mix64(s + GOLDEN) == rh`, and prints `world_seed = s ^ SILVER`.

---

## Fixtures (`fixtures/`)

| File | Description |
|---|---|
| `fixtures/spec_b10.txt` | Default seed `5977025423073031812`, 9 octaves (`-9..-1`), uniform half-width `2⁻¹¹` (10-bit precision), `mirror_y`. |
| `fixtures/spec_4k2s.txt` | Same seed with 4k-map 2σ CRLB half-widths (`1.98e-4` on oct `-9` [~11.3b] tapering to `3.125e-2` on oct `-1` [4b]). |
| `fixtures/fresh_b10.txt` | Second independent test seed, 9 octaves, 10-bit precision (`2⁻¹¹`). |
| `fixtures/corr_c0_oct5.txt` | 128 raw Continentalness correlation points on oct `-5` (`lac = 0.03125`, `thresh = 0.40`). |
| `fixtures/corr_biome_oct7.txt` | 128 biome-derived correlation points on oct `-7` (`lac = 0.0078125`, `thresh = 0.35`). |
| `fixtures/fresh_corr.txt` | 128 correlation points for the fresh seed on oct `-5` (`thresh = 0.45`). |
| `fixtures/vtx_check.txt` | 16 fitted vertex gradient checks on oct `-7` (`tol = 0.05`). |

---

## Build & Run

```bash
cd research/seed-reconstruction
make                           # builds CPU + CUDA tools (override CUDA_ARCH=sm_89 etc.)

# 1. Generate a 1024x1024-quart test world dump (default seed 5977025423073031812)
./dump_world

# 2. Optional feasibility checks (CRLB bits & pure biome-box reconstruction)
./crlb_test
./biome_box_test

# 3. Blind GPU phase fitting from continuous C0
./blind_xz_gpu world_c0.bin

# 4. Lift phase specs into a GF(2) affine subspace & verify on GPU
./lifter fixtures/spec_b10.txt sub.bin 15 0 15
./verify_gpu sub.bin --corr fixtures/corr_c0_oct5.txt

# 5. Invert surviving 128-bit fork to exact 64-bit Minecraft world seed
#    (requires building ../decoration/waves/deco_w3_xoro_gpu_crusher/xoro2_gpu first)
python3 back_half.py <fork_lo> <fork_hi>
```
