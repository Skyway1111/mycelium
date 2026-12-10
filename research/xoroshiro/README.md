# `Xoroshiro128++` State Reversal

Mathematical synthesis and RTX 5080 solver index for inverting Minecraft 1.18+ **`Xoroshiro128++`** states from consecutive full or truncated outputs.

> **Source implementations live in `research/decoration/waves/`** (kept alongside `decoration/ref/from2nextlongs.cu` to preserve shared build dependencies):
> - Wave 1D: [deco_w1_xoro_bridge](../decoration/waves/deco_w1_xoro_bridge/REPORT.md)
> - Wave 2D: [deco_w2_xoro_sub38_crusher](../decoration/waves/deco_w2_xoro_sub38_crusher/REPORT.md)
> - Wave 3A: [deco_w3_xoro_gpu_crusher](../decoration/waves/deco_w3_xoro_gpu_crusher/REPORT.md)

---

## 1. Problem Formulation

`Xoroshiro128++` maintains a 128-bit state $(l, h) \in \{0,1\}^{64} \times \{0,1\}^{64}$:
$$r_0 = \operatorname{rotl}_{64}(l + h,\, 17) + l, \qquad h_1 = h \oplus l, \qquad l_1 = \operatorname{rotl}_{64}(l, 49) \oplus h_1 \oplus (h_1 \ll 21), \qquad h'_1 = \operatorname{rotl}_{64}(h_1, 28).$$

Two core inversion problems arise across Minecraft seed-cracking:
1. **2-`nextLong` Reversal**: Given two consecutive 64-bit outputs $(r_0, r_1)$, enumerate all 128-bit initial states $(l, h)$ producing them. *(Used directly by `fork` inversion in [seed-reconstruction](../seed-reconstruction/README.md).)*
2. **4-Truncated `(a, b)` Reversal**: Given four top-32-bit outputs forming $(a, b)$ from `nextLongJ` in `setDecorationSeed`, recover $(l, h)$.

Stock baseline (`research/decoration/ref/from2nextlongs.cu`): `2^40` search (`105.581 s` mean on RTX 5080).

---

## 2. Breakthroughs & Results

### Algebraic & Tree Structure
- **Multi-chunk algebraic shortcuts (Wave 1D)**:
  - Two chunks `(x, z)` and `(2x, 2z)` invert in **6 shift-XOR rounds**.
  - Three independent parity chunks lift deterministically in **60 steps**.
  - Reordered 2-`nextLong` bit lifting immediately dropped brute-force width from `2^40` to **`2^38.53`**.
- **Adaptive Affine Tree & Compiled Straight-Line Schedule (Wave 2D)**:
  - Exploiting carry propagation and affine bit dependencies between $r_0$ and $r_1$ collapses 2-`nextLong` exhaustive search to **`2^35.885` compiled straight-line nodes** (`-4.12` bits below `2^40`, **`156.14 s` exhaustive on CPU**).
  - With dynamic branch ordering (adaptive affine tree), average visited nodes drop to **`2^30.840`** (`-9.16` bits / **~570×** below `2^40`).
  - For **4-truncated `(a, b)`**, static search drops from **`65 → 58` bits** (**`2^48.67`** adaptive).

### RTX 5080 Production GPU Solver (`xoro2_gpu`, Wave 3A)
- **Mean exhaustive 2-`nextLong` wall time**: **`0.2736 s`** across 8 fresh native pairs vs **`105.581 s`** for stock `from2nextlongs.cu` — a **`385.96×` aggregate speedup**.
- **Kernel profile**: `2^35.711` logical nodes, **0 register spills** across all 7 kernels, **1,453 `LOP3` / 2,152 SASS instructions**.
- **Upstream bug found**: Uncovered an `atomicInc(counter, 7)` wrap-around bug in stock `from2nextlongs.cu` that silently drops colliding or 8-hit batches.

---

## 3. Production Reuse

- **`research/seed-reconstruction/back_half.py`** invokes `xoro2_gpu` twice (~`0.55 s` total) to invert a recovered 128-bit Continentalness `forkA`/`forkB` back through `HASH_CONT` to the root `Xoroshiro128++` state and exact 64-bit world seed.
