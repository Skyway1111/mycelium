# Mycelium Research Index

All mathematical proofs, wave-by-wave cryptanalysis archives, analytical noise theory, and standalone CUDA solvers, decomposed by topic.

> For Minecraft terminology and formulas referenced below, see [docs/GLOSSARY.md](../docs/GLOSSARY.md).  
> For the production Rust/OpenCL engine architecture, see [docs/ARCHITECTURE.md](../docs/ARCHITECTURE.md).

## Topics

| Topic | Directory | Scope & Headline Results |
|---|---|---|
| **Climate / Biome Seed Reconstruction** | [seed-reconstruction/](seed-reconstruction/) | End-to-end 4-stage pipeline recovering the exact 64-bit Minecraft 1.21 world seed from observed Continentalness / biome maps: blind VP-PCG `(xo, zo)` phase fitting → exact padded circular-interval GF(2) fork lifting → RTX 5080 Gray-code + SMEM permutation/Pearson verifier → double `xoro2_gpu` + SplitMix64 unmix. |
| **Analytical Biome, ULB & Lava CRT** | [biome-crt/](biome-crt/) | The mathematical engine behind `src/`: `yo`-phase `q`-score & correlated multi-octave 8 KiB Stage-0 LUTs, `337/331` Mod-331 CRT (`6⁻¹ ≡ 276 mod 331`), Bernstein Perlin bounds & 4×4 tile certificates, ULB 12-stage MitM + 40-record anatomy, and Underground Lava Sea `Y=-56` phase geometry. |
| **`xSetSeed` Linear-Observation Reversal (Bounty 2)** | [xsetseed/](xsetseed/) | 24-wave theoretical & GPU campaign reversing $M'_L F(u) \oplus M'_H F(u+G) = t$. Theory: $O^*(2^{113n/128})$ universal, sub-$2^{113n/128}$ for $1-o(1)$ growing strides, Waves 4–24 barriers. Production RTX 5080 CUDA solver (`S7735`): **9.490 T/s** (**22.50 days** worst-case, **20.41×** baseline) + adaptive `--solve`. |
| **`Xoroshiro128++` 2-`nextLong` & 4-Truncated Reversal** | [xoroshiro/](xoroshiro/) | Complete synthesis of `Xoroshiro128++` inversion: CPU adaptive affine tree (`2^30.840` nodes, `156.14 s` static `2^35.885`), **0.2736 s mean** RTX 5080 GPU solver (`xoro2_gpu`, **386×** vs stock `from2nextlongs.cu`), `atomicInc(counter, 7)` bug discovery, and 4-truncated `(a, b)` reduction (`65 → 58` bits static, `2^48.67` adaptive). |
| **`decorationSeed` (Bounty 1) & Ore/Feature WR Hunting** | [decoration/](decoration/) | Waves 1–8 campaign: Bounty 1 sub-`2^59` carry joins (`2^57.808` general `(5,7)`) + **359.78 G/s** RTX 5080 solver; exact 2D Gauss lattice reduction; Mojang 1.21 verified records including **86 all-face 4-chunk diamond vein**, **76 ore+fossil**, **59 blocks 12.04b from spawn**, **55 all-face single-writer**, **11 all-face Ancient Debris**, **quad spawner** (`6.265b` spread), and **9-block cactus**. |
