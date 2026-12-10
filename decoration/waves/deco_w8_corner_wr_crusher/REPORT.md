# Wave 8 — Double-Multiply-Free Compensated Tiles, 4-Chunk Corner Diamonds & Nether Ancient Debris

## Summary

Wave 8 replaces Wave 6/7's single-hoisted SplitMix64 loops (`finish` / `finishMix` still executed two 64-bit `m2` multiplies per candidate) with a zero-exception `B = 6` (`64×64`) double-multiply-free compensated SplitMix64 tile (`0 m1`, `0 m2` multiplies for world/feature RNG; `0` register spills across all kernels on RTX 5080 `sm_120`), then applies it to two 4-chunk corner campaigns verified agent-free in vanilla Mojang Java 1.21:

| Campaign | Verified Result (Mojang 1.21) | World Seed | Teleport | Biome | Compute |
|---|---|---:|---|---|---|
| **Pure Diamond Ore (6-connected)** | **86 all-face** across **4 chunks** (`49+17+16+4`, `+4` over Wave 7's 82, zero bedrock loss at `Y=-51..-47`) | `7064440218043696765` | `/tp @s -5274113 -49 -20348511` | `snowy_plains` | 12.29T compatible worlds (`133s` @ `92.17 B/s`) |
| **Pure Diamond Ore (runner-up)** | **82 all-face** across **4 chunks** (`Y=-51..-47`, zero bedrock loss) | `7496778478710211213` | `/tp @s -6118501 -47 2204406` | `savanna` | 25.00T compatible worlds (`273s` @ `91.60 B/s`) |
| **Nether Ancient Debris (6-connected)** | **11 all-face** (7 independent verified worlds across 4 Nether biomes; `30` total in 3×3 chunks on `7298613332545336474`) | `7298613332545336474` | `/tp @s -12543713 16 -6764737` | `basalt_deltas` | 10.00T compatible worlds (`144s` @ `69.57 B/s`) |

## Kernel Benchmarks (RTX 5080, `sm_120`, `0` spills)

- **`corner_miner`** (`B = 6` compensated tile, audited `0` errors across `1,048,576` points): **`273.46 B/s`** (`cornerMax=1`, `20.00T` seeds in `73.1s`, **`1.90×`** Wave 6's `144.15 B/s` pure miner).
- **`corner_sweep`** (`B = 6` compensated tile on zero-bedrock 53-face NE corner template `7642017313970947277`, 3 touching neighbors `E/N/NE`): **`91.60–92.17 B/s`** sustained (`37.29T` worlds, **`1.36×`** Wave 7's `67.59 B/s` avg).
- **`debris_wr`** (`B = 6` compensated tile, exact Mojang 1.21 Nether salts `70021` / `70022` verified via `NetherProbe`): **`244.14 B/s`** template mining (55 overhanging 5-block all-face SE-corner templates in `2.25s`, champion `7388689993186533626`), **`69.57 B/s`** 4-chunk sweep.

## Verified 11-Block All-Face Ancient Debris Worlds (Vanilla Mojang Java 1.21)

| World Seed | Teleport (`/tp @s`) | Biome | 3×3 Total Debris |
|---:|---|---|---:|
| `7298613332545336474` | `-12543713 16 -6764737` | `basalt_deltas` | 30 |
| `7694936179904081450` | `1724032 15 -26569364` | `nether_wastes` | 24 |
| `7100458537469740634` | `-27272321 16 -25692929` | `nether_wastes` | 24 |
| `7010388763793003450` | `18070575 15 213358` | `nether_wastes` | 23 |
| `7478760326449129210` | `13387871 16 9252127` | `crimson_forest` | 23 |
| `7983165652868467642` | `-20909665 14 -199009` | `soul_sand_valley` | 21 |
| `6974353021912436634` | `12428239 15 -16455889` | `soul_sand_valley` | 17 |

## Build & Reproduce

```bash
make
.build/corner_miner audit
.build/corner_sweep 7642017313970947277 1 -1 0 100000000 3000000000 10 19 -53 -45 -4 7
.build/debris_wr mine 15 134217728
.build/debris_wr sweep 7388689993186533626 15 16777216 2441406250 11 13
```
