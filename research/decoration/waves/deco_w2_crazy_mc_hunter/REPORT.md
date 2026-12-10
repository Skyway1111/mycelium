# Playable high amethyst geodes in Java Edition

**World seed `1634706484054640` puts a geode 10.63 horizontal blocks from vanilla 1.21 world spawn.** The player starts around the shared spawn at (0, 75, 0). The geode placement starts at (8, 29, 7), and a budding-amethyst block is at (17, 33, 12). Minecraft generated 69 budding-amethyst blocks in the sampled volume. The feature rolled four distribution points, the maximum, and skipped its optional crack. [Generated terrain and coordinates](results/terrain.tsv)

The CPU mined **11,253 distinct decoration seeds from 320 million feature seeds**. Mojang’s 1.18, 1.19, 1.20 and 1.21 release classes reproduced every recorded draw. Across five CPU searches, all **29** emitted tuples passed the separately compiled upstream forward reference and feature replay. Vanilla 1.21 chunk generation placed **26** of those geodes. The remaining three calls to `GeodeFeature.place` returned false. [Mined seeds and exact rolls](results/border_rolls.tsv) · [Four-release verification](results/vanilla.log) · [Terrain results](results/terrain.tsv)

## Worlds to visit

Use the default Java Edition 1.21 Overworld with structures enabled. The final column identifies an actual budding-amethyst block. Distance is horizontal from the shared world spawn to the feature’s placement origin.

| Search | World seed | Chunk X, Z | Decoration seed | Feature seed | Score Y | Spawn distance | Budding block X, Y, Z |
|---|---:|---|---:|---:|---:|---:|---|
| Direct batch, origin | 1634706484054640 | 0, 0 | 1634706484054640 | 1634706484074642 | 29 | 10.63 | 17, 33, 12 |
| Fixed world, R=128 | 1000 | 27, 22 | 4962330120552010488 | 4962330120552030490 | 28 | 644.65 | 450, 31, 365 |
| Direct batch, R=625 | 2269046240 | 55, −171 | −4890435890539774272 | −4890435890539754270 | 30 | 2,822.35 | 885, 39, −2718 |
| Direct batch, R=625 | 630910016 | 76, −176 | −4068443980863157760 | −4068443980863137758 | 30 | 3,076.63 | 1228, 35, −2811 |
| Direct batch, world border | 288 | 1873051, −13453 | 6953972478037818048 | 6953972478037838050 | 30 | 29,969,592.07 | 29968828, 39, −215238 |

In world `1000`, the tight scan also found two successful geodes at chunks (56, 123) and (60, 126). Their placement origins are 73.24 blocks apart horizontally. [All tight-box tuples](results/tight_box_worlds.tsv) · [All blind near-origin tuples](results/near_worlds.tsv) · [All world-border tuples](results/border_worlds.tsv)

## What the miner scores

The default placed feature is `minecraft:amethyst_geode`. The normal Overworld uses decoration step **2** (`LOCAL_MODIFICATIONS`) and global feature index **2**. The two iceberg features precede it. The index is assigned over the biome source’s ordered features for the whole step. A plains biome JSON listing just one local feature can still use global index 2. Both CLI parameters are configurable for alternate registries. Default datapack and RNG checks cover the four named major releases. Physical block and spawn checks cover 1.21. [1.18 runtime registry](results/registry18.log) · [1.19 runtime registry](results/registry19.log) · [1.21 placement](https://raw.githubusercontent.com/misode/mcmeta/1.21-data/data/minecraft/worldgen/placed_feature/amethyst_geode.json) · [1.21 configuration](https://raw.githubusercontent.com/misode/mcmeta/1.21-data/data/minecraft/worldgen/configured_feature/amethyst_geode.json)

For vanilla step and index values, `F = D + index + 10000 × step` and `D = F − index − 10000 × step`, modulo 2⁶⁴. The miner reseeds xoroshiro128++ at F. The implementation also reproduces Java’s 32-bit signed multiplication for unusually large custom step values. [Miner](feature_miner.cpp) · [Mojang release manifests](https://piston-meta.mojang.com/mc/game/version_manifest_v2.json)

1. The rarity gate accepts `nextFloat() < 1.0f / 24`. In-square placement then draws X and Z using two `nextInt(16)` calls. Uniform height draws `−58 + nextInt(89)`, giving −58 through 30 inclusive. The miner keeps Y=28, 29 or 30.
2. After biome admission, the feature samples `3 + nextInt(2)` distribution points. The miner requires four. It consumes the crack-size double and keeps the no-crack roll, `(double)nextFloat() >= 0.95`. The intervening noise initializer uses a separate world-seeded RNG.
3. The score is the placement Y under those requirements. Every row records X/Z offsets, Y, point count, both 24-bit float numerators, and the 53-bit crack-size numerator. The idealized joint rate is about one in 28,480 feature seeds. This run observed one in 28,437.
4. Terrain can reject an attempt when too many sampled centers are air or invalid blocks. The offline probe loads vanilla’s normal preset and drives its own chunk generator. A Java instrumentation hook reads the actual feature origin and boolean return. The probe counts final amethyst, budding amethyst and calcite in a 21³ box centered at placement origin + (5, 5, 5). Counts describe that volume and include any overlapping generation. The no-crack score describes the feature’s crack decision. [Terrain probe](TerrainProbe.java) · [Return-value observer](PlacementTrace.java)

### Two bounded RNG paths

Direct `XoroshiroRandomSource.nextInt()` takes the **low** 32 bits of one xoroshiro128++ output. For a positive signed Java bound b, multiply that unsigned word by b in 64 bits. If the low product word is below b, retry while it is below `2³² mod b`. Return the high product word. For example, a bound dividing 2³² has threshold zero.

Vanilla feature decoration wraps that source in `WorldgenRandom`. Its `next(k)` takes the **high** k bits of a fresh xoroshiro output. Java-style bounded draws take 31 bits, scale power-of-two bounds by multiply-and-shift, and use modulo with signed-overflow rejection for other bounds. A float consumes 24 bits. A double consumes 26 then 27 bits. Decoration coefficients consume two high 32-bit draws per Java long, with a signed low addend. The native miner and Mojang agreed on 1,440 direct/wrapped bounded results per release, including bounds near 2³⁰ and 2³¹ and 125 observed wrapper retries. [Java oracle](VanillaRolls.java) · [Verification runner](verify_rolls.py) · [Unmodified forward reference](../../ref/worldtodecoration.cpp)

## CPU search

Ryzen 7 7800X3D, GCC 16.2.1, native AVX-512DQ. The blind searches used eight OpenMP threads pinned to cores. The miner traversed `F = 20002 + i × 16390740445785211216 mod 2⁶⁴`. This stride has gcd 16 with 2⁶⁴ and keeps all targets in decoration nibble zero. It covers 2⁶⁰ distinct seeds before repeating. The driver pipes accepted decoration seeds to the original Wave 1B executable as they are mined. The finder starts its search after ingesting the complete batch. [Driver](hunt.py) · [Wave 1B solver](../deco_w1_free_chunk_lattice/lattice_finder.cpp)

| Run | Compatible pairs | First lattice hit | Finder time | Lattice tuples | Placed in game |
|---|---:|---:|---:|---:|---:|
| World border, 128 compatible worlds | 1,440,384 | 0.346 ms | 0.610 ms | 20 | 19 |
| R=625, 180 million compatible worlds | 2,025,540,000,000 | 9.162 s | 42.566 s | 4 | 3 |
| R=128, 400 million further compatible worlds | 4,501,200,000,000 | — | 94.789 s | 0 | 0 |
| R=128, world 1000, recovered from four box-mined targets | 4 | 0.049 ms | 0.051 ms | 4 | 3 |
| R=0, first eligible D in the original batch | 0 | 0.0035 ms | 0.0035 ms | 1 | 1 |

Direct feature mining took **0.182 s**, or **1.76 billion feature seeds/s**. Mining, piping, saving all rolls, border search and independent replay of every border tuple together took **0.253 s**. The R=625 scan sustained **47.59 billion compatible pairs/s**. Timings exclude subsequent Java terrain generation. [Border timing](results/border.log) · [R=625 timing](results/near.log) · [Blind R=128 timing](results/tight.log)

For a small radius with a freely chosen world, the driver can invert the loop. In world 1000 it computed the feature seed at each of the 66,048 non-origin chunks in the ±128 box, scored each seed, then passed the four matching decoration seeds back to the exact lattice finder with a one-world shard. Two CPU threads scored the box in **0.247 ms**. The complete round trip took **11.78 ms**. At radius zero every mined D has an immediate candidate world equal to D, because both coordinate terms vanish. The measured 25.8 ms origin run used the original 11,253-target batch. [Box timing](results/tight_box.log) · [Origin timing](results/origin.log)

## RTX 5080 implementation

The new CUDA binary preserves Wave 1B’s CLI. A 32-column × 256-row matrix covers 8,192 upper-world values for one nibble. Each SplitMix input is split at bit 9 after applying the silver XOR. The kernel precomputes each low-fragment first multiplication once for all 256 rows. The second mix has 257 row products for the carry out of the low fragment and two column products for a crossing of bit 30 in the golden-offset input. Unsigned wrap handles the 64-bit seam. Ragged shards index their aligned containing matrices. [CUDA source](lattice_finder_v2.cu) · [Wave 1C derivation](../deco_w1_gpu_crusher/REPORT.md)

For a compatible world, Euclid reduces the first coordinate to at most 2³⁰. Each quotient from a float estimate is checked by exact integer subtraction. An out-of-range remainder triggers 64-bit division. One integer Gauss shear chosen by a double projection shortens the partner vector. Any integer shear preserves the lattice, and the shorter L¹ vector becomes the row key. During Euclid the determinant has magnitude N=2⁶⁰ and the z components alternate signs. At the stopping step the previous x is greater than 2³⁰, so the new |z| is at most 2³⁰. The initial q≤2³⁰ case has z=−1. Thus the short vector's L¹ norm is at most 2³¹ before the swap. The row bound is below N/2 even at the world border.

For either basis vector v, every point inside the box obeys `|det(v,p)| ≤ R ‖v‖₁`. Centering its residue modulo N yields a lower bound on the absolute determinant. Either failed bound rejects the pair exactly. The column test saturates at N/2. A warp shares one world’s two keys, and eight warps reuse a 256-target shared-memory tile. Only dual-bound survivors reach exact Wave 1B Gauss enumeration and forward verification on the host. A bounded launch can produce at most 2³⁰ candidate records. If the result buffer fills, the host replays the entire tile.

| sm_120 kernel | Registers/thread | Static shared bytes/block | Stack / spill stores / spill loads |
|---|---:|---:|---|
| SplitMix fragments | 22 | 0 | 0 / 0 / 0 |
| Coefficients and basis | 36 | 0 | 0 / 0 / 0 |
| Batched target screen | 40 | 2,048 | 0 / 0 / 0 |

CUDA 13.5.37 compiled with `-arch=sm_120 -Werror all-warnings -Xcompiler=-Werror --ptxas-options=-v`. The correctness smoke used **0.753 s cumulative GPU-process wall time**, including five process startups and input parsing. At radii 64, 128, 625 and 1,875,000, the GPU reproduced the complete CPU match sets, including all **101 planted tuples**. Every result passed the unmodified reference. Cases included a SplitMix wrap, a ragged matrix boundary, the last legal 60-bit world shard, and a million-target input. Sustained device throughput and speedup await Wave 3. [Compiler output](results/ptxas.log) · [Smoke results](results/gpu_smoke.log) · [Smoke runner](verify_gpu.py)

## Reproduction

From this directory, with GCC, CUDA 13.5 for SM120, and a JDK 21 or newer. The optional Java verification downloads Mojang’s server bundles and official mappings by digest, remaps names locally and loads the bundled libraries. Fresh terrain worlds live under the ignored build directory and are removed after probing.

```sh
make -j3 cpu cuda
export OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores
python3 hunt.py border 1875000 0 128
python3 hunt.py near 625 0 180000000 --rolls results/border_rolls.tsv
python3 hunt.py tight 128 180000000 400000000 --rolls results/border_rolls.tsv --first
OMP_NUM_THREADS=2 python3 hunt.py tight_box 128 0 1 --box 1000
python3 hunt.py origin 0 0 1152921504606846976 --rolls results/border_rolls.tsv --first
python3 verify_rolls.py
python3 verify_terrain.py
python3 verify_gpu.py
```

For post-Wave-2A timing, extract column one and use identical bounded shards in the original and v2 CUDA binaries. Both report verified hits and compatible pairs/s on stderr. For example, this v2 command uses the mined batch at R=625. Replace the radius with 64 or 128 for the other near-spawn workloads.

```sh
awk 'NR > 1 {print $1}' results/border_rolls.tsv > .build/targets.txt
.build/lattice_finder_v2 find @.build/targets.txt 625 180000000 65536 --non-origin --summary
```
