# Wave 6 diamond templates in Minecraft Java 1.21

**55 face-connected pure diamond blocks from one writing chunk** exceed the supplied 44-face mark. The strongest one-writer 26-neighbor component reached **59 pure blocks** against the supplied 62. Four fossil templates tied at **51** in solid substrate. Vanilla reproduced a 51-block cluster containing 19 fossil diamonds from one desert skull, plus 32 ore-feature diamonds, all inside one occupied chunk. The requested 70-block one-writer fossil target remains open.

## Vanilla worlds

| Category | 26 / 6 within | Ore + fossil | Occupied / writers | Decoration seed | World seed | Overworld teleport |
|---|---|---|---|---|---|---|
| Pure, 26-neighbor | 59 / 22 | 59 + 0 | 2 / 1 | `7641925774069561076` | `7641925774071200580` | `/tp @s -29090323 -46 -7898734` |
| Pure, face-connected | 55 / 55 | 55 + 0 | 2 / 1 | `7641999375205503142` | `7641999375228745862` | `/tp @s -14221337 -57 5693001` |
| Pure, one occupied chunk | 58 / 31 | 58 + 0 | 1 / 1 | `7642001762409882019` | `7642001762409882019` | `/tp @s 10 -49 1` |
| Pure faces, one occupied chunk | 54 / 54 | 54 + 0 | 1 / 1 | `7641990283876957066` | `7641990283876957066` | `/tp @s 5 -47 10` |
| Ore + fossil, strongest face subset | 51 / 47 | 47 + 4 | 1 / 1 | `7639724987311501684` | `7639724987334334228` | `/tp @s 26303909 -57 17261578` |
| Ore + fossil, richest peak tie | 51 / 14 | 32 + 19 | 1 / 1 | `7639741730867138663` | `7639741730931028439` | `/tp @s -24035154 -53 -3131170` |
| Multiple writers, pure | 81 / 22 | 81 + 0 | 2 / 2 | `7641925774069561076` | `2260205711155028` | `/tp @s 3912565 -49 17706125` |
| Multiple writers, ore + fossil | 70 / 34 | 61 + 9 | 2 / 2 | `7639748528413109965` | `2261710366748029` | `/tp @s 13362386 -54 -6352441` |

At chunk zero, the 59-block decoration seed produced 58 / 22 at `/tp @s 4 -52 2`. The lattice realization above preserved the full 59. The 62-block reference itself crosses a chunk boundary. A writer is the chunk whose feature placed the block. Occupied chunks contain physical blocks of the complete component. Each six-neighbor count measures the largest face-connected subset of the indicated 26-neighbor component. Teleports land on an actual diamond block. [All measured components](results/verified.tsv) · [Winning blocks and writers](results/winner_blocks.tsv.gz)

Mojang generated 135 distinct world/chunk regions with the normal Overworld and structures enabled. The independent fresh-world replay checked every winning coordinate, biome, feature, writer and face-subset membership. The inner 1.21 server jar SHA-256 is `8d47de9a76ab47186deba6c9beda6f9345c6f73618fa5a157c57608be0505a01`. [Fresh replay](results/replay_proof.tsv) · [Fossil placement biomes and templates](results/fossil_placements.tsv) · [Discovery blocks](results/terrain_blocks.tsv.gz)

## RTX 5080 search

| Miner | Distinct decoration seeds | CPU grid replays | Scan seconds | Billion seeds/s | Fastest full shard, B/s |
|---|---|---|---|---|---|
| pure | 150,633,093,005,312 | 239,564,792 | 1044.964200 | 144.151439 | 205.899691 |
| fossil | 60,473,139,527,680 | 13,422,865 | 176.951262 | 341.750258 | 368.785266 |

The disjoint sweeps covered **211,106,232,532,992** distinct decoration seeds. Each seed counts once across all four corners, the edges and the interior. Rates divide completed seed intervals by their measured wall time inside the miner, including GPU filtering and candidate transfer. Initialization, tuning runs, CPU scoring and terrain generation are outside those timers. Early pure shards paid for slower full-precision screening. [All shard intervals, times and survivor counts](results/scans.tsv) · [Compiler output and raw run logs](results/run_logs.tar.gz)

A lane tiles 32 consecutive SplitMix inputs, amortizing the first multiply on both streams across the untranslated anchor and the two translated carry cases. The first xoroshiro128++ output tests rarity before any state transition. Java's float comparison accepts 24-bit values below **1,864,136** for large ore and **262,144** for fossils. Warp prefix sums pack gate survivors. The final pure kernel compacts again after the height test. PTXAS reported zero register spill loads and stores for the production kernels. [Miner](mine.cuh) · [GPU overlap scoring](screen.cuh)

The GPU admits large origins at Y −58 through −38. The broad pure filter requires the first buried or first medium origin within six Chebyshev blocks, then weighs all four buried, both medium and up to seven small attempts. The broad fossil filter admits all eight shapes, requires a nearby large origin and at least nine overlay rolls, and ranks ore density. The focused fossil filter required 17 overlay rolls. Later small and medium attempts use approximate solid occupancy on the GPU. The CPU replays shortlisted seeds in feature order using the Wave 4 voxel simulator. These density thresholds can discard other high-scoring configurations. [CPU scorer](score.cpp) · [Ranked templates including total overlays](results/templates.tsv)

Both reference seeds survived the complete CUDA stages in focused and broad mode. The 62-block control had four buried, two medium and four small origins within six blocks. The 60-block control had four, one and four. Scalar rarity comparisons matched 4,194,304 inputs per miner, including both mixer seams. The fast spherical mask and slower baseline produced identical shortlists on 17,179,869,184 inputs per mode. [Reference controls](results/reference_filter.tsv) · [Raw audit logs](results/run_logs.tar.gz)

### Best solid-substrate scores by large-origin position

| Large origin | Pure 26 | Pure 6 | Mixed 26 |
|---|---|---|---|
| NW | 58 | 52 | 51 |
| NE | 59 | 53 | 50 |
| SW | 55 | 55 | 51 |
| SE | 56 | 51 | 51 |
| edge | 57 | 51 | 51 |
| interior | 53 | 50 | 44 |

Corner coordinates range from 0 through 6 or 9 through 15 on both axes. Edge positions meet that condition on one axis. The interior uses 7 or 8 on both axes. The largest overlay among published mixed candidates contained 24 diamonds before connectivity filtering. [Scored seeds and bounds](results/templates.tsv)

## Neighbor amplification

| Target | Decoration seed | World seeds | Billion worlds/s | Located world/chunks | Best solid model |
|---|---|---|---|---|---|
| pure | 7641925774069561076 | 1,731,274,473,472 | 31.214 | 4,017 | 92 |
| fossil | 7639748528413109965 | 1,932,399,738,880 | 32.448 | 109,519 | 75 |

The search fixed each target's low seed nibble, screened adjacent feature streams, then solved the in-border chunk coordinates by lattice reduction and checked the forward decoration equation. For fossils, cubiomes admitted the placement biome before nine-writer voxel scoring. The fossil bonus used the NW member of the four-way 51-block tie. Its neighboring terrain peaked at **70 mixed blocks**, against the supplied 76. The pure neighbor sweep reached **81**, against 112. [Neighbor miner](neighbors.cu) · [Verified results](results/winners.tsv)

## Reproduction

From this directory, `./run.sh` builds the tools, checks the two controls and runs the primary shards. `python3 -B verify.py` regenerates the published winners using the cached Mojang jar and JDK. `./replay_manifest.sh results/terrain_manifest.tsv` regenerates every discovery region. `python3 -B measure_replays.py results/terrain_manifest.tsv` ranks that replay. [Region manifest](results/terrain_manifest.tsv)
