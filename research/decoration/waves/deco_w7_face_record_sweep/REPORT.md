# Wave 7 diamond sweep in vanilla Java 1.21

**82 entirely face-connected pure diamond blocks** and **87 pure 26-connected blocks** were the strongest verified components in this sweep. The supplied 89, 112 and 76 marks held.

| Category | Supplied mark | Wave 7 | 26 / 6 within | World seed | Overworld teleport | Occupied / writing chunks |
|---|---:|---:|---:|---|---|---:|
| Pure ore, six neighbors | 89 | **82** | 82 / 82 | `7640749692488285718` | `/tp @s 25114043 -59 -13221126` | 2 / 2 |
| Pure ore, 26 neighbors | 112 | **87** | 87 / 51 | `7640769505935916438` | `/tp @s 22576328 -57 -18238993` | 2 / 2 |
| Ore + fossil, 26 neighbors | 76 | **55** | 55 / 54 | `7640463371189931382` | `/tp @s 27559727 -61 -12309588` | 2 / 2 |

Each teleport lands on a measured diamond block. Chunk counts and the teleport refer to the connectivity named in the first column. The fusion contains 54 ore-feature blocks and 1 fossil-overlay block. The centered trace recorded spine_2 in swamp at (27559726,-44,-12309593). [Fossil placements](results/fossil_placements.tsv)

| Category | Biome at teleport | Inclusive bounds (X,Y,Z) | Feature contributions |
|---|---|---|---|
| Pure ore, six neighbors | snowy_plains | (25114043,-60,-13221128) to (25114055,-54,-13221122) | buried 43, large 31, medium 8 |
| Pure ore, 26 neighbors | taiga | (22576328,-61,-18239000) to (22576343,-54,-18238993) | buried 39, large 32, medium 16 |
| Ore + fossil, 26 neighbors | swamp | (27559727,-61,-12309592) to (27559735,-54,-12309588) | fossil 1, buried 31, large 15, medium 8 |

Mojang generated 80 finalist regions using the normal Overworld, structures enabled and the cached 1.21 server. A fresh world centered on each winning component reproduced its coordinates, spawn, per-block biome, generating feature and writer. Independent union-find verified both connectivity counts. A further fresh run without the Java agent reproduced every diamond and biome in the centered scans, 824 blocks in total. The inner server jar SHA-256 was `8d47de9a76ab47186deba6c9beda6c9beda6f9345c6f73618fa5a157c57608be0505a01`. [Winning bounds and feature counts](results/winners.tsv) · [Winning blocks](results/winner_blocks.tsv) · [Centered replay](results/replay_proof.tsv) · [Agent-free comparison](results/agent_free.tsv) · [Finalists](results/finalists.tsv) · [Vanilla measurements](results/verified.tsv)

## Search coverage

The RTX 5080 screened **59,827,820,691,456 distinct compatible worlds** in **885.20 seconds** at **67.59 billion worlds/s** across disjoint intervals. It recovered **1,698,928 world/chunk realizations** in 1,698,923 world seeds. **13,465** passed the two-tight-large window, **183** passed the three-wide-large window and **15,283** passed at least one of the two-tight, three-wide or wide-close-pair tests. The counts overlap. Every emitted location satisfied the forward decoration equation at radius 1,874,998 and received a full nine-writer native score. [Shard ledger](results/scans.tsv) · [Coverage totals](results/totals.tsv) · [All realizations and scores](results/scored_realizations.tsv.gz)

| GPU mode | Compatible worlds | Seconds | Billion worlds/s | Fastest shard, B/s | Realizations |
|---|---:|---:|---:|---:|---:|
| linear | 4,398,046,511,104 | 140.79 | 31.24 | 32.41 | 36,717 |
| warp | 21,990,232,555,520 | 304.09 | 72.31 | 77.58 | 110,073 |
| fossil | 1,099,511,627,776 | 38.51 | 28.55 | 28.66 | 31,791 |
| pair | 1,099,511,627,776 | 29.73 | 36.98 | 37.36 | 528 |
| allwest | 31,240,518,369,280 | 372.07 | 83.96 | 96.16 | 1,519,819 |

`linear` admitted broadly placed western or southern large veins, then tested all three neighbors. `warp` grouped 32 compatible worlds per lane in the SplitMix input domain, shared the first multiplier products and compacted western rarity passes before advancing the placement RNG. Both paths checked the two-large, triple-large, buried and possible-fossil conditions before exact Euclid/Gauss lattice recovery. `pair` tested the first 24-bit output of all three neighboring large streams as needed. The rarity test accepted a 24-bit value below 1,864,136 without advancing xoroshiro. Only worlds with at least two rarity passes advanced to positions. Their measured gate fraction was 3.4294% (independent-roll expectation 25/729). `fossil` searched plausible adjacent fossil footprints independently of large rarity.

`allwest` spent a lattice query on every tightly placed western large origin, then classified every recovered position by its buried, fossil and additional large rolls. This ordering also captured reinforcement from medium and small ore. The hot path reached 96.16 billion complete worlds/s. All production kernels compiled for sm_120 with zero register spill loads or stores. The full-direction double-large kernel ran at the separate rate shown above. [Source](sweep_55face.cu) · [Compiler](logs/build.log) · [Variant benchmarks](logs/bench-final.tsv) · [Differential controls](logs/variant-audit.tsv) · [West-window control](logs/contact-audit.tsv)

The archived track mask uses 1 for two tight large origins, 2 for three wide, 4 for buried reinforcement, 8 for a plausible fossil with a tight large, 16 for a western origin at X ≥−3, Z ≥7 and Y −62…−54 within the tight box, 32 for the independent fossil search, 64 for two close wide origins and 128 for the exhaustive tight-west pass.

The tight box in writer-relative origin coordinates is X −5…10, Y −63…−49, Z 5…19. The wide box is X −8…13, Y −65…−45, Z 3…21. The wide-close-pair flag requires two origins inside the wide box at Chebyshev separation ≤7. The buried condition uses all four attempts and requires an origin in the wide box within four Chebyshev blocks of a tight large. Asynchronous OpenMP scoring used eight threads, the Wave 4 voxel simulator and cubiomes at each rolled fossil origin. It modeled solid substrate once and bedrock under two placement orders. The bedrock lookup matched Mojang on 12,288 signed-world, signed-coordinate samples. Cave air, aquifers, other substrate and generated feature order can change native scores. The model peaked at 87 pure faces and 92 pure 26-neighbors on solid substrate, and 82 / 87 with bedrock. The measured rates include device filtering, lattice recovery, forward checks and hit transfer. Initialization, profiling, native scoring and Java replays fall outside the productive shard timers. [Scorer](score.cpp) · [Bedrock check](logs/floor-audit.tsv) · [All filter tracks](results/tracks.tsv)

| Filter family | In-border realizations | Solid 6 / 26 maxima | Bedrock 6 / 26 maxima | Bedrock mixed maximum | Finalist regions | Verified pure 6 / 26 maxima |
|---|---:|---:|---:|---:|---:|---:|
| two tight large | 13,465 | 83 / 91 | 78 / 82 | 0 | 4 | 78 / 82 |
| three wide large | 183 | 71 / 71 | 66 / 67 | 0 | 0 | — |
| single large buried | 263,959 | 87 / 92 | 82 / 87 | 0 | 60 | 82 / 87 |
| double large buried | 2,268 | 76 / 91 | 70 / 76 | 0 | 1 | 63 / 68 |
| every tight west | 1,519,819 | 87 / 92 | 81 / 84 | 0 | 43 | 81 / 84 |
| fossil first | 31,791 | 72 / 76 | 67 / 68 | 55 | 8 | 54 / 54 |

## The 55-block body

Decoration seed `7641999375205503142` is `0x6a0dd5f154e190a6`, low nibble 6. Its large origin is (5, −57, 10). The body spans X −1…7, Y −61…−54, Z 8…12 relative to its sole writer. It contains 15 large, 8 medium and 32 buried blocks. Replaying the voxel simulator matched every block and feature in Wave 6's vanilla proof. The only other same-nibble corner with at least 50 faces in the supplied table was NW seed `7641922610196994806` with 51. All GPU time went to the 55-block target. [Base coordinates](results/core.tsv) · [Nibble peers](results/peers.tsv)

The central chunk holds 51 blocks and west (−1, 0) holds four. Eight central blocks present a face to the western chunk, with two ore-to-ore bonds crossing the boundary. South (0, +1) and southwest (−1, +1) both begin four horizontal Manhattan steps from the nearest core block. The maximum horizontal center displacement plus sphere radius for a size-12 vein is 2.375 blocks. Voxel centers lie at half-integers, so a southern origin at Z 16 reaches at most as far north as block Z 14. Both southern writers need another deposit to bridge the Z 13 gap. [All nine chunk distances and contacts](results/geometry.tsv)

| Y | Occupied local X coordinates at each Z |
|---:|---|
| -61 | Z 12 → X -1 |
| -60 | Z 8 → X 0, 1 · Z 9 → X 0, 1, 4 · Z 10 → X 1, 2 · Z 11 → X -1, 0, 1, 2 · Z 12 → X -1 |
| -59 | Z 8 → X 0, 1 · Z 9 → X 0, 1, 3, 4, 5 · Z 10 → X 1, 2, 3, 4, 5 · Z 11 → X -1, 0, 1, 2 · Z 12 → X 0 |
| -58 | Z 9 → X 4, 5, 6 · Z 10 → X 4, 5, 6 · Z 11 → X 0 |
| -57 | Z 9 → X 6, 7 · Z 10 → X 5, 6, 7 |
| -56 | Z 8 → X 4, 5 · Z 9 → X 4, 5, 6, 7 · Z 10 → X 6, 7 |
| -55 | Z 8 → X 4, 5 · Z 9 → X 4, 5 |
| -54 | Z 9 → X 5 |

## Reproduction

Run `python3 -B reproduce.py winners` here for fresh centered provenance and agent-free checks. `python3 -B reproduce.py finalists` regenerates the published manifest. `python3 -B reproduce.py scans` rebuilds and resumes the recorded GPU intervals. These commands use the sibling Mojang cache read-only and place scratch artifacts in `.build/`. [Replay driver](reproduce.py) · [Discovery blocks](results/terrain_blocks.tsv.gz) · [Baseline controls](../deco_w5_world_record_diamonds/results/archive_record_controls.tsv)
