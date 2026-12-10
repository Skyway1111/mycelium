# Connected diamond ore in vanilla Minecraft Java 1.21

The fresh search reached **93 pure 26-connected blocks**, **72 entirely face-connected blocks**, and **76 ore–fossil blocks**. The fusion contains 70 ore-feature blocks and 6 fossil-overlay blocks. Every listed result reproduced in a freshly generated normal Overworld. The supplied 112-block pure and 89-block face records held.

| Measurement | Supplied mark | Measured 26 / 6 | World seed | Overworld teleport | Occupied / writing chunks | Horizontal spawn distance |
|---|---:|---:|---:|---|---:|---:|
| Pure ore, 26-neighbor | 112 | 93 / 44 | `-4158738059519987590` | `/tp @s -23745151 -51 26403327` | 3 / 2 | 35,509,759.89 |
| Pure ore, face-connected | 89 | 73 / 72 | `-4158704748079755094` | `/tp @s 7048910 -43 -8286436` | 2 / 2 | 10,879,001.98 |
| Ore + fossil | 57 | 76 / 44 | `-4158706442923666966` | `/tp @s -23065963 -48 -10107674` | 3 / 2 | 25,183,277.75 |
| Within 16 blocks of spawn | 47 | 59 / 39 | `3385074870407468074` | `/tp @s 1 -49 12` | 3 / 3 | 12.04 |
| Within 1,024 blocks of spawn | 58 | 59 / 39 | `3385074870407468074` | `/tp @s 1 -49 12` | 3 / 3 | 12.04 |
| Within 2,048 blocks of spawn | 58 | 62 / 44 | `9184227202102490618` | `/tp @s -304 -50 1391` | 2 / 1 | 1,135.45 |
| Pure ore, one writer (solid reference) | 62 | 62 / 44 | `9184227202102490618` | `/tp @s -304 -50 1391` | 2 / 1 | 1,135.45 |
| Pure ore, one occupied chunk and one writer | — | 50 / 17 | `-2560815382365919814` | `/tp @s 0 -38 3` | 1 / 1 | 3.00 |

The winning overlay came from spine 3 in desert at (-23065971,-46,-10107674). [Observed fossil placements](results/fossil_placements.tsv)

26-connectivity permits touching faces, edges or corners. Each six-neighbor count is an independently measured face-connected subset. The face-ranked row uses the face subset’s teleport and chunk counts. Teleports identify the component block nearest shared spawn in horizontal Euclidean distance. [Exact bounds, biomes, source counts and squared distances](results/winners.tsv) · [Every winning block and writer](results/winner_blocks.tsv) · [Fossil templates and placement biomes](results/fossil_placements.tsv)

## The two reference decoration seeds

The −6891848762888992262 template has 62 connected blocks in solid substrate. Its 44-block face core lies inside a 26-connected bounding box from (0, −51, −1) to (5, −43, 8). The small feature contributes 8 blocks, medium 12, large 16 and buried 26. All four buried attempts join the cluster. The 1403213307165593138 template has 60 blocks, 22 face-connected, with bounds (0, −54, −1) to (6, −45, 4). [All feature origins and accepted writes](results/reference_placements.tsv) · [Exact modeled block coordinates](results/reference_blocks.tsv)

At chunk zero, vanilla produced 58 / 40 in the first supplied world and 60 / 22 in the second. The second occurrence is 263.94 blocks from spawn at `/tp @s 0 -48 -1`, which puts the strongest known-input control within the 1,024-block radius at 60. Both origin controls reproduced in fresh terrain. The table ranks newly discovered world seeds. A single writer can place ore across a chunk boundary. [Origin controls](results/reference_origin_worlds.tsv)

## Search coverage

- The corner sieve tested **6,001,000,000,000** distinct nibble-10 decoration seeds in 125.3 GPU seconds and retained 29,556,483 for native scoring. The largest new solid 26-component was 52 at local x = 5…9, z = 4…12. The largest new solid face component was 47. The final batch contains the supplied 62-block seed and 41 new targets close to the chunk boundaries, the largest of which had 51 blocks. A 45-block face-connected target (`-261991911752049190`) places 35 blocks centrally, six north, and four west. [Corner scores](results/corner_scores.tsv) · [Face template blocks](results/face_corner_blocks.tsv) · [Final batch](results/targets.txt)
- The radius-1,874,998 depth shards tested **151,268,748,165,120** world–target pairs across 4,123,168,604,160 compatible worlds. They recovered **1,845,047,500 exact in-border realizations**, including **50,295,481** of the original 62-block seed. The GPU exported 443,258 to native scoring. The median fully refined 42-target shard screened 100.8 billion world–target pairs per second, including lattice recovery and neighbor screening. A separate pilot contributed 164,316 more realizations. [Shard ledger](results/search.tsv) · [Track totals](results/search_totals.tsv)
- The neighbor-first search examined 35,500,000,000,000 additional compatible worlds across the reference and face targets and recovered 64,476 qualifying in-border realizations. It screened for two neighboring large origins or a large origin and a possible fossil. A separate low-16-bit lookup tested near-origin coordinates in the designated shards. Each recovered coordinate passed the full 60-bit forward equation. These conditional scans measure qualifying hits only. [Directed search](two_large.cu) · [Near-coordinate lookup](near_lut.cuh)
- The near search evaluated 32,000,000,000,000 forward world/chunk pairs in the R32 and chunk-zero shards. The origin replay also tested 29,551,638 corner candidates as world seeds at chunk zero. Shared spawn and final distances came from the loaded vanilla world. [Near miner](near_miner.cu) · [GPU origin replay](origin_batch.cu)

In the first 10,000 archived worlds, 9,766 had at least two neighboring large-diamond origins inside x,z = −3…3 and y = −54…−45 around the corner. None of the 191 unfiltered control realizations did. Mean modeled pure sizes were 73.89 and 62.17, respectively. Vanilla replay separately reproduced the two 112-block and two 89-face examples from the archive. Raw lattice depth and the archive’s placement-conditioned row count measure different populations. [Vanilla baseline controls](results/archive_record_controls.tsv) · [Window counts](results/origin_windows.tsv) · [Control scores](results/controls.tsv)

## Measurement and reproduction

The sm_120 CUDA pipeline shares the Wave 2 lattice reduction across targets, resolves coordinates on the GPU and screens west, north and northwest decoration seeds. Later shards refine marginal hits by replaying solid-substrate RNG for the later small and medium attempts. The audit matched 73,728 origin coordinates across 8,192 seeds. The classic and optimized reducers returned identical emitted rows over a 1,073,741,824-world control. Search kernels compiled with zero register spill loads and stores. [Fused kernel](fused_hunter.cu) · [Compiler output](results/build-fused.log) · [Lattice control](results/lattice_audit.log) · [Origin audit](results/origin-audit.log)

The OpenMP scorer inspected all nine potential writers, using cubiomes at the fossil placement position and the Wave 4 solid-substrate ore and fossil simulator. Across the discovery shortlist, the modeled maxima were 94 pure, 74 face-connected and 81 mixed. Native rankings include alternate feature and chunk orders. The window filters can omit strong configurations. Mojang generated the final terrain with the normal Overworld preset and structures enabled. A read-only bytecode observer identified the writer of each measured diamond block. [Native scorer](score.cpp) · [Finalist manifest](results/terrain_manifest.tsv)

Mojang generated 100 discovery regions in 100 distinct worlds. Numeric membership was checked against every one of the 2,436,444 rows in the supplied file. The fresh rankings exclude matching worlds and both supplied decoration seeds used as world seeds. Every winner regenerated at the midpoint of its bounding box. The verifier compared its complete coordinates, per-block biome, generating feature and writer chunk, and checked face membership by union-find. [Novelty audit](results/novelty.tsv) · [Discovery census](results/verified_regions.tsv) · [Centered blocks](results/centered_blocks.tsv.gz) · [Replay log](results/connectivity.log)

Run `./verify.sh` from this directory to regenerate and independently measure the published winners. It uses the Wave 2 Mojang 1.21 and JDK cache read-only. The inner server jar SHA-256 is `8d47de9a76ab47186deba6c9beda6f9345c6f73618fa5a157c57608be0505a01`. CUDA and native tools build with `make -j4`. [Independent fresh-world replay](results/independent_replay.log) · [Verifier](verify.py) · [All discovery blocks](results/terrain_blocks.tsv.gz)
