# Connected diamond ore in vanilla Minecraft Java 1.21

**Seed `62210675472` generated 73 connected diamond ore blocks across 2 chunks.** The two generating chunks contributed 43 and 30 blocks across all four diamond ore features. The largest face-connected subset contains 43 blocks. The largest component connected entirely by faces contains **60 blocks** in seed `101947289584`.

**Seed `31345457360` generated a 57-block ore–fossil fusion.** The fossil wrote 17 of those blocks. A separate world, `242704919840`, has 60 connected ore blocks placed by all four generating chunks surrounding one corner. These are maxima among 189 generated candidate regions in this search. [Verified regions](results/verified_worlds.tsv) · [Per-block provenance](results/winner_blocks.tsv)

## Worlds to visit

Run the teleport in the Overworld. It identifies the real ore block nearest to shared spawn in the component. Coordinates break distance ties. “26” includes face, edge and corner contact. “6 within” is the largest face-connected subset of that same component. Occupied chunks contain measured blocks. Writers are distinct chunks whose placed features generated those blocks. The four primary categories require one occupied and one writing chunk for singles, and at least two of each for multis.

| Find | World seed | Teleport | 26 | 6 within | Occupied / writers | Ore + fossil | Spawn distance |
|---|---:|---|---:|---:|---:|---:|---:|
| Pure ore, one chunk | `363878096` | `/tp @s 13072051 -24 -8768177` | 49 | 22 | 1 / 1 | 49 + 0 | 15,740,233.18 |
| Pure ore, multiple chunks | `62210675472` | `/tp @s 11209050 -56 -8161030` | 73 | 43 | 2 / 2 | 73 + 0 | 13,865,323.81 |
| Ore + fossil, one chunk | `336175904` | `/tp @s 15888404 -50 -3246630` | 41 | 13 | 1 / 1 | 38 + 3 | 16,216,719.40 |
| Ore + fossil, multiple chunks | `31345457360` | `/tp @s -9893537 -51 -25458324` | 57 | 12 | 2 / 2 | 40 + 17 | 27,313,153.15 |
| Four generating chunks at one corner | `242704919840` | `/tp @s -8830033 -49 7256841` | 60 | 30 | 4 / 4 | 60 + 0 | 11,429,401.74 |
| Largest face-connected component | `101947289584` | `/tp @s 15922753 -44 17262586` | 60 | 60 | 2 / 2 | 60 + 0 | 23,484,727.47 |
| Within 128 horizontal blocks of spawn | `-153600237813519488` | `/tp @s 12 -53 10` | 47 | 31 | 4 / 3 | 47 + 0 | 15.62 |
| Within 2 horizontal blocks of spawn | `151373783800180560` | `/tp @s 1 -52 1` | 46 | 22 | 2 / 1 | 46 + 0 | 1.41 |
| Non-origin R8 lattice hit within 128 blocks | `42573040` | `/tp @s -53 -49 -91` | 38 | 16 | 1 / 1 | 38 + 0 | 105.31 |

Distances are horizontal Euclidean block distances. The TSV gives the exact squared distance, shared spawn, independent six-neighbor anchor and both bounding boxes. The spawn searches use the measured shared spawn of the loaded world. [Winner measurements](results/winners.tsv)

| Primary category | Inclusive XYZ minimum | Inclusive XYZ maximum | Anchor biome | Exact squared spawn distance |
|---|---|---|---|---:|
| Pure ore, one chunk | 13072051,-28,-8768181 | 13072061,-23,-8768177 | forest | 247,754,940,711,338 |
| Pure ore, multiple chunks | 11209050,-59,-8161035 | 11209060,-53,-8161027 | beach | 192,247,204,271,432 |
| Ore + fossil, one chunk | 15888404,-54,-3246631 | 15888409,-49,-3246626 | badlands | 262,981,988,024,116 |
| Ore + fossil, multiple chunks | -9893544,-55,-25458333 | -9893533,-50,-25458324 | desert | 746,008,335,259,345 |

Mojang placed the single-chunk winner’s spine-4 fossil in desert at (15888411, −49, −3246627). The nearest ore block in the resulting cluster lies across the biome boundary in badlands. The multi-chunk winner contains a desert skull-2 fossil. [Observed fossil placement origins and templates](results/fossil_placements.tsv)

## Largest independently ranked face-connected veins

Each row qualifies using its own face-connected blocks, feature provenance and chunk footprint. The pure four-feature rows require a contribution from every ore feature within the face-connected component itself. The mixed rows require at least one fossil block and one ore-feature block.

| Category under face adjacency | Face-connected | Containing 26-connected component | World seed | Teleport | Occupied / writers |
|---|---:|---:|---:|---|---:|
| Pure, all four features, single | 48 | 48 | `1882496` | `/tp @s 13671393 -49 -1224967` | 1 / 1 |
| Pure, all four features, multi | 56 | 56 | `21110188672` | `/tp @s -6281901 -45 8914476` | 2 / 2 |
| Mixed, single | 35 | 53 | `24976789568` | `/tp @s -13324146 -56 -17451508` | 1 / 1 |
| Mixed, multi | 43 | 46 | `15548661728` | `/tp @s 13223707 -55 -9143619` | 2 / 2 |
| Pure, any feature combination, single | 48 | 48 | `1882496` | `/tp @s 13671393 -49 -1224967` | 1 / 1 |
| Pure, any feature combination, multi | 60 | 60 | `101947289584` | `/tp @s 15922753 -44 17262586` | 2 / 2 |

Each component has a complete measured coordinate list. The region census gives independent six- and 26-connected maxima for every scanned region. [Face winners](results/face_winners.tsv) · [Face block lists](results/face_winner_blocks.tsv) · [Region census](results/verified_worlds.tsv)

## Exact 1.21 mechanics

The runtime probe used Mojang’s normal Overworld biome source, feature sorter and registry codecs. All four ore placements occur in all 53 possible biomes of this preset. Each uses in-square X then Z, the height provider, then the biome filter. The feature RNG is Mojang’s `WorldgenRandom` backed by `XoroshiroRandomSource`, seeded with `D + 10000 × step + index` modulo 2⁶⁴. U(n) denotes Java’s bounded `nextInt(n)`, including rejection. [Runtime registry and configured feature JSON](results/registry.tsv) · [Registry probe](Registry.java)

| Placed feature | Step, index | Attempts or float gate | Placement Y | Configured size | Air discard |
|---|---|---|---|---:|---:|
| ore_diamond | 6, 18 | 7 | −144 + U(81) + U(81) | 4 | 0.5 |
| ore_diamond_medium | 6, 19 | 2 | −64 + U(61) | 8 | 0.5 |
| ore_diamond_large | 6, 20 | 1/9 | −144 + U(81) + U(81) | 12 | 0.7 |
| ore_diamond_buried | 6, 21 | 4 | −144 + U(81) + U(81) | 8 | 1 |
| fossil_lower | 3, 1 | 1/64 | −64 + U(57) | template | processor lists |

**Ore geometry.** An admitted placement draws a float angle times float π, then two U(3) endpoint heights relative to the origin, each reduced by 2. The horizontal endpoints lie on opposite sides of the origin at offsets (sin(angle), cos(angle)) × size/8. If the bounding footprint passes the ocean-floor height check, each of the `size` spheres consumes one Java double, consisting of 26 then 27 random bits. Sphere i is centered at float i/size along the segment. Its radius is `(1 + (1 + Mth.sin(floatπ × t)) × nextDouble() × size/16) / 2`. Vanilla removes contained spheres, visits surviving spheres in index order, tests voxel centers strictly inside each sphere in X/Y/Z loop order, and deduplicates in-bounds block positions. A matching stone or deepslate replacement tag triggers one float for fractional air discard. A roll below the discard chance requires all six neighboring blocks to be free of air. Buried ore always checks adjacency and takes no discard float. Rejected target tags consume no discard float. Attempts below the build floor can still consume geometry draws. Earlier placements share the feature RNG and affect later attempts. [Native geometry and traversal](simulator.hpp) · [Live trace observer](Trace.java)

**Lower fossils.** Desert, swamp and mangrove swamp admit the placement. Rotation U(4), template U(8) and burial U(10) follow placement X/Z/Y. The rotated template is horizontally centered on the origin. Its base is `max(−54, min(placementY, minimum footprint ocean-floor height) − 15 − U(10))`. More than four empty, water or lava bounding-box corners veto placement. Each of the bone and overlay passes draws U(1) for its palette, then processes template blocks in Y/X/Z order. Bone integrity is 0.9 and overlay integrity is 0.1, inclusive. The overlay rule converts retained coal placements to deepslate diamond ore. Spine 4 has 121 positions in each pass and measures 9 × 5 × 13 before rotation. Terrain attribution records the actual successful overlay writes. [Extracted templates](results/templates.txt) · [Native fossil replay](simulator.hpp)

## Search and verification

The RTX 5080 tested **408 billion distinct nibble-zero decoration seeds** in disjoint shards. The 24-billion broad pass retained 13,238,615 seeds with nearby features. A 320-billion follow-up concentrated on large-ore stacks and fossil overlaps. A 64-billion shard admitted deep spine-4 templates with at least 20 retained overlay rolls and a nearby ore origin. Every exported candidate received a block-level solid-substrate score. Face-connected and 26-connected rankings were computed separately on shortlisted shards. The filters prioritize promising geometry and can omit valid veins. The CUDA kernels compiled for sm_120 with zero spill loads and stores. [Search counts and timings](results/search.tsv) · [CUDA compiler output](results/ptxas.log) · [Miner](diamond_miner.cu)

For world W, the first two Java longs from its decoration RNG supply odd multipliers A and B. Chunk (x, z) uses `D = W XOR (16xA + 16zB mod 2⁶⁴)`. Thus W=D at chunk zero. The lattice finder recovers other worlds and coordinates with the same central D and the scorer computes each neighbor’s D from that world’s multipliers.

The first southeast-corner list contains 24,870 seeds with a connected component reaching within two blocks in both X and Z of local (15, 15). The focused list contains 19,947. Every list entry was scored at W=D with the east, south and southeast neighbors. Wave 2’s Gauss lattice finder tested compatible worlds against the target lists at chunk radius 1,874,998. The border runs returned **34,137,210 realizations**, including follow-up realizations of strong single-chunk seeds. The four-chunk scorer checked all three neighbors for every returned row. An R8 forward scan examined 1,069,547,520 non-origin chunk/world pairs, then recovered all 250 shortlisted seeds with the lattice kernel. All writer seeds in the winning clusters agree with the C++ reference and Mojang’s placement RNG. [Corner scores](results/corner_candidates.tsv.gz) · [Single-chunk candidates](results/single_candidates.tsv) · [R8 lattice hits](results/near_realizations.tsv) · [Verified writer decoration seeds](results/writer_seeds.tsv)

The direct shards use `D = i × 0xe3779b97f4a7c150 mod 2⁶⁴`. Their starting indices are 0, 24 billion and 344 billion. The broad GPU gate requires a large origin and checks the first small and medium origins plus all four buried attempts. The dedicated spine filter also tests ore origins when the large gate fails.

The native scorer models replaceable solid terrain, clips voxels outside the build height, and evaluates admitted and absent fossil branches. It models bone and ore blocking later replacements. Real terrain, chunk decoration order, surface heights, biome checks, bedrock, fluids, caves and other features can change acceptance and later draws. The mixed-candidate biome prefilter uses cubiomes’ MC_1_21_1 setting. The final biome and block measurements use Mojang 1.21. The 73-block winner scored 74 in solid terrain. In the pre-mining check the native replay matched 2,645 draw values and widths, 277 visited ore voxels and 285 diamond writes over 45 actual placed-feature invocations. That replay accepted the observed terrain predicates as inputs. The GPU independently matched the observed bits of every RNG draw. The archived audits cover **44,627 draws** across 702 invocations including fresh finalist worlds. [Per-world audits](results/audits.tsv) · [Complete live traces](results/oracle_traces.txt.gz)

For each candidate, Mojang’s 1.21 server created a fresh normal Overworld with default data and structures enabled. The verifier loaded nine chunks to FULL and scanned all sections for both diamond block IDs. It followed ore touching the outer boundary into additional FULL chunks until every touching component closed. A read-only observer recorded ore section writes and successful fossil overlay writes with the originating feature and chunk. The finalists regenerated in fresh regions centered on the midpoint of each winning bounding box. A separate end-to-end replay of 14 centered worlds reproduced all 19 published ranking rows. Publication requires identical block coordinates, per-block provenance and connectivity in the centered replay. [Raw generated blocks](results/terrain_blocks.tsv.gz) · [Terrain verifier](TerrainProbe.java) · [Connectivity measurement](measure.py) · [Independent union-find check](results/connectivity.log) · [Fresh-world replay log](results/verification.log)

## Reproduce

From this directory, `./verify.sh` rebuilds the tools, checks Mojang metadata, runs the pre-mining oracle and regenerates the winners. `./mine.sh` repeats the mining shards and lattice search with the archived target lists. Both use the Wave 2 Java 21/Mojang cache read-only. The original inner server jar SHA-256 is `8d47de9a76ab47186deba6c9beda6f9345c6f73618fa5a157c57608be0505a01`. GPU reproduction requires a CUDA toolkit supporting sm_120. The candidate table’s feature mask uses bits 1, 2, 4, 8 and 16 for fossil, small, medium, large and buried respectively. [Verification script](verify.sh) · [Mining script](mine.sh) · [Terrain manifest](results/terrain_manifest.tsv)

To regenerate all 189 discovery regions after compilation, run the following commands in this directory.

```sh
tail -n +2 results/terrain_manifest.tsv | cut -f2-4 | sort -u | ./game.sh TerrainProbe > .build/all-replayed.blocks
python3 measure.py .build/all-replayed.blocks
```
