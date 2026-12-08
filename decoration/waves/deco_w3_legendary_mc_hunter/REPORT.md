# Legendary worlds in Minecraft Java Edition 1.21

**Seed `513802224` has four working-distance monster-room spawners in one chunk. Seed `7718640272` has a nine-block natural cactus. Seed `-3434411227861452784` has a fossil with 30 deepslate diamond ore blocks just 13.89 horizontal blocks from spawn.** Fresh Java Edition 1.21 Overworlds generated all three with the normal preset, default datapack and structures enabled. The CPU search also found a seven-block cactus 9.85 blocks from spawn and a non-origin triple dungeon 91.81 blocks from spawn. [Generated blocks, spawner mobs and coordinates](results/terrain.tsv)

## Worlds to visit

Coordinates identify the base of a contiguous cactus, one actual spawner, or one piece of deepslate diamond ore written by the fossil. Distance is horizontal from the shared world spawn to that block. R64 and R625 bound each chunk coordinate relative to chunk zero. The border search used R=1,874,998. The terrain table records the observed spawn, placement biome, every measured ore or spawner coordinate, all spawner-pair distances and an activation point. [Full measurements](results/terrain.tsv)

| Feature | Search | World seed | Chunk X, Z | Block X, Y, Z | Measured trophy | Blocks from spawn |
|---|---|---:|---|---|---|---:|
| Cactus | Origin | 204891957637896736 | 0, 0 | 4, 71, 9 | 7 high | 9.85 |
| Cactus | R64 | 43888 | 13, −12 | 214, 70, −188 | 6 high | 340.90 |
| Cactus | R625 | 32 | −167, 213 | −2656, 63, 3416 | 6 high | 4,384.15 |
| Cactus | Border | 7718640272 | 1360566, −68697 | 21769059, 88, −1099144 | **9 high** | 21,796,789.84 |
| Dungeon | Origin | −4484194629396738384 | 0, 0 | 7, −9, 10 | 2 spider, 1 skeleton | 42.20 |
| Dungeon | R64 | 1435152 | 4, −4 | 77, −15, −50 | 1 skeleton, 2 zombie | 91.81 |
| Dungeon | R625 | 3520 | 26, 390 | 425, −36, 6245 | 1 zombie, 1 skeleton, 1 spider | 6,259.44 |
| Dungeon | Border | 513802224 | −627581, 323904 | −10041282, −27, 5182474 | **2 spider, 1 skeleton, 1 zombie** | 11,299,680.04 |
| Dungeon | Border | 276875024 | −523402, 926507 | −8374421, −2, 14824113 | **2 skeleton, 2 zombie** | 17,026,024.82 |
| Fossil | Origin | −3434411227861452784 | 0, 0 | 7, −54, 12 | **30 diamond ore, 78 bone blocks** | 13.89 |
| Fossil | R64 | 40464 | 43, 15 | 694, −49, 250 | 27 ore, 82 bone blocks | 717.57 |
| Fossil | R625 | 0 | −1, −180 | −14, −52, −2871 | 24 ore, 87 bone blocks | 2,871.06 |
| Fossil | Border | 1998864 | 719251, 1177203 | 11508015, −45, 18835244 | **30 ore, 82 bone blocks** | 22,072,626.16 |

In `513802224`, the four spawners are at (−10041282, −27, 5182474), (−10041285, −27, 5182470), (−10041290, −27, 5182474) and (−10041293, −27, 5182468), in that order. The six pair distances are 5.0000, 8.0000, 12.5300, 6.4031, 8.2462 and 6.7082 blocks. A player at **(−10041287.0, −26.5, 5182471.5)** is within 6.265 blocks of all four spawner centers. For the R64 triple, use **(71.5, −14.5, −51.5)**. The farthest of those three is 6.325 blocks away. These points describe activation range. Mob spawning also depends on the surrounding space and light. [Block entities and activation geometry](results/terrain.tsv)

## Targets for the RTX 5080

**124,654 distinct signed decimal decoration seeds**, all with low nibble zero. Each target file contains one seed per line. The six R64/R625 box hits are included in the counts below. Timings are observed OpenMP wall rates for the direct mining shards on the shared Ryzen 7 7800X3D. Java terrain generation and lattice search are separate operations.

| Feature and threshold | Targets | CPU feature seeds/s | Files |
|---|---:|---:|---|
| Desert cactus, at least 6 blocks on a sand terrace or flat sand | 19,134 | 17.35 million | [Targets](results/cactus_targets.txt) · [Rolls](results/cactus_rolls.tsv) |
| Desert cactus, three same-column placements totaling 7–9 blocks on an admitted branch | 65,167 | 43.35–48.96 million | [Targets](results/cactuswild_targets.txt) · [Rolls](results/cactuswild_rolls.tsv) |
| Deep monster rooms, at least 3 distinct spawners in a room with one initial doorway | 20,479 | 23.96 million | [Targets](results/dungeon_targets.txt) · [Rolls](results/dungeon_rolls.tsv) |
| Spine-4 fossil, at least 22 diamond overlay rolls | 19,874 | 1.159 billion | [Targets](results/fossil_targets.txt) · [Rolls](results/fossil_rolls.tsv) |

The stronger cactus file includes **309 nine-block branches**. The dungeon file includes **15 four-spawner layouts**. The first cactus file and stronger cactus file cover disjoint seed shards. R64 GPU input is ready. This track used CPU and Java only. [Cactus timing](results/cactus.log) · [Three-placement timing](results/cactuswild.log) · [Dungeon timing](results/dungeon.log) · [Fossil timing](results/fossil.log)

## What the game actually rolled

The normal Overworld's runtime feature sorter gave `patch_cactus_desert` **(step 9, index 74)**, `patch_cactus_decorated` **(9, 75)**, `monster_room` **(3, 2)**, `monster_room_deep` **(3, 3)** and `fossil_lower` **(3, 1)**. The registry export includes the placed and configured feature JSON and complete admitting biome sets. Each final terrain run independently checked the selected index on the loaded server. Feature seeds use `D + 10000 * step + index` modulo 2⁶⁴. [Runtime registry export](results/registry.tsv) · [Registry probe](Registry.java)

**Cactus.** The desert gate is `nextFloat() < 1f/6`; badlands use `1f/13`. The miner targets desert. Two `nextInt(16)` draws give X and Z. The motion-blocking heightmap and biome choose the patch origin. Each of ten tries consumes six draws in order, X = U8−U8, Y = U4−U4, Z = U8−U8, where Ub means `nextInt(b)`. Air and cactus survival must pass before the height provider draws `1 + nextInt(1 + nextInt(3))`. The block column can truncate on an obstruction. The terrace miner tracks raised columns and their neighbors. The stronger miner enumerates possible intervening predicate outcomes and keeps a specific three-placement branch. Its finite lookahead omits the rare candidates that could require an extra bounded-3 rejection. [Native miner](legendary_miner.cpp) · [Mojang provider replay](Oracle.java)

The winning D is `-2795208675276700320`. Tries 2, 5 and 9 landed at horizontal patch offset (−1, −4), with base Y offsets −3, 0 and +3. All three heights rolled 3. Vanilla produced cactus from Y=88 through Y=96 inclusive. **Nine is the maximum contribution of an isolated patch to a column starting on bare ground** because the lowest possible attempt starts at −3 and the highest possible last block is +3+2. A 12–18 block cactus requires contributions beyond that single patch. The measured maximum here was nine. The terrain probe walks to both ends of the final contiguous column, including any neighboring patch contribution. [Complete roll](results/cactuswild_rolls.tsv) · [Terrain probe](TerrainProbe.java)

**Dungeons.** Normal rooms make ten attempts in Y=0…319. Deep rooms make four in Y=−58…−1. Each draws X, Z and uniform Y. An admitted room draws two independent radii, each `2 + nextInt(2)`. The floor and roof must be solid, with one to five two-high wall openings. Success consumes floor-texture draws, chest-position draws, a Java long per placed loot chest and the spawner mob selection. This advances the same RNG used for the next attempt. The miner seeds the first room with a two-high east doorway in otherwise solid rock and allows later rooms to open into the earlier excavations. It tracks protected chests and spawners. Mojang's actual `MonsterRoomFeature.place` replayed the whole modeled chamber for every exported dungeon target. In real terrain the first room can fail, and different doors, floor support and chest placements can redirect later attempts. [Room oracle](Oracle.java) · [Mojang noise and carver screening](Screen.java) · [Carver mask extraction](CarverScreen.java)

**Fossils.** The placed feature is `fossil_lower` and its configured feature is `fossil_diamonds`. A 1/64 float gate precedes two square draws, `−64 + nextInt(57)`, rotation, template index, then `nextInt(10)` for burial. The miner selects template 3, `spine_4`, measuring 9×5×13 before rotation. Its two palettes each have 121 block entries. Each palette selection consumes `nextInt(1)`. The bone pass tests 121 floats against 0.9f and the coal overlay tests 121 against 0.1f. The vanilla rule processor converts surviving overlay coal to deepslate diamond ore. Excess empty corners can veto the fossil. The probe recorded successful writes within that fossil and checked their final block states, which excludes ore from nearby veins. [NBT template census](results/templates.tsv) · [In-game write observer](Trace.java)

## Verification and reproduction

The Java oracle compared each high-bit draw of Mojang's `WorldgenRandom(new XoroshiroRandomSource(...))` against the native 64-bit stream. **16,250,133 draws matched across all 124,654 target rows.** A separate fresh-world replay compared **all 2,634 actual draws** from the 13 selected placed-feature invocations. The observer scopes draws to `PlacedFeature.placeWithBiomeCheck` because a structure can reuse a decoration step and index. Each reported seed/chunk also passed Mojang's `setDecorationSeed`, the independently compiled Wave 1B forward reference and exact CPU lattice recovery. In the origin mangrove world, two runs observed spawn Y=76 and Y=85 at the same X/Z. The fossil, its block counts and horizontal spawn distance agreed. [Target audit](results/oracle.log) · [Actual draw streams](results/live_draws.tsv) · [Fresh-world audit](results/verification.log)

The direct shards use `D = i × 16390740445785211216 mod 2⁶⁴`. At chunk zero, W=D. The blind border search feeds selected D values to the Wave 1B CPU finder. For example, 47 conditional nine-high seeds from the first strong-cactus shard across 1.5 billion compatible worlds yielded 858,280 border tuples before biome and terrain screening. Small-radius searches instead enumerated chunks in fixed worlds, scored D, then recovered the selected tuples with the exact finder. The 60,000-world R64 dungeon run scored 998.4 million non-origin chunks. [47-seed shortlist](results/nine_shortlist.txt) · [Border timing](results/cactus9_border.log) · [R64 dungeon timing](results/dungeon_r64.log) · [Box driver](box.py)

From this directory, use a C++20 compiler with OpenMP and JDK 21. The game wrapper reads the Wave 2 cache, or bootstraps Mojang's pinned release and mappings into this wave's ignored build directory.

```sh
make -j3
./game.sh compile
./mine.sh
./audit.sh
./verify_terrain.sh
```

The earlier wave's CUDA binary accepts each list directly. For the post-Wave-3A run, the following command selects a 65,536-world shard. Change the list for the other features.

```sh
../deco_w2_crazy_mc_hunter/.build/lattice_finder_v2 find @results/cactuswild_targets.txt 64 0 65536 --non-origin
```

In each roll TSV, X/Y/Z are the cactus base relative to chunk X/Z and patch Y, the first deep-room center, or the fossil's placement origin. Cactus detail starts with the 24-bit gate numerator and patch X/Z, followed by ten (dx,dy,dz,applied-height) tuples. A zero height denotes a rejected branch. Path 0 is flat sand, 1–12 select terraces, and 1000 plus a bitmask encodes an enumerated acceptance branch. Dungeon detail gives (x,y,z,radiusX,radiusZ,mobRoll) for each of four attempts, with −1 for rejection and mob rolls 0/1/2/3 for skeleton/zombie/zombie/spider. Fossil detail gives the gate numerator, rotation, template, burial draw and retained bone rolls before overlay. Direct rows record W=D at chunk zero as a candidate. Measured blocks and confirmed playable worlds are in the terrain table. [All verified world records](results/terrain.tsv)
