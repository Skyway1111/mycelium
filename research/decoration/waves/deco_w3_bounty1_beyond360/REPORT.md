# Fixed-coordinate decoration seed reversal, Wave 3C

The single observation at **$(5,7)$ admits an every-target bound of $2^{57.808042}$ grouped search items**. A carry-aware join over 64 columns evaluates the high words of outputs 0 and 2 exactly. The same implementation and bound cover $(1,0)$. Separately, a sorted-window construction gives a uniform-compatible-target scalar time bound of $O^*(2^{0.987462n})$ at $(5,7)$. The native grouped query uses word-wide Boolean arithmetic for both xoroshiro transitions. Native scalar work below $2^{59}$ remains open. [Proof and cost model](PROOF.md) · [Integer certificate](logs/certificate.txt)

The seven-bit **all-carry CUDA candidate** compiles to **40.00 SASS instructions per candidate after the setup barrier**, or **44.84375 from kernel entry** through the empty ballot, counting both iterations of anchor preparation. It uses **40 registers, zero spills, 8,192 shared bytes and 48 resident warps per SM**. It has no exceptional-row rescan. This is a static reduction from the Wave 2 numerical loop's 51.9375. The RTX 5080 was used only for correctness. The 359.78 G/s general and 544.28 G/s single-axis throughput records still await a paired comparison. [Solver](solver_v3.cu) · [All four carry classes](four_carry.inc) · [Disassembly counts](logs/sass.csv) · [Device occupancy](logs/all-residency.txt)

## What the exponents count

| One fixed chunk | Native first group queries, worst | Native grouped items, worst | Native mean individuals surviving the first mask | Growing width, uniform compatible target |
|---|---:|---:|---:|---:|
| $(5,7)$ | 103,642,815,010,922,336 | 252,321,626,362,674,880 | $12\cdot2^{31}$ | $O^*(2^{0.987462n})$ |
| $(1,0)$ | 103,642,815,010,922,336 | 252,321,626,362,674,880 | $2^{32}$ | $O^*(2^{0.960895n})$ |
| $(1,0)$, finite stride held fixed as $n$ grows | same native instance | same | same | $O^*(2^{7n/8})$ |

The native item count charges one query per carry group and up to one individual check or exact grouped continuation. It also charges anchor and table preparation. The resulting masks identify the exact answers. Expanding them takes one output operation per seed. The native table uses **296 MiB**. A uniform target enters only the mean and growing-width columns. A guarantee below $2^{59n/64}$ for arbitrary growing odd strides remains open. [Native implementation](verify_join.cpp) · [Proof](PROOF.md)

The general asymptotic index traces six addition windows back through the binary-linear state updates. It guesses a fixed number of incoming carries at the exposed raw-product windows. The native implementation uses actual bit-plane carries. The six-bit carry transducer gives a stronger uniform bound on the number of groups at every width. On the axis, the sorted torus index can omit the low seed digit and absorb its entire effect in the error radius. This removes the folded key from its address and drops the native sorted index from 4 PiB to **16 TiB**. The native two-bit instance built its complete 16 MiB index. The six-bit 16 TiB figure and the growing general index are analytic results. [Shared sorted index](axis_index.cpp) · [Scaled and native executions](logs/axis-index.csv) · [Projected window traces](logs/windows.txt)

## What changed in the GPU kernel

For $b=7$, keep the fixed second product $C$ in the anchor. The padded correction row for $d$ is

$$
T[d,i]=K_2\{(t\ll j)\mathbin{|}((d\oplus t)\ll S)\},\qquad t=K_1i\bmod2^{b+4}.
$$

Starting the row at $t_0K_1^{-1}\bmod2^{b+4}$ makes the varying $q$ a contiguous lookup. The extra $2^b$ entries remove inner wrap branches. A second small directory maps the two stride carries and folded key to a shared descriptor. The all-carry layout gives two sets of 128 threads different 32-column slices of the same tile. The 256 threads therefore share all 512 descriptors in 8 KiB. A descriptor contains two 64-bit values, the translated $C$ and a pointer. Explicit paired 64-bit shared loads and additions avoid compiler-generated moves and partial-word reconstruction. At seven bits the correction table is 34 MiB and the all-carry directory is 512 KiB. [CUDA source](solver_v3.cu) · [All-carry layout](four_carry.inc)

For a state $(L,H_0)$ and $Z=L+H_0\pmod{2^{64}}$, dividing $\operatorname{rol}_{17}(Z)+L$ by $2^{17}$ leaves one incoming carry. Thus $P=\operatorname{lo}_{32}(L+H_0+(L\gg17))$ differs from $2^{15}(r_i\gg32)$ by $[-1,32767]$ on the 32-bit circle. Weight the projections for states 0 and 2 by 5 and 7 and include the signed Java carry. The kernel checks the resulting conservative interval before recomputing the exact forward equation. The eight-bit version includes the high $q$ digit's contribution to the target. Head and tail fragments use exact rank decoding. Overflow of the result buffer triggers subdivision. [Screen and bounded-range runner](solver_v3.cu)

| RTX 5080 reject path | Instructions / 32 candidates | Instructions / candidate | Shared loads / 32 | Global loads / 32 |
|---|---:|---:|---:|---:|
| Wave 2 numerical loop | 1,662 | 51.9375 | 16 | 0 |
| Wave 2 cap7 compensated loop | 1,853 | 57.90625 | 32 | 0 |
| Wave 3 common carry, $b=7$, after exceptional-row fork | 1,283 | 40.09375 | 32 | 96 |
| Wave 3 common carry, $b=8$, after exceptional-row fork | 1,261 | 39.40625 | 32 | 96 |
| Wave 3 all carries, $b=7$, after setup barrier | 1,280 | 40.00000 | 32 | 94 |
| Wave 3 all carries, $b=7$, from entry | **1,435** | **44.84375** | **32** | **96** |

The numerical winner spends 512 shifts, 480 Boolean instructions and 386 multiply-add-family instructions per 32 candidates. The cap7 loop removes the full mixer multiplications but still issues 392 multiply-add-family instructions, including shift/address forms. It also issues 344 additions versus 160 and twice as many 128-bit shared loads. The translated descriptor, its correction and the dependent output-2 projection remain in the hot path. Wave 3 moves those corrections into lookups. Each candidate reads two correction entries and a directory entry. Cache behavior and the dependent directory/shared/global load chain can decide the race. Static SASS cannot identify a measured stall source or predict a throughput win. [Instruction-class breakdown](logs/sass.csv) · [Full SASS](logs/solver_v3.sass) · [PTXAS](logs/solver_v3.ptxas)

The standalone $(1,0)$ GPU prototype assigns a warp to a carry group. Its 128 MiB packed table gives the two high-16-bit torus summands, with one entry per normalized signature and column. If $g=\lceil E/2^{44}\rceil$, summing the three floor bins gives a possible interval from the center bin minus $g+2$ through the center bin plus $g$. Intersection with the group's column mask precedes exact verification. The compiled join uses **48 registers, zero spills and 3,072 shared bytes**. The 544.28 G/s baseline was measured at $(17,0)$ and serves only as a throughput target for this prototype. [GPU join](join_gpu.cu) · [Join PTXAS](logs/join_gpu.ptxas) · [Join SASS](logs/join_gpu.sass)

## Verification

* **10/10 complete scaled group-join lists** matched exhaustive enumeration at $n=16,20,24,28,32$ on both coordinate pairs. At 32 bits each search covers 134,217,728 seeds. For target 3488696350 at $(5,7)$ the complete list is **602506046, 2023406814**. Four native shards added 1,048,576 comparisons against the directly included upstream generator. Another 2,048 random native groups forced and checked the dense continuation. [All lists and stage counts](logs/join.csv) · [Dense native checks](logs/dense.txt) · [Upstream forward generator](../../ref/worldtodecoration.cpp)
* The shared sorted axis index matched all **five complete scaled lists** and one **524,288-candidate native shard**. The independent window tracer passed **12,288** projected-state and Java-band checks across the six widths. [Sorted lists](logs/axis-index.csv) · [Window results](logs/windows.txt)
* **9/9 GPU correctness cases** matched complete CPU-oracle lists. Three comparisons covered $2^{28}$ compensated ordinals each, across two independent targets. Other cases exercised a ragged interval, the unsigned endpoint, the packed axis join, and a carry from the lower digit that changes the upper digit. Seed 1000 was recovered at the official coordinate and on the axis. Two invocations used **379.590 ms total wall time**, including context creation, and **71.853 ms** combined CUDA-event span. The six tested search entry points have matching machine-code hashes in the smoke and delivery binaries. [First smoke](logs/smoke.txt) · [All-carry smoke](logs/all-smoke.txt) · [Independent CPU oracle](smoke_oracle.cpp) · [Machine-code hashes](logs/smoke-code.txt)
* At $(1048576,0)$ and target **2207849204452164584** the known full-domain list is **1000, 13679534927396209640**. The new solver uses exact forward enumeration on the compatible numerical lane at this coordinate. Fresh CPU/GPU checks covered a separate $2^{18}$-candidate interval around each answer. Full-domain coverage comes from the exact lane partition and Wave 2's complete upstream sweep. Wave 3 did not spend the GPU smoke budget on another $2^{39}$-candidate sweep. [Bounded oracle](logs/smoke-oracle.txt) · [Prior full sweep](../deco_w2_gpu_tile_crusher/logs/full.csv)

## Race handoff

From this directory, build with `./build.sh` and `./build.sh join_gpu`. Both compile for `sm_120` with verbose PTXAS and dump SASS. The all-carry method number is **70**. The common-carry method number is the digit width **5, 6, 7 or 8**. At $(5,7)$ the input interval is the Wave 2 compensated ordinal convention. Other coordinates use numerical admissible prefixes. The axis join accepts a starting six-bit tile and a tile count. The following commands are for the subsequent contention-free race.

```sh
build/solver_v3 5504131388542975368 5 7 0 68719476736 70
build/solver_v3 5504131388542975368 5 7 0 68719476736 7
build/join_gpu 16186132680385132088 0 16777216
```

The solver's `ms` includes directory construction, correction construction, search kernels and any overflow subdivisions. Both executables print `setup_ms` separately. The join includes the chart upload and its two table kernels. Equal-length numerical and compensated intervals measure equal candidate counts over different seed sets. Compare bounded results on the same ordinal convention. [Audit script](audit_sass.py) · [Exact proof](PROOF.md)

CPU reproduction uses the following commands from the wave directory.

```sh
export TMPDIR="$PWD/build/tmp"
for name in verify_join dense_check axis_index smoke_oracle; do
  g++ -O3 -march=native -fwrapv -std=c++20 "$name.cpp" -o "build/$name"
done
build/verify_join 64
build/dense_check
build/axis_index
python -B certificate.py
python -B windows.py
```
