# Fixed-coordinate decoration seed reversal on RTX 5080

At **(5, 7)** the fastest numerical search checked **359.778 billion candidates/s**, or **11.512891 trillion world seeds/s**. The compensated SplitMix tile independently reached **352.227 billion candidates/s**. Both recovered seed **1000** for decoration seed **5504131388542975368**. The numerical kernel retains the two second mixer multiplications and screens with outputs 0 and 2. The compensated tile removes both full-width multiplications from each mix on its common path. [Four-way official timings](logs/headtohead.csv) · [Official summary](logs/official-summary.csv)

| Official case | Checked G/s | World T/s | Full days on one 5080 | Relative to paired native | Relative to paired Wave 1C | Local score |
|---|---:|---:|---:|---:|---:|---:|
| Native reference | 174.384 | 5.580 | 38.260 | 1.000× | 0.611× | 59.000 |
| Wave 1C | 285.572 | 9.138 | 23.364 | 1.638× | 1.000× | 58.288 |
| Wave 2 compensated, b=7 | 352.227 | 11.271 | 18.942 | 2.020× | 1.233× | 57.986 |
| Wave 2 numerical, default | **359.778** | **11.513** | **18.545** | **2.063×** | **1.260×** | **57.955** |

Against Wave 1C’s published **286.203439 G/s**, the numerical and compensated speedups are **1.25707×** and **1.23069×**. Each still enumerates 2⁵⁹ admissible prefixes at (5, 7). Full days extrapolate median kernel time. The local score is 59 − log₂(effective speedup over native on this card). The bounty specifies an RTX 4090 grid. [Scoring rules](../../ref/ReadMe.md) · [Wave 1C](../deco_w1_gpu_crusher/REPORT.md)

## Coordinate suite

Checked rates count admissible candidates. Effective world throughput also accounts for the **5 + min(v₂(x), v₂(z))** fixed bits. Every numerical row uses the solver’s default dispatch and block size. Each compensated row uses the kernel named in the compensated summary. [Final coordinate results](logs/final-coordinates.csv) · [Compensated results](logs/compensated-summary.csv)

| Chunk (x, z) | Fixed bits | Numerical G/s | Compensated G/s | Numerical world T/s | Full days | Effective × native | × Wave 1C |
|---|---:|---:|---:|---:|---:|---:|---:|
| (5, 7) | 5 | 359.778 | 352.227 | 11.513 | 18.5448 | 2.063 | 1.260 |
| (17, 0) | 5 | 544.280 | 536.517 | 17.417 | 12.2584 | 3.115 | 1.358 |
| (0, 17) | 5 | 358.172 | 351.321 | 11.462 | 18.6279 | 2.052 | 1.251 |
| (5, 256) | 5 | 378.893 | 312.302 | 12.125 | 17.6092 | 2.172 | 1.047 |
| (42, -18) | 6 | 351.782 | 331.158 | 22.514 | 9.4831 | 4.034 | 1.230 |
| (-135789, 51233) | 5 | 279.130 | 250.866 | 8.932 | 23.9029 | 1.601 | 1.071 |
| (-512, 1024) | 14 | 339.895 | 314.408 | 5,568.832 | 0.0383 | 998.207 | 1.336 |

## A high-word carry test saves one transition

Let x and z be chunk coordinates after removing their common power of two. Let f be the number of forced bits and S = (D XOR world) >> (f−1). An odd Java long is 2³²A + l, where A is the upper word of the earlier xoroshiro output and l is the signed, odd low word. For the two longs, A and B come from outputs **0 and 2**. With H = S >> 32, a true hit satisfies

    H = xA + zB + c  (mod 2^(33−f))
    c = floor((x·lA + z·lB) / 2^32)
    |c| ≤ ceil((|x|+|z|)/2).

For a state (L,Hs), let P = low32(L) + low32(Hs) + low32(L >> 17), modulo 2³². Splitting the two additions in xoroshiro128++ at bit 17 gives P − 2¹⁵A a representative in [−1, 32767]. Replacing the last term by high32(L) << 15 widens the interval to [−32768, 32767]. Summing the signed coefficient intervals and the signed-low-word carry interval therefore bounds x·PA + z·PB − 2¹⁵H. At (5,7) the carry lies within ±6. Narrower high-word moduli use the appropriate mask or an exact upper-word interval.

The fast general form evaluates P for state 0 directly. It computes P for state 2 from state 1 using t = L XOR Hs. In particular, low32(L₂ >> 17) is high32(L₁) XOR low32(t >> 17) XOR (low32(t) << 4). A numerical thread keeps the minimum unsigned interval distance over 32 rows. A warp ballot identifies lanes whose minimum passes. The warp checks all 32 rows of each such column together with the exact forward generator. This handles multiple survivors in one group. The official specialization uses literal normalized weights 5 and 7. Other small pairs use runtime weights. Single-axis kernels omit the unused output. The (5,256) dispatch uses the Wave 1C valuation-gap test on output 1 with vectorized row loads. [Filters](filters.inc) · [Dispatch and exact checks](solver.cu)

## Double-multiply-free compensated tile

At width b the raw digits P and Q lie at m=30−b and j=60−b. For a fixed folded key P XOR Q, an anchor prepares both full-width mixer products. The varying second product is the anchor plus T[d XOR t] + (T[t] << 27), with T[i] = i·M₂·2^(j−27) modulo 2⁶⁴. The last term uses only the top b+4 bits. For b=5 the first term has 28 zero low bits and 36 significant bits. A register-only implementation uses a 32×32→64 multiply-add for the low coefficient and 32-bit arithmetic for the high coefficient. The high 32 bits of M₂ still contribute. [Anchor construction](tile.inc) · [Original algebra](../deco_w1_cryptanalysis/tile.hpp)

The four-carry implementation and both lookup widths were raced for every requested b. The lookup columns use the same high-word screen and keep the untranslated anchor in registers. The common-carry column shows the fastest median in the b=3…6 scheduling trials. Shared bytes and resident warps are per 128-thread block and per SM respectively. [Bank-layout runs](logs/bank-layout.csv) · [CUDA kernel attributes](logs/resources.csv)

| b | Register G/s | One 64-bit T load G/s | 32-bit upper T load G/s | Two T loads G/s | Common-carry G/s | Shared bytes, 64-bit T | Resident warps, register / 64-bit T |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3 | 202.3 | 188.8 | 184.0 | 181.1 | 277.5 | 7,168 | 48 / 48 |
| 4 | 225.1 | 209.6 | 203.2 | 200.6 | 305.9 | 8,192 | 48 / 44 |
| 5 | 239.9 | 221.3 | 214.9 | 213.5 | 329.7 | 10,240 | 48 / 36 |
| 6 | 244.6 | 225.4 | 219.8 | 217.1 | 341.2 | 14,336 | 48 / 24 |

The 128-thread block holds four independent b=5 tiles, giving 6,144 bytes of translated anchors plus 4,096 bytes of T. At b=5, modeled 64-bit T requests took an average **2.36 and 2.44 bank wavefronts per 128-byte phase** for the two mixes. The simulator counts distinct words per bank and collapses broadcasts. The XOR bank permutation increased modeled conflicts. Hardware profiling counters were restricted. [Bank model](banks.py) · [Modeled transactions](logs/banks.csv) · [NVIDIA shared-memory guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#shared-memory-and-memory-banks)

**One translated carry class changes the result.** The six bits of G immediately below bit 30 are all ones. For b≤6 the translated P offset is therefore zero or 2ᵇ−1. In the latter case only P=0 misses the common carry. Each lane holds its untranslated anchor and loads a packed translated anchor from two shared rows. The exceptional P row receives an independent exact screen and verification, and is excluded from the common path’s hit output. For b=7 the exceptional prefix has one or two rows. Its cost is included in every timing. The common path folds the anchor-dependent top correction into setup and shares the q-dependent correction across the two mixes. At low f the high-word target bits do not touch either digit and stay constant for the tile. [CUDA implementation](sparse.inc)

The final seven-bit kernel caps allocation at 40 registers per thread and fits six 256-thread blocks per SM. Its shared anchors use 8,192 bytes. The uncapped generic seven-bit kernel used 42 registers, five blocks per SM and reached 349.890 G/s. [Occupancy tuning](logs/occupancy-cap.csv)

The original four-carry, register-only b=6 layout measured 244.6 G/s. Packing 16-byte anchors reached 262.7 G/s in tuning. The common-carry b=6 implementation reached **339.6 G/s**, and the seven-bit finalist reached **352.227 G/s** in independently counterbalanced runs. For b≤6, preparing 3·2ᵇ anchors uses 6·2ᵇ full-width multiplications. At most 2ᵇ exceptional seeds add four each before rare verification. The b=7 bound is 14·2ᵇ, against 4·2²ᵇ for direct evaluation. [Packed anchors](diagonal.inc) · [Common-carry tuning](logs/sparse.csv) · [Seven- and eight-bit tuning](logs/extended.csv)

## Blackwell measurements

One physical RTX 5080, 84 SMs, CUDA 13.5.37 and driver 620.73.04. The numerical winner uses **40 registers, zero spills, 8,192 shared bytes and 48 resident warps per SM**. Its normal reject path has **1,662 static SASS instructions for 32 candidates** (51.94 per candidate), including 16 aligned 128-bit shared loads. Wave 1C used 139 per two candidates (69.5 per candidate). Explicit final XOR-shift fusion, half-width window projections, transposed row digits, shared lookup permutations, multiplication lowering, block geometry and group rescans have recorded trials. [Winner SASS](logs/winner.sass) · [Compensated SASS](logs/sparse-cap7.sass) · [Counts and loop addresses](logs/sass-counts.csv) · [PTXAS](logs/solver.ptxas) · [Fusion](logs/high-first.csv) · [Windows](logs/windows.csv) · [Multiply scheduling](logs/mul-schedule.csv) · [Output projections](logs/partials.csv)

Every reported throughput sample scans **2³⁶ candidates**. The final official race counterbalances all four implementations in a Williams design with 12 samples per implementation. The coordinate suites rotate all six orders of native, Wave 1C and the chosen kernel over low, middle and high starts. Each nonofficial coordinate median uses six samples per implementation. Native uses the verbatim upstream kernel and its 512-thread launch geometry. CUDA-event time includes setup kernels, filtering and exact matching. The median busy-clock sample was 2,917 MHz under normal display load. At equal f, paired numerical runs cover the same worlds. At higher f, equal candidate counts cover different numbers of worlds. A compensated rank interval covers a sparse set, and its equal-count reference timing measures throughput on numerical prefixes. The independent bounded hit-set checks compare identical sets in both orders. Fresh processes on the official CLI gave median wall times of 0.5199 s native, 0.3693 s Wave 1C and 0.3267 s Wave 2. [Four-way driver](headtohead.py) · [Coordinate driver](finalbench.py) · [Compensated driver](squarebench.py) · [Wall timings](logs/wall.csv) · [Telemetry](logs/paired-telemetry.csv)

## Verification

* All 86 original numerical world intervals matched both native and Wave 1C. They include 1000, ragged shards, both bit-30 seams, the unsigned endpoints, addition wrap, axes, the origin, random signed coordinates and empty cases. Every planted target came from the upstream C++ binary built with wrapping arithmetic. [Bounded hits](logs/bounded.csv)
* 365 sparse comparisons matched independent bit-by-bit rank decoding and the original CUDA compute_ab on identical bounded sets. Both planted and empty cases are included. [Four-carry and packed tiles](logs/bounded-tiles.csv) · [Common-carry tiles](logs/bounded-sparse.csv)
* Device audits checked **11,005,853,696 candidate-specific forward targets with zero discrepancies**. They compare mixer states, forced suffixes, filter acceptance and forward values. Tile audits also check the rank round trip. [Audit implementation](audit.cu) · [Device counts](logs/audit.csv) · [Common-carry device counts](logs/audit-sparse.csv)
* At (1048576,0), seven complete 2⁶⁴-world sweeps agreed across the upstream compute_ab enumerator, Wave 1C and each Wave 2 method. Target **2207849204452164584** has exactly **1000** and **13679534927396209640**. The other targets yield zero, one, two or four answers. Median whole-domain kernel times were 2.366 s for Wave 1C, 1.501 s for the numerical solver and 2.742 s for the common-carry tile. [Complete answer sets](logs/full.csv)

## Running

```sh
./build.sh refs
./build.sh
./build.sh audit
build/solver 5504131388542975368 5 7 0 68719476736
build/solver 5504131388542975368 5 7 0 68719476736 hiFreePartial60Cap7u8
build/solver 2207849204452164584 1048576 0
build/audit 28
build/audit sparse 28
python -B verify.py numeric squares sparse full
python -B finalbench.py
python -B squarebench.py
python -B headtohead.py
```

The default interval is a numerical admissible-prefix interval. Omitting bounds requests the whole domain. Explicit Tile, Diag, Sparse, Ext and Cap methods use tile ordinals. Their lowest b bits are raw P, the next b bits are raw Q, and the remaining bits pack the other world-prefix positions in increasing order. Partition the same ordinal convention across workers. Partially covered tiles run an exact edge kernel. Output buffer overflow triggers subdivision and re-enumeration. All printed seeds are unsigned 64-bit world seeds. [Solver](solver.cu) · [Verification driver](verify.py)
