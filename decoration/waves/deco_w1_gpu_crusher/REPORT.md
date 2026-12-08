# Fixed-coordinate decoration seed reversal on RTX 5080

At the official coordinates `(5, 7)`, one physical RTX 5080 scanned **286.203 billion admissible candidates/s**, covering **9.158510 trillion world seeds/s**. The native reference achieved **175.417 billion candidates/s**. The median-rate ratio is **1.63156×**, saving **0.70625 bits** and taking the local projected score from **59 to 58.29375**. Both programs returned world seed **1000** for decoration seed **5504131388542975368**. [Paired timings](logs/paired.csv) · [Derived metrics](logs/summary.csv)

| Implementation at (5, 7) | Checked G/s | Effective world G/s | Full sweep, one GPU | Speed vs native |
|---|---:|---:|---:|---:|
| Stock reference, compute_86 PTX JIT | 171.766778 | 5,496.536880 | 38.8434 days | 0.97919× |
| Native reference, sm_120 | 175.417123 | 5,613.347936 | 38.0351 days | 1.00000× |
| Wave 1, native sm_120 | 286.203439 | 9,158.510048 | 23.3121 days | 1.63156× |

Relative to the stock build the gain is **1.66623×**, or **0.73659 bits**. Each admissible prefix represents 32 world seeds here. Both a complete 2⁵⁹-prefix sweep and a complete 2⁶⁴-world-seed sweep take the time shown. The draft bounty assigns `59 + log2(runtime / baseline runtime)` using a notional grid of 16 RTX 4090 desktops. All scores here extrapolate this 5080's measurements. [Bounty rules](../../ref/ReadMe.md)

## Running the solver

Run in this directory with CUDA capable of compiling `sm_120`. `NVCC` can override the default `/usr/local/cuda/bin/nvcc`. The two upstream source files live in the repository's [reference directory](../../ref).

```sh
./build.sh all
build/solver 5504131388542975368 5 7 0 8388608
build/solver DECORATION_SEED CHUNK_X CHUNK_Z FIRST_PREFIX PREFIX_COUNT
build/solver DECORATION_SEED CHUNK_X CHUNK_Z
```

The first command-line example checks the first 2²⁸ world seeds and prints `seed 1000`. Omitting bounds requests all matches over the full domain. Every output seed is an unsigned decimal 64-bit bit pattern. Negative decimal input also works. Empty results print `none`.

For fixed residue `s` and width `f`, prefix `i` denotes world seed `(i << f) | s`. Give workers disjoint half-open prefix intervals totaling `2^(64-f)`. Unaligned shards use an exact scalar kernel on the leading and trailing fragments. A bounded output buffer counts every hit with a 64-bit atomic. If the buffer fills beyond capacity, the host bisects and rescans that shard. At the origin the answer is the decoration seed itself. [Solver](solver.cu)

## Fixed bits and the one-output filter

Write `a = 1 + 2A` and `b = 1 + 2B`. Let `m = min(v₂(cx), v₂(cz))` with `v₂(0) = ∞`. The weighted sum is

```text
16(cx + cz) + 32(cx A + cz B).
```

For any nonzero coordinate pair, **f = 5 + m** and **s = (dec XOR (16(cx + cz))) mod 2^f**. The variable term ranges over the multiples of 2ᶠ when the odd multipliers vary. At least one normalized coefficient is odd, so parity alone determines no further bit. Equal valuations make bit `4 + m` of the sum zero. Unequal valuations make it one. The double-zero pair fixes all 64 bits.

With `x = cx / 2^m` and `z = cz / 2^m`, the reduced target is `t = (((dec XOR seed) >> (4+m)) - x - z) / 2`. It satisfies `x A + z B = t` modulo every available low-bit modulus. If `x` is odd and `z` contains `g` powers of two, then `A = t / x mod 2^g`. The host computes the odd modular inverse. For a sufficiently wide valuation gap, the hot loop evaluates only the first required output, saves surviving lanes in bit masks and runs the full forward check on those seeds. The symmetric filter uses the third-state output when `z` has the smaller valuation. Reaching that state still costs three transitions. [Coordinate timings](logs/coordinate-final.csv) · [Gap experiments](logs/axis.csv)

| Chunk coordinates | Fixed bits | Checked G/s | Effective world T/s | Full days | Speed vs native at these coordinates |
|---|---:|---:|---:|---:|---:|
| (−135789, 51233) | 5 | 262.764 | 8.408 | 25.392 | 1.497× |
| (42, −18) | 6 | 286.844 | 18.358 | 11.630 | 3.277× |
| (5, 256) | 5 | 362.891 | 11.613 | 18.386 | 2.067× |
| (4096, 1) | 5 | 284.199 | 9.094 | 23.477 | 1.619× |
| (17, 0) | 5 | 402.631 | 12.884 | 16.571 | 2.294× |
| (0, 17) | 5 | 287.586 | 9.203 | 23.200 | 1.638× |
| (−512, 1024) | 14 | 254.040 | 4,162.191 | 0.0513 | 740.942× |

The last row removes nine more enumeration bits than the upstream implementation. Absolute coordinate-case scores and the measured per-coordinate reference rates are in the [summary CSV](logs/summary.csv).

## Amortizing both first SplitMix multiplications

Holding `u >> 30` constant does not make `u XOR (u >> 30)` an arithmetic progression. For `u = 2^35, 2^35+32, 2^35+64`, the transformed values have successive differences **−32 and +96**. A carry at bit 30 is independent of this counterexample.

The winning tile splits `u = seed XOR XH` at bit `cut = f + 16` into a column below the cut and a row above it. Its 256 rows fit within one fixed `u >> 30` region. In the first mix, visit the rows in the order of the **transformed** row field. Its first product then increases by `M1 << cut` modulo 2⁶⁴. The second mix uses a 257-entry shared table of high-fragment products. Each thread computes its column product once. The carry from its low field selects row `j` or `j+1`. When that row crosses bit 30 of `u+XL`, the thread selects the second column product made with the incremented XOR-shift mask. Unsigned arithmetic covers the wrap at 2⁶⁴. The table and two column values reconstruct the exact product for each candidate. The loop retains both second multiplications and final XOR-shifts. Smaller tiles cover larger `f`. [CUDA implementation](solver.cu)

## Filtering with a conservative carry interval

The low word of the first Java long comes from the upper word of state output 1, counting from zero. The low word of the second comes from output 3. For their xoroshiro states `(l,h)` write `r = rotl(l+h,17)+l` and `q = (r >> 33) mod 65536`. Forcing oddness gives `(r >> 32) | 1 = 1 + 2q mod 2^17`.

Compute the 32-bit quantity `P = low32(l) + low32(h) + (high32(l) << 15)`. Then `q = high16(P + e)` with modular 32-bit addition and **0 ≤ e ≤ 32768**. Splitting the final addition at bit 17 gives `e = (low32(l) >> 17) + carry`, where the omitted low 17-bit sum produces one carry bit. Thus `P - 65536q` has a representative in **[−32768, 65535]**.

The host picks an odd `d mod 65536` minimizing `|α| + |β|`, where `α` and `β` are the signed 16-bit residues of `d x` and `d z`. Every true hit satisfies `α qA + β qB = d t mod 65536`. Its unsigned 32-bit distance `α PA + β PB - 65536 d t` must therefore lie in the modular interval `α[−32768,65535] + β[−32768,65535]`. One range comparison checks this condition. Signed extrema and a saturated interval length preserve the bound for every coordinate. With `(5,7)` the interval accepts roughly 18 out of 65,536 uniformly distributed high-word values. When the smallest coefficient norm exceeds 768, the default dispatch uses a tighter filter. At (1, 32769) this measured 248.3 G/s versus 99.3 G/s for the loose interval. [Coefficient stress case](logs/wide-coefficients.csv) Each thread accumulates 32 outcomes in a bit mask and performs exact 64-bit Java-long checks only on survivors.

The alternate narrow interval uses `P = low32(l) + low32(h) + low32(l >> 17)` and **e ∈ {0,1}**. In the last transition, `low32(l' >> 17) = high32(l) XOR low32(t >> 17) XOR (low32(t) << 4)`, where `t = l XOR h`. The rotation by 49 cancels the shift by 17 for the first term. This variant helps at larger coefficient magnitudes. The final verification preserves sign extension of each Java low word, modular multiplication by signed chunk coordinates, and the XOR with the original world seed. [Forward reference](../../ref/worldtodecoration.cpp) · [Variants](variants.inc)

## Timing and instruction costs

The native reference and stock build use the original source and upstream launch dimensions of 512 threads and 2²³ blocks. Both original executables recovered seed 1000 and three further plantings with negative, even and zero coordinates. [Additional CLI outputs](logs/upstream-plants.txt) The stock executable embeds compute_86 PTX. On this card its runtime kernel attributes report 120 for the executed binary and 86 for the PTX. The native build reports 120 for both. [Stock CLI](logs/official-ref86.txt) · [Native CLI](logs/official-ref120.txt) · [Stock runtime](logs/ref86-runtime.txt) · [Native runtime](logs/ref120-runtime.txt)

The timing harness reuses the upstream kernel verbatim and times whole batches with CUDA events. The original host rounds its inclusive upper bound up to a whole launch, reports the endpoint difference, and includes CUDA startup. Its eight-element output array also lacks a device-side bound check. Primary paired measurements used 12 runs of **2³⁶ candidates per method**, rotating order and visiting low, middle, and high ranges. Each solver measurement includes tile creation, filtering, full matching and result writes. The original native CLI and the optimized CLI also ran end to end in alternating order on six 2³⁶-prefix pairs. Median wall time was **0.51347 s vs 0.36527 s**, including process startup. Rank-order tuning used 2³⁴ or 2³⁶ candidates per sample. [Harness](refbench.cu) · [Final benchmark](finalbench.py) · [Wall timings](logs/wall.csv)

CUDA 13.5.37, driver 620.73.04, 84 SMs and normal workstation display load were present. Median sampled SM clock was 2910 MHz during the paired run. The native reference used 26 registers, zero local memory and three resident 512-thread blocks/SM. The winning kernel used **38 registers, zero spills, 2056 bytes of shared memory and six resident 256-thread blocks/SM**. Both reach the hardware limit of 48 resident warps/SM. The stock JIT kernel used 24 registers on this GPU. [Compiler](logs/nvcc.txt) · [Runtime resources](logs/solver-runtime.txt) · [PTXAS](logs/ptxas-solver.txt) · [Telemetry](logs/telemetry.csv)

The native reference's ordinary reject path has 115 static SASS instructions through its predicated exit. The optimized hot loop has 139 instructions for two candidates. That includes 42 shifts/funnels, 36 Boolean instructions, 27 IMAD-family instructions including shift forms, and two 64-bit shared loads. Global candidate traffic is absent inside that loop. The counts exclude setup and rare verification and include uniform instructions. They identify the remaining arithmetic work. Stall percentages and achieved execution-unit occupancy were unavailable with this installation's admin-only GPU counters. [Baseline SASS](logs/ref120.sass) · [Winning SASS](logs/compact.sass)

Straight per-thread unrolling by 2, 4 or 8 reached 164–168 checked G/s. A carry-aware table with an exact output test reached 227 G/s. Forcing three-way XOR with PTX `lop3.b32` and using the partial scrambler reached 244 G/s. Delaying verification with per-thread hit masks and applying the coefficient bound reached the paired 286 G/s. Block size, unroll factors through 32, shared-table permutations, carry handling, the fused last transition and alternate multiplication lowering all have saved trials. Long-run selection used disjoint slices. [Initial sweep](logs/sweep1.csv) · [Scramblers](logs/sweep2.csv) · [Carry handling](logs/sweep3.csv) · [Hit masks](logs/sweep4.csv) · [Table layout](logs/sweep5.csv) · [General filters](logs/sweep6.csv) · [Final transition](logs/sweep7.csv) · [Seam variants](logs/sweep8.csv) · [Long-run finalists](logs/finaltune.csv)

## Verification

The planted cases use the separately built upstream forward generator with wrapping integer arithmetic. The bounded comparisons check both builds of the reference kernel, including complete match sets over 2²⁸ world seeds and over 2²⁸ admissible prefixes (2³³ world seeds for the official case). Inputs cover seed 1000, random signed coordinates, even coordinates, both zero-axis orientations, the origin, the coordinate limits, unsigned seed endpoints, ragged shards, bit-30 boundaries in both inputs, and the 64-bit addition wrap. All 606 comparisons across 86 cases passed, including 40 pseudorandom plantings. Each records the world interval, target and actual hit list. [Comparison runner](verify.py) · [Match sets](logs/verification.csv)

A separate device audit generated a fresh target for every candidate with the original CUDA `compute_ab`. **Eight runs of 2²⁸ seeds each produced zero discrepancies** in the solver's forward value, residue or filter. This exercises successful targets across the entire sample even when a fixed-target search would have only one hit. [Audit](audit.cu) · [Audit counts](logs/all-plants.csv)

At the legal pair **(1048576, 0)** the 25 fixed bits leave only 2³⁹ prefixes. Seven **complete 2⁶⁴-world-seed searches** took a median **2.376 s** of kernel time each. A separate full enumeration using the upstream `compute_ab` agreed on all answers. The planted target 2207849204452164584 has exactly two world seeds, **1000** and **13679534927396209640**. Other targets produced zero, one and four hits. [Full-domain results](logs/full-domain.csv) · [Reproduction](fullcheck.py)

```sh
python verify.py
build/audit
python fullcheck.py
python finalbench.py
python stats.py
```
