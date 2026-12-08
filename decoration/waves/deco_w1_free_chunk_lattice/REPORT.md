# Exact free-chunk decoration-seed inversion

**Every decoration seed D occurs at chunk (0, 0) in world D.** Both coordinate terms vanish. This gives one verified answer per target immediately, even at radius zero. For applications that need another location, the eight-core CPU solver found an unplanted match within 625 chunks in **32.37 s** from 10,000 uniformly generated targets. World **1659123861**, chunk **(494, 98)**, produces decoration seed **−4136941418983037803**. The chunk corner is at block (7904, 1568). The radius measures distance along each axis from the world origin. Terrain, biome and the player's actual spawn require separate in-game checks.

## Running the solvers

From this directory, run the following commands. The CUDA build defaults to the RTX 5080's SM 120. Set `GPU_ARCH` to the desired NVCC target on a different GPU. Both programs accept the same arguments.

```sh
make cpu cuda verify
python3 verify_cli.py --gpu
.build/lattice_finder 1659123861 494 98
.build/lattice_finder origin -4136941418983037803
OMP_NUM_THREADS=8 .build/lattice_finder find -4136941418983037803 625 0 103695242 --non-origin
.build/lattice_finder_cuda find -4136941418983037803 625 103695241 1
```

`find D|@file R START COUNT` exhausts the half-open interval of **upper 60 world bits** [START, START + COUNT) in each occupied low-nibble bucket. For upper bits h and bucket n, the world is 16h+n. The full interval is `0 1152921504606846976`. Partition it into disjoint intervals for independent jobs. Files contain whitespace-separated decimal seeds. Both signed and unsigned 64-bit seed spellings are accepted and duplicate bit patterns are removed. The forward three-number mode prints the same three signed values as the reference.

Each output row contains `decorationSeed worldSeed chunkX chunkZ` in signed decimal. Every row passes a fresh forward calculation and box check. Default search emits every match. `--first` returns the first verified match found by any worker. `--non-origin` excludes exactly (0, 0). `--summary` retains verification and suppresses tuple output. A zero-hit search exits successfully and reports `hits=0` on stderr. `first_ms=-1` means the interval exhausted without an observed hit. The timer begins after input parsing and includes worker startup. The CPU supports eight AVX-512DQ lanes, four AVX2 lanes, and a scalar build selected by the compiler target.

## Why enumeration is exact

Let N = 2⁶⁰. All forward products, shifts and sums are taken modulo 2⁶⁴. The PRNG uses four xoroshiro128++ draws. Each Java-style nextLong uses the signed low 32-bit addend from its second draw. The implementation performs the sign extension in unsigned arithmetic, giving the reference's two's-complement result for every input bit pattern.

1. **Reduce the congruence.** The XOR result fixes the bottom four bits of the world s to those of D. For each eligible s, set r = (D XOR s) >> 4. Division by 16 gives a·x + b·z ≡ r (mod N). Both coefficients are odd. For A = a⁻¹ mod N, q = A·b mod N and c = A·r mod N, this is x + q·z ≡ c (mod N). The inverse starts with (3a) XOR 2, correct for all 16 odd residues modulo 32. Four Newton updates x ← x(2−ax) double the number of correct bits each time.
2. **Find a reduced basis.** The kernel L has index N since x + q·z maps onto every residue. The vectors (N, 0) and (q, −1) are in L and have determinant −N, so they generate it. Ordinary Euclidean steps on the first coordinate until it is at most 2³⁰ give a cheap 64-bit preconditioning pass. Exact Gauss reduction then orders vectors by norm and subtracts a nearest integer multiple of the shorter from the longer whenever 2|v·w| > v·v. Every subtraction strictly lowers the sum of integer squared lengths. Swaps and subtractions preserve the lattice. Orient w so det(v, w) = N. At termination |v| ≤ |w| and 2|v·w| ≤ |v|². Every nonzero integer combination m v + n w has squared norm at least (m² − |mn| + n²)|v|² ≥ |v|². Thus v is shortest, including ties.
3. **Determine the only possible row.** For p = (x, z) in the target coset (c, 0) + L, define t = det(v, p) and u = det(p, w). Then t ≡ −v.z·c and u ≡ w.z·c (mod N), and Np = u v + t w. A point in the box has |t| ≤ B = R(|v.x| + |v.z|). Gauss reduction gives N² = |v|²|w|² − (v·w)² ≥ ¾|v|⁴. Consequently B ≤ R√(4N/√3) < 3.1 × 10¹⁵ < N/2 at every supported radius. The centered residue of −v.z·c, in [−N/2, N/2), is the unique possible t. Rejecting |t| > B loses zero solutions.
4. **Recover every column in that row.** Let u₀ be the centered residue of w.z·c and C = R(|w.x| + |w.z|). A solution requires some u = u₀ + kN with |u| ≤ C. Centering minimizes |u|, so |u₀| > C rejects the target. The integer point p₀ = (u₀v + tw)/N belongs to the coset. Starting from (c, 0), changing either determinant coefficient by a multiple of N adds an integer basis vector. Every remaining possibility is exactly p₀ + kv. If C < N/2, k must be zero and two inclusive coordinate checks decide the query. Otherwise intersect the two integer intervals −R ≤ p₀.i + kv.i ≤ R using exact signed floor/ceiling division, handling a zero component directly. Return one point for every integer in the intersection. They are all distinct because v is nonzero. Equality C = N/2 takes this interval path so that both signs of a tie are covered.

The query takes constant arithmetic plus one step per emitted point. For a = b and r = 0, the entire diagonal x = −z is returned, including **3,750,001** points at the world border.

**Arithmetic bounds.** During the Euclidean prefix, remainders are nonnegative, z components alternate sign, and their determinant has magnitude N. The Euclidean quotient times the current x is at most the previous x. The quotient times |z| is at most N. All components have magnitude at most N. Input norms for Gauss reduction are at most 2N² and its maximum vector norm never increases. Dot products, rounding numerators, and twice a dot product fit in signed 128 bits. Reducing w − kv in 128-bit arithmetic before narrowing avoids intermediate signed overflow. Final vector components have magnitude below 2N. The centered reconstruction numerator is below 2N² per coordinate. Each coordinate of p₀ has magnitude below 2N, and thus a feasible k has |k| ≤ 2N for at least one nonzero integer component of v (the tighter bound |p₀.i| ≤ (|v.i|+|w.i|)/2 < √2 N leaves room for R). Integer interval products finish at in-box coordinates. All geometric bounds use integers.

## Batching and density

One PRNG initialization, inverse and basis serve every compatible target for a world. Store d = D >> 4 per bucket. The first dual residue is a multiply by the seed-specific key −v.z·A applied to d XOR h. SIMD rejects entire failing lanes. Only surviving lanes need the second residue and box reconstruction. Sorting input removes duplicates. The changing XOR and multiplier permute the dual residues anew for each world. This implementation streams the buckets. CUDA uses one thread per seed for buckets below 32 targets and one warp per seed for larger buckets. A saturated result tile is replayed on the host before it emits anything, preserving exhaustive output.

For a uniformly distributed compatible target, linearity of expectation gives exactly (2R+1)²/N tuples per pair, even if coordinates collide. Excluding the origin replaces the numerator by (2R+1)²−1. Probability of at least one match can be smaller when a coset contains multiple points. Expected first-hit times below use the rare-event approximation and measured throughput. They are statistical projections for an arbitrary target and shard. At R = 625, the reciprocal density is 736.69 billion compatible pairs. With 10,000 targets sharing one nibble this is 73.67 million world trials on average. With 10,000 uniformly spread targets the average is 625 compatible targets per world and **1.18 billion** world trials.

## CPU measurements

Ryzen 7 7800X3D, eight physical cores, GCC 16.2.1, C++20, `-O3 -march=native -fopenmp`, AVX-512DQ, `OMP_NUM_THREADS=8 OMP_PROC_BIND=close OMP_PLACES=cores`. Python's seeded generator (0x1B18) produces the target sets. Each larger set shares the smaller set's prefix. Start is zero; each invocation exhausts the same fixed shard for all six radii. All measurements exclude origin tuples.

| Chunk radius | Compatible pairs per expected tuple | One target, hits / wall time | 10,000 targets, hits / wall time | Projected mean, one target | Projected mean, 10,000 targets |
|---:|---:|---:|---:|---:|---:|
| 1,875,000 | 81,985 | 380 / 277 ms | 31,961 / 100 ms | 0.711 ms | 0.00314 ms |
| 100,000 | 28.82 M | 0 / 277 ms | 88 / 88.3 ms | 250 ms | 0.970 ms |
| 10,000 | 2.882 B | 0 / 276 ms | 3 / 83.6 ms | 24.9 s | 91.9 ms |
| 1,000 | 287.94 B | 0 / 277 ms | 0 / 82.2 ms | 41.6 min | 9.03 s |
| 625 | 736.69 B | 0 / 277 ms | 0 / 82.5 ms | 106 min | 23.2 s |
| 64 | 69.29 T | 0 / 277 ms | 0 / 82.2 ms | 6.94 days | 36.2 min |

The single-target column covers 32,000,000 compatible pairs each. The 10,000-target column covers 2,621,440,000 pairs each. The projected means are steady-state intervals between tuples; command startup matters for very short times. At the border the measured rates were **1,369 verified tuples/s** for one target and **318,267/s** for 10,000 targets.

| Target count | R = 625, uniform nibbles, pairs/s | Speedup over one target | R = 625, one nibble, pairs/s |
|---:|---:|---:|---:|
| 1 | 115.52 M | 1× | 115.52 M |
| 100 | 701.15 M | 6.07× | 9.55 B |
| 10,000 | 31.76 B | 275× | 52.15 B |
| 1,000,000 | 54.63 B | 473× | 53.72 B |

### Observed first matches

| Search | Chunk radius | Time to first verified tuple | World and chunk |
|---|---:|---:|---|
| Fixed target 4967251561041395916 | 1,875,000 | 0.940 ms | 968236, (1240012, −360742) |
| Same fixed target | 100,000 | 516 ms | 935153068, (25253, −43963) |
| Same fixed target | 10,000 | 12.83 s | 23308200668, (−7397, 9424) |
| 10,000 independent targets | 1,875,000 | 0.231 ms | First verified tuple in the fixed matrix run |
| 10,000 independent targets | 1,000 | 6.26 s | 294738975, (978, −615) |
| 10,000 independent targets | 625 | **32.37 s** | **1659123861, (494, 98)** |
| Single-target replay of that batch winner | 625 | **912 ms** | 1659123861, (494, 98) |

The R = 625 batch tested 1.037 trillion compatible pairs across 1.659 billion worlds and returned one tuple, or 0.0309 hits/s in that run. The 912 ms replay searched from zero with only the winning target. Selecting that target after the batch hit biases the single-target time. For a preselected target, the measured 115.52 M pairs/s implies a mean of **1 h 46 min**. Single-target and batched R = 64 fixed shards both observed zero non-origin hits. For the original unrestricted question, the origin shortcut returned a verified one-target answer in **1.04 ms** including process startup, or all 10,000 answers in **2.80 ms** including parsing and formatting (medians over 41 subprocesses with stdout redirected).

## Validation and reproduction

- `make verify` compiles the mathematical checks with signed-UB traps. It compares 1,916,688 target counts and validates all 60,038,398 returned points in those checks. Small-square exhaustive forward enumeration covers every reachable residue for each tested seed, random misses, singular-looking slopes near powers of two, positive and negative short directions, and zero radius. Independent full-height sweeps check planted boundaries and highly colliding lattices up to the world border.
- The CLI suite compares all three forward values on 216 signed-boundary input combinations with the original executable, exercises duplicate targets, both search interval ends, and plants 16 box corners. The scalar, AVX2, AVX-512 and CUDA executables returned the same 163 tuples, including both GPU bucket paths. NVCC 13.5.37 built SM 120 with all CUDA warnings treated as errors. GPU execution was limited to this smoke test.
- All **84,845** tuples from the 24 fixed-shard runs were reproduced and individually checked with the unmodified reference executable. To reproduce timings and the external checks, use the commands below. The matrix records exact hit counts, tested pairs, actual worlds, elapsed seconds and observed first-hit times. Measurements can vary with CPU load and thread scheduling. The reference is compiled as C++20 with `-fwrapv` to give its signed arithmetic the requested wrap semantics.

```sh
make cpu cuda verify
for mode in matrix bucket near replay firsts; do python3 benchmark.py "$mode" > "$mode.csv"; done
python3 verify_cli.py --matrix
```
