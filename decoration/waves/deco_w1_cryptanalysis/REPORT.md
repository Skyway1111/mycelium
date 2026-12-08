# Reversing a decoration seed at fixed coordinates

For nonzero coordinate pairs, let `v = min(v₂(cx), v₂(cz))`, with `v₂(0) = ∞`. Exactly **5 + v consecutive seed bits** are forced by the low output bits. The remaining exhaustive search has **2^(59−v)** candidates, down to **2^39** at legal coordinates. The origin has the unique answer `s = D`. For primitive coordinates such as (5,7), this investigation found no exact generic search visiting fewer than 2^59 candidates.

Two results narrow the next experiment. A rectangular enumeration shares both SplitMix preparations across many candidates, even through carries of the real golden-ratio stride. It reduces full-width mixer multiplications by up to 25.6× at a six-bit tile while retaining every candidate. Direct SIMD evaluation was faster on the tested CPU. Conversely, the first useful parity alone distinguishes every one of the 2^27 admissible low words at the native 32-bit cut and has no quadratic representation in the seed and mixed state on the tested residue. The linear-observation solver from Bounty 2 cannot consume this parity directly.

## Forced bits and exact fiber sizes

All arithmetic below uses unsigned residues. Write `x = cx`, `z = cz`, `p = x/2^v`, `r = z/2^v`, `h = 60−v`, `q = 5+v`, and `a = 1+2A`, `b = 1+2B`. Then

    (D xor s) = 2^(4+v) (p+r+2(pA+rB)) mod 2^64
    s mod 2^q = (D xor (16(x+z))) mod 2^q.

Below bit 4+v the seeds agree. Bit 4+v flips if exactly one normalized coordinate is odd. Both normalized coordinates are odd at equal finite valuations, so all q bits agree in that case. An odd normalized coefficient makes the image of the sum precisely this congruence class. Odd common divisors have no effect modulo a power of two.

Define `P₁ = bit33(r1)` and `P₃ = bit33(r3)`, using zero-based output indices and bit positions. For `W = (D xor s) >> (4+v)`, the first test after the forced bits is

    bit1(W − p − r) = (p mod 2) P₁ xor (r mod 2) P₃.

**Sharpness for the real generator.** The CPU census visited every one of the 2^26 low seed suffixes. For each suffix it found at least three distinct pairs (P₁,P₃), in at most 30 trials, using 290,817,653 states total. Three vertices of the binary square take both values under each of its three nonzero parities. Since q≤25, fixing even the first q+1 seed bits leaves both choices of the next decoration bit for every legal coordinate family. In particular, knowing q+1 low decoration bits cannot recover seed bit q. For seven representative coordinate pairs we also found collisions of the **full 64-bit D** whose seed bit q differs. At (5,7), seeds 16354279082869843400 and 2305918158158509608 both give D=3105655154156435496. The two axes, both unit diagonals, (1,2^20) and (2^20,−2^20) have independent full-word witnesses. Each was checked through the original executable. For all other coordinates the exhaustive sharpness statement concerns low prefixes. [Census](native.cpp) · [Seven collision witnesses](collisions.tsv) · [Collision search](collisions.cpp) · [Results](results.txt)

| Family | Forced seed bits | Remaining candidates | First useful computation |
|---|---:|---:|---|
| (0,0) | 64 | 1 | Return D |
| (5,7), (1,1), (1,−1) | 5 | 2^59 | P₁ xor P₃, with the coordinate-dependent constant |
| (1,0), (0,1) | 5 | 2^59 | P₁ or P₃ alone |
| (1,2^20) | 5 | 2^59 | 20 tests using r1 before any data from r3 |
| (±2^20,0), (0,±2^20), (2^20,±2^20) | 25 | 2^39 | One parity on an axis, two on a diagonal |
| (t,±t), nonzero | 5+v₂(t) | 2^(59−v₂(t)) | Both outputs enter the first parity |

For a compatible fixed s, solve `pa+rb = W mod 2^h`. Choose the nonpivot odd word freely modulo 2^h. Invert the odd pivot coefficient to recover the other word, whose parity is already correct. The number of **odd ordered pairs** depends on the representation.

| Domain for each word | Compatible odd pairs |
|---|---:|
| Modulo 2^(60−v), after normalization | 2^(59−v) |
| Modulo 2^60, before normalization | 2^(59+v) |
| Full 64-bit words | 2^(67+v) |

An incompatible s gives zero. At the origin, s=D allows all 2^126 odd ordered pairs in the arithmetic relaxation. These counts do not assume that independent a,b are reachable from one seeded state. The independent Python implementation checks 80 exhaustive small-modulus histograms. In the black-box model with an independently assignable odd pair at each seed, every compatible seed must be queried to certify the full answer list. An unqueried compatible seed can be assigned either a hitting or a missing pair while preserving the transcript. Improvements for the real problem must exploit the generator or lower the cost of each query. [Arithmetic checks](audit.py)

For small coefficients there are also few ordinary integer wrap values k in `pa+rb=W+k·2^h`. Using odd representatives from 1 through 2^h−1, the full span of the left side is (2^h−2)(|p|+|r|), so at most |p|+|r| integers k can occur. One can count each integer line exactly by solving for the two half-words A,B and intersecting their arithmetic progression with the box. For the public (5,7), s=1000 instance, all 12 wrap values occur. The smallest line contains 4,914,403,025,484,799 pairs and the largest 82,351,536,043,346,213. Their sum is exactly 2^59. Guessing a carry or reducing this two-variable lattice only isolates a long line. Any gain from it must come from restricting the seeded xoroshiro image on that line. [Exact lattice counts](audit.py)

In an n-bit scaling with a fixed block shift four, varying v gives a candidate count of 2^max(0,n−5−v). This is subexponential when n−v=o(n), and polynomial when n−v=O(log n). These regimes require coordinates with correspondingly large common powers of two. The native coordinate cap gives v≤20.

## Early aborts and the one-axis inverse

For the low m bits of D xor s, the x term uses exactly `max(0,m−4−v₂(x))` low bits of a, up to word width; the z term is symmetric. Of those bits, bit zero is a constant. Every included bit above zero can change the sum when a,b are treated as independent odd words. For the low-32 filter, an odd x therefore needs r1 bits **33 through 59**, and an odd z needs the same bits of r3. Bit 32 is erased by OR 1. If the valuations differ by d, the first d tests after the forced prefix use only the lower-valuation term and the other term's constant odd bit. For a uniform independent D conditional on the forced suffix, the exact average survivor fraction is 2^(−d). This follows by counting target prefixes for each candidate and needs no random-generator assumption.

On the x axis, `a mod 2^h = W p⁻¹ mod 2^h`. Here 40≤h≤60. The known low 32 bits specify **31 bits of r1** (33 through 63). Its sign bit gives the Java borrow. Adding this borrow to the known high part of a recovers **h−32 bits of r0** (32 through h−1). A candidate can test r1 alone first, with an exact 2^−31 average survivor fraction for a uniform independent target on its compatible suffix. Only a survivor requires r0's output addition. For the z axis use r3 and r2, with two extra linear state transitions. Knowing r0 completely at fixed L would recover H as `rotr(r0−L,17)−L`. The actual axis observation leaves **36+v bits of r0 unspecified**, and the observed window itself still depends on s. The current result saves output and transition work, with the same number of candidates at odd coordinates. [Exact axis and guarded native list solver](native.cpp) · [Independent partial inverse](audit.py)

## Sharing the first two multiplications across candidates

Holding the high 34 raw bits fixed makes `u >> 30` constant. The translated branch has at most two such constants over the same 30-bit interval. A fixed first xor mask allows the first product to be expressed as a common base plus precomputed multiples of a varying digit. It does not hold final state bits fixed. On one such interval restricted to a single translated carry class and a fixed five-bit suffix, all 64 bits of both mixed words and both words of states 1 and 3 varied.

Conversely, fix k low raw bits, 1≤k<64. The guaranteed low-prefix lengths after the first xor, first multiplication, second xor and second multiplication are `max(0,k−30)`, the same, `max(0,k−57)`, and the same. A right xor shift can lose its shift count in known bits; an odd multiply preserves the lowest difference. Concrete witnesses achieve each bound at **every native cut**. For each k, every individual bit of each final mixed word and both words of states 1 and 3 changed in some same-prefix pair. [Dependency and projection witnesses](audit.py)

**A compensated raw bit pair.** Flipping u bits 29 and 59 changes only bit 59 of `u xor (u>>30)`. The first product then shares its low 59 bits and the second multiplier input shares its low 32 bits. The same property holds on the translated branch exactly when adding G leaves the input bit unchanged at each of positions 29 and 59. Native G has a one at both positions. A carry into 29 is required, after which carry into 30 equals one independent of raw bit 29. Carry into 59 is then determined by the independent 29-bit middle digit. Over uniform u the exact success fraction is

    (G mod 2^29) × (1 + ((G >> 30) mod 2^29)) / 2^58
      = 219017391005718750 / 2^58 = 0.7598692196496238.

For fixed low q-bit residue R, replace the first factor divided by 2^29 by the fraction of 29-bit integers congruent to R modulo 2^q which are at least `2^29−(G mod 2^29)`. The pair preserves every legal seed suffix since q≤25. [Carry checks](audit.py)

**A tile covering every carry case.** Choose a digit width b with `b≤30−q` and `b≤23`. Put `j=60−b`, `m=j−30`, `w=64−j=b+4`. Vary raw digits P and Q at positions m and j independently, fixing all other raw bits. Each tile has 2^(2b) distinct admissible seeds. The implementation includes b=1 through 10.

1. For `V=u xor (u>>30)`, the only changing digit of its low j bits is P xor Q at position m. Thus there are 2^b unshifted low keys. Translating by G adds carries out of P and Q. For each of their four possible carry pairs, all raw bits outside these two translated digits are fixed. This gives at most 4·2^b translated low keys, including wrap at bit 64.
2. For one key `v₀=V mod 2^j`, prepare `y₀=K₁v₀`, `Y=y₀ mod 2^j`. Its varying first product is `Y + t·2^j`, with `t=((y₀>>j)+K₁(V>>j)) mod 2^w`. Within a row the variable high contribution advances by a constant.
3. Put `d=(Y>>(j−27)) mod 2^w`. In `Y xor (Y>>27)`, clear this w-bit digit to obtain B. The varying second multiplier input is exactly `B + t·2^j + (d xor t)·2^(j−27)`. The two windows are disjoint since w≤27. Prepare `K₂B` once. A table `T[i]=K₂ i·2^(j−27) mod 2^64` gives the complete second product as `K₂B + (T[t]<<27) + T[d xor t]`. Apply the final xor-shift normally.

Counting the arithmetic recipe before compiler strength reduction, direct evaluation uses **4·2^(2b)** full-width mixer multiplications per tile. The construction uses at most **10·2^b**, plus a shared 2^(b+4)-entry constant table, low-width offsets, lookups and additions. At b=6 this is 640 versus 16,384. The high-key sharing is sharp for the first branch at this cut. Inverting the first xor gives `u=V xor (V>>30) xor (V>>60)`. With V's low j bits fixed and j≥30+q, fixing the raw suffix imposes four independent constraints on the remaining high V bits, leaving exactly 60−j=b free bits. [Tile implementation](tile.hpp) · [Dimension checks](audit.py)

All **8,781,728** state pairs in the tile verification agreed with the native reference. Small-window all-match searches agreed on 1,280 tiles spanning axes, equal valuations, signs, unequal valuations, and maximum allowed powers of two. For the (5,7) low-32 screen at b=6, the recorded median was about **188 million tiled vs 892 million direct candidates/s** on one Ryzen 7 7800X3D thread with GCC and native SIMD. Both paths processed identical candidates and produced identical checksums. Memory access costs outweighed the multiplication savings here. This experiment measures the CPU implementation and gives no GPU timing. [Checks and microbenchmark](native.cpp) · [Raw timings](results.txt)

## A small carry formula for ++ and a sharp obstruction

For current state words L,H, let `R=rotl(L+H,17)+L` and compute the inner sum modulo 2^64. Splitting the outer addition at bit 17 gives

    e = ((L mod 2^17) + ((L+H mod 2^64) >> 47)) >> 17
    R >> 17 = (L + H + (L >> 17) + e) mod 2^47.

The wrapped high field affects the entire high output through **one bit e**. For p low bits of R>>32, pick guard width 0≤g≤15 and compute

    J = (L>>(15−g)) + (H>>(15−g)) + (L>>(32−g)) mod 2^(p+g).

The true window belongs to `{((J+c)>>g) mod 2^p}` for c in {0,1,2}, or {0,1} at g=15. Each discarded remainder is less than 2^(15−g), and e≤1. For g≥1 the endpoints cover every possible candidate after OR 1. Checking both output windows against the target and verifying survivors is lossless. At g=4 the OR'ed r1 window was ambiguous in 6,243/100,000 native samples. Discarding the ambiguous case would have produced 3,116 incorrect outputs. At g=15 there was one ambiguous sample and it required the correction.

The three narrow inputs are linear projections of the seeded state. Pulling an 8-bit window with four guards back through T¹ and the final xor uses 56 and 54 individual K₂ product bits across the two branches, both reaching bit 63. At T³ the same window uses **all 64 bits of both products**. These are exact supports for those three intermediate windows. A different representation of the final predicate could have a smaller support. [Guarded filter](native.cpp) · [Support calculation](audit.py)

**Where a linear observation fails.** In an unrestricted current state with L,H<2^16, bit 33 of R equals the carry out of their 16-bit sum. The outer addition has disjoint occupied fields in this restriction. The inner addition alone suffices to destroy affine dependence. A stronger restriction embeds a 30-bit comparator. Set

    L = (X << 33) | ((2^17−1) << 16),   H = Y << 33,   0≤X,Y<2^30.

Then `bit33(R) = 1 xor bit0(X) xor [X+Y≥2^30]`. The high inner carry appears at rotated bit 16 and propagates through the fixed ones of L. The Boolean matrix indexed by X,Y has GF(2) rank **2^30**. Row zero is all ones. After subtracting this row as needed the other rows are nested suffixes of lengths 1 through 2^30−1, which give independent pivots. Hence an XOR sum of separable Boolean products needs at least 2^30 terms across that current-word split. When Y is restricted to one bit, its comparator term equals the AND of that bit and all 30 bits of X. This proves algebraic degree at least 31 for a single observed bit. The linear state transition is invertible, so the degree lower bound also holds in unrestricted initial-state coordinates at times 1 and 3. A comparator itself is inexpensive. The rank bound concerns separable parity representations and does not preclude ordered or carry-aware joins. [Native diagonal and random checks](cuts.cpp) · [Exact comparator submatrix ranks](audit.py)

## Testing a direct transfer of the xSetSeed cuts

The prior 2^56.5 scaled bound takes a fixed system of binary linear observations of the two mixer outputs. The decoration target first introduces output additions and also uses raw seed bits on the target side. Three finite certificates test broader forms of the proposed transfer.

- **Quadratic equations on the seeded curve.** Fix s mod 32 = 8, the public (5,7) example's suffix. Take the 59 variable seed bits, all 128 mixed state bits, and P₁,P₃. The constant, linear, and squarefree quadratic monomials in these 189 variables have evaluation rank **17,956/17,956** on 18,048 reproducible native seeds. Therefore no nonzero degree-at-most-two polynomial in these variables vanishes on the graph. In particular, no nonzero parity of P₁,P₃ equals a quadratic of the seed and state. Each accepted or rejected first-parity class, including its seed-bit correction, has full affine hull in the 187 seed/state variables. Any affine equation on such a class would give a forbidden quadratic by multiplying it by the class indicator.
- **Raw low/high cuts.** At cuts 27, 30 and 32, all nine 2048×2048 parity matrices have GF(2) rank at least 2047. Every individual free seed bit influences all three parities on this residue. Even allowing arbitrary scalar order of high keys and different intervals per low row, the observed parities shatter **17, 19 and 20 fixed high assignments** at the respective cuts. The first acceptance bit including the seed-bit correction shatters the same sets. The cut-32 check observed all 1,048,576 patterns for each function. A separate exhaustive check evaluated 64 fixed high words on **all 134,217,728 admissible low words**. For each of the three parities all 64-column row signatures are distinct, even after identifying every signature with its complement. A row-dependent seed-bit correction preserves distinctness. Hence the exact deterministic one-way message size from low to high is **27 bits at cut 32, 25 at cut 30 and 22 at cut 27**. The two smaller cuts inherit distinctness by fixing the intervening upper low bits to zero, and sending the low index attains each bound. This is a restriction on computing a candidate’s acceptance bit across a split; it does not impose a matching time bound on an inverse search. Some row requires at least ten disjoint circular intervals in any common order of the high keys, by taking alternating accepted columns. This excludes simple additive-parity keys and single-interval threshold joins at these cuts.
- **Scaled full solution lists.** Widths 16, 20, 24 and 32 use the low n bits of the constants, half-word Java sign extension, the literal block shift four, and nearest-integer proportional shifts and rotations. Seven coordinate families matched independent direct enumeration at each width. Direct checks covered the entire 16-, 20-, and 24-bit domains and all 2^27 seeds in the compatible 32-bit parent lane. Nontrivial raw-cut ranks persisted at every width. The exact 64-bit version of the scaled implementation matched the native implementation on 10,000 random seeds.

These certificates leave carry-dependent multiple charts, higher-degree systems, and multi-dimensional nonlinear joins open. They do not establish a general complexity lower bound for Minecraft. [Certificate code and toy models](cuts.cpp) · [Rank and solution counts](results.txt) · [Prior solver assumptions](../../../xsetseed/MATH_AND_WAVES.md)

## Wave 2 priorities

1. **Ship the valuation and axis dispatch first.** Use stride 2^(5+v), a direct origin return, and the 31-bit single-output axis test. Benchmark (1,0), (0,1), (1,2^20), (2^20,−2^20) and (5,7) separately. The exact candidate reductions already apply to the whole legal input range.
2. **Try a cooperative b=5 mixer tile on GPU.** A tile covers 1,024 candidates with at most 320 wide mixer products versus 4,096 direct. The current five anchor tables and the shared digit-product table use 6,656 bytes of payload. Compare register/shuffle and shared-memory implementations against direct enumeration on identical candidates. The CPU result makes an end-to-end timing essential.
3. **For a generic exponent change, test one axis first.** Use the exact r1 window and the r0 Java-adjusted window with explicit guard/carry variables. Retain all carry possibilities. A constructive success must count setup, all carry charts, candidate reporting, and final verification against the 2^59 odd-axis baseline. The native shattering and quadratic certificates give cheap gates for proposed replacements.

A baseline detail matters for future comparisons. Its supplied CUDA runner launches a full last batch past an arbitrary end bound and appends to an eight-element result array without checking its index. The CPU checks here used explicit extents and compared full lists. [Reference kernel](../../ref/decorationreverse.cu)

Run `./reproduce.sh` in this directory to rebuild the unmodified reference and reproduce the CPU checks. The exhaustive row-signature check uses about 3 GiB of memory. To regenerate the optional collision discovery runs, compile `collisions.cpp` with `g++ -std=c++20 -O3 -march=native` and run the executable with `high`, `generic`, `axes`, `diagonals`, or `unequal`. The default reproduction verifies the saved witnesses directly. Throughput timings are machine-dependent. [Reproduction script](reproduce.sh) · [Complete output](results.txt) · [Forward oracle](../../ref/worldtodecoration.cpp)
