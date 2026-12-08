# Worst-case search for two mixed words

For the stated 64-bit multipliers kept fixed as the word width grows, deterministic counting takes **(O^*(2^{n/2}))** and listing takes **(O^*(2^{n/2}+Z))** for every matrix and target. The stride may occupy the entire word. The proof splits the mixer into two computations with a bounded amount of information exchanged between them. Its constant is large.

Even if **both multipliers and the stride change arbitrarily with (n)**, the merged-prefix algorithm below counts in **(O^*(2^{0.99899049n}))** and lists in that time plus (O(nZ)). This improves the prior general saving in the exponent by about 282,000 times. A separate certificate nearly determines the worst growth rate of the original carry-coset construction. The finite 64-bit results include an exact operation ceiling and two zero-output instances on which window filters do unnecessary work.

| Regime or filter | Deterministic result |
|---|---:|
| Fixed multipliers, arbitrary stride, all (M,t) | Counting exponent (1/2) |
| Growing multipliers and stride, original trace cosets with improved index | Counting exponent at most (0.99948628) |
| Growing multipliers and stride, merged prefixes | Counting exponent at most (0.99899049) |
| Native single-projection sorted join, explicit zero-output target | At least (3cdot 2^{59}) projected leaves, zero exact-window leaves |
| Native unscaled window, a different explicit zero-output target | At least 70,093,866,270,720 exact-window leaves |
| Native full-rank matrix and target, packed-word Gray traversal | At most 571,849,066,284,997,100,096 elementary word operations plus three per packed output |

The native lower bound for the **unscaled** window is (2^{45.99435}). Whether that filter can admit more than (2^{59}) native points on a zero-output instance remains open. The 64-bit operation ceiling exceeds (2^{64}) word instructions. All runs used the CPU.

## Fixed multipliers give a square-root algorithm

Color raw bit positions by whether the fractional part of (64i/n) lies in the first or second half of the unit interval. Each color has at most (n/2+64) positions and the coloring consists of at most 128 contiguous runs. A shift by (a) differs from 30 whole periods by at most half a bit position. A shift by (b) differs from 27 whole periods by at most half a position. A shifted dependency crosses colors only at one of the run boundaries. Thus there are (O(128)) crossing bit dependencies per shift and branch, uniformly in (n). This handles the actual rounded shifts.

Enumerate a boundary record comprising the following information.

- At every internal run boundary, record one incoming carry for addition of (G), and a carry for multiplication by (K_1) and (K_2) on each branch.
- For both branches and both XOR shifts, record each source bit whose destination has the other color.

A multiplier by the positive integer (K) propagates a carry in ([0,K-1]). On a length-(d) run and input chunk (v), its output and next carry are the remainder and quotient of (Kv+c) on division by (2^d). A bound of (127(1+2\lceil\log_2K_1\rceil+2\lceil\log_2K_2\rceil)+O(512)) bits suffices for the entire record. For the literal multipliers this is a width-independent constant. The same argument gives (2^{n/2+o(n)}) if their bit lengths are (o(n)).

For each record, enumerate the raw inputs on each color separately. Evaluate all chunks of that color in circuit order. Check each outgoing carry and each exported bit against the record. Every surviving partial input supplies its contribution to (M_Lx_L\oplus M_Hx_H) from the output bits of its color. Sort one side by syndrome and look up the complementary syndrome from the other. Equal-range lengths give counts. For listing, form the raw word of every matching pair.

A pair that passes all boundary checks evaluates the original circuit, since each imported value has been recomputed by its unique owner. Every raw seed determines one record, so the procedure charges each answer once. Polynomial arithmetic and sorting per partial word give the claimed complexity. Finite verification includes native-constant shard joins, an exhaustive enumeration of every boundary assignment on a small instance, and non-divisible widths. With native constants the small-shard harness obtains relevant records from an exhaustive oracle before testing the independent partial evaluations and all cross combinations. A full native enumeration of the asymptotic algorithm's boundary records would be impractical. [Boundary evaluator](stripes.py) · [Join checks](stripes_checks.json)

## Worst-case transfer bound for growing constants

Let (r=n-h) and fix (v_0=A_a(u)\bmod 2^r). The high (h)-bit word (q) of (v=A_a(u)) is also the high raw word. Varying (q) changes three raw windows starting at (r,r-a,r-2a). In each window the raw value is (q\oplus\alpha_j), with (alpha_{\rm top}=0). At the choices of (h) below the windows are complete and disjoint for all sufficiently large widths. The native implementation clips the lowest window at bit zero.

### The original trace cosets

Read one bit from each of the three windows at a time. Write (c,g,z) for the three-bit carry, stride and raw-input labels. Each next carry is the bitwise majority of (c,g,z). The wave-2 trace discounts a raw assignment by (1/2) if (c=g), since its shared toggle is free. The top terminal carry can change the count by a factor of at most two. Guess the three incoming carries if necessary. End conditions can only reduce the count.

Use a three-column look-ahead on the stride. Normalize each lane's upcoming three stride bits by XOR with its current carry and sort the lanes. This leaves 120 states. For every state and each possible next three-lane extension, sum the successor weights over the eight independent raw triples, multiplying by the active discount and dividing by eight. The positive integer weights in the certificate satisfy the componentwise upper bound
[
 T f\le (9818745867/10^{10})f.
]
The operator takes the maximum over all extensions. Induction bounds every fixed stride sequence by a constant times this factor per column. Hence (C(n,h)=O(2^n2^{-0.02638933h})). This value is close to sharp. When all three stride lanes alternate, the Hamming-distance transfer has rows ((0,0,0,1/2),(0,0,1/2,1/2),(0,1/4,1/2,1/4),(1/8,3/8,3/8,1/8)). Its Perron root is approximately 0.98187458659. The three incoming carries can be reset independently by fixing one suitable gap bit before each window. [Carry computation](carry.py) · [Integer weights](carry_certificate.json)

The top raw addition always gives (q_H=q+G_{\rm top}+c_{\rm in}\bmod2^h). The prior index can therefore replace its arbitrary (h)-bit XOR translation by one incoming carry bit. Its exponent becomes (2b+8h). Balancing with the trace bound gives a saving of (0.00051372n).

### Merging equal first-round prefixes

For one fixed left prefix group together values of (q) that give the same right low first-round word and the same carries out of the lower windows. To generate these groups, the two lower (alpha) words and the gap carry functions suffice. A fixed gap acts on the incoming carry as constant zero, identity, or constant one. Equal exit carries give equal raw right words outside the windows. Inside the windows two candidates give equal right low first-round bits precisely when their right raw window words differ by the same top XOR pattern, clipped where necessary. The carry entering the top window is fixed within each group.

Across all left prefixes there are (O(2^{2h})) shapes, each partitioning (2^h) parameter values. Construct these small partitions once. For every left prefix, use its shape and visit precisely its groups. A representative supplies both low first-round words.

To count the total number of groups, fix the raw bits outside the three windows and guess their entry and exit carries. At each column emit the two independent pairwise XORs of the three left raw bits. These identify the raw triple up to complement. Emitting the corresponding right XORs reveals the current carry triple up to complement, since the stride triple is known. After emitting the current carry parity, the possible carry set is a singleton or a complementary pair. For each of the four left symbols, try its two raw triples and every carry in that set. Compute the outgoing carries and group them by their complementary pair. Each nonempty group gives one distinct next observable symbol, together with its new singleton or doubleton state. This determinization counts distinct output strings. There are at most two terminal carry choices per string. Recording the next rather than current carry parity affects just the initial and final labels.

Normalize a four-column look-ahead by a carry representative, permute lanes, and also identify global complements for a doubleton. There are 1,224 states. In each state and for each of eight possible extension triples, sum the integer weights of the distinct successor symbols with multiplicity across the four left symbols. The certificate establishes
[
   10^{10}\sum_{\text{successor symbols}} f(s')
       \le 8\cdot9602443772\, f(s)
]
for every such transition choice. The factor eight normalizes by all raw triples. The recurrence bounds prefixes for any future stride bits, including those chosen adversarially. Summing over (2^{n-3h}) exterior raw assignments and the constant number of boundary guesses bounds total groups by
[
   O(2^n\lambda^h),\qquad \lambda=0.9602443772.
]
This proof requires no probabilistic assumption about raw boundary carries. Maximization and certificate checks use exact integers. Floating point is used only to propose weights. [Merged transfer and verifier](merged.py) · [Integer certificate](merged_certificate_4.json)

### Paying for arbitrary-matrix queries

Write (p=b+h,e=n-p). For either branch with low first-round word (v_0), compute (y_0=K_1v_0\bmod2^r), (c=(K_1v_0\bmod2^n)\mathbin{\gg}r), and (d=(y_0\mathbin{\gg}e)\bmod2^h). Clear the (d)-window from (A_b(y_0)), multiply by (K_2), and split the resulting base word into its fixed low (e) bits and its upper word (C). For high first-round parameter (q) the exact upper output is
[
   Y=(K_1q+c)\bmod2^h,\qquad
   X=C+K_2[(d\oplus Y)+2^bY]\pmod{2^p}.
]
The top and shifted windows of (Y) are disjoint. The low output is constant throughout the group.

Index each pair of contexts ((C,c,d)), the top incoming carry and each shape/group identifier by the upper-output syndrome. For every member (q) insert its two-branch syndrome and (q) itself. There are (2^{2p+4h}) context pairs and only (O(2^{3h})) group members in total over all shapes. Thus all tables including sorting cost (O^*(2^{2b+9h})). On-demand construction has the same upper bound. Subtract the two fixed low-output syndromes from the target, binary-search the group table and count or emit the equal range. The construction works for singular halves and all targets.

Set (delta=-\log_2\lambda=0.05852648394\ldots) and (h=\lfloor(n-2b)/(9+delta)\rfloor). Balancing the table and group exponents saves ((10/64)delta/(9+delta)=0.00100951994\ldots) times (n). The separate (2^{n-h}) iterations over left prefixes fit the bound. The executable implements the finite word sizes and allocates tables on first use. [Indexed count and list solver](solve.cpp) · [Group generator and independent oracle](verify.cpp) · [CLI checks](cli_checks.json)

## When an adversarial target defeats a window

Let (V(x)=K_1^{-1}A_b^{-1}(K_2^{-1}x)), (D=V(x_H)-V(x_L)) and (W=2(2^{n-a}-1)). A change of chart on the same affine graph cannot change the exact count (L_W).

For the literal growing-width family, the explicit graph (x_H=x_L) has **(Z=0)** at every width and **(L_W=2^n)** whenever (W\ge G). Its only difference is zero and (A_a(u+G)=A_a(u)) is impossible. Thus an exact first-round test immediately resolves the instance. For dense full-rank observations, multiply both identity halves by the same dense invertible (D_0). One choice is (D_0=I+\mathbf{1}v^T) with (v) all ones at even widths and all but one at odd widths. Its rank-one update squares to the identity since (v) has even weight.

### A high-rank obstruction for fixed constants

Large window counts also occur when both halves have rank (n) and their difference has rank (n-a-O(1)). The following is a growing-width existence and deterministic search construction. Its constants are too large for a native example.

Let (k=n-a-1). Use graphs where the upper (n-k) bits match and the low words satisfy (x_{H,\rm low}=Bx_{L,\rm low}\oplus t_0). For any fixed upper word, (V(x)) lands in at most (C_*=4K_1K_2) distinct length-(2^k) aligned bins. Inverse multiplication by fixed (K) lifts an input (x) to ((x+j2^n)/K), with (0\le j<K). An input interval of length (2^k) therefore maps into at most (2K) aligned bins. The inverse right XOR shift preserves high-prefix agreement. Apply the two multiplier bounds consecutively. For independent uniform low words, Cauchy–Schwarz gives bin coincidence probability at least (1/C_*). Within one bin, (D) lies within (2^k-1) of zero, and hence within (W) of fixed (G) for sufficiently large (n). Averaging over offsets, at least (1/(2C_*)) of offsets have (L_W\ge2^n/(2C_*)).

There is a constant (R) bounding the number of bit runs in every physical (x_H\oplus x_L) for fixed (G,K_1,K_2). Initially (u\oplus(u+G)) has at most the bit length of (G) plus two runs. A right XOR shift at most doubles the number of transitions, up to a constant endpoint correction. On any run where two multiplication inputs coincide or complement each other, their output chunks have one of the same two relations followed by adding a signed constant of magnitude at most (K-1). This follows directly from the two incoming carries in ([0,K-1]). A small signed addition changes its low (O(\log K)) bits and at most one consecutive carry or borrow chain above them. Each run therefore splits into at most (O(1+\log K)) runs. There are only two multiplications.

Select a fixed block length (m) large enough that (2\sum_{i=0}^{R}\binom{m-1}{i}/2^m<1/(2C_*)). Take (B=I) on (m) low coordinates in one contiguous block. On the remaining (k-m) coordinates choose an invertible linear map with (B-I) invertible, such as direct sums of companion matrices of (x^2+x+1) and (x^3+x+1). The XOR on the reserved block is exactly its offset. Fewer than (1/(2C_*)) of offsets could be physical, since a physical substring has at most (R) transitions. Some high-window-count offset therefore has **zero actual answers**. Picking the first offset meeting both tests makes the family deterministic. Both observation halves are invertible and the difference rank is (k-m). Shared row mixing can densify the representation. This refutes a classification based solely on low half rank or small rank of the difference. It does not give a native lower bound or a growing-multiplier separation.

### Two different native obstructions

Use (M=[D_0\mid D_0]) and (t=D_0\tau), so the graph is (x_H=x_L\oplus\tau).

**Single scaled projection.** For (	au=2^{55}), the Wave 2D sorted join with (k=5,q=15289) passes at least (3/32) of the full graph. To certify this, write the affected five-bit high, middle and low windows of the uncleared part of (K_2^{-1}x) as (s,m,l), starting at positions 54, 27 and 0. For each (m,l) and each possible carry (c) from lower bits into the high window, enumerate the 32 high values (s). The corresponding output high chunk is (K_2s+c\bmod32). Toggle its designated bit and invert this five-bit affine arithmetic map to get (s'). The three signed changes in the cleared anchor are (s'-s), ((m\oplus s')-(m\oplus s)), and ((l\oplus m\oplus s')-(l\oplus m\oplus s)), shifted to their respective positions. Count interval passes and minimize over (c) separately for each (m,l). Summing gives **3,072 of 32,768**, a rigorous global lower bound because every (s) is free for fixed lower bits. The exact unscaled support enumeration gives **zero** admissible (D)'s. This certificate concerns the specified single projection. The three simultaneous projections impose additional constraints. [Projection certificate](projected.py) · [Single-projection results](projected.json) · [Three-projection experiment](projected_triple.json) · [Exact support](support_certificates.json)

**Unscaled window.** For (	au=\mathtt{0x02a4800000000000}), at least **70,093,866,270,720** graph points have the *same* (D^*=\mathtt{0x9e3779b8af1b4e65}) inside the true window. No raw pair realizes that first-round difference. A complete exact native inversion also gives **(Z=0)** for the whole target.

The witness fixes the XOR of the two (w=K_2^{-1}x) words to (z2^{46}), (z=\mathtt{0x54a}). On their inverse-shifted (Y) words this mask appears at 46 and 19, with (z\gg8) at zero. Choose the signed arithmetic differences of the three chunks to be (\mathtt{0x2ca}), (z-2\cdot\mathtt{0x548}), and ((z\gg8)-2\cdot4). Their weighted sum is exactly (K_1D^*\bmod2^{64}). This fixes five top and seven lower bits of the left (w), since each constrained (Y) bit has its higher shift source fixed as well. All such pairs have the same modular output displacement (\mathtt{0xfe5b800000000000}).

For every carry into the top 18 output bits, count by cyclic integer convolution the allowed top (w) values that give the requested output XOR. Vary the ten free bits 6 through 15 as well. Addition of their contribution to the remaining low input can produce one extra carry, so take the smaller of the two neighboring counts before convolving the ten-bit distribution. The minimum over all remaining offsets is **130,560** accepted assignments to those top and ten low bits. The remaining (46-7-10=29) bits are free. The products in each number-theoretic transform are exact modulo 998244353 and all recovered coefficients are below that modulus. [Witness and convolution](native_witness.py) · [Integer minima](native_witness.json) · [Exact first-round carry test](round_one.py) · [Complete native inversion results](native_exact_solutions.jsonl)

An exact hybrid for these high-only XOR targets enumerates the possible signed modular output differences, uses the unchanged low (w) bits, and range-joins the possible signed differences in the three (Y) windows. Test each surviving (D) with the three-limb first-round carry automaton. For the second target there are 32 modular output differences, 20 relaxed unscaled differences and nine first-round-feasible differences. The coupled middle-word search from Track 2 resolves the remaining possibilities, visiting 7,034 prefix nodes for this target. Thus the hybrid eliminates the certified (D^*) at the support stage and finishes the entire instance. For the first target it finishes at the unscaled support stage. Track 2's measured sparse-XOR running time supplies no polynomial bound for arbitrary XOR masks. [Signed-support join](support_filter.cpp) · [Carry feasibility](support_certificates.json) · [Track 2 exact implementation](../xsetseed_astra_track2/coupled.cpp)

## Native work and verification

| Top bits (h) | Exact native merged groups | (\log_2) groups |
|---:|---:|---:|
| 1 | 17,577,263,066,729,414,656 | 63.93034 |
| 2 | 16,356,278,595,655,494,192 | 63.82648 |
| 3 | 15,069,396,972,486,525,510 | 63.70826 |
| 4 | 15,066,594,200,390,078,878 | 63.70799 |
| 5 | 9,372,142,023,554,173,742 | 63.02308 |
| 6 | 7,332,148,774,138,115,238 | 62.66894 |

The census weights each fixed gap of length (d) and stride chunk (g) by the exact multiplicities (2^d-1-g,1,g) for the three gap functions. The native figures are table-query counts. A dense high-word context index at (h=6) can be much more expensive than that query count. [Exact census](census.cpp) · [Results](census.jsonl)

For the native scalar ceiling, count each 64-bit arithmetic, Boolean, shift, trailing-zero count, comparison, branch, word address addition and word load/store as one operation. Packed output uses a store and pointer update. Locals are held in registers, masks of all ones are removed, and the two native shift distances are constants. This specifies an algorithmic word-RAM bound, independent of clock speed or compiler.

Packed Gaussian elimination expresses the graph as an affine origin and 64 directions. Reducing each of 128 columns needs at most 64 pivot steps, each consisting of a trailing-zero lookup, a three-word pivot load and three XORs plus branching and addressing. One million word operations covers elimination, target reduction and initialization. Visit the graph in reflected Gray order. Invert (x_L) in ten operations, form (u+G) and compute its full output in seven, and compare/branch in two. Updating the Gray position costs at most ten, including the index increment, loop comparison/branch, trailing-zero count, two address calculations, two loads and two XORs. Two further operations cover a two-word count increment. This gives **(10^6+31\cdot2^{64}+3Z)** operations for packed listing and the same bound without (3Z) for counting. The bound covers full-rank inputs with singular halves. Text formatting and physical I/O are outside this packed-word model. [Gray traversal](gray.cpp) · [Native independent inverse-side checks](gray_checks.json)

For the paired forward solver there are (B=2^{63}) base raw words and exactly (H=869481006980136960) compatible mates. The mate toggles raw bits 63, 33 and 3. Its right branch also toggles only the top first-round bit precisely when (u) and (u+G) agree at positions 33 and 3. A two-state carry count gives (H). Within a compatible branch, the second pre-product word toggles bits 63 and 36, so its mate output is the base output plus one of two constants. Four upper-byte syndrome lookups suffice. Charging all branch, loop and lookup work gives (100000+144B+27H+47(B-H)=1744274438899659540128) operations plus three per packed output. The simpler Gray bound above is tighter. [Paired solver](solve.cpp) · [Accounting and exact frequencies](native_bound.py)

Every width 12 through 24 was exhausted for the grouped forward solver. The 21 reduced runs checked 69,341,184 seed evaluations, with dense invertible halves, complementary singular halves and equal halves represented. Nine native runs checked 18,874,368 seed evaluations on 64-bit shards. The verifier compares every reconstructed full word and every sorted answer list. A separate CLI check exercises actual on-demand sorted tables in count and list modes. All widths 12 through 28 have an explicit zero-output XOR target and an exhaustive direct graph-window census. The native raw-window witnesses were independently scanned on consecutive and dispersed shards of (2^{22}) points. The three dispersed shards for the unscaled witness returned 75, 101 and 71 occurrences of (D^*). The finite experiments do not extrapolate across widths. [Solver checks](solver_checks.jsonl) · [CLI checks](cli_checks.json) · [Zero-output targets and counts](window_checks.jsonl) · [Native dispersed scans](native_window_spread.jsonl) · [Consecutive scans](native_window_shards.jsonl)

To run the indexed solver, compile `solve.cpp` with C++20. Its arguments are width, number of top bits, column file, hexadecimal target, hexadecimal base prefix start, log-two number of base prefixes, `count` or `list`, and `indexed`. Each column-file line holds the left and right packed syndrome columns for the same bit position in hexadecimal, least-significant position first. A complete run uses start zero and (n-h) base-prefix bits. At native width `paired` with (h=1) interprets the base start as the lower 63 raw bits. The research implementation uses ordinary 64-bit machine words. The asymptotic proof uses growing-width words with polynomial-cost arithmetic.
