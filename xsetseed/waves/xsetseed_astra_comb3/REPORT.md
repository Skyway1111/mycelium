# Symbolic contraction of the xSetSeed carry automata

**No sub-\(2^{55}\) equivalent-work algorithm for arbitrary dense observations emerged.** A split cyclic transform does sum characters without expanding the physical low-half language. For Way 1's 64-bit trial-zero offset `0x32bb1abbb9fe0bf3`, the minimized union DFA has width **436** and accepts exactly **2,289,016,015,744,680 distinct pairs**. Summing one nonzero single-branch character on the entire union took **7.36 s** with **611 MiB** peak process RSS. A two-branch character and four sizes of parity register were also tested on full-width slices.

**The exact obstruction for the proposed dense completion is stronger than a candidate-count argument.** The original 8,192-offset certificate, combined with the actual matrix's two off-diagonal ranks, forces rank at least **215,661,995,997,338,620** (\(2^{57.58155}\)) for the incidence matrix between the two low halves and the two completed high halves. This holds over every field. For invertible off-diagonal blocks the lower bound rises to \(2^{58.58155}\). This excludes a small explicit bond at that cut. It leaves other elimination orders, implicit matrix operations, and imposing the common first-round seed earlier open.

## What the two machines actually recognize

Use \(A_j(u)=u\oplus(u\gg j)\), \(v=A_a(u)\), \(y=K_1 v\), \(w=A_b(y)\), \(x=K_2w\), with word arithmetic modulo \(2^n\). The branches start at \(u,u+G\). The trailing linear XOR shift is absorbed into the observation. Constants are \(G=\mathtt{9e3779b97f4a7c15}\), \(K_1=\mathtt{bf58476d1ce4e5b9}\), \(K_2=\mathtt{94d049bb133111eb}\). The reduced widths use constants truncated to the word size and the same nearest-integer scaling of 30 and 27 as Way 1.

1. The first-round carry machine tests the differential \(D=v_H-v_L\) using boundary conditions on shifted input limbs. The physical offset is \(\delta=K_1D\). An offset witness establishes that some seed realizes that offset. Coupling to the second round requires the **same** \(y_L=K_1v_L\). Independently accepting a first-round witness and an arbitrary second-round starting word can overcount.
2. Write \(m=n/2\). The second-round projected language accepts the low \(m\) bits of \((w_L,w_H)\) for some \(y_H=y_L+\delta\). Overlap and carry guesses can have common emitted pairs. Way 1's 3,902,980,312,983,904 leaves count pairs **with slice multiplicity**. I determinized the union of all slices and merged equal right languages backwards. Its exact distinct count at the same offset is \(2^{51.02365}\). The unminimized peak is 1,467. An independent sum of the 64 individual physical cases reproduces Way 1's multiplicity-weighted count exactly. Restricting to one physical overlap/carry case gives a smaller language.
3. Once full output bits are available, **every** dense parity row can be updated incrementally. A register of \(r\) bits suffices for the observation alone. At the low-half projection, the number of independent rows of \(x_L\oplus Bx_H=t\) that can be evaluated from the two low halves is exactly \(m-\operatorname{rank} B_{01}\). A row combination \(\lambda\) must have \(\lambda_{\rm hi}=0\) and \(\lambda_{\rm lo}^{T}B_{01}=0\). For the 64-bit trial-zero matrix this number is **zero**. Every low pair extends to the affine graph; upper arithmetic still decides whether it belongs to an actual seed.

The reduced-width projected DP below uses independent dense masks on the available output bits. The full-seed experiments use dense masks on **all** word bits of both branches. A projected-mask rejection is a certificate for that projected query. Applying it to the original observations requires deriving the mask from them.

## A. Multiplication inside a transfer matrix

### Exact cut theorem

Fix a cut after \(k\) low bits of one input, \(w=l+2^kh\). Put \(M=2^{n-k}\). The low product is already known and the remaining output is

\[
(Kh+q(l))\bmod M,\qquad q(l)=\lfloor (Kl\bmod 2^n)/2^k\rfloor.
\]

Hence the exact number of live residuals of the LSB-first multiplier transducer is \(D_K(n,k)=|\{q(l):0\le l<2^k\}|\). Every distinct residual gives a different suffix on the all-zero continuation. For the input/output graph tensor, the suffix supports for distinct residuals are disjoint nonempty translates of a permutation graph. Its exact flattening rank is also \(D_K\), over any field. The same graph read in output coordinates swaps the two symbols at every position. Consequently \(K^{-1}\) has identical widths. Taking limbs only changes which cuts are exposed; a whole multiplication can of course still execute as a single machine instruction on an individual input.

For a single Walsh sign \((-1)^{\alpha\cdot Kw}\), let the highest selected bit be \(t\ge k\). After removing the prefix sign and permuting suffix columns by the odd multiplier, each row is a translate of the suffix sign character on a cycle of length \(2^{t+1-k}\). Its Fourier polynomial factors as \(\prod_j(1+(-1)^{\alpha_{k+j}}z^{2^j})\). Exactly the odd frequencies survive. At each odd frequency the highest factor is 2 and all lower factors are nonzero. Translations differing by half the period are negatives. Translates with distinct residues modulo half the period are independent by a Vandermonde matrix on the odd frequencies. Therefore its **exact real or odd-characteristic rank** is \(D_K(t,k)\) for \(t>k\), and 1 for \(t\le k\) or an empty mask. For odd characteristic the proof takes roots in a finite extension, which preserves rank. Signs collapse in characteristic two.

| Width | \(K_1\) multiplier | \(K_2\) multiplier | \(K_1\) top-bit character | \(K_2\) top-bit character |
|---:|---:|---:|---:|---:|
| 12 | 38 | 38 | 21 | 32 |
| 16 | 218 | 131 | 128 | 71 |
| 20 | 786 | 765 | 463 | 512 |
| 24 | 3,585 | 3,052 | 2,048 | 1,728 |
| 32 | 58,703 | 33,002 | 32,768 | 32,210 |
| 64 | 2,192,744,706 | 2,023,973,802 | 1,178,493,020 | 2,023,973,802 |

All entries use the balanced cut. The 64-bit maximum is at bit 32 for \(K_1\) and bit 33 for \(K_2\), where the latter reaches 2,128,546,659. Both have widths 256, 65,536 and 16,777,216 at bits 8, 16 and 24, reversing those values at bits 56, 48 and 40. On two **unrestricted** branches, the two-character flattening is a Kronecker product. With both masks containing bit 63, its exact balanced rank for \(K_2\) is **4,096,469,951,182,335,204** (\(2^{61.82909}\)). Multiplying that number by another DFA's width would not prove a lower bound on their intersection. Restrictions can substantially reduce rank, as the measurements below show.

**Counting without a \(2^{32}\)-entry array.** Partition the cycle of length \(N=2^n\) into buckets of length \(A=2^k\). The points are \(Kl\bmod N\) for \(0\le l<A\). Compute the two shortest positive distances \(f,g\) from the origin in the forward and reverse progressions by binary searching a Euclidean floor-sum count. If their source indices are \(r,s\), the successor map on indices takes steps \(+r,r-s,-s\) on the intervals \([0,A-r),[A-r,s),[s,A)\) with cyclic distances \(f,f+g,g\). The implementation verifies that the interval images partition the index set, all distances are positive, and their sum over all points is precisely \(N\). Those identities themselves certify a single ordered circuit around the circle. Count successor pairs lying in a common bucket with another floor sum. Subtracting that count from \(A\) gives the occupied-bucket count. Iterating successors gives \(\sum_j (h_j-t)_+\), where \(h_j\) is bucket occupancy; second differences give the full multiplicity histogram. Brute-force comparisons cover widths 2–11, including degenerate constants. [Implementation](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb3/widths.py) · [All digit-cut widths and multiplicities](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb3/widths.json)

**Approximation and sketches.** For the unrestricted multiplier graph, residual rows are orthogonal. Each nonzero squared singular value is \(2^{n-k}h_j\). At width 64 the exact minimum ranks for 10% relative Frobenius error are **2,149,795,034** for \(K_1\), **1,981,024,130** for \(K_2\), and **3,912,002,510,445,239,688** for two independent \(K_2\) graphs. These optima apply to randomized linear factorizations on every draw attaining the stated error. Over a finite field, an exact linear factorization needs the exact rank; there is no analogous Frobenius norm. A probabilistic equality fingerprint can use fewer coordinates with collisions. A zero integer count cannot generally be certified from a zero residue alone unless a cardinality bound or sufficient CRT modulus eliminates nonzero multiples.

### Character contraction without expanding leaves

Split the paired-label DFA at bit \(k\) with suffix modulus \(M=2^{m-k}\). For each boundary state \(s\) collect the signed prefix counts \(P_s(q_L,q_H)\), including the Walsh signs of the low output bits. Let \(H_s(d,e)\) be the suffix-acceptance indicator with the suffix input words permuted to \((d,e)=(K_2h_L,K_2h_H)\bmod M\). With upper-mask signs \(f,g\), the inner sum is exactly

\[
\sum_{s,q,z} P_s(q,z)\sum_{d,e} H_s(d,e) f(q+d)g(z+e).
\]

The inner table is a 2D cyclic correlation. A radix-two NTT computes it with a convolution against the separable kernel. The implementation uses prime 998244353 and a second prime 1004535809 if the signed coefficient could wrap. Prefix and suffix words are never cross-enumerated. For a one-branch character the unobserved label is summed at each DFA transition. This gives one-dimensional transforms, with a vector indexed by the half-word and DFA state on each side of the cut. The full production-width calculation used mask \(\mathtt{5a02d3b7}\) on \(x_L\) and returned the integer **63,699,660**, by this method.

There is also a constant-time symmetry test on the masks. Toggling bit \(b+m-1\) of \(y_L\) toggles the top visible bit of both \(w\)'s, because translation commutes with the top-bit flip modulo \(2^{b+m}\). Odd multiplication toggles the corresponding top output bits. Every projected character selecting exactly one of these top bits sums to zero on the full language. The 64-bit two-sided example below selects both top bits and has a nonzero sum. This symmetry belongs to the projected second-round language.

| Word width | Measured scope | Distinct pairs | Two-branch sum | Prefixes at split | Suffix cells per state | Split time |
|---:|---|---:|---:|---:|---:|---:|
| 12 | union | 744 | -8 | 38 | 64 | 3.96 ms |
| 16 | union | 9,504 | 104 | 126 | 256 | 8.00 ms |
| 20 | union | 38,312 | -336 | 340 | 1,024 | 65.02 ms |
| 24 | union | 464,704 | 120 | 1,024 | 4,096 | 35.07 ms |
| 64 | fixed 20 low pair bits per branch, one physical case | 148,480 | -204 | 1,216 | 4,096 | 5.81 ms |

Independent direct integer sums agreed in all five cases. At reduced widths the union itself was checked against all \(2^{m+b}\) relevant low starting words. The full 64-bit **two-sided** dense transform for the unrestricted low-32 union was costed analytically. With \(k=18\), its suffix array has \(2^{28}\) cells (1 GiB in 32-bit residues), 416 live interface states, and exactly 1,477,135,768 viable prefixes. Process states serially, store a few arrays, use in-place row/column NTTs, and rescan prefix paths per state if necessary. One modulus suffices for each signed suffix sum since \(2^{28}<998244353/2\); accumulate the final dot product in a wider integer. This gives a memory-bounded algorithm well below leaf enumeration for a **single** fixed-offset character. An explicit accounting allows 416 prefix-trie traversals, 416 sets of \(14\cdot2^{28}\) suffix-symbol tests, and about \(416\cdot28\cdot2^{28}\) butterflies for forward and inverse 2D transforms, plus one kernel transform and pointwise work. Even a single pass over those prefixes exceeds the 898,323-visit average allowance per attainable offset. The time for this particular large run was not measured. The full implementation validated the split on the smaller domains in the table; its NumPy implementation uses more temporaries than an in-place 32-bit implementation.

Multiplication permutes cyclic frequencies and the XOR shift permutes Walsh masks. A dense Walsh sign whose top bit is selected occupies all odd cyclic frequencies. A small complementary block in a change-of-basis matrix does not by itself bound the rank or cost of this joined product. The transfer above specifies the intermediate grid explicitly. It also makes clear why rank and running time differ: structured circulants have fast matrix actions despite large rank. [DFA construction](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb3/language.py) · [NTT and prefix contraction](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb3/contractions.py) · [Full union and marginal](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb3/union64.json)

### Partial-row products and exact zero pruning

The explicit DP carries the physical DFA state, the two *residual* multiplication carries, and a projected parity register. The optional target-conditioned DP tests whether the residual target lies in the binary span of the remaining output-bit columns. Failure is an exact rejection. The following are peak reachable DP states for computing all projected bins. The nominal 16-row register alone has 65,536 entries.

| Width | 4 rows | 8 rows | 12 rows | 16 rows | Time for largest row set | Target-conditioned certificate |
|---:|---:|---:|---:|---:|---:|---|
| 12 | 181 | 509 | 744 | — | 0.12 ms | target 0, zero after 8 viable-label tests |
| 16 | 1,031 | 3,501 | 8,331 | 9,504 | 3.68 ms | target 0, zero after 6 viable-label tests |
| 20 | 3,712 | 13,123 | 33,002 | 37,797 | 8.60 ms | target 0, zero after 96 viable-label tests |
| 24 | 12,211 | 31,899 | 78,979 | 324,006 | 127.00 ms | target 1143, zero after 1,166 viable-label tests |
| 64 | 5,448 | 13,760 | 31,998 | 86,493 | 61.42 ms | target 9, zero after 1,064 viable-label tests |

Twelve projected independent rows exhaust the available 12 columns at \(n=12\). The 64-bit row uses the same conditioned physical case as the two-branch experiment. Its 16-row certificate tested 1,064 labels to reject a target over **148,480** distinct admissible low pairs. At 24 bits 1,166 tests rejected a target over 464,704 pairs. For these existence experiments I chose the first absent target when one existed, using exhaustive bin counts as a reference. Certificate execution receives only the target and can be repeated independently. The learned target selection cost is excluded. At high row density these are genuine symbolic rejections of projected subtrees. For the actual 64-bit normalized graph none of these nonzero low-only functionals belongs to the full row span. On the production slice 14,646 positive 16-row bins had count divisible by three. Those bins illustrate the hazard of identifying modular zero with integer zero. [C++ transfer and pruning](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb3/transfer.cpp) · [64-bit data](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb3/contraction64.json)

### Extending past the 32-bit projection

I also advanced the physical automaton through 33, 35, 37 and all 64 output-bit positions at the true width. For precision \(p\le37\), fixing the \(p-27\) overlapping input bits in a physical case still makes the two lanes glue exactly. For \(p>37\), the upper shifted input and output contribution is zero past bit 63; the second addition carry at that boundary is discarded. The first three measurements fix a physical case and then a witnessed low-label prefix leaving 12 paired bit positions free. The last measurement fixes the upper 52 bits of the middle word and its carry boundary, leaving 4,096 actual starting words in the case. All full-word pairs in this last scope were independently checked against direct 64-bit multiplication.

| Precision per output | Distinct pairs tested | Zero-target hits at 4 / 8 / 12 / 16 rows | Viable-label tests certifying an absent 16-row target |
|---:|---:|---:|---:|
| 33 | 62,464 | 3,881 / 243 / 15 / 2 | 856 |
| 35 | 38,912 | 2,369 / 128 / 9 / 2 | 776 |
| 37 | 8,192 | 530 / 31 / 2 / 0 | 196 |
| 64 | 4,096 | 277 / 22 / 2 / 0 | 187,808 |

The full-word row illustrates the cost of late pruning: zero is correct, but finding it by this streaming product took more transitions than direct enumeration. [Extended precision implementation](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb3/extensions.py) · [All tested row counts](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb3/extensions.json)

### Character ranks after physical restriction

I flattened the signed language indicator, with zero on rejected pairs, across the paired low-prefix/high-suffix cut. Exact modular elimination used 3 and 65,521. Exact integer rank used integer nullvectors, structural saturation or FLINT integer rank. Singular values came from the matrix compressed by identical signed rows and columns, with square-root multiplicity weights. The approximation criterion is relative Frobenius error over the entire grid.

| Width | Flat shape | Exact real / mod 3 / mod 65,521 rank | Optimal ranks at 50%, 10%, 1% | Gaussian one-pass dimension / observed error |
|---:|---:|---:|---:|---:|
| 12 | 64² | 18 / 18 / 18 | 5 / 14 / 18 | 7 / 51.8% |
| 16 | 256² | 75 / 75 / 75 | 16 / 53 / 72 | 26 / 51.9% |
| 20 | 1,024² | 177 / 177 / 177 | 29 / 119 / 166 | 59 / 47.4% |
| 24 | 4,096² | 446 / 446 / 446 | 60 / 291 / 426 | 145 / 43.7% |
| 64 | 4,096² | 112 / 112 / 112 | 38 / 98 / 112 | 49 / 56.9% |

The last row uses 12 free paired bit positions above the fixed prefix, with the actual 64-bit constants. Its rank 112 is exact for that slice. It gives no upper bound on the whole 64-bit language. These results also show why transferring the unrestricted multiplier rank directly to the physical language would be unjustified. [Rank experiment](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb3/restricted.py) · [Modular eliminator](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb3/rank.cpp)

### A literal transfer through both rounds

I implemented an exact shared-seed transfer in addition to the compiled decision diagram. At tick \(t\), emit bit \(t\) of \(u,u+G\) with the addition carry. A length-\(a\) queue yields \(v_{t-a}\) on each branch, a residual multiplier carry emits \(y_{t-a}\), and a length-\(b\) queue yields \(w_{t-a-b}\). The second pair of multiplier carries then emits the two bits for the arbitrary full-word parity rows. Virtual top zeros drain each shift. Hash-equivalent tuples accumulate integer path counts. The transfer retains counts for **all** requested parity bins. This construction keeps first-round and second-round witnesses coupled throughout and bypasses an explicit offset loop.

There is an exact obstruction for this contraction order even with a single observation row. Just before the first output bit, after \(a+b\) real input bits, the left raw queue contains \(u_b,\ldots,u_{a+b-1}\); the left middle queue contains \(y\bmod2^b\). Invert \(K_1\bmod2^b\) to get \(v\bmod2^b\). Since \(a\ge b\), every \(u_{a+j}\) for \(j<b\) is in the raw queue, and \(u_j=v_j\oplus u_{a+j}\) recovers every missing input bit. **The queue pair is bijective on all \(2^{a+b}\) prefixes.** On the full production domain the literal joint table already has **exactly \(2^{57}\) states before one parity update**. Even a one-bit-per-live-state indexed materialization exceeds the memory budget. The queue values themselves fit in one word along an individually visited path. This establishes a width for this particular elimination order; other symbolic factorizations can avoid materializing it.

| Word / free seed bits | Rows | Peak joint states | Transitions, largest row set | Time, largest row set |
|---:|---|---:|---:|---:|
| 12 / 12 | 4, 8, 12 | 4,096 | 53,124 | 0.007 s |
| 16 / 16 | 4, 8, 12, 16 | 65,536 | 1,111,971 | 0.110 s |
| 20 / 16 | 4, 8, 12, 16 | 65,536 | 1,505,166 | 0.154 s |
| 20 / 20 | 4, 8, 12, 16 | 1,048,576 | 19,503,043 | 4.690 s |
| 24 / 16 | 4, 8, 12, 16 | 65,536 | 2,029,527 | 0.187 s |
| 64 / 16 | 4, 8, 12, 16 | 65,536 | 7,010,149 | 0.620 s |

Every true target count matched direct seed evaluation. The production slice used all 64 bits of both outputs; every one of its 65,536 free-prefix assignments survived as a distinct tuple at peak for all four register widths. [Shared-seed experiment](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb3/joint.py) · [Full-width layer counts](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb3/joint64_16.json)

## B. True seed blocks and the cost of self-reduction

I built a layered decision diagram for the **full two-round** seed predicate, with the same seed passed through both branches and with \(r\) dense full-word rows. The two observation halves were generated independently and each has full rank. Leaf values use the actual mixer. Interning pairs of children and storing their exact counts gives a query for an aligned block of \(2^k\) consecutive seeds in \(d-k\) child lookups and one count lookup, where \(d\) is the number of free seed bits. All block counts at the queried depth were checked against the accumulated per-level totals. A separate NumPy implementation exhaustively verified every reported full-seed root count, including all four 64-bit projections over the entire production slice. [Independent audit](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb3/audit.py) The build evaluates all \(2^d\) seeds and visits \(2^d-1\) internal positions. A cheap query after this preprocessing supplies no first-query asymptotic improvement.

| Width / free bits | Empty blocks at \(k=r\), for 4 / 8 / 12 / 16 rows | Full 16-row hits | Build time including truth | Time to query all 16-row blocks |
|---:|---|---:|---:|---:|
| 12 / 12 | 101 / 7 / 1 / — | — | — | — |
| 16 / 16 | 1463 / 94 / 7 / 0 | 1 | 3.3 ms | 6.4 µs |
| 20 / 20 | 23459 / 1544 / 108 / 6 | 17 | 15.2 ms | 13.9 µs |
| 24 / 24 | 373248 / 23940 / 1519 / 98 | 233 | 305.8 ms | 21.3 µs |
| 64 / 24 | 373530 / 24009 / 1464 / 101 | 254 | 254.3 ms | 13.7 µs |

Each denominator equals \(2^{d-r}\). In the 64-bit case all 256 blocks of \(2^{16}\) were queried. Exactly 101 were empty; the whole \(2^{24}\)-seed slice contained 254 hits. For four rows every 256-seed block in that slice contained a hit. A perfect partial count has no rejection power on a block containing even one projected hit.

**How often can any exact partial count reject a large block?** For any preselected set of \(S\) distinct output pairs, draw a uniformly full-rank \(r\)-row observation on the paired output space and an independent uniform target. This is also the marginal distribution of the first \(r\) rows of a uniformly full-rank larger observation. A given pair hits with probability \(p=2^{-r}\). For two distinct pairs in a \(d\)-bit ambient space, the probability their difference is in the kernel is \((2^{d-r}-1)/(2^d-1)\le p\). Thus the pair's hit indicators have nonpositive covariance, and the hit count \(X\) has variance at most \(Sp(1-p)\). The one-sided variance bound gives

\[
\Pr[X=0]\le\frac{2^r-1}{S+2^r-1}.
\]

No independence between mixer outputs is required. Distinct raw seeds always give distinct output pairs because either branch alone permutes the seed. For \(r=16\), an exact zero oracle rejects a fixed \(2^{30}\)-seed block with probability below \(2^{-14}\); on \(2^{51}\) distinct pairs the bound is below \(2^{-35}\). By linearity the same upper bounds apply to the expected rejected fraction of a preselected equal-size partition. This quantifies a limitation even if a partial count were free. The averaging assumptions matter for matrices or blocks chosen to expose a particular parity, or for adaptive partitions.

**A from-scratch zero certificate on real seed blocks exists for structured dense matrices.** I constructed full-rank matrices with **both halves invertible** and every original row dense, whose first two rows XOR to the paired bit \(x_{L,0}\oplus x_{H,0}\). Choose an affine raw-seed cube where the carries of \(u+G\) through bit \(a+b\) and the bottom \(b+1\) bits of \(A_a(u)\) are fixed. Each carry mismatch pins one raw input bit; at every match the carry is independent of that bit. Thus the low bits of both first XOR-shifted words are fixed, which fixes both output low bits. XOR the two observed RHS bits and compare with this single fixed parity. The conflict rejects the entire cube. These cubes have respectively **3, 5, 6, 7 and 20 free raw seed directions** for widths 12, 16, 20, 24 and 64. I exhaustively checked the full \(2^{20}\)-seed production cube. Certificate checking from its defining linear constraints costs polynomial work in the word width, or constant word work once the common low-bit implication is given. This provides a concrete sublinear zero test on a million true seeds without a truth-table build.

If the right observation half may be singular, another full-row-rank dense example exposes \(x_{L,0}\) by XORing two rows. Fix \(A_a(u)\bmod2^{b+1}=0\). Exactly \(2^{n-b-1}\) seeds satisfy this constraint, and their left output low bit is zero. The 64-bit cube has **36** free directions; direct reduced-width enumeration and 4,096 production samples supplement the proof. Both examples rely on a designed row-space implication. The generic full-word runs above had no such premise. [Matrices, raw directions and verification](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb3/certificates.py) · [Certificates](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_comb3/certificates.json)

## C. Composition with the dense high-half map

There is a useful exact symbolic composition for **one high-half character**. For \(\gamma\) on \(x_{H,\rm hi}\), let \(v=B_{01}^{-T}\gamma\). Pulling the character back gives a constant sign from \(v\cdot t_{\rm lo}\) times masks \(v\) on \(x_{L,\rm lo}\) and \(B_{00}^Tv\) on \(x_{H,\rm lo}\). This is precisely the two-sided character contraction above. The pullback of the linear map itself costs only binary linear algebra. Jointly materializing the high-half distribution can entail many characters.

Let \(L\) be any set of distinct low input pairs. Multiplication by the odd constant gives a bijection to low output pairs. Suppose \(B_{01}\) is invertible. Each low output pair fixes a unique high pair. If \(\eta=\operatorname{nullity} B_{10}\), a high pair has at most \(2^\eta\) low preimages: the high equations prescribe \(B_{10}x_{H,\rm lo}\), and then the low equations determine \(x_{L,\rm lo}\). The restricted incidence matrix between low pairs and high pairs has one 1 per row and disjoint, nonempty supports for its occupied columns. This proves

\[
\operatorname{rank}_{\mathbb F} = |\operatorname{image}(L)| \ \ge\ \lceil |L|/2^\eta\rceil
\]

over **every field**, including characteristic two. Its squared singular values are the preimage counts, each at most \(2^\eta\). Retaining 99% of squared Frobenius mass therefore needs at least \(\lceil .99|L|/2^\eta\rceil\) components. If \(\eta=0\), the cut contains an actual identity minor of size \(|L|\), and its nonzero singular values equal one.

Way 1 certified a union size of at least \(\lceil467480631616024256^2/506668177500346076\rceil=431323991994677239\). Trial zero has ranks **32, 31** for \(B_{01},B_{10}\). Applying the theorem gives the \(2^{57.58155}\) lower bound in the opening paragraph. With both off-diagonal blocks invertible, rank is at least \(2^{58.58155}\). Either rank exceeds \(2^{55}\) explicitly indexed coefficients, even if the automaton generating the low pairs is tiny. An implicit reversible circuit can represent a huge identity cheaply, so this rank does not bound arbitrary algorithms or work in equivalent seed evaluations.

For the map retaining **only** \(x_{H,\rm hi}\), use the same proof with a maximum preimage size of \(2^m\). The certificate gives at least **100,425,443** occupied high words at width 64, with an absolute upper bound of \(2^{32}\). It would be incorrect to attribute a \(2^{58}\) rank to this single-output map. As a direct test I generated dense invertible matrices with both off-diagonal blocks invertible and measured the two maps on the physical sets.

| Width | Low pairs | Distinct high \(H\) words | Distinct high pairs / exact cut rank |
|---:|---:|---:|---:|
| 12 | 744 | 64 | 744 |
| 16 | 9,504 | 256 | 9,504 |
| 20 | 38,312 | 1,024 | 38,312 |
| 24 | 464,704 | 4,096 | 464,704 |
| 64, fixed prefix slice | 148,480 | 148,480 | 148,480 |

No exact transform across the entire block of \(2^{30}\) offsets was obtained. The 8,192-offset experiment yields a certified lower bound on the block's completion-cut rank without timing a full-block character sum.

The union certificate imposes first-round *attainability of each offset*, followed by the projected second-round language. It has not already intersected the two rounds on the common intermediate word. Polynomial ideals, different tensor orders and a direct count that never materializes the low/high incidence factor remain outside the lower bound.

## Reproduction and scope

Run these commands in this directory. Python uses NumPy; the optional exact integer-rank cross-check at widths 20 and 24 uses python-flint. The C++ kernels require C++20. Prior artifacts supply only the physical-language definitions, trial instance convention, offset count and 8,192-language union certificate.

```sh
g++ -std=c++20 -O3 -march=native -Wall -Wextra transfer.cpp -o transfer
g++ -O3 -std=c++20 -Wall -Wextra -shared -fPIC rank.cpp -o rank.so
python widths.py > widths.json
OPENBLAS_NUM_THREADS=1 python contractions.py 12 16 20 24 64
OPENBLAS_NUM_THREADS=1 python full_union.py 12 16 20 24 64
OPENBLAS_NUM_THREADS=2 EXACT_RANK=1 python restricted.py 12 16 20 24 64
OPENBLAS_NUM_THREADS=1 python certificates.py
OPENBLAS_NUM_THREADS=1 python extensions.py
OPENBLAS_NUM_THREADS=1 python joint.py 12/12 16/16 20/16 20/20 24/16 64/16
OPENBLAS_NUM_THREADS=1 python audit.py
```

Times are single-machine elapsed measurements on a Ryzen 7 7800X3D with concurrent research processes and include no conversion from NTT butterflies to seed evaluations. The 64-bit true-seed decision diagram fixes the upper 40 input bits. The two-branch projected experiment fixes 20 low bits of each branch and one physical overlap/carry case. Only the single-branch transform, union DFA, multiplier widths, symmetry, and completion-cut certificates apply to the full specified domains at width 64. None establishes the sought total-work bound for arbitrary dense observations.

[Way 1 physical languages and union proof](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way1/REPORT.md) · [Exact intersection moments](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way1/block_union64.jsonl) · [Track 2 shared intermediate requirement](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_track2/REPORT.md) · [Way 3 dense observation cut](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_way3/REPORT.md) · [Track 3 transform probes](/home/Matthew/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/10d0f461-f145-4f1b-8dcb-e8156e8445f6/scratch/xsetseed_astra_track3/REPORT.md)
