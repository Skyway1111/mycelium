# Wave 9A · Adaptive reporting in physical mixer tiles

**The four-letter and cube-edge tensors occur in a legal physical tile on the Wave 5A denominator family. A second legal tile realizes inner product modulo 15. Both restricted graphs have exact input-dependent reporters taking near-linear time in the full tile side length plus output.** The uniform-target exponent for arbitrary inputs remains open below $113/128$.

- In the first tile every pair of distinct same-side completions is separated by more than $W$. Every accepted witness has circular error **exactly $W/2$**. A fixed pure-bucket index for the embedded cube has optimal mean load $2^d$. At the full cut, a stride-independent reporter handles the entire one-varying-mask family in $O^*(N+Z)$.
- For adaptive reporters that certify an empty physical join by explicitly covering one side with empty circular intervals, the tight certificate size is $\Theta(N^2)$. This holds on a $1-2^{-\Omega(n)}$ fraction of (target, tile) pairs of one graph family at both proposed growing cuts. Endpoints may be chosen after seeing both lists.
- The composite-modulus submatrix has ordinary matrix rank $\Theta(2^d)$ for its $0/1$ entries in **every characteristic**. It has strict real sign rank $2^{\Omega(d)}$ and raw-bit probabilistic degree of order $\min(d,\sqrt{d\log(1/\epsilon)})$ over every prime field at small error. Arbitrary groups admit an exact residue-table reporter. A complementary half-coordinate partition even lowers every block's field rank to at most 15. A growing-prime $\mathrm{AC}^0[p(n)]$ obstruction for the deterministic predicate is impossible with unrestricted polynomial-size circuits.

## Problem and accounting

Put $P=2^n$, $a=\lfloor(30n+32)/64\rfloor$, $b=\lfloor(27n+32)/64\rfloor$, $A_j(v)=v\oplus(v\gg j)$, $F=K_2 A_b K_1 A_a$. Word multiplication is modulo $P$. The task is to list every $u$ with $M'_LF(u)\oplus M'_HF(u+G)=t$ for arbitrary odd $K_1,K_2$, arbitrary $G$, rank-$n$ observation and uniform $t$. Let $I=K_1^{-1}$, $J=K_2^{-1}$, $Y(x)=A_b^{-1}(Jx)$, $v(x)=IY(x)$, and $W=2(2^{n-a}-1)$. The necessary deterministic interval test is $\|v_H-v_L-G\|_P\le W$, where $\|z\|_P=\min(z\bmod P,-z\bmod P)$.

A zero-overlap tile has $N=2^k$ distinct low-word anchors per side in our examples. The **existential** test frees each of the two top digits independently. In the **deterministic** test they are supplied by the affine chart. The solver checks the actual seeds at candidate chart points. A low anchor's completions form one part of a partition because the inverse word maps are permutations. A side with $N$ distinct anchors covers $N^2$ words. The partition of all $P$ words uses all $2^{n-k}$ distinct low anchors.

There are $2^{n-2k}$ zero-overlap tiles. For an $O^*(N^\alpha+Z)$ reporter its input term beats the old bound when $\alpha<2-a/(4k)$ with constant slack. Here $Z$ counts distinct candidate pairs. At $k=10n/64$ the threshold is $1.25$, and at $11.37n/64$ it is approximately $1.3404$. A worst-tile tensor bound leaves target averaging to be justified. [Wave 8A](../xsetseed_astra_w8_zeta/REPORT.md) · [Wave 8B](../xsetseed_astra_w8_detlift/REPORT.md)

## 1. A fixed-stride physical tensor on a good denominator line

Take $m=2^{n-k}$, $B=2^b$, $s=n-k-b$, $h=\min(k,n-2b)$, $c=k-h$, $s_2=\max(0,n-k-2b)$. The three copied windows are disjoint in these cuts. Use low pre-shift words $w_0=A_b(A2^s)$ for $k$-bit masks $A$. Their completions in the raw $Y$ coordinate are exactly
$$
 mT+2^s(T\oplus A)+2^{s_2}(T\gg c),\qquad 0\le T<N.
$$
Choose $K_2\equiv1\bmod m$, for instance $1+2^{n-1}$. The low output words form a binary $k$-space $U$. On each branch use independent $p,q\in U$ as own low labels, the other index as its top digit through a binary isomorphism, and the same $n-2k$ free coordinates in a low complement. Both projections of this $n$-dimensional graph are bijective. It supplies a full-rank observation with invertible halves and zero overlap. All cleared words on the displayed lists are zero. There is one occupied cleared cell on each side, including when the right cell key absorbs $G$.

### Separation lemma

Let $L=\lfloor a/4\rfloor$. For $L\le k\le 2L-\eta n$ with fixed $\eta>0$ and nonempty range, one strengthened Wave 5A denominator line and lift work at all cuts. Let both masks and an integer $0\le D<N$ be divisible by $2^c$. Set $G=I2^sD+W/2\bmod P$. The physical interval test accepts a completion pair exactly when
$$
 T_H=T_L,\qquad (T_H\oplus A_H)-(T_L\oplus A_L)=D
$$
as an integer equality. Its residual then equals $-W/2\bmod P$.

Use a prime $Q=2^{2L-o(n)}$ and primitive $1\le r_1,r_2\le\lfloor\sqrt Q\rfloor$ with $r_1$ odd and $r_2$ even. Let $QI_0=Br_2+r_1\bmod B^2$, $0\le I_0<B^2$, and $I=I_0+B^2v$, $0\le v<2^{n-2b}$. Define $P_2=(QI-Br_2-r_1)/B^2$ and $P_1=BP_2+r_2$. Modulo $Q$, $P_1=-r_1/B$ and $P_2=(P_1-r_2)/B$. Thus $(P_1,P_2)$ depends projectively and injectively on the primitive direction. Distinct primitive candidates have cross determinant of magnitude below $Q$.

For the good-line condition, if there are $S_0=2^{o(n)}$ forbidden sparse $L$-bit prefixes, take $Q$ between $X$ and $2X$ for $X=\lfloor4^L/(4096S_0^2)\rfloor$. At most $4S_0^2Q^2/4^L\le Q/512$ directions have a nonzero point with two forbidden prefixes, since each interval contains at most $2Q/2^L$ residues. Apply this to the invertibly transformed direction $(P_1+P_2,P_1-P_2)$. There are at least $(1/72-o(1))Q$ primitive candidates. The parity count is $Q/4-O(\sqrt Q)$ and common odd divisors discard at most $Q\sum_{j\ge1}(2j+1)^{-2}$. Bound the sum by telescoping $1/(4j(j+1))$ and retain the first-term difference $1/8-1/9$. [Wave 5A prefix condition](../xsetseed_astra_w5_omegak/REPORT.md)

Write $x=T\oplus A$, $y=T\gg c$, $\delta t=T_H-T_L$, $\delta x=x_H-x_L-D$, $\delta y=y_H-y_L$. The rational phase numerator modulo $QN$ is
$$
 QI\,\delta t+P_1\delta x+2^cP_2\delta y.
$$
If it vanishes, reducing modulo $2^c$ fixes the difference of the two clipped tails to zero. Indeed $\delta t,\delta x$ have identical low residues, and $QI+P_1\equiv r_1+r_2\bmod 2^c$ is odd when $c>0$. Divide by $2^c$. With $t'=\delta y,\ x'=\delta x/2^c$ the remaining equation is
$$
 (QI+P_2)t'+P_1x'=0\bmod Q2^h,\qquad |t'|<2^h,\quad |x'|<2^{h+1}.
$$
A nonzero such pair spoils at most one primitive direction modulo $Q$, since both bounds are $o(Q)$. For that direction the fraction of lifts satisfying the equation modulo $2^h$ is at most $\gcd(t',2^h)/2^h$, including $t'=0$. The coefficient of $v$ modulo $2^h$ is $Qt'$ and $v$ ranges uniformly over all residues there. Summing the fraction over $t'$ costs $O(h+1)$ by 2-adic valuation. The exclusions cost $O((h+1)2^h)$ direction-equivalents per cut. Summing over all cuts gives $o(Q)$ since $h\le n-2b=(10/64)n+O(1)$. A positive fraction of directions and lifts remain in this counting measure. The resulting $I$ are distinct since $QI\bmod B^2$ recovers the primitive pair. Excluding all $K_1<2^L$ still leaves choices.

The circular error from replacing the physical phase by the rational one is at most
$$
 E=\frac{P}{Q}\left(\frac{2r_1}{B}+\frac{Br_2+r_1}{B^2}\right)=o(W).
$$
Indeed $I/B=P_1/Q+r_1/(BQ)$, $I/B^2=P_2/Q+(Br_2+r_1)/(B^2Q)$, $|\delta x|<2N$, $|\delta y|<2^h$, and $a-b<L-\Omega(n)$. A nonzero rational phase has circular word distance at least $m/Q\gg W$ from zero. Subtracting $W/2$ still leaves distance greater than $W$. Zero phase forces $t'=x'=0$ and equal tails, hence $\delta t=\delta x=\delta y=0$, proving the lemma.

### Four letters, twelve edges and disjointness

Put $e=\lfloor h/3\rfloor$ and $D=\sum_{i<e}2^{c+3i}$. In each three-bit digit give $A_L$ low bit zero, $A_H$ low bit one, and let the two high bits on either side be its four-letter symbol. Set unused mask bits to zero. With a common $T$ the signed local digit difference is odd and between $-7$ and $7$. The only alternative to local difference $+1$ with zero entering carry is $-7$. The resulting carry of $-1$ would require an even difference in the next active digit. It also fails the final boundary, since the unused high bits are identical. Each digit must have difference $+1$.

For consecutive three-bit integers without overflow the possible XORs are $1,3,7$. The sole forbidden odd mask is $5$. The letter indices conflict exactly if their XOR is $2$. Relabeling the right alphabet makes this equality. The choices of common $T$ in different digits are independent, proving the physical minor $(J_4-I_4)^{\otimes e}$. In fact **every two distinct completed words on one side are farther apart than $W$** on these lists. Apply the same rational-kernel proof with $D=0$ and no stride adjustment. Equality forces identical $T,x$, which recovers $A=T\oplus x$. Otherwise the spacing is at least $m/Q-E\gg W$. Each positive relation is witnessed at a common $T$. At each fixed $T$ the local arithmetic condition determines at most one opposite mask. The graph arises as a union of matchings.

Cube edges are partial assignments in three binary coordinates, with exactly one wildcard. Two edges intersect iff there is no coordinate with opposing fixed bits. In the four-letter inequality alphabet encode $0,1,*$ on the left by $0,1,2$, and on the right by $1,0,3$. Three inequality coordinates therefore implement the twelve-edge graph, giving dimension $d_C=\lfloor h/9\rfloor$. A two-letter restriction with one forbidden pair independently gives $e$-bit disjointness.

The cube matrix has real rank $12^{d_C}$. Locally it is $V^\top V-I$ for vertex-edge incidence $V$. The spectrum of $VV^\top=3I+A_{\rm cube}$ consists of $6,4,2,0$, so $V^\top V-I$ is nonsingular. Deterministic communication requires at least $\log_2(12^{d_C})$ bits by the monochromatic rectangle bound. The optimal fixed pure-rectangle load is $2^{d_C}$. Weight meetings of distinct local edges. On a true rectangle this weighted matrix has operator norm at most two. A singleton sees at most four other edges. Rectangles with both sides of size at most two have Frobenius norm at most two. If one side has at least three and both have at least two, the other side cannot contain disjoint edges, since these have at most two connectors. An adjacent pair forces the first side into its three-edge star, and only that star meets all three. Its off-diagonal adjacency has norm two. Tensor and restrict to bound the weighted coverage of any rectangle by $2^{d_C}\sqrt{|X||Y|}$. Summing over the $48^{d_C}$ weighted pairs and applying AM–GM gives mean load at least $2^{d_C}$ on uniform cube-edge words. Common vertex tags attain equality. The transferred dimension is smaller than Wave 8A's unrestricted synthetic dimension.

**An adaptive positive case on the whole tile.** At an unclipped cut $c=0$ let all $k$ first-mask bits vary. The entire fixed-stride physical tile satisfies
$$
 (A_L\oplus A_H)\in\{z\oplus(z+D):0\le z<N-D\}.
$$
For arbitrary subsets this admits an $O(kN+kZ)$ reporter. Build a low-bit-first trie of the supplied right masks. At depth $i$ store, for every left suffix, the set of incoming addition carries that can reach a supplied right leaf with terminal carry zero. With incoming carry $g$ require the difference bit $m_i=D_i\oplus g$. If $D_i=g$, the outgoing carry is $D_i$. Otherwise either outgoing carry is possible by choosing $z_i$. Union the child preimages. There are at most $2^i2^{k-i}=N$ entries per depth. Query with carry zero, descending only into children admitting a complete match. Every visited live node has a reported descendant. Store duplicate labels at the leaves.

For any fixed relation between two alphabets of size $A$, the same suffix table without carries reports its coordinatewise tensor in $O^*(A^d+N+Z)$. Embedding the entire tensor in one $N$-by-$N$ tile requires $A^d\le N$. Such a tensor alone consequently gives no superlinear adaptive lower bound. Embedding selected sparse lists from a larger alphabet of words, or processing the rest of a tile containing only a minor, poses a different problem. [Grouped reporters](group_join.py)

### Arbitrary stride on the same physical family

The carry reporter extends to **every $G$**, with all first-mask bits free, a constant cleared word per side, and zero second mask. On the good-line family its worst-case time is $O^*(N+Z)$ at the full cut and $O^*(2^c(N+Z))$ at the clipped cut. In particular this gives an output-sensitive exponent of one at the full $k=10n/64$ cut on these physical tiles. This companion uses the single varying mask. A general tile has two varying masks and nonconstant cleared words.

Absorb the cleared difference into a stride $G'$. A rational grid point within $W+E$ of $G'$ is unique because $m/Q>2(W+E)$. Round $G'QN/P$ cyclically to the nearest integer numerator $z$ and reject it if it fails the distance bound. Write $C=2^c,H=2^h$ in this paragraph. Split the top digit and the first XOR digit into their low $c$ bits and upper $h$ bits. Their signed low differences $l_t,l_x$ each lie in $(-C,C)$ and obey
$$
 QI l_t+P_1 l_x=z\bmod C.
$$
Odd $QI$ leaves at most two $l_t$ per $l_x$. For each of these $O(C)$ pairs, the signed upper differences $t',x'$ must satisfy
$$
 (QI+P_2)t'+P_1x'=(z-QI l_t-P_1l_x)/C\bmod QH,\qquad |t'|,|x'|<H .
$$
Scan $t'$ and solve for $x'\bmod Q$ using $P_1\ne0\bmod Q$. The full congruence and the actual circular distance can then be checked in polynomial time per proposal. This scan costs $O^*(CH)=O^*(N)$. For fixed low differences the signed upper domain partitions into four boxes of side length $H$. Each contains at most one solution by subtracting two solutions and applying the homogeneous kernel exclusion proved above. Keep at most $O(C)$ candidates in total.

For each candidate the pair test is simultaneous addition of its two signed differences to $T_L$ and $T_L\oplus A_L$, separately on the low and upper chunks. A four-state automaton keeps the two incoming carries. Choose the next $T_L$ bit, compute both sum bits, and check that their XOR equals the right mask bit. At a chunk boundary require the two outgoing carries to be the signs of their signed differences (one for a negative displacement represented modulo the chunk width). Reset for the next chunk. This enforces the exact integer differences without accepting a spurious wrap. The suffix-trie algorithm stores the four-bit entering-state mask per node and left suffix. One candidate therefore costs $O^*(N+Z_i)$, where each of its $Z_i$ accepted pairs belongs to the true output. Deduplicate across candidates to obtain the bound. In the full case only a constant number of candidates occur for the entire pair of input lists. The clipped bound includes repeated reporting across candidates. The implementation shares suffix tables for right trie nodes with identical child subtrees, keeping leaf postings separate. On a complete right list all nodes at a depth have the same suffix language, so a candidate takes exactly $2N-1$ distinct table entries.

The stride-independent implementation was tested with random first masks, including arbitrary clipped tail bits, at native $k=9,10,11$. At each cut the word-arithmetic oracle checked one pair of 40-entry lists at five strides. These include both signed interval boundaries, wraparound, equal top digits, a random stride, and clipped instances with several candidate difference tuples. All 24,000 pair decisions agreed. [Stride-independent reporter](denominator_join.py) · [Comparisons](denominator_join.jsonl)

A separate full-list check compared each reported pair set to an independent sweep over all physical completions. These strides were chosen to put a true witness at the signed radius boundary. At the full native cut, 2,047 distinct suffix entries sufficed to recover 39 pairs among 1,048,576. Entries exclude the congruence scan, trie construction, searches and emission.

| $k$ | Physical anchor pairs | Recovered difference tuples | Distinct suffix entries | Reported pairs |
|---:|---:|---:|---:|---:|
| 9 | 262,144 | 1 | 1,023 | 39 |
| 10 | 1,048,576 | 1 | 2,047 | 39 |
| 11 | 4,194,304 | 5 | 20,475 | 161,544 |

The clipped run includes cross-tuple deduplication. [Full pair comparisons](denominator_full.jsonl)

### Physical word checks

One native inverse multiplier $I=31489458901606399$ works at $k=9,10,11$ with $Q=8191,r_1=1,r_2=32,v=1$. All three $64$-by-$64$ four-letter submatrices, each with three tensor coordinates, were checked against sorted, independently completed physical words. Every one had 1,728 positive pairs out of 4,096. Every positive witness had distance $17,179,869,183=W/2$. The proved lower bounds on false distances exceed $4.38\times10^{12},2.18\times10^{12},1.08\times10^{12}$, respectively. The finite checks certify constant-prefix exclusion, the complete bounded rational-kernel exclusion and the circular error budget. The asymptotic theorem imposes sparse-prefix exclusion. [Verifier](certificates.py) · [Certificates](certificates.jsonl)

## 2. The cost of adaptive intervals on the actual word circle

An empty-join certificate in this section is an explicit family of circular intervals covering all left completed residues, each interval disjoint from the radius-$W$ enlargement of the shifted right set. Intervals may overlap, have arbitrary endpoints, and be chosen with full access to the two sides. This model includes certifying all left points by gaps in the sorted union of right completions. It charges each explicit interval once. A symbolic progression describing many intervals for one price falls outside the model.

Let $2k<b-\Omega(n)$ and $2k<a-\Omega(n)$, as at the proposed full and clipped cuts. Choose $K_1=-1\bmod P$, any growing $K_2\equiv1\bmod m$, $S=2^{n-2k}$, and $G=S/2$. Use the preceding swap chart with low generators $A_b(pS)$, $0\le p<N$. At the zero base the complete words in the raw $Y$ coordinate are
$$
 mT+pS+\ell(T), \qquad 0\le p,T<N,\qquad 0\le \ell(T)<2^{n-b}.
$$
Here $\ell(T)$ consists of the lower inverse-shift copies of the top digit. All $N^2$ same-side points are distinct. Successive gaps inside a top block are $S$, and the cyclic seams between top blocks are within $2^{n-b}$ of $S$. Negation preserves distance and reverses the circle. A translate by $S/2$ therefore strictly interleaves the two sets, with minimum cross distance at least $S/2-2^{n-b}>W$ for large widths. Every empty interval covers at most one left point. Exactly $N^2$ are necessary and sufficient. At native $k=9,10,11$ these empty tiles require respectively $262,144$, $1,048,576$, and $4,194,304$ intervals. The verifier checks the endpoint words of every top block and the exact arithmetic progression between them. [Finite cyclic gaps](certificates.jsonl)

**Uniform-target bound.** For every base, the arbitrary top digit and the independent $pS$ supply precisely one point of each aligned length-$S$ bin in the raw $Y$ coordinate. The other bits undergo an XOR translation. In particular high bits of the remainder modulo $S$, at positions $[n-b,n-2k)$, are fixed on each side throughout the tile. Write these fixed multiples of $V=2^{n-b}$ as $C_L,C_H$. A necessary condition for a nonempty tile is
$$
 \|C_H-C_L+G\|_S\le W+V .
$$
Choose a uniform target and a uniform point in its graph fiber, which also selects a uniform tile at that target. The two output words are independent uniform words, since full-rank fibers have the same size and partition word-pair space. Undoing $J$ and $A_b$ preserves that law. Reading the two fixed middle remainders at this point makes $C_H-C_L$ uniform on the multiples of $V$ modulo $S$. Consequently the fraction of nonempty tiles is $O((W+V)/S)=2^{-\Omega(n)}$.

On any empty tile an arc avoiding the shifted right set has length at most $2S$ because there is one right point per bin, also after a common rotation of its bins. Such an arc intersects at most four aligned left bins, each containing one left point. At least $N^2/4$ intervals are necessary. Singletons always suffice on an empty tile. This proves tight $\Theta(N^2)$ target-mean interval-certificate size if empty tiles are charged and nonempty ones cost zero. Over all tiles the charge is $\Omega(2^n)$. The short-rational multiplier in this theorem admits a faster symbolic solver in Wave 7B. It illustrates exactly which representation the lower bound prices. [Short-rational solver](../xsetseed_astra_w7_primal/REPORT.md)

### An exact adaptive reporter for unrestricted physical anchors

The prototype caches the sorted modular offsets of a completion shape, keyed by the bits of the zero-top inverse shift inside the variable windows. The remaining cleared bits contribute a unary arithmetic translation. For the full cut there are at most $4^k$ shapes of $2^k$ points each. The clipped cut has fewer. Within a tile only shapes actually encountered are constructed.

Let $B_0=2^{\lceil\log_2(W+1)\rceil}$. Put the shifted right residues $v_H-G$ into conceptual bins of width $B_0$. A true pair shares a bin in at least one of the three passes on left residues $v_L,v_L+B_0,v_L-B_0$. Recursively bisect the word circle on aligned boundaries. At a node retain only the nonempty sorted shape slices on each side, locating a split by binary search within each slice. Prune a one-sided interval. When the two actual point counts have product at most 32, or the final bin is reached, check original circular distances and deduplicate label pairs. All three passes are exact even across the word boundary. Shared chart directions are restored before verifying the actual seed. Preprocessing and repeated node visits each incur work. [Implementation](reporter.cpp)

The first native translate per cut uses Wave 8A's physical swap chart, production multipliers and stride, and its exact three-axis cell assignment. The $k=10,11$ entries are also the full common-cell lists. The reference generates every physical completion from the original word and performs an independent sorted three-range sweep. The complete pair sets, across all aliases and signed noise values, agree.

| $k$ | Scope | Left × right | Live node visits | Anchor records visited | Residue comparisons | Distinct pairs |
|---:|---|---:|---:|---:|---:|---:|
| 9 | Full tile | 512 × 512 | 392,977 | 12,754,842 | 2,943,062 | 112 |
| 9 | Largest common cell | 356 × 349 | 268,753 | 8,194,796 | 2,046,179 | 45 |
| 10 | Full tile / common cell | 1,024 × 1,024 | 1,573,149 | 57,525,481 | 11,758,086 | 1,714 |
| 11 | Full tile / common cell | 2,048 × 2,048 | 6,292,650 | 255,933,733 | 47,091,882 | 23,181 |

At $k=10$, $N^{1.25}\approx5,793$. A warm shape catalog still leaves tens of millions of visits. These are measurements of this subdivision method, with one translate per native cut. The tests at every integer width 12–24 traverse 208,640 tiles, report 9,388,906 distinct within-tile anchor pairs in total, and match complete forward seed enumeration in **13/13** cases, with 16 solutions. Even-width observations have invertible halves. The odd-width observations have singular halves and include shared directions. Targets are planted every third width and drawn pseudorandomly otherwise. [Chart inputs](native_cells.py) · [Native measurements](native.jsonl) · [Small-width solutions](small.jsonl)

## 3. A physical inner product modulo 15

Take $K_1=15(1+2^b)$, $K_2=J=1+2^{n-1}$. For $1\le k\le n/2$ start blocks at $j_i=n-k+4i$ and use all $i\ge0$ with
$$
 j_i\le\min(n-k+\min(k,b)-3,\ n-a+b+2).
$$
Let $d$ be the number of blocks and $u_i=j_i-b\ge0$. The bound reserves three bits per block, separates the three bands of positions and leaves the word-error margin. This gives $d=\Theta(n)$ whenever $\min(k,b)$ and $k-(a-b)$ have positive linear slack. In particular it includes the proposed small and large cuts. The numerical checks use $k=b$.

For input bits $x=p_i,y=q_i$, use the following local **pre-shift** $w=Jx_{\rm output}$ digits, all XORs bitwise. A term such as $3x$ repeats the one bit in the two set positions of 3.

| Start bit | Left digit | Right digit |
|---|---|---|
| $j_i$ | $2\oplus3x\oplus y$ | $3\oplus x\oplus7y$ |
| $u_i$ | $6\oplus4x$ | $6\oplus4y$ |
| $u_i-b$ | $4\oplus6x$ | $5\oplus2y$ |

Clip the bottom digit to the word by dropping positions below zero. All unused bits are zero. Undoing the shift leaves the top digits as displayed. At $u_i$ the decoded digits are $4\oplus7x\oplus y$ and $5\oplus x\oplus3y$. At $u_i-b$ both decode to $x\oplus y$, with the same clipping. No fourth copy survives since $3b\ge n$. In order $(x,y)=(0,0),(0,1),(1,0),(1,1)$ the top left/right integer values are $(2,3,1,0)$ and $(3,4,2,5)$. The middle left/right values are $(4,5,3,2)$ and $(5,6,4,7)$. In both bands the signed difference is $1+4xy$ on all four inputs. The decoded bottom difference vanishes.

The bits at $u_i+2$ are private independent low pivots. Opposite-side variations have independent top columns. Complete each cross map to a basis of the top $k$ bits, extend the private low columns to $k$ independent low vectors, and use the remaining $n-2k$ low directions for a common index. This is an affine $n$-space with both projections bijective and zero overlap. Applying the binary-linear $K_2$ preserves these facts and the low-word location of the pivots. Fixing the extra coordinates recovers exactly the displayed submatrix.

Put $C=\sum_i2^{u_i}$, $U=\sum_i2^{u_i}p_iq_i$ and $G=C/15\bmod P$. The true signed difference is
$$
 Y_H-Y_L=(1+2^b)(C+4U),\qquad v_H-v_L-G=4U/15\bmod P.
$$
All $2^{u_i}$ are congruent to the same unit modulo 15 because $2^4=1\bmod15$. Consequently $15\mid U$ iff $\sum p_iq_i=0\bmod15$. For $d>0$, $U\le C<(16/15)2^{u_{d-1}}\le(64/15)2^{n-a}$. Thus $4C/15<W$ and $(P-4C)/15>W$ for $n\ge12$ ($a\ge6$). In the divisible case $4U/15$ is an ordinary small integer. Otherwise any signed representative $v$ satisfies $15v=4U+lP$ for a nonzero integer $l$, so $\lvert v\rvert\ge(P-4C)/15$. This proves the **true circular predicate** on every pair.

| $n$ | $k$ | $d$ | Direct word-pair checks | Positives in checks | Checked positives of weight ≥15 | Pairs certified by composition |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 27 | 7 | 16,384 | 2,187 | 0 | $4^7$ |
| 96 | 41 | 10 | 8,544 | 504 | 0 | $4^{10}$ |
| 128 | 54 | 13 | 8,640 | 241 | 0 | $4^{13}$ |
| 160 | 68 | 16 | 8,736 | 142 | 32 | $4^{16}$ |
| 320 | 135 | 31 | 9,216 | 117 | 84 | $4^{31}$ |

The all-pairs machine certificate checks all four assignments at **each** position after forward multiplication by $K_2$ and actual inverse decoding, disjointness of their decoded bit supports, and both integer margin inequalities. Disjoint supports allow the certified integer differences to add. The direct checks exhaust through $d=8$ and otherwise use a fixed sample plus probes at every intersection weight. At $n=160$ the predicate already accepts weight 15 and rejects weight 16. The same program checks the small widths 12–24. [Code](certificates.py) · [Counts](certificates.jsonl)

### Exact degree and rank over every field

Write $z_i=p_iq_i$ and $f(z)=[15\mid |z|]$. Its unique multilinear Boolean-cube polynomial is $\sum_S c_{|S|}\prod_{i\in S}z_i$ with
$$
 c_j=\sum_{0\le l\le j,\ 15\mid l}(-1)^{j-l}\binom jl,\qquad
 \sum_{j\ge0}c_j X^j=\frac{(1+X)^{14}}{(1+X)^{15}-X^{15}} .
$$
Möbius inversion gives the coefficient formula. Summing $\sum_{j\ge l}(-1)^{j-l}\binom jl X^j=X^l/(1+X)^{l+1}$ over multiples of 15 gives the generating function as a formal identity over any field. Numerator and denominator are coprime since the denominator is nonzero at $-1$. It is nonconstant in every characteristic. In characteristic $p$, writing $15=p^a r$ with $p\nmid r$ gives a nonconstant coefficient $r$ at degree $p^a<15$ (take $a=0$ for $p\nmid15$). In characteristic zero use the linear coefficient. The denominator has degree at most 14 and constant term one. Fourteen consecutive zero coefficients starting at a positive index would force all later coefficients to vanish by the recurrence, contradicting the reduced nonpolynomial generating function.

The exact raw degree on the $2d$ index bits is therefore between $2d-26$ and $2d$ for sufficiently large $d$. Substitution $z_i=p_iq_i$ makes distinct monomials remain distinct. An exponential raw degree in $d$ or $k$ is impossible for **any** Boolean predicate on two $k$-bit indices, since multilinear interpolation always has degree at most $2k$.

Let $Z_{p,S}=[S\subseteq p]$ be the Boolean subset zeta matrix, triangular with unit diagonal in inclusion order. The physical $0/1$ submatrix is $Z\,\mathrm{diag}(c_{|S|})Z^\top$. Hence its field rank is exactly $\sum_{c_j\ne0}\binom dj$, evaluated by testing coefficients in the field. At least $(1/14-o(1))2^d$ survives, uniformly in characteristic. Partition the central binomial window $\lvert j-d/2\rvert\le d^{2/3}$ into runs of 14 indices. Each full run has a nonzero coefficient, and binomial weights differ by a $1+o(1)$ factor within it. The omitted tails have $o(2^d)$ mass by Chebyshev and the partial boundary runs cost $O(2^d/\sqrt d)$. For example at $d=16$ the ranks in characteristics $2,3,5$ are 65,520, 65,519, 65,519 out of 65,536. This prices exact common field factorizations of the Boolean value, including features tailored to this tile.

### Probabilistic degree, sign rank and the choice of prime

For prime characteristic $p$, use $q=3$ if $p\ne3$, and $q=5$ otherwise. Repeat each input coordinate $15/q$ times and pin unused bits to zero. Pin every active row bit to one. The restricted function on $m=\lfloor d/(15/q)\rfloor$ variables is the weight-zero residue modulo $q$. The Smolensky bound in Lemma 9 and Remark 10 of Srinivasan, Tripathi and Venkitesh applies for $q\le m/4$, $2^{-m}<\epsilon<1/(3q)$. Its lower bound is $\Omega(\sqrt{m\log(1/(q\epsilon))})$ over any field of characteristic coprime to $q$. Pinning and variable repetition preserve a pointwise error bound and cannot increase degree. For smaller $\epsilon$ use monotonicity at $2^{-\Theta(m)}$. Conversely their Lemma 11 gives the Alman–Williams upper bound $O(\sqrt{d\log(1/\epsilon)})$ for symmetric functions over **any field**. Substitute $z_i=p_iq_i$ at a cost of two in degree, or use exact interpolation. In particular for $0<\epsilon\le1/100$ the claimed order follows. At usual constant error $1/3$, constant-size independent repetition and Boolean majority interpolation amplify to $1/100$ with a constant degree factor (interpolate a robust majority on possibly non-Boolean failures using the standard probabilistic-polynomial amplification lemma). [Srinivasan, Tripathi and Venkitesh, Facts 6 and Lemmas 9–11](https://arxiv.org/pdf/1910.02465)

For each fixed $p$, this rules out polynomial-size constant-depth $\mathrm{AC}^0[p]$ for the growing raw-bit family. A $\mathrm{MOD}_p$ gate has degree at most $p-1$ on its sum. An OR gate can use independent random linear forms and accept a nonzero vector if at least one form is nonzero. With $O(\log s)$ forms per gate in a size-$s$ circuit, a union bound gives small constant error and composed degree $(O(p\log s))^{O(\mathrm{depth})}$.

The quantifier on $p$ matters. For a growing prime $d<p<2d$ the modular-inner-product minor has a polynomial-size depth-three circuit. Compute the coordinate ANDs, test the exact counts $0,15,\ldots\le d$ with shifted $\mathrm{MOD}_p$ gates, and OR the answers. Thus a simultaneous $\mathrm{AC}^0[p(n)]$ hardness claim for this minor would be false. More generally, the **deterministic full tile predicate** on its index bits also has polynomial-size constant-depth circuits for a suitable polynomially growing prime. Affine chart bits are parities of polynomial fan-in. Odd constant multiplication is addition of at most $n$ shifted binary words. To sum them, use radix $H$ a power of two between $2n$ and $4n$. Within each digit the weighted sum is below $nH$. Duplicate wires by their digit weights, all below $H$, and test every possible count with shifted $\mathrm{MOD}_p$ gates for one prime $p>nH$ of polynomial size. Each digit sum splits into a digit and a carry smaller than $H$, leaving two radix-$H$ numbers to add. For their addition compute generate and propagate at each digit. An OR of all earlier generates with an AND of the intervening propagates gives every carry in constant depth. Comparison, shifts, XOR and the fixed number of remaining word operations preserve polynomial size and constant depth. Constants and the chart may be compiled for that tile. This circuit fact supplies no subquadratic all-pairs evaluation cost.

For strict real sign rank, repeat Boolean pairs of coordinates five times to restrict to inner product modulo 3 on $m=\lfloor d/5\rfloor$ independent pairs. For $\omega=e^{2\pi i/3}$ the sign witness $H_{xy}=\omega^{x\cdot y}+\bar\omega^{x\cdot y}$ takes values 2 and $-1$. Each summand is a tensor power of a $2$-by-$2$ matrix with rows $(1,1),(1,\omega)$ or their conjugates. The base operator norm is $\sqrt3$ from its Gram matrix. Therefore $\|H\|\le2(\sqrt3)^m$. The Forster same-sign witness bound gives strict sign rank at least $2^m/\|H\|\ge(2/\sqrt3)^m/2$. To recall the bound, for a rank-$r$ strict sign representation on $D$ rows and columns put the normalized row vectors in radial isotropic position $\sum_i u_i u_i^\top=(D/r)I$, transforming the column vectors dually and normalizing to $v_j$. Then $D^2/r=\sum_{ij}(u_i\cdot v_j)^2\le\sum_{ij}H_{ij}(u_i\cdot v_j)\le D\|H\|$. Strictness permits generic perturbation. The isotropic normalization follows by minimizing $\prod_i(a_i^\top S a_i)$ over positive definite determinant-one $S$, as in the Wave 8B proof. [Forster inequality and normalization proof in Wave 8B](../xsetseed_astra_w8_detlift/REPORT.md)

### What survives choosing the polynomial after the groups

Let $D_0=2^d$. For one common field, partition the gadget rows and columns arbitrarily into $g_L,g_R$ groups. Extend any proposed exact block matrices by zero and sum. Their ranks must sum to at least $(1/14-o(1))D_0$. Thus some block requires that rank divided by $g_Lg_R$, even if each block selects its own features **after** seeing its members. For random block matrices with pointwise error $\epsilon$ on the Boolean entries, the expected number of erroneous entries in the assembled matrix is at most $\epsilon D_0^2$. Each edited entry changes rank by at most one. The same sum-of-ranks bound holds in expectation after subtracting $\epsilon D_0^2$. A common choice of field is essential to this particular summation. For very small groups or constant error it gives little information. The full-tile degree bounds concern a single polynomial distribution on all the inputs.

**Exponential-size groups can all have exact rank at most 15, simultaneously over every field.** Split the coordinates into two halves $A,B$. Partition rows by their restriction $p_B$ and columns by their restriction $q_A$. On a block,
$$
 p\cdot q=(p_A\cdot q_A)+(p_B\cdot q_B).
$$
The first residue is a function of the row and the fixed column-group key. The second is a function of the column and the fixed row-group key. Compare the first to the additive inverse of the second modulo 15. Group-specific unary preprocessing and 15 residue buckets recover all witnesses in $O^*(|L|+|R|+Z)$ for this block. Equivalently, the two 15-dimensional one-hot features have the exact Boolean inner product over **any** field. If both residue sets are complete, local rank is exactly 15 by the identity minor. The real sign score $1-2(s_L-s_R)^2$ for the matched integer residue labels has width at most three. These conclusions hold for every block of the same partition, with group sizes up to $2^{\lceil d/2\rceil}$ on the full minor. There is also a direct all-block bound $O^*(2^{\lceil d/2\rceil}(|L|+|R|)+Z)$, charging each label once per occupied opposite group. No unknown pair answer is used to select the groups or features. The analogous split for a coordinatewise intersection tensor makes the block indicator the product of a row indicator and a column indicator, of rank at most one. Thus even the physical tensors' exponential common rank can disappear on every one of exponentially large groups.

Two further bounds describe arbitrary supplied groups.

1. Any function on an arbitrary set of $s$ distinct Boolean labels interpolates over every field in degree at most $\lfloor\log_2 s\rfloor$. Isolate one label by repeatedly following a smaller nonempty branch of a varying bit. The product of the chosen literals is one on it and zero on the rest. Inductively interpolate on the remaining labels, then correct this one value. Thus every block on $s_L$ by $s_R$ labels admits an exact polynomial of degree at most $\lfloor\log_2(s_Ls_R)\rfloor$ by interpolation on the paired labels. Finding its coefficients may require knowing the answers. For a polynomial specialized to a *fixed pair of groups* whose only output is the Boolean existence bit, even a constant could encode the answer if construction cost is uncharged.
2. There is a constructive group detector here. Insert the actual right labels in a low-bit-first trie. At every depth-$i$ node and every left suffix store a **15-bit set** of attainable dot-product residues over its right descendants. For a child at bit $b'$, rotate its set by $b'x_i$ modulo 15 and OR it into the parent. The leaf starts with residue zero. At each level there are at most $2^i2^{d-i}=2^d$ entries. A left query carries the prefix residue and follows the children whose suffix sets contain its additive inverse. A live node has a reported descendant. Arbitrary row and column groups, duplicate entries, emptiness and witness recovery all work in $O(d2^d+d(|L|+|R|+Z))$ for the two supplied lists. The table can be reused for independent queries against the same right group. Rebuilding it for every small group would have to be charged separately. At the gadget's ambient tile scale $2^d\le N$, so the obstruction to low-degree common polynomials coexists with a near-linear exact reporter. At $d=16$ a pair of 512-entry sampled lists gave 2,644 reports from 678,492 suffix entries, checked against all 262,144 pair decisions. This experiment also shows why the ambient-domain additive term matters for small groups. [Implementation](group_join.py) · [Grouped comparisons](group_join.jsonl)

For a conventional group-pair union bound on $S^2$ pair errors, $\epsilon$ of order $S^{-2}$ gives a full-gadget degree barrier of order $\min(d,\sqrt{d\log S})$. A grouped witness need not compute all those pair bits with that error, and large degree alone does not give a lower bound on the number of monomials actually used. Even the scalar $\sum_i p_iq_i$ in $\mathbb Z/15$ gives an exact pairwise zero test at degree two. Recovering Boolean witnesses of an OR over such tests requires additional work. For generic physical tiles one would need a detector for the original interval or its existential lift, a charge for its construction and false positives, and a procedure to recover every positive leaf. The opposing-half partition and the residue recurrence above use the actual modular-inner-product restriction. There is no reduction here from a general tile to that restriction.

## Reproduction

Run from this directory. The physical reporter uses the neighboring Wave 2 chart header and Wave 7 exact lattice geometry as read-only dependencies. A Python 3 interpreter and a C++20 compiler suffice. The first run of each physical verifier is a short gate.

~~~sh
python -B certificates.py --quick
python -B certificates.py > certificates.jsonl
python -B group_join.py > group_join.jsonl
python -B denominator_join.py > denominator_join.jsonl
g++ -std=c++20 -O3 reporter.cpp -o .reporter
./.reporter 12
./.reporter 12 24 > small.jsonl
set -o pipefail
python -B native_cells.py | ./.reporter native > native.jsonl
python -B denominator_join.py --full | ./.reporter denominator > denominator_full.jsonl
~~~

The open case is an input-dependent reporter for arbitrary physical tiles with a uniform-target bound covering preprocessing, recovery and seed verification. The interval-certificate lower bound covers adaptive endpoints. The tensor and field results cover the stated common representations. Neither gives that broader time lower bound or a sub-$113/128$ algorithm.
