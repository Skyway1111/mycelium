# Wave 12B · Reporting the modular phase and XOR windows together

For **every odd \(K_1,K_2\)** and **every stride \(G\)**, an explicit high-column rank condition on the observation gives an all-seeds solver below \(113/128\). It includes physical \(2^k\times 2^k\) tiles with invertible observation halves, arbitrary affine cross maps, and arbitrary own top maps. On the family below the uniform-target exponents at \(64k/n=10,11,11.37\) are respectively **55.02575, 55.37190, 56.02814** in units of \(n/64\). The algorithm uses the actual signed contribution of each bit to all three windows and the full modular phase. It recovers every existential pair in these tiles. A second family, with a short rational second inverse modulo \(2^{2k}\), has a deterministic interval reporter with linear input cost up to polynomial factors and constant rational height.

For unrestricted full-span charts a joint digit-cell index gives a **mean** \(O^*(N^{1.5})\) at \(k=10n/64\), with one shared table. This falls short of the input budget for a universal improvement. A random full-rank observation has, with high probability, a constant upper bound on the number of deterministic interval pairs in **every** tile, simultaneously for all multipliers and strides. At the full cut even the maximum existential degree is \(2^{O(\sqrt n)}\). Finding those pairs efficiently on arbitrary observations remains open.

**Budget correction.** Put \(s=n/64\) and \(N=2^k\). There are \(2^{n-2k}\) zero-overlap tiles. An \(N^\alpha\) input term costs \(2^{n-(2-\alpha)k}\) overall. The strict-improvement condition is \(\alpha<2-a/(4k)\) with constant slack. At \(k=10s\), \(N^{1.65}\) gives \(2^{60.5s}\) and break-even is \(N^{1.25}\). At \(11s\) and \(11.37s\) the break-even powers are \(1.31818\ldots\) and \(1.34037\ldots\). The actual Wave 11B output ceiling fits all three budgets. All exponents below permit bounded cut rounding. [Wave 11B][w11]

## Words and tiles

Let \(P=2^n\), \(I=K_1^{-1}\), \(J=K_2^{-1}\), \(A_j(y)=y\oplus(y\gg j)\), \(a=\lfloor(30n+32)/64\rfloor\), and \(b=\lfloor(27n+32)/64\rfloor\). Write \(V(x)=I A_b^{-1}(Jx)\) and \(F=K_2 A_b K_1 A_a\), with modular multiplications. An exact solution satisfies
\[
 \|V(x_H)-V(x_L)-G\|_P\le W=2(2^{n-a}-1),\qquad L_0=2W+1.
\]
Indeed each application of \(A_a\) changes its input as an integer by at most \(2^{n-a}-1\). Recover \(u=A_a^{-1}(V(x_L))\) and test \(F(u+G)=x_H\) on the observation fiber. Uniform target and then uniform fiber point give independent uniform output words for every full-rank \(M\). The expected deterministic interval count on the whole fiber is exactly \(L_0\).

A transverse physical chart has \(k\) row labels affecting only the high \(k\) raw bits on the opposite branch, and \(k\) column labels with the symmetric property. The private directions are disjoint. On the charts used for pair reporting the own low labels are injective. An **existential** pair lets each of the two high \(k\)-bit digits vary independently. A **deterministic** pair uses their actual affine cross contributions. These predicates and the final seed sets are measured separately.

For \(d\le b\), fix the low \(n-d\) raw bits \(x_0\) of one side. Write \(w_0=Jx_0\bmod 2^{n-d}\), \(y_0=A_b^{-1}(w_0)\). All completions are \(w=w_0+2^{n-d}T\). Multiplication by \(J\) permutes this raw fiber. Since \(3b\ge n\), the inverse shift is \(w\oplus(w\gg b)\oplus(w\gg2b)\). The copies of the variable band are disjoint. At position \(i\) of \(T\), set \(u_i=2^{n-d+i}\). Turning on that bit adds the following modular weight to \(V\):
\[
 I\,[u_i+\sigma_i(u_i\gg b)+\tau_i(u_i\gg2b)] \pmod P.
\]
The signs are determined by the bits of \(y_0\) at the shifted positions. The latter shift can be zero. In the width range of interest \(h=n-2b\), there are \(C=d-h\) two-lane positions and \(h\) three-lane positions when \(d\ge h\). The zero-top decoder permutes the low \(n-d\) word bits, via two invertible triangular maps. On independent uniform low words the signs of all active copies on both sides are independent fair bits.

## An all-multiplier theorem for the observation matrix

Let \(R_d\) be the binary rank of the \(2d\) columns of \(M\) belonging to the high \(d\) raw bits on the two sides. Let \(k\le d\), \(h\le d\le b\), \(0\le v\le h\), and \(t_0=d-h+v\). Define
\[
 B_k=(n-a)+2k-\epsilon_2(k-h)_+-\epsilon_3\min(k,h),
\quad
 \epsilon_2=-\tfrac1{11}\log_2(746518/2^{22}),\quad
 \epsilon_3=-\tfrac1{11}\log_2(6323599352/2^{33}).
\]

**Theorem 1.** For arbitrary full-rank \(M\), arbitrary odd \(K_1,K_2\), and every \(G\), every seed can be listed with uniform-target expected work
\[
 O^*\!\left(
 10^{d-h}36^v
 +2^{n-2d+R_d}(15/4)^{h-v}
 +(1+2^{R_d-2k})\,2^{B_k}
 \right).                                                    \tag{1}
\]
Alternatively replace the entire last term by \(O^*(L_0\,2^{R_d})\) by recovering all raw completions. The geometry of \(I\) has no role in these bounds. They include construction of the tables once for the solve. Hash sets can be replaced by ordered dictionaries. One convenient space bound for the compressed version is \(O^*(2^{n-2d+R_d}+4^{t_0}+4^{h-v}+2^{2(d-k)})\), in addition to streamed seed output.

**Projection.** Gaussian elimination projects the target fiber onto the two low \(n-d\) words. Each projected pair has \(2^{2d-R_d}\) graph points above it. The distinct projected pairs form an affine space of dimension \(n-2d+R_d\). Enumerate this basis once and process its distinct values. A uniform projected pair on a uniform target is uniform on the ambient low-word product, as follows by giving back the constant-size fiber. This is the only distribution assumption in (1).

**Index.** For a projected pair of bases use \(V_H(0)-V_L(2^d-1)-G\) as the baseline, where the arguments denote completion digits. Complement the left selection bit and use the ordinary right bit. The two unary weights at a position now both enter with a plus sign. Sort their two types and retain the orientation for decoding. If they agree, their four selection pairs yield three terms \(0,w,2w\). If they differ, retain \(0,w_1,w_2,w_1+w_2\). Equal types allow one stored term to represent both middle choices.

Precompile the first \(t_0\) positions. On two-lane bits there are two equal unordered types and one unequal pair, giving \(2\cdot3+4=10\) total terms across profiles. On three-lane bits there are four equal types and six unequal pairs, giving \(4\cdot3+6\cdot4=36\). Sort each profile table by the **full word sum modulo \(P\)**. For each assignment of the remaining positions query a circular interval of radius \(W\) in that table. This couples the top digit, both shifted windows, and the exact modular interval before an individual anchor pair is proposed. Under the uniform low-base law an uncompiled common bit has expected \(3/4+3=15/4\) terms. Independence across positions gives the first two terms of (1). This partial tabulation reuses the unordered-type identity from Wave 8A. Using it on a projected pair of larger raw blocks and decoding the actual private labels is the change that produces (1). [Wave 8A][w8]

**Retrieving labels.** In the low \(d-k\) digit positions retain the selected weights. When equal types give a single-selected term, expand its two orientations only on a successful interval hit. The choice of these bits determines the low \(n-k\) raw word by multiplying the corresponding low \(w\) by \(K_2\). Thus it recovers the fine anchor on each side. Expanding *all* upper positions produces exactly the independent raw witnesses. Their mean over the projected pairs is \(2^{n-2d+R_d}2^{2d}L_0/P=L_0\,2^{R_d}\). Checking each actual word pair against the observation and seed equations proves the alternative bound.

For the sharper reporter split the high \(k\) positions into blocks of eleven aligned by digit, splitting also at clipping and at the table/query boundary. Within each block retain one representative of every normalized modular sum for the two fixed mask words. This is safe since the low \(n-k\) raw words are invariant under these choices. Different sums modulo \(P\) can be retained using the three signed digit differences as a finer key. All interval hits recover genuine existential pairs. Deduplicate the fine low pairs within each projected base. For a recovered pair solve the remaining affine constraints on the two high \(k\) words and check every compatible graph point. Each graph point belongs to one coarse base and one fine pair. This proves correctness for arbitrary restricted ranks, including nontrivial shared high directions.

**Bounding representative multiplicity.** This step is needed because a bound on distinct outputs alone does not price the interval hits. Fix \(\Delta=Y_H-Y_L\bmod P\), where \(Y=A_b^{-1}(Jx)\), so there are \(L_0\) possible full increments. For a block of \(\ell\) positions and \(e\) live lanes, specify the entering addition carries. If \(\delta_j\) is the effective limb increment and \(z_j\) its left word, the right limb is \(z'_j=z_j+\delta_j\bmod 2^\ell\). Retain the \(e-1\) XORs with lane zero on **both** sides and the \(e\) wrap bits of this addition. These determine both local masks and the outgoing carries. A known extra carry from an effective increment \(2^\ell\) is restored. With entering and outgoing carries fixed, each lane's signed block difference is fixed. Hence a retained block sum occurs at most once for these data. Given both fine low anchors the choices below these blocks are also fixed.

If \(S_e(\ell)\) is the largest number of signatures divided by \(2^{e\ell}\), the number of representatives for one \(\Delta\), over all ambient fine low pairs, is at most
\[
 O(2^n)\, S_2(11)^{\lfloor(k-h)_+/11\rfloor}
                 S_3(11)^{\lfloor\min(k,h)/11\rfloor}.
\]
To count them, fix the left bits outside the three bands and guess the incoming carry at the start of each physical band, at most eight choices. Traverse the aligned blocks. After their signed differences and wraps are known, the outside right bits follow from the fixed increment and the left outside bits. The local XOR masks and outside bits recover both fine low words. The product of the unrestricted block domains and the unrestricted left outside bits is \(2^n\). The constant number of extra cuts costs a constant factor. Merging assignments with the same modular phase can only reduce this count.

For completeness the finite signature maximum can be evaluated by looping over the effective increments and left limbs, inserting
\(( (z_i\oplus z_0)_{i>0},(z'_i\oplus z'_0)_{i>0},([z'_i<z_i])_i)\) into a set. Permuting limbs, or complementing both words in a limb and negating its increment, preserves the count. The eleven-bit values are the finite integer maxima in the definition of \(B_k\), verified by the Wave 11B carry transfer. A self-contained four-bit loop supplied here gives \(178/256\) and \(4008/4096\). Substituting those two four-bit rates alone proves a strict \(56.48211s\) bound at the largest requested cut, independent of the larger computation. Using the four-bit certificate in the algorithm means forming four-bit blocks. [Direct certificate][bounds] · [Eleven-bit transfer and certificates][signed]

Each coarse base has \(2^{2(d-k)}\) fine low pairs. Averaging over projected bases gives the uniform ambient fine-pair law, with total mass \(2^{n+R_d-2k}\). The \(L_0\) increments and the preceding signature count therefore charge at most \(O^*(2^{R_d-2k+B_k})\) representatives. Compatible graph points checked after deduplication have total mean at most \(O^*(2^{B_k})\) by the same count with the original graph-point measure. This proves (1). For the space statement, sort the coarse bases by their stored profile and release each table after the last query for that profile. At most \(2^{2(d-k)}\) distinct fine pairs occur in a single base.

### Full-span physical family and exact exponents

Take \(d=2k\). Give each branch an arbitrary invertible affine map of its own \(k\)-bit label into \([n-2k,n-k)\). Let its top word have an arbitrary affine own contribution and an invertible opposite contribution. Put the \(n-2k\) outer variables into the low \(n-2k\) bits via independent invertible linear maps on the two sides, allowing arbitrary extra contributions above them. Both word projections of this \(n\)-dimensional kernel are bijective. Its high-\(2k\)-only kernel has dimension \(2k\), giving \(R_{2k}=2k\). Each projected base is exactly one physical tile. All its fine labels are distinct and can be translated directly to their row and column. Equation (1) thus reports the existential relation and recovers every seed on every target. Full high-word mixing in \(J\), dense \(K_1\), a Wave 5A denominator, and any growing stride are allowed simultaneously.

In the table \(v/s\) balances the first two terms. On writing \(K=k/s\), \(D=2K\), \(u=\log_2(15/4)\), and \(b_j=\log_2 j\), that choice is
\[
 v/s=\frac{64-D+10u-(D-10)b_{10}}{b_{36}+u}.
\]

| \(K\) | Stored positions \(t_0/s\) | Build and query exponent | Raw witness exponent | Compressed representative bound | Full solver exponent |
|---:|---:|---:|---:|---:|---:|
| 10 | 14.21795 | 55.02575 | 54 | 53.59828 | **55.02575** |
| 11 | 14.99651 | 55.35489 | 56 | 55.37190 | **55.37190** |
| 11.37 | 15.28458 | 55.47667 | 56.74 | 56.02814 | **56.02814** |

The criterion extends to observations with larger high-column rank. For a chosen \(d\), build and query fit if there is a \(v\) satisfying \((d-h)\log_2 10+v\log_2 36<56.5s\) and \(n-2d+R_d+(h-v)\log_2(15/4)<56.5s\). The third condition is \(B_k+\max(0,R_d-2k)<56.5s\). All strict inequalities need linear slack. For example \(d=20s,k=10s\) allows \(R_d<22.01802s\). At \(d=22s,k=11.37s\), the active limit is \(R_d<(22.74+56.5-56.02813075)s=23.21186925s\). Equivalent lower dimensions can be obtained by rows mixing the given observations. A uniformly random matrix has \(R_d=2d\) except with probability \(O(2^{2d-n})\) here, by a union bound over high-column dependencies. Then the projected fiber has \(2^n\) distinct bases for **every** target. This is an exact limitation of enumerating every projected base. [Numerical exponents][numbers]

## A small-table deterministic reporter

On the adjacent physical charts above, let \(u_S\) be the binary rank of the own top contribution and let \(qJ\equiv e\pmod {2^{2k}}\), \(q>0\). Set \(g_S=\min(N,2^{u_S}(|e|+2q))\). There is a deterministic interval reporter in \(O^*(N(g_L+g_H)+Z_{\rm det})\) per tile, with \(O^*(N+Z_{\rm det})\) space. The full expected time is \(O^*(2^{n-k}(g_L+g_H)+L_0)\). In particular constant rational height and \(u_L,u_H=O(1)\) give **\(54s\)** and **\(52.63s\)** at the two endpoints. The high \(n-2k\) bits of \(J\) are arbitrary. This short-rational condition is on the second inverse and uses a different modulus from the earlier first-inverse solver. [Wave 11C][w11c]

**Proof.** On one branch write the raw word as \(z+2^{n-2k}\big(p+N(A(p)\oplus Q)\big)\), with \(0\le z<2^{n-2k}\) fixed and opposite tag \(Q\). Let \(D(p)\) be the top digit of \(J(z+2^{n-2k}p)\). The decoded top of \(Jx\) is \(D(p)+J(A(p)\oplus Q)\bmod N\). The changing middle digit and the changing top digit have disjoint copies under \(A_b^{-1}\), since \(2k\le b\). Consequently
\[
 V_S(p,Q)=h_S(p)+f_{S,D(p),A(p)}(Q) \pmod P,
 \qquad h_S(p)=V_S(p,0).
\]
The difference function is recovered by evaluating any representative in its class at \(Q\) and at zero. To count \(D(p)\), write \(qJ=e+jN^2\). At a fixed \(p\bmod q\), the high-digit phase consists of a fixed circular translate of \(ep/(qN)\) before flooring modulo \(N\). Its span is at most \(|e|/q\). This contributes at most \(|e|/q+2\) distinct integers. Summing over residues and multiplying by the number of own top tags gives the claimed cap.

For fixed response classes \(\lambda,\rho\) on left and right, the interval is a one-dimensional join between left keys \(h_L(p)-f_{H,\rho}(Q_L(p))\) and right keys \(h_H(j)-f_{L,\lambda}(Q_H(j))-G\). Each label participates once per opposite class. Index the right keys in dyadic bins of width at least \(2W+1\), sort the occupied buckets, and range-report at most two bins per left key. Every hit passes the complete deterministic interval. The target-average output identity gives the whole-solver bound. The implementation scans tiny buckets directly.

## A joint lattice and digit index for unrestricted private lists

**Theorem 2.** On transverse \(N\times N\) charts, for any \(1\le r\le\min(k,n-2b)\), the target-and-tile mean number of operations per tile for exact existential reporting is
\[
 O^*(2^{2k-r}+2^{4k+r-a}),
\]
after \(O^*(36^r+8^r)\) shared preprocessing. There is no condition on the constants, cleared-word span, or affine private bases. Put \(r=a/2-k+O(1)\) in the requested interval. The per-tile exponent in base \(N\) is then \(3-a/(2k)\), giving \(1.50000,1.63636,1.68074\) at the three cuts. Across all tiles the exponent is \(n+k-a/2\). In particular this is a sub-\(N^{1.65}\) **mean** reporter at the full cut. The budget correction explains the gap to a full-problem improvement.

**Construction.** For every original low anchor expand the low \(k-r\) bits of its missing digit in \(Jx\). This creates \(2^{2k-r}\) records per side. Each has a fixed \(y_0\), two \(r\)-bit masks, and a free top digit \(T\). Let \(D(T)\) be the modular sum of its unary weights. Start with the three Wave 3 dual axes at residual cut \(r\), modulo \(2^{n-r}\), multiplying their multipliers by \(2^r\) to put all phases modulo \(P\). The prototype also reduces the full four-dimensional basis with coefficients \(1,I2^{n-r},I2^{n-r-b},I2^{n-r-2b}\), weights \(W,2^r-1,2^r-1,2^r-1\), and modulus \(P\). It adds one useful axis with multiplier indivisible by \(2^r\) when available. This axis sees the actual free top as well as both lower windows.

For each fixed multiplier \(q\), bound the lift span by \(S_q=\sum_i\max_{\rm type}\|q w_i\|_P\). Choose a dyadic bin of width at least \(\max(1,\|q\|_P W,S_q/16)\), rounding up. A width at least \(P\) discards the axis. Round each base phase \(q(Iy_0-G\mathbf1_H)\) down to a quarter-bin grid, or an integer when finer. For a right record store the joint bin tuple attained by **each common \(T\)** across all axes, deduplicating identical tuples. On the left, evaluate each common \(T\) and include every tuple meeting its box of radii \(\|q\|_P W+\mathrm{guard}_q-1\), where guard is the spacing of the rounding grid. The difference of the two rounding errors has absolute value at most \(\mathrm{guard}_q-1\). Thus every genuine interval witness has a common hash key. Each small box is enumerated inclusively on the torus. Using the same \(T\) in every axis retains correlations lost by taking the Cartesian product of separately attainable projections.

The number of distinct tuples per record is bounded by an absolute constant because the lift spans at most sixteen bins per axis. Cache relative tuples by the two mask words, the constant-size fractional base key, and the choice of build or query side. All these templates cost \(O^*(8^r)\) to compile. Hash right records, look up left keys, and deduplicate right record IDs within a query. One exact lookup in a whole-residual unordered-type table tests every hit for a genuine full-word interval witness. This table costs \(O^*(36^r)\) including sorting. Deduplicate positive IDs back to the original anchor pair. A passing output also supplies its actual chart word pair for deterministic verification.

**Candidate accounting.** A matched key bounds the difference of the two base phases on every original Wave 3 axis by a constant multiple of that dual row's weighted length, including the freedom of either residual digit. Indeed each bit lift has size at most the sum of its two lifted lower coefficients times its binary place value on these axes. Restoring arbitrary residual top words changes the difference by at most two more spans. By the dual lifting lemma, the actual difference modulo \(2^{n-r}\) then lies in the image of a constant enlargement of the integer box with widths \(W,2^r-1,2^r-1\). This lemma follows by taking the bounded nearest-integer errors on the dual basis and multiplying by its inverse. In the scaled coordinates the inverse columns have norm at most a constant divided by the corresponding basis-row length, by the bounded orthogonality defect of fixed-dimensional LLL. The resulting vector lies in the box and in the correct integral coset since full dual pairings of the coset differ by integers. [Lattice construction][lll]

Choose a random graph point on a uniform target and independently uniform free prefix and suffix digits for both sides. The completed raw words are independent uniform words, so their actual phase difference is uniform modulo \(2^{n-r}\). The enlarged box has \(O(W2^{2r})\) images. A uniform expanded record pair has hit probability \(O(2^{3r-a})\), including for adversarial \(G\). There are \(2^{4k-2r}\) such pairs per tile. Each shares only constantly many keys. This proves the time bound, including all false positives. A sparse per-query marker and an output dictionary suffice. The earlier independent-window expansion yields the same volume exponent. The additional joint templates change which pairs are visited and give an explicit account of their cost.

## Decision trees and random observations

### The cost of a joint emptiness query matters

If an oracle returns **exact** joint emptiness of the requested predicate on two coordinate subcubes, a binary split of the \(2k\) coordinates finds every pair in \(1+O(kZ)\) oracle calls. Every positive internal node has an output descendant and each visited negative node has a positive parent, apart from an empty root. Summing over tiles costs \(O(2^{n-2k}+kZ_{\rm total})\). Wave 11B bounds the mean of the second term strictly below \(2^{56.5s}\) throughout the window. A lower bound of the proposed size in **unit-cost queries** for such an oracle is therefore false. The construction cost of an exact oracle on succinct affine subcubes is the unresolved computational question.

### A matching barrier with genuinely joint cells

Here is a lower bound permitting exact common choices of the residual digits within a cell and arbitrary nonlinear information in a unary cell label. Write \(r_*=\lfloor a/4\rfloor\), \(R=2^{r_*}\). Consider a balanced raw cross-prefix tree on each physical tile. At the canonical \(R\times R\) cut, use a common partition of the full phase circle into at most \(C R\) cells for a fixed \(C\). The partition may depend on \(n,I,J,G\) and the canonical block index and is fixed before drawing the graph and translation. The two actual phases being compared are \(V_L\) and \(V_H-G\). Allow arbitrary joint modular and bit data inside the unary cell functions. Require the following accounting.

* A block stopping at or above the canonical cut visits every label pair whose **actual** phases belong to the same canonical cell. This holds for a join reporting the common occupied cells of the two exact completion sets, with coarser partitions at ancestor levels.
* A block proceeding below that cut pays for explicit label incidences carrying the finer opposite prefix. Distinct canonical blocks carry distinct tagged incidences on any shared label.

For every choice of the constants, there are full-rank observations with invertible halves on which a positive fraction of targets have a positive fraction of tiles costing \(\Omega(N^2/R)\). Their uniform-target total costs \(\Omega(2^{n-a/4})\). This extends the independent-box obstruction to joint same-cell witnesses. It allows data-dependent stopping and arbitrary semantic cell shapes. Secondary pair-dependent tests that reject a same-cell pair before materialization, implicit sharing of tagged incidences, and partitions with a larger effective refinement lie outside the hypotheses.

**Proof.** Use independent uniform injections into the own \(n-k\) low bits, uniform affine own top maps, and identity opposite top tags. Extend the private low bases to complementary bases on each side using the outer labels. Both word projections are then bijections. Average over a uniform full translation, equivalently over uniform target and tile with an independent translation of the private indices. Refine every cell for the proof by chopping it into pieces of size at most \(\lceil P/R\rceil\). There are at most \((C+1)R+O(1)\) pieces, and membership in a common piece implies membership in a common cell.

In a canonical block, count edges whose actual phases occupy a common piece. For one edge the phases are independent uniform words, so the probability is at least the reciprocal of the number of pieces by Cauchy–Schwarz. Two edges sharing a row have joint probability \(O(R^{-2})\). Condition on the entire left word map. The two right own words at different column indices have the law of independent uniform words conditioned on distinct low \(n-k\) values. The independent uniform translation and the injective random linear map give precisely that law, including independent top bits. The cross tag on the right is constant in the row. Before conditioning, each prescribed left piece has mass \(O(R^{-1})\), and conditioning costs at most \(1/(1-2^{-(n-k)})\). The column argument is symmetric. Therefore the edge count \(E\) has mean \(\Omega(R)\), and \(\mathbb E\sum_v d_v^2=O(R)\).

Keep edges with the smallest independent random priority at both endpoints. The expected matching size on a fixed graph is at least \(E^2/\sum_v d_v^2\), by summing \(1/(d_i+d_j-1)\) and applying Cauchy–Schwarz. Averaging gives \(\Omega(R)\) disjoint edges per block. Each edge either incurs a visit in a stopping ancestor or forces a distinct finer label incidence. Sum over \((N/R)^2\) canonical blocks in a tile. The sum of the matching sizes is bounded above by \(N^2/R\) and has mean a constant times this upper bound. Thus a constant fraction of the joint sample has tile matching sum of that order. Fixing a graph, then conditioning on the target, yields the two positive fractions claimed. For prefix-index dependent partitions, decompose the uniform ambient translation into target, outer, and private coordinates. Averaging fixes one private origin shift for the full chart while preserving the constant fraction over targets and tiles. The bound applies to these charts. A lower bound for arbitrary coordinate orderings or arbitrary affine subdivisions would require a different argument.

### Affine tiles exclude large dense positive gadgets

With probability \(1-2^{-\Omega(n)}\) over a uniform full-row-rank observation, its maximal private spaces in the requested window are transverse and have dimension \(k\) on each side. Failure of surjectivity onto either low \(n-k\) side is bounded by \(O(2^{-k})\) by counting annihilators. A nonzero kernel vector supported on the two high \(k\) blocks has probability \(O(2^{2k-n})\) by a union bound. The following bounds hold on that random ensemble, **simultaneously for all translates, odd multipliers, and strides**, with the same high probability.

1. Every row and column of the existential relation has degree at most \(2^{(3k-a)_++O(\sqrt n)}\). At \(k=10s\) this excludes any injected complete \(d'\)-bit Disjointness truth table with \(d'=\Omega(n)\), anywhere in any tile.
2. On every tile with \(10s\le k\le11.37s\) the **total number of deterministic interval pairs is bounded by an absolute constant**. For example \(2^{94}\) works for sufficiently large \(n\). This asymptotic constant has little numerical content at native width. For any fixed full-rank \(M\) with transverse tiles the unconditional target-and-tile fraction containing even one deterministic hit is at most \(2^{2k}L_0/P\).

**Proof.** Apply independent ambient transformations \((x_{\rm low},x_{\rm top})\mapsto(A x_{\rm low},x_{\rm top}\oplus S x_{\rm low})\) on each side, with uniform invertible \(A\) and independent uniform binary \(S\). These preserve the uniform kernel law and fix the opposite raw top contributions. On a fixed transverse kernel they randomize each own private low injection, and provide independent uniform own top words on linearly independent labels. All affine translations will be covered by a union bound, so no independence between different tiles is needed.

For one left low anchor, its \(N\) completions and \(L_0\) allowed differences define at most \(N L_0\) permissible right low words, since \(V\) is a permutation. In a right affine \(k\)-flat, an ordered tuple of \(u\) linearly independent **labels** maps to uniform independent ambient low words conditioned on independent linear parts, at a cost factor at most two in the range used. A fiber of size at least \(2^u\) contains at least \(\prod_{i=0}^{u-1}(2^u-2^i)>2^{u^2}/4\) such tuples. Their expected number is at most \(2(2^k N L_0/2^{n-k})^u\). Take \(u=\lceil(3k-a)_++C'\sqrt n\rceil\) for a sufficiently large constant, treating \(u>k\) trivially. The resulting tail absorbs all \(2^{O(n)}\) choices of anchor, translations, constants and cuts. Disjointness has a zero-vector row of degree \(2^{d'}\).

For the deterministic claim fix the left map, parameters, and both translations. For each of \(u\) linearly independent column labels choose an arbitrary row label. Before conditioning on independence of their right low vectors, the right own words are independent uniform full words. The right cross contributions are fixed by the chosen rows. The actual matching-interval probability is at most \(2(L_0/P)^u\). There are at most \(N^{2u}\) ordered choices. Union over both full translations and all three arithmetic parameters costs at most \(2^{5n}\). For \(u=48\), \(u(a-2k)-5n=\Omega(n)\) throughout the stated window. Hence the active column labels span dimension at most 47, and the same holds for the rows. Multiply the two size bounds and sum the exponentially small failure probabilities over all cuts. The fraction assertion for fixed \(M\) follows directly from the exact mean \(L_0\) and Markov's inequality.

The degree bounds obstruct pair-preserving embeddings with many incident positives on random full tiles. An OV decision reduction can use empty instances, sparse positives, or pair-dependent decoding. These results give no average-case fine-grained lower bound for that problem. The restricted matching cost above arises even though the actual deterministic output is sparse.

## Measured work

The production family uses \(K_1=\mathtt{bf58476d1ce4e5b9}\), \(K_2=\mathtt{94d049bb133111eb}\), and \(G=\mathtt{9e3779b97f4a7c15}\). The published Wave 5A run uses \(Q=193,r_1=3,r_2=2\) and its **actual full** \(K_1=9237383229939034859\), giving \(I=1478954115974147523\). Its reduced \(I\bmod 2^{54}=1773438196624835\) alone does not determine the top-phase test. The strengthened denominator run uses \(Q=8191,r_1=1,r_2=32,I=31489458901606399\). Both keep the production \(K_2,G\) unless explicitly marked as second-inverse tests. Reduced widths use the published Wave 5A rows at 16, 20, and 24, and the earlier small-denominator constructor at every width 12–24. [Wave 5A parameters][wave5params] · [Strengthened line][line]

**Dense native tiles.** Each matrix is sampled uniformly at full row rank, conditioning on a transverse chart. The unplanted and planted matrices have half-ranks \(63,63\) and \(63,63\) at \(k=10\), and \(63,64\) and \(64,64\) at \(k=11\). All four have \(R_{2k}=4k\). The rows below are the unplanted tiles. “Probes” counts compatible expanded record pairs submitted to the complete residual predicate, after joint cell tests and per-query deduplication. Hash lookups and table searches have separate columns.

| \(k\) | \(K_1\) | Expanded records | Joint hash lookups | Exact probes | Search comparisons | Existential pairs |
|---:|---|---:|---:|---:|---:|---:|
| 10 | Production | 65,536 | 13,058,114 | 1,175,703 | 12,092,765 | 1,569 |
| 10 | Wave 5A \(Q=193\) | 65,536 | 28,667,366 | 34,893 | 356,841 | 275 |
| 10 | \(Q=8191\) | 65,536 | 7,852,841 | 274,314 | 2,830,049 | 1,705 |
| 11 | Production | 524,288 | 80,363,664 | 7,671,152 | 64,708,068 | 23,137 |
| 11 | Wave 5A \(Q=193\) | 524,288 | 171,791,107 | 672,716 | 5,680,091 | 3,628 |
| 11 | \(Q=8191\) | 524,288 | 63,038,863 | 627,762 | 5,320,270 | 21,736 |

At \(k=10\) the requested \(N^{1.65}\) comparison is 92,681.90 operations, and the actual frontier budget is 5,792.62. At \(k=11\) the respective counts are 290,866.98 and 23,170.48. One probe column falls below the larger threshold. All six index runs exceed it when hash lookups are included. The maximum existential row or column degrees in the dense production / published-line / strengthened-line examples were \(8/3/7\) and \(28/7/26\). Randomly planted companion runs recovered their seeds. The JSON records also charge postings, template construction, per-table sorting, deduplication comparisons, and successful interval hits. [Dense and adjacent native audits][native] · [Published Wave 5A audits][wave5]

**Structured native tiles.** The table split through the high digit was run at the nearest integral predicted cut. At \(k=10\) the same unplanted adjacent tile as the default audit was used. At \(k=11\) trial 57 was chosen from 96 deterministic offsets/charts to reduce cold table size, using only mask equalities. This selection is relevant to finite counts. Every physical label pair and both complete branch lists were checked independently.

| \(k,t_0\) | \(K_1\) | Stored terms | Cold sort comparisons | Interval queries | Search comparisons | Representatives | Distinct pairs |
|---|---|---:|---:|---:|---:|---:|---:|
| 10,14 | Production | 20,155,392 | 589,981,681 | 4,096 | 7,789 | 1,654 | 1,398 |
| 10,14 | \(Q=8191\) | 20,155,392 | 595,621,561 | 4,096 | 6,979 | 1,741 | 1,391 |
| 11,15 | Production | 37,791,360 | 1,119,567,341 | 7,680 | 14,933 | 8,795 | 7,416 |
| 11,15 | \(Q=8191\) | 37,791,360 | 1,127,228,717 | 7,680 | 12,532 | 9,224 | 7,842 |

A directory on leading phase bits accelerates searches in large sorted tables. Every cold comparison and directory input is charged once per reached profile. The default native suite uses \(t_0=k\), a smaller one-tile table. At \(k=10\) on the production tile its 186,624 terms require 368,640 queries. The deeper table reduces this to 4,096. The global asymptotic theorem includes **all** profiles. These finite runs built the profiles actually reached by their inputs. [Deep native audits][deep]

The small-table deterministic join was measured separately on \(3J=1\bmod 2^{2k}\) with dense higher bits copied from the production inverse and zero own top rank. Both first-multiplier families took 16 class blocks at both native cuts. Each \(k=10\) run built 8,192 unary keys, issued 8,192 bucket lookups, and made one exact interval test. At \(k=11\) those counts were 16,384, 16,384, and one. Each recovered the single planted seed, with zero bucket sort comparisons. Keys plus lookups plus the range test cost 16,385 and 32,769 units, below the requested finite threshold at both cuts and above the two frontier budgets. [Carry-class audits][carry]

**Full seed sets.** Across 105 complete graph/stride/target runs the three reporters and boundary suite recovered **171 seeds**, exactly matching **220,028,928 independent forward evaluations**. Each of the following three full suites covers every \(n=12,\ldots,24\) with both first-multiplier families.

| Complete suite | Runs | Physical tiles or projected bases | Forward evaluations | Seeds |
|---|---:|---:|---:|---:|
| Adjacent full-span | 26 | 464,384 | 67,100,672 | 43 |
| Short second inverse | 26 | 464,384 | 67,100,672 | 48 |
| General rank solver, \(R_d=d+1,\ R_k=2k-1\) | 26 | 1,243,136 | 67,100,672 | 56 |
| Additional dense boundary and published-line graphs | 27 | 98,304 | 18,726,912 | 24 |

The rank suite varies \(d\) about \(2k\). Its fine high system has a one-dimensional kernel, so every compatible fine anchor has two graph completions. Four extra native projected bases with \(R_d=21,23\) each recovered their planted seed. In every case the reference enumerates allowed high-raw completions independently, compares the full existential set by a sorted circular sweep, and checks every deterministic graph pair by inverting the **opposite** side. The full forward oracle separately evaluates the observation by byte tables. Boundary targets include both signed endpoints, the first excluded integer on either side, zero stride and half-word stride. [All widths][small] · [General matrix elimination][rankdata] · [Boundary runs][boundary]

Across 206 logged runs, including repeated examples at different cuts or predicates, the reference evaluated 372,077,952 physical graph pairs and 888,843,008 single-branch completions. Of these, the 60 native tile or projected-base runs evaluated **152,043,520** physical graph pairs and **314,572,800** single-branch completions. The native runs cover individual tiles or bases. The growing-width estimates follow from the preceding bounds.

## Reproduction

Run from this directory with a C++20 compiler supporting 128-bit integers and Python 3.10+. The Python driver imports the earlier exact LLL routine and denominator constructor read-only. Every emitted count is integer except timing fields and decimal exponents. The global rank solver itself requires only the C++ sources.

~~~sh
export TMPDIR="$PWD"
c++ -std=c++20 -O3 -Wall -Wextra -Wpedantic joint.cpp -o .joint
python -B audit.py gate
python -B audit.py small > small.jsonl
python -B audit.py native > native.jsonl
python -B audit.py wave5 > wave5.jsonl
python -B audit.py deep > deep.jsonl
python -B audit.py carry > carry.jsonl
python -B audit.py rank > rank.jsonl
python -B audit.py boundaries > boundaries.jsonl
python -B bounds.py > bounds.jsonl
~~~

The standalone solver accepts arbitrary observation rows. Pipe decimal integers to \(\texttt{./.joint solve}\) in the order \(\texttt{n k d table_bits I J G target}\), followed by \(n\) pairs \(\texttt{left_row right_row}\), row zero first. It writes one unsigned seed per line, with the trailing linear \(A_{31}\) already folded into the rows. The executable supports \(12\le n\le64\), \(k\le d\le b\), and at most sixteen digit positions on either side of the table split. The audit checks the standalone seed stream against forward evaluation at widths 12–16. The rank mode enumerates every projected base, which can be expensive on dense unstructured input. [Reporter and word oracle][code] · [Rank solver][rankcode] · [Generator and checks][driver]

![Structured whole-solver exponents across physical cuts](exponents.svg)

The plotted curves follow (1) at \(d=R_d=2k\). Regenerate the figure with \(\texttt{python -B bounds.py --figure}\) and Matplotlib.

**Outcome.** The all-multiplier rank family reaches \(55.02575s\) at the full cut and \(56.02814s\) at the largest cut. All 105 complete comparisons and 60 native tile or projected-base comparisons matched. For random dense observations the high-column projection has \(2^n\) different bases, yet almost all tiles have empty deterministic output. A universal improvement would need to locate the relevant bases or decide their joint emptiness more cheaply than the measured joint-cell index. The matching lower bound prices explicit same-cell visits with bounded refinement. The degree bounds rule out dense positive pair gadgets. Neither establishes hardness of locating sparse hits on affine tiles.

[w11]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w11_fulltile/REPORT.md
[w8]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w8_zeta/REPORT.md
[lll]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w3_lll/REPORT.md
[signed]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w11_fulltile/collisions.cpp
[w11c]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w11_highoverlap/REPORT.md
[line]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w9_adaptive/certificates.jsonl
[wave5params]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w5_omegak/growing.jsonl
[bounds]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w12_jointtile/bounds.py
[numbers]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w12_jointtile/bounds.jsonl
[native]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w12_jointtile/native.jsonl
[deep]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w12_jointtile/deep.jsonl
[small]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w12_jointtile/small.jsonl
[wave5]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w12_jointtile/wave5.jsonl
[rankdata]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w12_jointtile/rank.jsonl
[boundary]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w12_jointtile/boundaries.jsonl
[carry]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w12_jointtile/carry.jsonl
[code]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w12_jointtile/joint.cpp
[rankcode]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w12_jointtile/rank.hpp
[driver]: /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w12_jointtile/audit.py
