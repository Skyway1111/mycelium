# Wave 12C. Two-sided joins, sparse carry, and four-polytope incidence

* A two-sided trie that materializes the common bottom prefixes of its two short-key lists has target-mean exponent **56.891965 per 64 bits** on the Wave 5C example and **56.861537** on a family that also has Wave 5A hard denominators and permits dense second multipliers. On the latter family, supplying the active requests drops the full-list scan exponent to **55.680741**. A modular relation between the two window generators gives an all-solutions solver of exponent **54** for a growing family outside both Wave 11C inverse families, with arbitrary odd second multiplier and arbitrary full-rank observations.
* For every fixed **$c<c_*=1.51769034\ldots$**, exact signed carry with at most $c\log_2 r$ shared features requires stretched-exponential local load, with no magnitude restriction. This includes the former open endpoint $j=\log_2 r$. At width 16 an exact load-four nonnegative realization would have to average **more than 270** three-term leaking zeros, including **more than 24 with products $(t,t,-2t)$, $t>0$**, and can have at most **419** three-term zeros per row.
* For the vertex–facet matrix $V$ of **every convex four-polytope**, and for each row/column restriction, $\sqrt{\operatorname{degeneracy}(V)}/40000\le\gamma_2(V)\le2\sqrt{\operatorname{degeneracy}(V)}$. Improving the norm bound for unrestricted incidences requires improving a hereditary extremal incidence bound. The proof counts four-cycles through a vertex–facet flag and allows irregular degrees.

The unrestricted solver still has uniform-target expected time $O^*(2^{113n/128})$. The four-sparse feasibility of widths 9–16 and a size-only improvement on $O(N^{1/6})$ for all four-polytopes remain open here. [Problem and wave history](../../MATH_AND_WAVES.md) · [Wave 5C](../xsetseed_astra_w5_sparse/REPORT.md) · [Wave 11C](../xsetseed_astra_w11_highoverlap/REPORT.md)

## 1. Physical reporting

Write $A_s(u)=u\oplus(u\gg s)$, $F=K_2 A_b K_1 A_a$, with the multipliers acting modulo $2^n$. Given $G$, full-rank $M=[M'_L\mid M'_H]$, and uniform target $t$, list all $u$ with $M'_L F(u)\oplus M'_H F(u+G)=t$. The shifts are nearest to $30n/64,27n/64$. An exponent written in bits per 64 multiplies $n/64$. $O^*$ suppresses polynomial factors.

### A relation between generators

**Theorem 1.** Let $k\le n-2b$ be a positive full-window cut with $k\le b$, $m=2^{n-k}$, $s=n-k-2b$, $N=2^k$, $W=2(2^{n-a}-1)$, and $I=K_1^{-1}$. For integers $Q\ge1$ and $H$, let $R$ be the centered residue of $QI(2^b-H)\bmod 2^{2b}$ and set
$$
 A=QW+2^s(N-1)|R|,\qquad D=(1+|H|)(N-1).
$$
For polynomial-bit parameters the expected listing time is
$$
 O^*\!\left(2^{n-k}+2^n\min\{1,(A+1)(D+1)/m\}\right)
$$
with $O^*(2^k)$ working space. In particular $n=64l,\ k=10l,\ H=Q=1,\ |I(2^b-1)|_{2^{2b}}\le2^{24l}$ gives $O^*(2^{54l})$.

**Proof.** A low $n-k$ output word determines $K_2^{-1}x\bmod m$. Complete its top bits by zero, undo $A_b$, and clear the two $k$-bit intervals beginning at $s,s+b$ to obtain $C$. The finite shift series for $A_b^{-1}$ gives $y=C+2^sz_2+2^{s+b}z_1\bmod m$, $0\le z_i<N$, for all middle words with this low output. On a solution $|I(y_H-y_L)-G|_m\le W$, since each $A_a$ changes its input by at most $2^{n-a}-1$ in circular distance. In the scaled cleared difference the digit terms reduce to
$$
 2^sQI(\delta_2+H\delta_1)+2^sR\delta_1\bmod m,\qquad |\delta_i|<N .
$$
The first digit has magnitude at most $D$. The second term enlarges the interval to radius $A$.

Use the lattice $\{(h,z):h+2^sQIz=0\bmod m\}$, scale its axes by $1/A,1/D$, and reduce a basis in dimension two. A reduced basis $b_i$ and its reciprocal basis $b_i^*$ obey $\|b_i\|\|b_i^*\|=O(1)$ by the angle bound. Bin fractional reciprocal coordinates of $(x/A,0)$ at circular widths comparable to $\min(1,C_0\|b_i^*\|)$ for an absolute $C_0$ large enough for the box diameter. A valid difference lies in neighboring bins. Conversely each neighboring-bin difference lifts into a constant enlargement of the box by summing its reduced-basis coefficients. Store one left anchor and probe a constant number of bins per right anchor, translating by $QG$.

In the $n$-dimensional affine output fiber choose $k$-spaces fixing opposite low outputs by rank-nullity. If their intersection has dimension $j$, quotient it out. There are $2^{n-2k+j}$ outer blocks, $2^{k-j}$ unary anchors per side, and $2^j$ shared completions per match. A full pair belongs to one block and one pair of incidences. Averaging over targets weights each full output pair by $2^{-n}$. Restoring its actual digit differences after a grid hit only enlarges the box by another constant. The independent uniform full middle words have scaled difference uniform on a coset of the subgroup of step $\gcd(Q,m)$. For each of $O(D+1)$ digits the probability of a length-$O(A)$ arc is $O((A+\gcd(Q,m))/m)=O(A/m)$. This proves the build and verification charges, including singular observation halves and shared directions. Invert the left word and forward-check the right word to emit each solution once. At the stated cut $A=O(2^{34l}),D=O(2^{10l}),m=2^{54l}$. [Inverse-chart grid](../xsetseed_astra_w3_lll/REPORT.md)

**Breadth.** Take $I=(1+2^{27l})r_0\bmod 2^{54l}$, for every odd $2^{23l}\le r_0<2^{24l}$, with arbitrary higher bits. The residual is $-r_0$. On the low $27l$ bits no $Q=2^{o(l)}$ can wrap $Qr_0$ or attain the Wave 11C balanced raw-band height $12.40371l+o(l)$. At its long precision $P=(52.79814\ldots)l+O(1)$ the inverses are distinct. At most $O(X(1+\log X))$ residues admit $qI=r\bmod 2^P$, $0<|qr|\le X=2^{9.522l}$. For odd denominators count the possible integer pairs. For even denominators divide the common $2^\nu$ out of numerator and denominator, count pairs with product at most $X/4^\nu$, and allow $2^\nu$ lifts. Summing proves the bound. Thus all but an exponentially small fraction miss both stated short-rational and two-band guarantees. The solver uses the inverse chart of the physical mixer and saves a digit dimension before enumerating pairs.

### The cost of certifying common prefixes

The Wave 5C graph has a cell part $A$, long and short quotient alphabets $B,C$, and enumerable cover $R\subset B\times C$. The incidences $AB,AC$ come from neighboring physical lattice addresses in a common chart block. At the balanced split write $\lambda^4=3\lambda^3+2\lambda+4,\lambda>3$, $\gamma=\log_2\lambda-1$, $k_0=(64-8\gamma)/7$, $q_0=34-k_0-4\gamma$, $p_0=30+q_0$. Actual $k,q,p$ equal these normalized widths times $n/64$ up to rounding. Put $\ell=n-k-2b$, $h=64-k_0=55.680741\ldots$, $d=4k_0-30=3.277035\ldots$. All three inputs have exponent at most $h$. The target-mean compatible leaves, counting physical multiplicities, also have exponent at most $h$.

**Theorem 2.** In the Wave 5C hard-chart construction, for every specified odd $K_2$ (including dense choices) there are a first multiplier, growing stride and full-rank two-invertible-half chart for which the expected number of distinct triples
$$
 (a,b,z),\quad ab\in AB,\qquad z\in \pi_\ell(N_C(a))\cap\pi_\ell(R(b))
$$
is $\Theta(2^{n-k}(\lambda/2)^\ell)$ for the Wave 5C cover or the exact seed-image relation. Here $\pi_\ell$ takes the untouched low bits of the short quotient. The normalized lower exponent is $64-k_0+\gamma(10-k_0)=\mathbf{56.891965\ldots}$. A two-sided radix join that emits these common-prefix records pays this cost even with free removal of every empty prefix.

**Proof.** We use two physical input facts established in Wave 5C. Its good inverse has, for each fixed long low word, at least a constant times $\rho=2^{3k-a}$ coarse-passing right-word fraction **in each entire canonical $q$-bit prefix**. Its growing stride gives a bottom raw relation $P_\ell$ of cardinality $\Omega(\lambda^\ell)$. For each long word of bottom raw value $v$, each prescribed right bottom value in $P_\ell(v)$ extends to a real seed with that long prefix. Both facts precede the choice of affine chart maps. Bottom $\ell$ bits are untouched quotient coordinates. Multiplication by the odd first multiplier permutes their values, so the short bottom tags are distinct and lie in the cover row.

Let $H_L,H_H$ be independent uniform rank-$(n-2k)$ block maps on $n-k$ low output bits. For a fixed long word and one prescribed short bottom tag the number of eligible right low words is $\Omega(2^{n-k-\ell}\rho)$ by summing complete $q$-prefixes. Sampling the matching right block under $H_H$ and uniform target gives mean $\Omega(2^{4k-a-\ell})$, whose exponent is $(3.277035-1.680741\ldots)n/64$. Indicators for distinct right words have nonpositive covariance since their difference is in the kernel with probability $(2^k-1)/(2^{n-k}-1)\le2^{-(n-2k)}$. Chebyshev bounds a missing tag by $o(1)$, uniformly per marked word and tag. A second long word with the same long key shares its block with probability at most $2^{n-p-(n-2k)}=o(1)$ after union-bounding all such words for the fixed one. Dropping collisions and absent tags loses $o(1)$ of the expected marks. Before dropping, the number is $2^{n-k-\ell}|P_\ell|$ by balanced unary marginals. All surviving marks are distinct requested triples. Averaging fixes maps, and the loss estimate gives a fixed chart with the bound on a constant fraction of targets. This uses Wave 5C's smoothing at the entire short prefix. [Physical smoothing, stride extension and block experiment](../xsetseed_astra_w5_sparse/REPORT.md)

For the matching upper bound, at depth $i\le\ell$ each bottom tag is the odd-multiplier image of a raw neighbor in the length-$i$ two-limb carry relation, even in the enumerable cover because its initial $n-2a$ bits were generated by this carry language. Allowing every entering carry gives at most $O(\lambda^i)$ raw pairs by the exact worst-stride recurrence. Each long word has exactly one left cell and its bottom raw marginal has constant multiplicity $2^{n-k-i}$ on the chosen zero-overlap chart. Hence the record count at depth $i$ is at most $O(2^{n-k}(\lambda/2)^i)$. Building both tries costs input size times $O(q)$. From each common prefix one tests just two children. Summing this geometric bound proves a matching runtime exponent **through depth $\ell$**. [Carry projection and rate](../xsetseed_astra_w4_ylang/REPORT.md)

### A common family with Wave 5A hard denominators and dense second multiplier

**Theorem 2a.** At the same cut one can require the Wave 5A hard-denominator property (for its stated subexponential direction budget), any prescribed odd $K_2$, and a full-rank chart. The worst target-mean cost of the two-sided binary prefix traversal down to depth $\ell$ on the family constructed below has exponent **56.86153655**. The exponent for the number of records *at* depth $\ell$ is **56.84974131** with stride chosen to maximize that depth. The maximizing depth for traversal is $(1.63851756\ldots)n/64+o(n)$.

**Choosing one denominator that does both jobs.** Take Wave 5A's $L=\lfloor a/4\rfloor$ and prime $D_0=2^{15n/64-o(n)}$. Put $B=2^b$. Its construction offers $\Omega(D_0)$ distinct projective slopes $(p_1,p_2)$ from primitive pairs $1\le r_1,r_2\le\sqrt{D_0}$, with $r_1$ odd, via
$$
 D_0(I\bmod B)=Bp_1+r_1,\qquad D_0 I=B^2p_2+Br_2+r_1.
$$
More precisely the count is at least $\lfloor\sqrt{D_0}\rfloor^2/4$. At most $D_0/512$ slopes are spoiled by that construction's sparse-prefix exclusion after its invertible change of directions. The count follows by mapping each bad projective point to its line through the origin. The defining primitive pairs have cross determinant of magnitude less than $D_0$, so they yield different slopes. [Hard-line construction and original direction-budget hypotheses](../xsetseed_astra_w5_omegak/REPORT.md)

With $N=2^k<D_0$, map $[0,N)^2$ to $p_1x+p_2y\bmod D_0$. For a uniform projective slope its collision probability for two independent digit pairs is at most $N^{-2}+(1-N^{-2})/(D_0+1)$ because any nonzero digit difference annihilates one projective slope. If the image fractions are $t_j$, the mean of $\sum(t_j-1/D_0)^2$ is at most $N^{-2}$. A support of size at most $D_0/2$ would give squared deviation at least $1/D_0$. Since $D_0/N^2=o(1)$, only $o(D_0)$ slopes fail the half-support test. Choose one passing both exclusions. The actual normalized digit directions $I/B,I/B^2$ are within $r_1/(BD_0)$ and $(Br_2+r_1)/(B^2D_0)$ of the corresponding rational directions modulo one. For $O(N)$ digits their combined displacement in the modulus $m=2^{n-k}$ is $o(W)$, since its ratio to $W$ is $O(2^{a-b}/\sqrt{D_0})$. The rational center spacing $m/D_0$ is exponentially larger than $W$. Thus the union of the half-radius boxes around the actual centers has size $\Omega(D_0W)$. Even a constant enlargement of the original box has size $O(D_0W)$.

**Uniform smoothing at the required prefix.** It suffices to condition on a canonical short prefix of length $q'=n-2b$, much shorter than the full quotient prefix $q$. Given this prefix, the cleared right word is a fixed translate of $2^{q'}Z+2^{n-b}T$ with independent uniform $Z,T\in[0,H)$, $H=2^{b-k}$. This follows by reading the two remaining runs of free bits around the upper cleared window. Dither the anchor difference by independent uniforms $U+2^{q'}J$ with $0\le U<2^{q'}$, $0\le J<V=2^{2b-a}$, so the dither has magnitude at most $W/2$. The low $q'$ bits are uniform, the top $b-k$ bits uniform conditionally by odd multiplication on $T$, and the middle is a translate or reflection of $IZ+J\bmod B$.

In each block of $D_0$ consecutive $Z$ values, the points $IZ\bmod B$ are within $r_1$ of a translate of the $D_0$ equally spaced points $Bj/D_0\bmod B$. This uses $I/B=p_1/D_0+r_1/(BD_0)\bmod1$ and $p_1\ne0\bmod D_0$. Every cyclic interval of width $V$ therefore contains between $D_0(V-2r_1)/B-O(1)$ and $D_0(V+2r_1)/B+O(1)$ such points. Here $V\gg r_1$, $D_0V/B\gg1$ and $H\gg D_0$. Cover the last incomplete block by one full block for the upper bound, and drop it for the lower bound. The conditional density of the dithered difference is between constant multiples of $1/m$ at every residue. This holds for every long word, hence also separately for each specified bottom tag at depth $i\le\ell$.

If the dithered difference is in a half-radius box, the undithered difference is in the coarse test. Conversely an accepted neighboring grid cell implies membership in a constant enlargement of the box by the reciprocal-basis lifting argument. Adding the dither still gives such an enlargement. The conditional coarse-passing fraction is consequently $\Theta(D_0W/m)$ on this hard denominator. This calculation avoids imposing the stronger smoothing condition at precision $q$.

**Exact cost at each depth.** Put $L_0=2^kD_0W/m=2^{(2k_0-15)n/64-o(n)}$. For each extendible tag and each long word, the right-block hit count has mean $\Theta(L_0/2^i)$ and variance at most its mean in the random chart experiment of Theorem 2. The probability of a nonzero count is $\Theta(\min(1,L_0/2^i))$ by Cauchy–Schwarz on that count and Markov. For a fixed surjection the target-averaged hit probability still has the same upper bound by the first moment. Dropping repeated long keys in a block costs at most $O(2^{2k-p})$ of the marked words, exponentially smaller than the hit probability throughout $0\le i\le\ell$. Choose stride limbs to maximize the length-$i$ raw relation. Wave 5C's extension argument applies at each $i\le\ell$ by using the extremal bottom two limbs and forcing the entering carry with the two opposite stride bits in the free gap $[q,a)$. There are $\Theta(2^{n-k}(\lambda/2)^i)$ marked word–tags. For every stride the same expression is an upper bound. Thus the worst target-mean record count, with the stride and chart allowed to attain the chosen depth, is
$$
 \Theta\!\left(2^{n-k}(\lambda/2)^i\min(1,L_0/2^i)\right).
$$
The peak is at $i=\lfloor\log_2 L_0\rfloor+O(1)$, since $1<\lambda/2<2$. The sum across depths has the same exponent. A single stride maximizing the peak suffices for the full traversal lower bound. Writing $i_c=2k_0-15$ and $\ell_0=10-k_0$, the peak exponent is $h+\gamma i_c$ and the last-depth exponent is $h+\gamma\ell_0+i_c-\ell_0$. Both exceed 56.5. This charges a specific class of joint-prefix reporting algorithms even with both physical lists preprocessed.

**Theorem 2b (cost with the active requests supplied).** On the same hard-denominator family, the compatible physical leaf count has target-mean upper exponent **54.042224**, for every zero-overlap chart of the specified block-map form. For the random block maps above, all triangles can be listed with expected input-plus-scan exponent **55.680741** when supplied only the set of $AB$ edges lying in at least one triangle. Each selected request scans its **entire** local $C$ list. One can fix a single full-rank matrix with this target-mean advice bound and the prefix traversal lower bound of Theorem 2a. In particular charging all oracle-dispatched scans on this family cannot prove a 56.5 wall.

**Proof.** In a target-averaged full pair the two middle words are independent uniform words. Conditional on the whole long word and the short prefix of length $q$, the modular full difference $I(y_H-y_L)\bmod m$ is uniform on a residue class modulo $2^q$. A coarse hit restores into $O(D_0)$ arcs of width $O(W)$, by the rational-center upper bound, even after the two actual word digits are reinserted. Since $2^q\le W$, the conditional passing probability is $O(D_0W/m)$. The two quotient keys have independent uniform marginals before filtering, and membership in the cover is determined by the conditioned data. Thus the expected number of compatible full pairs is at most
$$
 O^*\!\left(2^n\frac{D_0W}{m}\frac{|R|}{|B|\,|C|}\right).
$$
At the balance the cover fraction has upper exponent $-d=-(4k_0-30)$, giving total exponent $49+k_0-d=79-3k_0=54.04222365\ldots$. Low-pair membership in these zero-overlap charts has probability $2^{-(n-2k)}$ and every included low pair has exactly one high completion at any fixed remaining target. Hence the same bound counts the compatible low-pair witnesses.

For each possible compatible coarse low pair $(x,y)$ charge the local scan at $x$ to its inclusion. Over random maps and target, conditioning on inclusion leaves both maps uniform, since it just fixes the independent target block value. Another coarse-neighbor right low word $y'$ belongs to that same block only when $H_H(y'\oplus y)=0$, with probability at most $2^{-(n-2k)}$. The upper smoothing bound gives $O(2^{n-k}D_0W/m)$ possible coarse-neighbor right words for this $x$, before the block constraint. Thus its conditional expected complete list length is $O(1+L_0)$. Summing over compatible witnesses overcharges any selected $AB$ edge, as required for an upper bound. The list cost has exponent at most $(79-3k_0)+(2k_0-15)=64-k_0=h$. Build the three input lists in $O^*(2^{hn/64})$ and charge actual expansions to the preceding leaf bound.

At peak depth, Theorem 2a obtains a constant fraction of the available word–tags in joint expectation, and their count is deterministically bounded by their supply. A constant fraction of maps therefore have target mean at least a constant fraction of that supply. Markov on the target-averaged advice cost leaves one such map with the stated upper exponent. The inputs themselves have target-mean order $2^{n-k}$ long incidences on suitable maps. Indeed liveness fails on only $O(1/L_0)$ of the expected long-word mass by the unrestricted block variance bound, and same-key block collisions lose $o(1)$ more. These good events can be imposed simultaneously. The advice is precisely the missing algorithmic step. The upper bound concerns the constructed family of maps and multipliers.

**A skewed physical instance.** If $\nu_2(G)\ge a+\ell_0$, $n-2b\le\ell_0\le q$, the two $A_a$ words and hence the two middle words agree modulo $2^{\ell_0}$ on every seed. The short quotient restricted to these bits has $\ell_0-k$ independent coordinates because its single omitted $k$-window is complete there. Projection from the long quotient to the same short-prefix quotient is well-defined. Intersect the enumerable cover with this equality. Each long row then has at most $2^{q-\ell_0}$ short neighbors. Building the filtered cover and scanning these rows on $AB$ costs $O^*(2^{(64-k_0)n/64+q-\ell_0})$, including verification by the original compatible-leaf bound. At $\ell_0=q$, one lookup per long incidence gives exponent **55.680741** for all $K_1,K_2,M$, including Wave 5A denominators and dense second multipliers. A strict gain follows when $q-\ell_0<(56.5-h)n/64$ with linear slack. High-valuation strides already have faster end-to-end algorithms. This example gives an actual quotient scan that succeeds when its cover degrees are skewed. [Stride algorithm](../xsetseed_astra_w10_algbreak/REPORT.md)

### Unrestricted mixed requests and degree buckets

For a known tripartite graph give each edge $e=ij$ weight $w_e=\min(|N_K(i)|,|N_K(j)|)$ in the third part. If activating a request permits a whole-neighborhood scan from either input and different triangles can be dispatched to any of their three edges, the **exact optimum with free dispatch information** is the minimum weighted edge set meeting all triangles. Each reported triangle activates one of its edges. Conversely, scan the cheaper list at each selected edge, hash the opposite incidence and use a canonical emitting edge. The fractional relaxation and dual are
$$
 \min_{z\ge0:\ \sum_{e\in T}z_e\ge1}\sum_e w_e z_e
 =\max_{y\ge0:\ \sum_{T\ni e}y_T\le w_e}\sum_T y_T .
$$
Rounding at $z_e\ge1/3$ gives an integral cover within three times the fractional optimum. Thus a fractional triangle packing characterizes the possible lower exponent up to constants in this advice model. For a finite certificate, greedily put the minimum residual edge capacity on each triangle. The tight edges cover all triangles and have total cost at most three times the packed mass. Discovering a cover or certifying its triangle-free remainder requires additional work.

For the published prescribed-entry charges, requests in a fixed rotation with maximum degree $K$ on either outer side have at most $K^{\epsilon_*}$ speedup over their designated full-list triples, $\epsilon_*=\log4/(5\log10)$. A call of outer width $L$ and inner width $D$ costs at least the partial-output count and $LD^{1/\epsilon_*}$, and handles at most $LKD$ such triples. Taking the smaller bound gives $\min(D,KD^{1-1/\epsilon_*})\le K^{\epsilon_*}$. Thus one may put the corresponding $w_e/K^{\epsilon_*}$ capacities on the packing lower bound for calls that process one entire input neighborhood per activated request. Different outer products have separate calls. This bounds those published cost formulas. [Prescribed-entry theorem, Corollaries 26, 31–32](https://arxiv.org/html/2610.06783v1)

For a specified partition of each vertex part into degree buckets, the exact number of inner membership probes when each Cartesian triple of buckets may choose a rotation and each request its cheaper endpoint is the sum, over bucket triples, of the minimum of the three restricted sums of $w_e$. Empty relation slices require zero probes. Each triangle has exactly one bucket triple, proving the formula. Building buckets and their restricted incidences costs an additional input-linear factor times the number of choices of the remaining bucket. Dyadic bucketing of the two degrees per vertex has polynomially many choices in the word width.

The complete physical checks use Wave 5C finite smoothing inverses, dense $K_2=\mathtt{0x94d049bb133111eb}\bmod 2^n$, exact all-seed covers, seeded invertible charts, and either zero or the production stride reduced modulo the word. The prefix column counts occupied joint-prefix records. The final column gives certified lower and upper bounds on the oracle mixed scan optimum. The bucket column counts probes before incidence multiplicity expansion.

| $n$ | $G$ | Triangles | Joint prefixes | Best whole rotation | Dyadic buckets | Mixed packing, cover |
|---:|---:|---:|---:|---:|---:|---:|
|12|0|497|1,518|2,048|2,048|497–581|
|12|3,093|1,648|3,060|3,920|3,920|2,266–5,389|
|14|0|941|6,108|8,192|8,192|941–1,439|
|14|15,381|3,086|11,192|15,661|15,659|4,084–7,358|
|16|0|7,084|16,384|16,384|16,384|7,084–7,128|
|16|31,765|35,340|16,384|56,657|56,657|46,363–106,262|

The smaller of the displayed cover and whole-rotation costs is also a valid upper bound. Under fully joint nonhierarchical pruning the sum of exact intersection lengths in a single rotation equals the triangle count. Theorem 2 charges intermediate records at a particular precision. The unrestricted mixed packing exponent on the dense hard-stride mixer and the work to certify arbitrary empty two-sided intersections are open.

## 2. Exact signed carry beyond a full logarithm

In an opposite-parity component the suffix matrix is indexed by $\mathbb F_2^{r-1}$ on each side. After complementing a column mask the allowed XOR set is $S=\{z:z\mathbin{\&}(z\gg1)=0\}$. Equivalently the physical discrepancy before complement has low bit one and no two consecutive zeros. Each endpoint uses at most $s$ nonzero real named features and every pair shares at most $j$. In this section exact support alone suffices. The numerical nonzeros can have either sign. Write $\gamma_2(B)=\inf_{B=LR^\top}\max_i\|L_i\|_2\max_j\|R_j\|_2$. For an XOR matrix this equals the sum of the absolute **normalized** Walsh coefficients of its mask. Walsh diagonalization gives a factorization with that norm by splitting each eigenvalue's magnitude equally. In the reverse direction the normalized trace norm is a lower bound by the Frobenius product inequality.

**Theorem 3.** For every fixed $\eta>0$ there are positive constants $a_\eta,b_\eta$ such that, for $j\ge2$,
$$
 \log_2 s\ \ge\ a_\eta\,\frac{r}{j\,2^{(1+\eta)j}}-b_\eta\log_2(2r).
$$
In particular every $j\le c\log_2 r$, with fixed $c<1$, forces stretched-exponential load. For each $\epsilon>0$ with $1-c-\epsilon>0$ one may take $\log_2s=\Omega_{c,\epsilon}(r^{1-c-\epsilon}/\log r)$. The former cutoff was $c<1/2$.

**A compressed Boolean matrix.** Fix a positive integer $d$, let $q=2^u$, $m=\lfloor dq/2\rfloor$, and consider $f$ on $m$ independent $u$-bit letters, equal to one if every letter is nonzero. For a frequency of letter-weight $d$ its normalized coefficient is the constant
$$
 a=(-1/q)^d(1-1/q)^{m-d},\qquad K=\binom md(q-1)^d
$$
with $K$ such frequencies. Put $p=2^{\lceil\log_2K\rceil}$. Choose a binary linear map from ambient frequencies to $\log_2p$ bits. Each distinct pair collides with probability $1/p$. The expected sum of squared bucket populations is $K+K(K-1)/p\le2K$. Fix a map $L^\top$ attaining this bound. Cauchy–Schwarz gives at least $K/2$ occupied buckets. Select one frequency $\xi_y$ in each occupied bucket $y$.

Restrict the physical test to $g_h(x)=f(Lx+h)$, with a uniform ambient shift $h$. Its coefficient at $y$ is the sum of $\widehat f(\xi)(-1)^{h\cdot\xi}$ over $L^\top\xi=y$. Pair it with $\operatorname{sgn}(a)(-1)^{h\cdot\xi_y}$ in occupied buckets and zero elsewhere. This multiplier has magnitude at most one. Averaging in $h$ kills every other frequency in each bucket, even frequencies of other letter-weights. Consequently some shift has $\gamma_2(g_h(x\oplus y))\ge K|a|/2$. With $d$ fixed and $q\to\infty$,
$$
 \frac{K|a|/2}{\sqrt p}\ \ge\ (1-o_d(1))\,b_d,\qquad
 b_d=\frac{e^{-d/2}(d/2)^{d/2}}{2\sqrt{2d!}},\qquad
 -\log_2 b_d=d/2+O(\log(d+1)).
$$
Indeed $K\le p<2K$, and the limit follows by expanding $\binom md$. The last estimate is Stirling's formula. The notation $o_d(1)$ here tends to zero as $q$ tends to infinity for the chosen $d$.

The physical width is only $3mq$. For each of the $m$ letters apply $q$ two-bit inequality tests, each preceded by a forced opposite separator bit. In the test for symbol $v$, the left writes 0 if its logical letter is $v$, and 1 otherwise. The right writes 0 if its letter is $v$, and 2 otherwise. Equality in some test is equivalent to equality of the logical letters. The left letters are the coordinates of $Lx$, and the right letters those of $Ly+h$. Every separator prevents a zero run crossing two tests. This realizes the entire XOR matrix. Duplicating endpoints, if a linear map has a kernel, preserves the factorization upper bound. Concatenating $t=\lfloor r/(3mq)\rfloor$ copies and filling unused bits oppositely gives a tensor power with $p^t$ logical endpoints per side and norm at least $(K|a|/2)^t$, by multiplication of the Fourier sums.

**The upper bound on a sparse dot.** On an $L_0$-by-$L_0$ restriction the nonzero indicator of a real $i$-coordinate dot, $i\le j$, has norm at most
$$
 2(1+C\log(2L_0))^{j/2}\,L_0^{(j-1)/(2j)} .
$$
On $v$ sampled rows the zero set of a nonzero column is determined by at most $i-1$ sampled row vectors spanning the vanishing ones. A zero column adds one trace, for at most $1+(v+1)^{i-1}$ traces. Sample $v=\lceil4\log(2L_0)/\delta\rceil$ uniform rows. With positive probability equal traces imply Hamming distance at most $\delta L_0$ for all column pairs, by a union bound. Replacing each column by its trace representative costs at most the square root of the trace count in norm by a one-hot factorization. The residual has at most $\delta L_0$ unit-magnitude entries per column and norm at most $\sqrt{\delta L_0}$. Take $\delta=L_0^{-1/j}$.

For each subset $T$ of shared names put the alternating sum of partial-dot indicators over $U\subseteq T$ on the rectangle in which both sides contain $T$. Summing these kernels returns the full indicator by Boolean inversion on an individual pair's actual intersection. For $|T|=i$, each endpoint participates in at most $\binom si$ rectangles. Balance each rectangle's factors and concatenate over them, then sum the contributions from $i=1,\ldots,j$. This multiplies the preceding upper bound by at most $(j+1)(2s)^j$. Both the sampling and the named-subset estimate retain their constants as $j$ grows. [Earlier sampling and inversion argument](../xsetseed_astra_w11_highoverlap/REPORT.md)

**Balance.** Choose $u=\lceil(1+\eta)j/2\rceil$. Now $\log_2p=2d\log_2q+O_d(1)$, $3mq=O_d(2^{(1+\eta)j})$, and the gain per gadget over the upper-bound power $p^{(j-1)/(2j)}$ in binary logarithms is at least
$$
 \frac{\log_2p}{2j}+\log_2 b_d-o_d(1)
 \ \ge\ \frac{\eta d}{2}-O(\log(d+1))-o_d(1).
$$
Choose $d$ large in terms of $\eta$ and then $j$ large enough that the gain exceeds one. Apply the upper bound with $L_0=p^t$, where $\log_2(2L_0)=O(r+1)$ since $\log_2p\le 3mq$. This gives $j\log_2s\ge t-O(j\log(2r))$. For the finitely many smaller $j$, take a larger constant $q$ for the same $d$ to obtain positive gain and absorb its fixed cost into $a_\eta,b_\eta$. For $t=0$ the asserted bound is trivial after adjusting constants. This proves Theorem 3. The loss $2^{-d/2+O(\log d)}$ is incurred by keeping one letter-weight layer.

### An additive bound below the logarithmic endpoint

**Theorem 3a.** For $j\ge2$ let $k=\lceil\sqrt{9j+4}\rceil$, $d=\lceil j/2\rceil+k$ and $w_j=3(2^d-1)2^d$. An exact signed factorization satisfies
$$
 \log_2 s\ \ge\ \frac{\lfloor r/w_j\rfloor}{j}-O(\log_2(2r)),
 \qquad w_j \le 48\cdot 2^{j+6\sqrt j}.
$$
In particular if $J=\log_2 r$ and $j\le J-(6+\epsilon)\sqrt J$, then $\log_2 s=\Omega(2^{\epsilon\sqrt J}/J)$ at sufficiently large $r$. At $j\le cJ$ with fixed $0<c<1$ the bound is $\Omega(r^{1-c}2^{-6\sqrt{cJ}}/J)$.

**Encoding.** Index each endpoint by a $d$-by-$d$ binary matrix. For every nonzero binary vector $v$ require that $Xv$ and $Yv$ be distinct letters. The preceding three-bit test for each possible letter symbol uses exactly $w_j$ physical bits. The resulting XOR mask is $f(Z)=1_{\ker Z=0}$ on $d^2$ bits. Translation and linear restriction of the endpoint labels are permitted.

**Fourier spectrum.** Write $P_d=\prod_{i=1}^d(1-2^{-i})$ and $P_0=1$. Frequencies are binary matrices with the entrywise dot pairing. At a frequency of rank $k$, the normalized coefficient $a_k$ and number of such frequencies $K_k$ obey
$$
 a_k=(-1)^k 2^{\binom{k}{2}-dk}P_{d-k},\qquad
 K_k=2^{(2d-k)k}\frac{(P_d/P_{d-k})^2}{P_k},\qquad
 K_k a_k^2=2^{-k}P_d^2/P_k.
$$
For the first identity expand the indicator of zero kernel as a sum over subspaces $U\le\ker Z$ with weight $(-1)^u2^{\binom u2}$ for $u=\dim U$. These weights sum to zero on the subspaces of any positive-dimensional space by the binary Gaussian binomial identity
$$
 \sum_{h=0}^t {t\brack h}_2\,2^{\binom h2}z^h
   =\prod_{i=0}^{t-1}(1+2^i z).
$$
The Gaussian coefficient counts $h$-spaces in a $t$-space. Classifying them by containment in a fixed hyperplane gives the recursion $\smash{{t\brack h}_2}={t-1\brack h}_2+2^{t-h}{t-1\brack h-1}_2$, proving the identity by induction. The normalized transform of $1_{Z|_U=0}$ is $2^{-du}$ when the frequency's row space lies in $U$ and zero otherwise, by row-wise character orthogonality. Summing over the subspaces containing a given $k$-space, apply the same identity with $t=d-k$ and $z=-2^{k-d}$ to obtain $a_k$. For $K_k$, factor a rank-$k$ matrix into a full-column-rank $d$-by-$k$ matrix and a full-row-rank $k$-by-$d$ matrix. There are $\prod_{i=0}^{k-1}(2^d-2^i)$ choices for each factor and precisely $2^{k^2}P_k$ choices of intermediate basis per product. This gives the other two identities.

**Load.** The product bound $P_d\ge1/4$ follows by separating $i=1$ and applying $\prod(1-x_i)\ge1-\sum x_i$ to $i\ge2$. Apply the hash and shift proof of Theorem 3 to the rank-$k$ frequencies. For $p=2^{\lceil\log_2 K_k\rceil}$ the resulting restriction has norm $g\ge K_k|a_k|/2$, so
$$
 \log_2(g/\sqrt p)\ge -k/2-7/2,\qquad
 \log_2 p\ge (2d-k)k-4.
$$
It follows that $\log_2(g/p^{(j-1)/(2j)})\ge(k^2-4)/(2j)-7/2\ge1$. Tensor $\lfloor r/w_j\rfloor$ copies and use the sparse-dot upper bound proved above. Its logarithmic prefactor contributes $O(j\log_2(2r))$ since $\log_2p\le d^2\le w_j$. Finally, $2d\le j+1+2\lceil\sqrt{9j+4}\rceil\le j+6\sqrt j+4$ for $j\ge2$, giving the stated width.

### Combining Fourier ranks crosses the endpoint

**Theorem 3b.** Put $P=\prod_{i=1}^{\infty}(1-2^{-i})$. Let $x_*\in(1/2,1)$ be the unique solution of
$$
 \prod_{i=0}^{\infty}(1-x_*2^{-i})=P^2,\qquad
 c_*=\frac{1}{1+\log_2 x_*}\in(1.51769034,1.51769035).
$$
For each $1<c<c_*$ and every $j\ge2$, an exact real factorization of overlap at most $j$ satisfies
$$
  \log_2 s\ \ge\ \Omega_c\!\left(\frac{r}{j\,2^{j/c}}\right)-O_c(\log_2(2r)).
$$
Consequently every $j\le\alpha\log_2 r$, for any fixed $0<\alpha<c_*$, requires stretched-exponential load. For each fixed $c$ strictly between $\max(1,\alpha)$ and $c_*$ the bound is $\log_2 s=\Omega_{\alpha,c}(r^{1-\alpha/c}/\log_2 r)$. In particular $\log_2s=\Omega(r^{1/3}/\log r)$ at $j\le\log_2r$ by taking $c=3/2$, and $\log_2s=\Omega(r^{1/100}/\log r)$ at $j\le\tfrac32\log_2r$ by taking $c=50/33$.

**Proof.** Set $\beta=(j-1)/(2j)$, $t=1/(1-\beta)=2j/(j+1)$ and $d=\lceil j/(2c)\rceil$. For each fixed rank $k$, use the exact spectrum from Theorem 3a:
$$
 K_k |a_k|^t=(K_k a_k^2)|a_k|^{-2/(j+1)}
 \ \longrightarrow\ \frac{P^2}{P_k}\,(2^{1/c-1})^k
 \qquad (j\to\infty).
$$
Write $x=2^{1/c-1}$. For $0<x<1$, the series $T(x)=\sum_{k\ge0}x^k/P_k$ converges since $P_k\ge1/4$. Subtraction of consecutive coefficients gives $(1-x)T(x)=T(x/2)$. Iterating yields $T(x)=\prod_{i\ge0}(1-x2^{-i})^{-1}$. The product decreases continuously from $P$ at $x=1/2$ to zero at $x=1$. Existence and uniqueness of $x_*$ follow. At $c<c_*$ we have $P^2T(x)>1$. Choose a fixed truncation $0\le k\le H$ with sum strictly above one. For all sufficiently large $j$ it follows that $\sum_{k=0}^H K_k|a_k|^t>1+\nu$ with $\nu>0$ depending only on $c$.

Take $m$ independent binary-matrix tests from Theorem 3a. A type records the number $n_k$ of the $m$ frequencies of each rank $k\le H$. Its frequency count is $K'=\binom{m}{n_0,\ldots,n_H}\prod_k K_k^{n_k}$ and its common signed coefficient is $a'=\prod_k a_k^{n_k}$. The multinomial formula gives
$$
 \sum_{\text{types}} K'|a'|^t
   =\left(\sum_{k=0}^{H}K_k|a_k|^t\right)^m.
$$
There are at most $(m+1)^{H+1}$ types. Choose a fixed $m=m(c)$ large enough that $(1+\nu)^m/(m+1)^{H+1}>64$. Some type then has $(K')^{1-\beta}|a'|>8$ since $t<2$. The hash and uniform-shift argument of Theorem 3, now on the joint frequency space of these $m$ tests, gives a $p$-endpoint restriction with $K'\le p<2K'$ and norm $g\ge K'|a'|/2$. Hence $g>2p^\beta$. The physical width is $3m(2^d-1)2^d=O_c(2^{j/c})$, with $m$ independent of $j$.

Tensor as many copies of this restriction as fit in width $r$ and apply the sparse-dot upper bound. Each copy adds at least one bit of gain over its $p^\beta$ factor. The logarithmic losses are $O(j\log_2(2r))$ as before. For the finitely many smaller $j$ a fixed positive-gain gadget from Theorem 3a suffices after adjusting the constant. This proves the theorem. The critical constant comes from aggregating a finite set of Fourier ranks before compressing. If $j\ge2d$, a single rank with one representative per bucket only has gain at most $K_k^{1-\beta}|a_k|\le P_d/\sqrt{P_k}\le1$, since $K_k\le2^{2dk}$. The multinomial factor is essential to the improvement.

**Finite certificates.** The dyadic endpoints $847651461/2^{30}$ and $847651462/2^{30}$ bracket $x_*$. The checker bounds each infinite product by its first 45 factors and multiplies by one minus the sum of the omitted terms for the lower bound. The positive logarithms in $c_*=\ln 2/\ln(2x_*)$ are enclosed by 24 terms of the $\operatorname{arctanh}$ series and a geometric tail. As an independent multi-rank check, take $d=16$, $j=35$, $m=128$ and $(n_0,\ldots,n_8)=(10,18,21,21,18,15,11,8,6)$. The integer certificate gives $(K')^{j+1}|a'|^{2j}>16^{2j}$.

## 3. Finite four-sparse and noisy carry

Let $N=2^{r-1}$ and $D=F_{r+1}$, the cardinality of $S$, from the two-state recurrence for words without adjacent ones. The matrix in this section has nonnegative entries, is strictly positive on every true edge, and has real factors with at most four names per endpoint. A three-term leaking zero has three nonzero shared products adding to zero.

### Erasures in a fixed row's three-term zeros

**Theorem 4.** At $r=14,15,16$ an exact four-sparse realization has mean three-term leak count respectively in $(8,302],(58,355],(270,419]$ on each component. At $r=16$ the mean number of three-term zeros with products $(t,t,-2t)$ for $t>0$ exceeds 24.

**Column geometry.** The true columns have distinct equicardinal supports. In the original suffix convention a query accepts a word when it matches no two-bit window. To distinguish a column from all those with a different fixed window symbol, put the latter symbol in the query there and take the bitwise opposite of the chosen column elsewhere. Summing such nonnegative query coordinates over the columns outside that symbol class exposes the class as a face whenever it is nonempty and proper. In any linear subspace of numerical columns normalize by coordinate sum. All columns are vertices, since the support of a positive convex combination is the union of its constituent supports. A one- or two-dimensional subspace has at most one or two columns.

In a three-dimensional subspace the section is at most a polygon. If it has five or more vertices, every nonconstant two-bit window has at most two vertices per symbol, adjacent when two occur. A fixed bit next to a varying bit would allow only two symbols in that window, so every bit varies. Endpoints $y,z$ of a polygon diagonal thus differ in every window. For any third column $v$, the window starts where $v$ differs from $y$ and from $z$ are both nonempty and together cover all starts. There are starts in opposite sets at distance at least three. If every opposite pair were closer, the two extreme starts, at distance at least five in these widths, are in the same set and no member of the opposite set can be within two of both. Set the query equal to $y,z$ on these two separated windows and opposite $v$ elsewhere. It rejects both endpoints and accepts $v$. The two sides of a crossing of polygon diagonals have positive convex combinations with the same support, contradicting this query. Hence any three-dimensional subspace has at most four columns.

Fix one row $x$ and its at most four names. Its three-term zero columns project on these names into $u_x^\perp$ of dimension at most three. Each has at most one extra name. Give each absent extra its own dummy of coefficient zero. Consider a subset of these columns with projections in some $h$-space for $h=1,2,3$. A query with nonempty prediction from the projection uses at least one base name, hence at most three extra names. **For each such extra it can erase at most $1,2,4$ predicted nonzeros**, respectively. Indeed its actual coefficient on an erasing extra is nonzero. The erased column vectors with this extra are in the kernel of its nonzero functional on the $h$-space plus the extra axis. Their numerical columns are in the image of a subspace of dimension at most $h$. Apply the column geometry. Thus at most $e_h=3,6,12$ erasures are possible for a nonempty prediction. This improves the earlier general edit allowances $8,16,64$ in the duplicate-extra test.

Suppose $z$ columns are selected, and $b=z-z_{\mathrm{prev}}+1$ with $z_{\mathrm{prev}}$ the first excluded size in dimension $h-1$ (start at one). Each nonempty projected prediction has at least $b$ entries. Write $k_w$ for the true number in query $w$, $c(d)=|S\cap(S\oplus d)|$, and $C_z$ for the sum of its $z$ largest values. Then $\sum k_w=zD$, $\sum k_w^2\le zC_z$ by summing the differences from each selected column. With distinct extras the actual query edits at most four positions. An empty prediction costs $k_w$ edits, a nonempty one costs at least $b-k_w$ when this is positive. The common lower bound $k_w-k_w^2/b$ follows by splitting at $b/2$ and using $(b-k_w)^2\ge0$. Therefore $(zD-4N)b>zC_z$ excludes distinct extras.

If two columns with nonzero difference $d$ share an extra, the symmetric-difference queries $D_d=S\mathbin\triangle(S\oplus d)$, translated by one column, distinguish them. A zero projection would predict them identically from their common extra. Each such query consequently has at least $b-e_h$ true incidences. Let $C_z(d)$ be the sum of the top $z$ values of $|D_d\cap(S\oplus v)|$ over $v$. The duplicate is impossible if $|D_d|(b-e_h)>C_z(d)$. The bound $C_z(d)\le2C_z$ screens shifts. The others are computed exactly by XOR convolution. Every test is valid on arbitrary subsets, so excluding one size suffices. The three successive excluded sizes are as follows.

| Width | Line | Plane | Whole | Distinct exact shift convolutions, reused across the search |
|---:|---:|---:|---:|---:|
|14|93|183|303|461|
|15|112|219|356|529|
|16|136|264|420|766|

### Walsh certificates and false positives

For a pair let $d_v$ count positive minus negative products of absolute magnitude $v$. Put $K=\sum_v d_v(d_v+1)/2$. This integer is nonnegative, at least one on a positive dot, and at most ten. Its factorization uses one unit tag for each positive-product test of a shared name and one signed tag per equal-magnitude pair. Equality of the left absolute coefficient ratio and reciprocal right ratio implements the latter. The maximum squared factor row norm is $4+\binom42=10$. At a paired zero $K=0$. A three-term zero has $K\le2$ except when the two positive products are equal and the negative product is their double, giving $K=3$. A four-term zero has $K\le6$ by counting positive terms and equal like-sign pairs. At most four such columns can occur per row by the hyperplane dimension bound.

Take an integer Walsh multiplier of magnitude at most $L=4096$ and let $h$ be its unnormalized Walsh transform. The XOR dual $h(x\oplus y)/(NL)$ has operator norm at most one. Put $A=\sum_S h,\ E=\sum_S(-h)_+$, and let $B(j)$ sum the largest $j$ off-edge negative parts, interpolating linearly. Normalized pairing with the dual is at most $\gamma_2(K)\le10$. If the mean three-term leak count is at most $m$, its numerator is at least $A-9E-3B(m+4)-3B(4)$ by sorting the adverse entries in each row and concavity. At width 16 there are at most 419 three-term leaks per row. If at most 24 in the mean are of the doubled positive-pair type, the lower numerator is $A-9E-2B(423)-B(28)-3B(4)$. In each line the checker constructs the multiplier, rounds it to integers and verifies the strict comparison against $10NL$.

| Width | Assumption | Lower numerator | Upper comparator |
|---:|---|---:|---:|
|14|mean leaks $\le8$|335,886,288|335,544,320|
|15|mean leaks $\le58$|721,322,876|671,088,640|
|16|mean leaks $\le270$|1,373,427,555|1,342,177,280|
|16|mean doubled positive-pair zeros $\le24$|1,352,118,253|1,342,177,280|

This rules out all width-16 constructions without that specific additive coincidence, even if they use other unpaired cancellations. The old unrestricted interval at width 16 was $(170,624]$.

**A noisy bound at width 22.** At $s=4$ and $s^3P\le1/2$, the mean number of false positives per row inside the opposite-parity components is at most $2^{21}/64-F_{23}=4111$. Average both components, counting same-parity positives against the same budget. If the mean number of zeros with unpaired magnitudes is at most $m$, the lower dual numerator is $A-9E-4B(4111)-6B(4111+m)$. Indeed false positives have weight at most ten and unpaired zeros at most six, and their positions are disjoint. Concavity applies across rows and across components. For $m=3660$ a fully integer multiplier gives numerator **85,903,991,906** against upper comparator **85,899,345,920**. Thus any such four-sparse reporter must have **more than 3,660 unpaired cancellations per row on average**. The previous requirement was 2,504.22.

At $r=25,\ s=5$, the mean additional budget is $2^{24}/125-121393<12825$. The same proxy has maximum value and norm bound 15. At a zero with an unpaired sum it has value at most ten, since both signs occur and the positive singletons plus like-sign pairs are maximized with four positive terms and one negative. With the false-positive budget rounded **up** to 12,825, the lower numerator at mean leak cap 5,892 is $A-14E-5B(12825)-10B(12825+5892)=\mathbf{1,030,797,844,648}$, exceeding $15NL=\mathbf{1,030,792,151,040}$. Thus any five-sparse reporter beating the threshold there needs **more than 5,892 unpaired cancellations per row on average**. Both noisy multipliers and their final inequalities use integer arithmetic throughout.

**A finite noisy class.** Suppose for each row of an opposite-parity component its numerical column function is a signed sum of at most $s$ indicators of affine binary subspaces, with codimensions $d_i$. All choices and real weights may depend on the row. Its Walsh support size is at most $L=1+\sum_i(2^{d_i}-1)$, since the transform of an affine-subspace indicator lives on its annihilator and all the annihilators contain zero. A nonzero function of Fourier sparsity $L$ has support at least $N/L$ because Cauchy–Schwarz bounds its squared supremum by $L$ times its squared uniform $L^2$ norm. Every row must be nonzero. Consequently $P\ge1/(2L)$ on the full two-component problem, regardless of same-parity output. In particular all four affine comparisons of four bits each, and all five comparisons of widths $(5,5,5,4,4)$, fail $s^3P<1/2$ at **each width 22–28** because $L=61,124$ respectively. This covers cancellations among overlapping, noncoordinate comparisons with row-specific directions. It does not place a width cap on unrestricted feature names. The true degrees alone exclude $s=5$ through width 24. The full unrestricted noisy feasibility remains open when the true density permits it.

## 4. The norm of a four-polytope incidence restriction

**Theorem 5.** Let $X$ be any row/column submatrix of the ordinary vertex–facet incidence matrix of a convex four-polytope. Let $\delta$ be the degeneracy of its bipartite graph, the largest minimum degree of a nonempty induced subgraph. Then
$$
             \frac{\sqrt\delta}{40000}\ \le\ \gamma_2(X)\ \le\ 2\sqrt\delta .
$$
Empty incidence has norm zero. The constants are absolute. In particular the unrestricted rank-five cone boundedness question of Wave 11C is equivalent to **a linear incidence bound on every choice of vertices and facets of a four-polytope**. The lower estimate is quantitative, including when many four-cycles are present.

**Local count.** In any restriction write $r_i,c_j$ for degrees and $C_4$ for the number of unoriented four-cycles. Fix an incident vertex and facet $(v,F)$. In a cycle through it a second facet $F'$ intersects $F$ in a face containing both $v$ and a second vertex $w$. If that face is an edge, $F'$ determines the other endpoint, at most $r_v-1$ choices. Otherwise it is a ridge, a polygonal face of the three-polytope $F$. Each ridge has exactly one other incident facet in the four-polytope. For each chosen $w\ne v$ in $F$, at most two polygonal faces of $F$ contain both $v$ and $w$. Three would force their common face to have dimension at least one, whereas an edge of a three-polytope belongs to exactly two facets. This gives at most $2(c_F-1)$ choices. Summing flags yields
$$
 4C_4\le\sum_i r_i(r_i-1)+2\sum_j c_j(c_j-1).
$$
Polarity also gives the transposed inequality. Counting coincidences of two rows in two columns gives the exact identity and its consequence
$$
 \operatorname{tr}\big((XX^\top)^2\big)
 =\sum_i r_i^2+\sum_j c_j(c_j-1)+4C_4
 \le 2\sum_i r_i^2+3\sum_j c_j^2 .                                      \tag{1}
$$
These inequalities hold after every choice of row and column subsets.

**Upper bound.** Peel a vertex of degree at most $\delta$ and orient its remaining edges outward. In the part of the matrix oriented out of rows, use a row's outgoing list and a singleton column factor. Their norm product is at most $\sqrt\delta$. Transposing gives the same estimate for the other part. Add the two matrices.

**Lower bound, including irregular degrees.** Start from a subgraph of minimum degree $\delta$ and take an induced subgraph of maximum average degree $d_0\ge\delta$. Its minimum degree is at least $d_0/2$ by deletion. On the larger side at least half the vertices have degree at most $2d_0$ by counting edges. Retain them and all of the smaller side. The remaining average degree is at least $d_0/3$, since the retained larger-side vertices have at least $d_0/2$ neighbors and the smaller side has at most twice their number. Take a maximum-average induced subgraph once more. Its average degree is $d'\ge\delta/3$, its minimum is at least $d'/2$, and all degrees on one side are at most $2d_0\le6d'$. Transpose if necessary so this is the column side. Denote its incidence by $Y$, its number of edges by $f$ and its number of columns by $n_c$. This one-sided regularization and the dyadic singular-value argument follow Tomon's method for four-cycle-free matrices. Equation (1) is what permits it here. [Tomon, Lemmas 3.1–3.2](https://arxiv.org/pdf/2502.18429)

Weight row $i$ by $\sqrt{r_i/f}$ and each column by $1/\sqrt{n_c}$, giving the matrix $Z$. The weighting vectors have unit Euclidean norm. For any factorization of $Y$, the Frobenius norms of the weighted factors are at most the two original maximum row norms. Hence $\gamma_2(Y)\ge\|Z\|_*$. Split the rows into dyadic classes $D\le r_i<2D$. For a class of size $s$, write $Y_D$ for its rows. A nonempty class has $D\ge d'/4$, hence column degrees in $Y_D$ are at most $24D$. There are at most $2sD$ edges. Equation (1) gives
$$
 \operatorname{tr}\big((Y_DY_D^\top)^2\big)\le 152sD^2 .
$$
For $B_D=Z_DZ_D^\top$ the trace is at least $sD^2/(fn_c)$, whereas the sum of squared eigenvalues is at most $608sD^4/(fn_c)^2$ by the row-weight bound $r_i<2D$. Eigenvalues at least $D^2/(2fn_c)$ carry at least half the trace. Cauchy–Schwarz therefore shows that their number is at least $s/2432$. By interlacing, at least that many singular values of $Z$ exceed or equal $D/\sqrt{2fn_c}$.

Integrate the singular-value counting function over the disjoint intervals $[D/(2\sqrt{2fn_c}),D/\sqrt{2fn_c}]$. Since $\sum_D sD\ge f/2$,
$$
 \|Z\|_*\ge\frac{\sqrt{f/n_c}}{9728\sqrt2}
 \ge\frac{\sqrt{d'}}{19456}
 \ge\frac{\sqrt\delta}{40000}.
$$
The norm decreases under restriction, proving the theorem.

For any hereditary collection of incidence restrictions with at most $N$ rows and columns, let $A(N)$ be the maximum average degree in the collection. Maximum hereditary average degree is between maximum degeneracy and twice maximum degeneracy, by peeling. Therefore the worst norm has order **$\sqrt{A(N)}$**. The one-sided incidence estimate $O((mn)^{2/3}+m+n)$ recovers $O(N^{1/6})$. A hereditary $O(\log^c N)$ norm would imply $O((m+n)\log^{2c}N)$ incidences. A constant bound would in particular bound the classical four-polytope complexity and fatness, by the flag-vector inequalities relating $f_{03}/(f_0+f_3)$ and $(f_1+f_2)/(f_0+f_3)$. The converse from a bound only on the **whole** polytope's fatness would require controlling induced subconfigurations. Qualitative equivalence with bounded degeneracy also follows from Tomon's general $K_{t,t}$-free theorem because three distinct vertices span at least a two-flat, and a ridge belongs to two facets, so $K_{3,3}$ is impossible. The quantitative square-root bound above uses additional four-dimensional geometry. [Edelsbrunner–Sharir](https://research-explorer.ista.ac.at/record/3566) · [Ziegler, §4](https://arxiv.org/pdf/math/0208073) · [Tomon, Corollary 1.3](https://arxiv.org/pdf/2502.18429)

### Candidate families

**Cyclic and neighborly.** A simplicial four-polytope has at most four ones per facet column, hence norm at most two, as does its dual. A neighborly four-polytope is simplicial. Every pair of vertices in a three-dimensional facet must be an edge, and planarity excludes five such vertices. For the moment curve, the facets are two disjoint edges of a cycle on $v$ vertices. Indeed a supporting affine polynomial has four simple roots at the chosen parameters and constant sign at all other parameters. The negative intervals must contain no other vertices, or the two extreme roots use the cyclic wrap. This gives exactly $v(v-3)/2$ facets. For $v\ge6$, the diagonal of $VV^\top$ is $2v-6$, and its off-diagonal entries are $v-2,3,4$ at cyclic distances $1,2,\ge3$ respectively, by counting pairs of disjoint cycle edges covering both specified vertices. Thus the constant eigenvalue is $8(v-3)$, and at $\theta=2\pi j/v,\ j\ne0$, the eigenvalue is $2(1+\cos\theta)(v-4-2\cos\theta)$. Consequently the normalized nuclear norm tends to $4\sqrt2/\pi$ by a Riemann sum.

**Theorem 5a (exact cyclic formula).** Put $\theta_j=2\pi j/v$, $E(\theta)=|1+e^{i\theta}|$, and allow a probability vector $\rho$ on disjoint-edge offsets $2\le l\le\lfloor v/2\rfloor$. Then
$$
 \gamma_2(V(C_4(v)))=
 \max_\rho \frac1v\sum_{j=0}^{v-1} E(\theta_j)
     \sqrt{2+2\sum_l\rho_l\cos(l\theta_j)} .
$$
The limit exists and lies strictly between **1.80189 and 1.81204**. The formula and limit hold for the dual by transposition.

Give every vertex weight $1/v$ and distribute column probability $\rho_l$ uniformly on the orbit at distance $l$. Under these square-root weights the normalized trace-norm argument gives the displayed expression as a lower bound. Indeed the Gram matrix is circulant. Its eigenvalues are $h_j^2/v^2$ where $h_j^2=\sum_l\rho_l b_{jl}$ and $b_{jl}=E(\theta_j)^2(2+2\cos(l\theta_j))$, by Fourier transforming the two disjoint edges. Choose a maximizing $\rho$. If $h_j=0$, then all $b_{jl}=0$ there, since moving weight $\epsilon$ to any orbit with $b_{jl}>0$ gains order $\sqrt\epsilon$ with losses at most $O(\epsilon)$ at positive coordinates. The one-sided derivative toward each orbit $l$ gives $\sum_{j:h_j>0} b_{jl}/h_j\le\sum_jh_j$. Factor each column in the unitary Fourier basis using row spectrum $h_j$ and dividing the column's Fourier coefficients by $\sqrt{h_j}$ on positive coordinates. Squared row norms are $\sum h_j/v$ and squared column norms are $\sum b_{jl}/(v h_j)$ there. Conjugate symmetry gives real factors. This proves equality.

For the limit replace the average by uniform integration on the circle and maximize over $\rho_l\ge0$, $l\ge2$, $\sum\rho_l\le1$. To see this, along a subsequence of finite optimizers take coordinate limits. Their cosine mixtures, multiplied by uniform measures on the discrete circles, converge weakly to the limiting mixture times uniform circle measure. This holds first on every fixed trigonometric polynomial by discrete orthogonality, and then on continuous functions by approximation. Jensen on each arc of a finite partition, using the maximum of $E$ on the arc, bounds the limsup. Refine the partition, using continuity of the limit mixture by absolute summability. Conversely any finite set of weights is attained in the limit by spreading the unused probability uniformly on all oriented disjoint offsets, identifying $l$ with $v-l$. The diffuse cosine sum is $O(1/v)$ at all nonzero frequencies by character orthogonality. Truncating an infinite set of weights has vanishing error by continuity of the square root.

For explicit bounds write $a=\int E\,d\theta/(2\pi)=4/\pi$ and $t_l=a^{-1}\int E\cos(l\theta)\,d\theta/(2\pi)=(-1)^{|l|+1}/(4l^2-1)$, including $t_0=1$. These follow by integrating $2|\cos(\theta/2)|$. Put limiting mass $1/10$ at offset three. On $|x|\le1/10$, Taylor's inequality gives $\sqrt{1+x}\ge1+x/2-x^2/[8(9/10)^{3/2}]$. Hence the limit is at least
$$
 a\sqrt2\left(1+\frac1{700}-\frac{71}{143\cdot800(9/10)^{3/2}}\right)>1.80189 .
$$
For the upper bound use Cauchy–Schwarz in the limiting formula with positive scaling $1+b\cos(3\theta)$, $b=1/28$. The square of the norm is at most $2a^2(1+b/35)\sup_l U_l$ with
$$
 U_l=(1+t_l)(1+b^2/(1-b))-b\big(t_3+(t_{l-3}+t_{l+3})/2\big).
$$
Indeed the reciprocal of the scaling is at most $1-b\cos(3\theta)+b^2/(1-b)$. The diffuse term is the limit of $U_l$ as $l\to\infty$. At even $l\ge2$ the subtracted bracket is positive and $t_l<0$. At odd $l\ge7$ the bracket is positive since it is at least $1/35-(1/63+1/399)/2$, and $t_l\le1/195$. Both bounds are below $U_3=21256/21021<U_5=11263048/11133045$. Thus the upper bound is $a\sqrt{2(1+1/980)U_5}<1.81204$.

**Paraboloid and sphere lifts.** A nonvertical supporting hyperplane of the lift $p\mapsto (p,\|p\|^2)$ of three-dimensional sites cuts out an empty sphere on the lower hull, or an enclosing sphere on the upper hull, by completing the square. A vertical hyperplane preserves an ordinary plane incidence only when all the sites are on one side of that plane. A generic rich point-plane grid can have sites on both sides. In dimension two the analogous empty-circle lift lives in affine dimension three. On a three-polytope the radial vertex–facet graph embeds on the boundary sphere and every induced bipartite subgraph has degeneracy at most three. Two-dimensional richness by itself consequently gives no unbounded norm from that lift. Using every incidence of arbitrary spheres without checking support changes the matrix. Even the superlinear lower-bound question for **bichromatic minimum** distance pairs in three dimensions was identified as open in current geometric work. [Edelsbrunner–Sharir](https://research-explorer.ista.ac.at/record/3566) · [Edelsbrunner–Pach, *Maximum Betti Numbers of Čech Complexes*](https://doi.org/10.1007/s00454-025-00796-5)

An explicit degenerate Delaunay test uses the entire three-dimensional lattice box $\{0,\ldots,q\}^3$, $q\ge2$. The lower hull has $q^3$ supporting unit cubes, each with eight sites, since $\sum_i(x_i-a_i)(x_i-a_i-1)\ge0$ on lattice points and vanishes exactly at a cube's corners. Their projections tile the entire box, so there are no other lower facets. The single upper facet has its eight corners, by $\sum x_i^2\le q\sum x_i$ and by coverage of the box by their convex hull. The six vertical facets project to the six box faces. All sites are exposed by tangent planes. The nonvertical columns give norm at most $\sqrt8$ and the vertical block has at most three ones per row, giving $\gamma_2\le\sqrt8+\sqrt3$ by padding both matrices with zero columns and adding. This includes non-simplicial facets of unbounded size.

**Products, quotients and spherical samples.** A product of two polygons has four facets per vertex and norm at most two. A generic linear projection of a cube to four dimensions is a zonotope whose generating directions have every four independent. A facet consists of the exposed endpoints of the nonorthogonal segments plus at most three free segments, so its columns have at most eight ones. Arbitrary linear images of simplices include every polytope, by mapping the simplex generators affinely to its vertices. The unqualified operation of taking a quotient imposes no useful restriction here. Independent points with an absolutely continuous law on $S^3$ are almost surely in affine general position because for any chosen four affinely independent points their hyperplane cuts the sphere in a surface of zero measure. The full-dimensional hull is simplicial and all points are exposed by tangency.

The normalized nuclear norms below are numerical lower bounds displayed to five decimals. The checker separately verifies the cyclic Gram entries, the supporting determinants at small widths, and both fourth-moment inequalities in integer arithmetic.

| Family | Vertices | Facets | Incidences | Four-cycles | Normalized nuclear norm |
|---|---:|---:|---:|---:|---:|
|$C_4(12)$|12|54|216|828|1.75022|
|$C_4(128)$|128|8,000|32,000|1,055,616|1.79790|
|heptagon times 11-gon|77|18|308|1,078|1.70705|
|lattice lift, $q=2$|27|15|126|300|1.81092|
|lattice lift, $q=4$|125|71|670|1,812|1.86560|
|rational sphere sample, seed 37|12|35|140|383|1.75167|

## Verification and remaining openings

Run from this directory with Python 3 and NumPy. The scripts use earlier arithmetic helpers read-only. Setting the BLAS thread count to one suffices.

~~~bash
OPENBLAS_NUM_THREADS=1 python -B graphs.py
OPENBLAS_NUM_THREADS=1 python -B denominators.py
OPENBLAS_NUM_THREADS=1 python -B overlap.py
OPENBLAS_NUM_THREADS=1 python -B finite.py
OPENBLAS_NUM_THREADS=1 python -B polytopes.py
~~~

The affine solver matched all 24 complete brute-force answer sets, covering 522,240 seeds, 496,736 checked leaves and 87,064 returned solutions. Nine complete physical graphs, including three small rational-denominator charts, check the three rotations, dyadic buckets, common-prefix records and integral packing/cover certificates. Four exact middle-interval histograms and three prior hard denominator lines verify smoothing and center occupancy, including all 360,406 nonzero slope parameters of the latter certificates. Four Fourier restrictions enumerate **1,856** shifts and verify the shift-averaged dual in rational arithmetic. The matrix test checks all **66,066** coefficients at dimensions 1–4, 4,095 single-rank parameter choices, the 128-factor multi-rank certificate, and the critical constant by rational product and logarithm intervals. The finite exact-carry checker uses **1,756** cached, nontrivial shift convolutions, plus the Walsh norm certificates at widths 14–16, 22, and 25 and 128 signed affine comparison rows. Twelve polytopes and **1,200** random incidence restrictions satisfy the four-cycle bounds. Six cyclic hulls also satisfy the explicit Fourier primal and dual bounds, with the two extremal limiting column estimates checked as fractions. The geometric source facets are checked by exact supporting determinants for three cyclic hulls, the $q=2$ lattice lift and three rational spherical samples.

Remaining openings are the cost of identifying arbitrary joint intersections and optimal mixed dispatch on hard physical charts, unrestricted exact four-sparse realizations at widths 9–16, unrestricted noisy reporting where the true density allows it, overlap constants at or above $c_*$ and superlogarithmic overlaps, and a size-only incidence bound improving $O(N^{1/6})$ or an unbounded realizable four-polytope family.
