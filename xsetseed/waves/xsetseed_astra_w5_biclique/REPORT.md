# Superset rectangle covers for the carry and quotient joins

**The carry-consistent low-prefix graph has a growing stride for which the exact fractional optimum of $L^3P_\mathrm{sum}$ is $1/2$ at every physical prefix length.** With both outer incoming carries available, the worst-stride optimum is exactly 1 at every length. Arbitrary false-positive rectangles are allowed. For the union objective, the worst free-boundary optimum is exactly 1 at every length from 1 through 8. The physical factor of two comes entirely from one parity bit and gives zero saving in the asymptotic exponent. This closes the low-prefix route for a join paying for every tag hit, at the stated uniform-tag costs.

**The literal quotient graphs at widths 16, 20, 24, and 28 all have exact optimum 1 for multiplicity. At widths 24 and 28 their deduplicated-union optimum is also 1.** At widths 16, 20, 24 and 28, every balanced hash partition of the short side with arbitrary long-side replication has score at least 1. For growing widths, there is a stride family on which any unreplicated equality tag on the two quotient keys has at most two values, for every odd first or second multiplier.

The results do not establish a growing-width barrier for replicated covers of the quotient graph or for a carry index that charges only deduplicated pairs. I obtained no uniform exponent below $113/128$.

## Cost and finite optimization

Let $E\subseteq A\times B$ be the true relation, with uniform separate marginals. For every nonempty rectangle $R=X\times Y$, write $x_R=|X|/|A|$, $y_R=|Y|/|B|$, and give it weight $w_R\ge0$. Define

$$
 L=\max\{\textstyle\sum_R w_R x_R,\sum_R w_R y_R\},\qquad
 P_s=\sum_R w_R x_Ry_R,\qquad
 P_u=|\bigcup_{w_R>0}R|/(|A||B|).
$$

For every $e\in E$ require $\sum_{R\ni e}w_R\ge1$. The mean-load bounds here also obstruct maximum-load budgets. These two meanings of $P$ require different optimizations.

* For multiplicity, fix a rational budget $l$, minimize $\sum w_R x_R y_R$ subject to the edge constraints and the two linear load constraints with upper bound $l$. The lower frontier in $(l,P_s)$ is rational and piecewise linear. Evaluate $l^3P_s$ at its vertices. The logarithm of the objective is concave along each frontier segment, so a minimum is attained at an endpoint. Equivalently enumerate projected vertices of the rectangle LP. For optimization below 1, weights can be clipped at 1 and every vertex has positive $L,P_s$.
* For union density, range over $E\subseteq S\subseteq A\times B$. Restrict columns to rectangles contained in $S$ and solve the LP minimizing the common load bound $l$. Minimize $l^3|S|/(|A||B|)$ over these finite supports. This is an exact fractional-cover optimization with a discrete support choice. Binary support variables and $0\le w_R\le1$ give the corresponding mixed-integer formulation for a fixed union budget. Multiplicity LP weights do not give fractional discounts on the area of the union.

For a carry block, construct $E$ by propagating the pair of carries through *all* its columns. Equivalently, for block residues $g,h$, emit $X=u\oplus v$, $Y=((u+g+c)\bmod 2^B)\oplus((v+h+e)\bmod 2^B)$ for all raw limbs and allowed outer incoming carries. If composing blocks, retain the outgoing carries as the next incoming carries. The proof below treats the entire physical prefix at once. An independent floating-point LP census gave optimum 1 for both objectives for each of the 20 stride pairs at lengths 1 and 2. It enumerated every allowed union support. The rational all-length proof below applies to the multiplicity objective. [LP census](block_lp.py) · [Results](block_lp_results.jsonl)

## A rectangle certificate on a single carry-consistent path

Take $G=2^a h$, with alternating low digits of $h$ starting at 1. For prefix length $r\le\min(a,n-a)$, the two raw limbs are independent. The paired pre-multiplier words have the form $X=U\oplus V,\;Y=U\oplus(V+h)$ modulo $2^r$. The feasible masks $d=X\oplus Y$ have $d_0=1$ and no consecutive zeros. Indeed $d_i=h_i\oplus c_i$. When $d_i=0$, the next carry equals $h_i$, forcing $d_{i+1}=1$. When $d_i=1$, either next carry can be chosen by the raw bit. Freeing the outer incoming carry permits either first mask bit. Thus any distribution on masks obeying the adjacency restriction supplies actual edges for that whole block. Multiplication by an odd unit separately permutes both prefix alphabets.

Write $Z_i=1-d_i$. To generate an auxiliary distribution on masks, let a three-state stationary Markov chain output $Z_i=1$ precisely in state zero, with transition matrix and stationary row

$$
 T=\frac1{200}\begin{pmatrix}0&200&0\\50&0&150\\59&0&141\end{pmatrix},
 \qquad \pi=(59,59,150)/268.
$$

Successive ones in $Z$ are impossible. Choose $X$ uniform, independently of the chain, and set $Y=X\oplus d$. Its marginals are uniform. For every set of selected positions $S$,

$$
 |\mathbb E (-1)^{\sum_{i\in S} Z_i}|\le (3/5)^{|S|}. \tag{1}
$$

Here is a finite rational proof valid for arbitrary gaps between selected positions. Put $D=\operatorname{diag}(-1,1,1)$. The supplied centrally symmetric rational polytope $V\subset\mathbb R^3$ has 26 vertices, contains the all-ones vector, and satisfies $\max_{v\in V}|\pi v|=1$. For $j=1,2,3$,

$$
 D T^j V\subseteq (3/5)V,\qquad
 T^4=(9T+50T^2+141T^3)/200.
$$

The last identity puts every $T^j, j\ge1$, in the convex hull of the first three powers by induction. Writing the selected-position moment as a product of signed gap matrices, with an immaterial final $T\mathbf1=\mathbf1$, proves (1). The independent integer verifier reconstructs all 48 supporting facets from the vertices and checks all inclusions, the matrix identity, and stationarity. It does not use a numerical convex-hull or LP solver. [Vertices](carry_polytope.json) · [Integer verifier](verify_ribbon.py)

For uniform measures of arbitrary subsets $x=|X_0|/2^r, y=|Y_0|/2^r$, the constructed edge measure satisfies

$$
 \mu(X_0\times Y_0)\le (xy)^{5/8}. \tag{2}
$$

In the normalized Walsh basis the bilinear form for this pair distribution is diagonal with coefficients bounded in absolute value by (1). Cauchy–Schwarz bounds the form by $\|N_{\sqrt{3/5}}1_{X_0}\|_2\|N_{\sqrt{3/5}}1_{Y_0}\|_2$, where $N_t$ multiplies coefficient $S$ by $t^{|S|}$. The two-point hypercontractive inequality gives $\|N_{\sqrt{p-1}}f\|_2\le\|f\|_p$ for $p=8/5$. For completeness, in one coordinate set $H(t)=(\mathbb E|a+t\varepsilon b|^p)^{2/p}$ with uniform sign $\varepsilon$. Differentiation and Hölder give $H''(t)\ge2(p-1)b^2$ away from zeros, with the inequality extending by integration. Specifically $\mathbb E|a+t\varepsilon b|^{p-2}\ge(\mathbb E|a+t\varepsilon b|^p)^{(p-2)/p}$. Use $H'(0)=0$ for $a\ne0$, with $a=0$ direct. The product inequality follows by tensorization using Minkowski to interchange $L^2$ and $L^p$ since $p\le2$. Indicators have $L^p$ norms $x^{5/8},y^{5/8}$.

Integrating the cover constraints against this edge measure and using Hölder gives

$$
 1\le\sum_R w_R(x_Ry_R)^{5/8}
 \le \Big(\sum_R w_R\sqrt{x_Ry_R}\Big)^{3/4}P_s^{1/4}
 \le L^{3/4}P_s^{1/4}.
$$

The whole rectangle attains equality in the cost, so the optimum is 1. For freely allowed outer carries, the alternating-stride relation with lower carry fixed zero and upper incoming carry free is a subgraph of the full graph, which gives the same lower bound. Since the whole rectangle works for every other stride, the worst finite-block optimum is exactly 1 for **every** $B\ge1$.

For the physical starting carries, choose $d_0=1$ and use the stationary chain on the suffix. Split a proposed rectangle by the two values of $X_0$ at bit zero, with opposite first bit on the other side. With conditional sizes $x_i,y_i$ the mass is at most $\tfrac12\sum_i (x_i y_{1-i})^{5/8}\le 2^{1/4}(xy)^{5/8}$. The last inequality uses Cauchy–Schwarz and the fact that the $5/4$ norm is bounded by the 1-norm. The cover argument yields $L^3P_s\ge1/2$. The two parity rectangles attain it for this stride. The single physical parity factor cannot be repeated at internal block boundaries. Direct word enumeration checks both mask descriptions for lengths 1 through 16. [Audit](carry_audit.py) · [Counts](carry_results.json)

For a growing **odd** stride one can also take $G=1+2^a h$ with $h\equiv1\pmod4$. Restrict the lower raw bit zero to 0 and the shifted raw bit zero to 1. The lower addition has no carry into bit 1, and the upper suffix stride becomes $(h+1)/2$. Choose that suffix stride odd with alternating low digits. On the two fixed-first-bit slices the same physical graph occurs, with independent higher raw limbs. Passing to constant-density slices changes the load and density bounds by constant factors. Thus the multiplicity obstruction also holds in exponent for odd growing strides.

For *union* costs this hypercontractive proof gives a weaker bound. Give every label one independent exponential clock with rate its weight and let each vertex choose its earliest incident label. On any edge with endpoint loads $l_x,l_y$, the collision probability is at least $1/(l_x+l_y-1)$. It is the weight of the intersection divided by the weight of the union. The witness marginals are uniform, so the mean collision probability on true edges is at least $1/(2L-1)$ by Jensen. For every fixed realization of the clocks there is one tag per vertex, and (2) bounds its collision probability on true edges by $P_\mathrm{coll}^{1/4}$, where $P_\mathrm{coll}\le P_u$ under independent endpoints. Consequently $P_u\ge(2L-1)^{-4}$ in the free-outer-carry graph and $P_u\ge[2(2L-1)^4]^{-1}$ for the physical graph. The power four leaves a gap to the required power three. An index visiting each common tag pays multiplicity even if it suppresses duplicate outputs afterward. Turning a union-only saving into a solver would also require a way to enumerate that union at its claimed cost.

### Exact union optima for block lengths 1 through 8

A density correction strengthens the clock argument for finite blocks. Let $\nu$ be the product of the uniform marginals, and suppose $\nu(x,y)\ge\eta\mu(x,y)$ at each pair for an edge coupling of maximal correlation $r$. Write $c$ for the mean clock collision probability under $\mu$, and $p$ for that under $\nu$. For each pair the clock collision probability is at most its union indicator. Since $\mu$ is supported on true edges, integration of the difference gives $P_u-p\ge\eta(1-c)$. For each clock realization, the spectral bound for its partition gives $c\le r+(1-r)p$ after averaging, as proved for the quotient graph below. Combining them with $c\ge1/(2L-1)$ gives

$$
 P_u\ge 1-\left(\frac1{1-r}-\eta\right)\left(1-\frac1{2L-1}\right).
$$

Write $D_0$ for the true graph density. The right side suffices for $L^3P_u\ge1$ if

$$
 \frac1{1-r}-\eta \le
 \frac{(L^2+L+1)(2L-1)}{2L^3},\qquad 1\le L\le D_0^{-1/3}.
$$

The last expression decreases for $L\ge1$ since its derivative is $-(L-1)(L+3)/(2L^4)$. The true density suffices at larger loads.

For each $B=1,\dots,8$ take the same alternating stride digits as above with freely allowed outer carries, and choose $X$ uniform independently of a no-adjacent-ones mask $Z$. For $B\le7$, start the mask with probability $1/3$ of a one, force a zero after a one, and choose a fair next bit after a zero. At $B=8$ use the supplied distribution of denominator 60. In each case the maximum nonconstant absolute Walsh coefficient is exactly $r=1/3$ and $\eta=1/(2^B\max_z\Pr[Z=z])$. The true edge counts at these widths are respectively $4,14,50,166,554,1814,5930,19286$. Each count includes both incoming carries and keeps every interior carry consistent. Exact Walsh transforms, true word enumeration, and rational interval endpoints verify the displayed inequality in all eight cases. Thus no block at these lengths has a union-cost improvement **for all choices of stride digits**. The result gives a finite-length obstruction without making a tensorization claim for union costs. [Eight certificates](block_union_results.jsonl) · [Integer verifier](verify_block_union.py) · [Length-eight noise](block8_witness.json)

## The quotient graph at increasing width

There is a connectivity obstruction for *every* pair of odd multipliers on an adverse growing stride. Let $s=n-2a\ge1$, $s<q\le a$, $p=a+q$, and $G=2^ah$ with $h$ odd. Write $V=A_a(u)$, let $w=V\bmod 2^q$, and let $Y=(u\gg a)\bmod 2^q$. For a fixed long raw prefix $V\bmod 2^p$, the high $q-s$ bits of $Y$ are fixed and its low $s$ bits can vary freely. Indeed $V_{a+i}=u_{a+i}\oplus u_{2a+i}$ and the top $s$ raw bits pair with these first $s$ coordinates. The lower raw limb can be adjusted to preserve all the fixed lower bits of $V$. Equivalently, invert the triangular word permutation $A_a$ with $V\bmod 2^p$ fixed and its top $s$ bits free. Across different long rows, $w$ is independently arbitrary. The short raw prefix is $w\oplus d(Y)$, with $d(Y)=Y\oplus(Y+h)\bmod 2^q$, where the reduction acts on the sum before XOR.

The graph on short vertices that joins two neighbors of a common long row is therefore a Cayley graph. Its steps include every $d(Y)\oplus d(Y')$ for $Y,Y'$ with the same high $q-s$ bits, and every translate of such a step occurs. Their span is exactly the even subspace.

* Write $h=h_0+2^s h_1$, $0<h_0<2^s$. Compare low limbs 0 and $2^s-1$, which produce distinct carries. At fixed high limb $H$, the high portion of the step is $(H+h_1)\oplus(H+h_1+1)$. As $H$ varies this gives all nonempty initial runs of ones up to length $q-s$, with the same low portion every time. Differences of successive runs give all unit directions above position $s$.
* If a nonzero linear form orthogonal to all the steps still has largest coordinate $j\in[1,s]$, the bit $d_j$ is $h_j\oplus c_j$, with $c_j$ the carry from the low $j$ positions. Since $h$ is odd and $h\bmod2^j\ne0$, one can change $c_j$ by toggling raw bit $j-1$ at an appropriate common lower suffix. This changes none of $d_0,\ldots,d_{j-1}$ and keeps the high $q-s$ raw positions fixed. This contradicts orthogonality. Finally $d_0$ is constant.

Thus there are precisely two components on the raw short side. Odd multiplication is a bijection on each raw prefix and preserves parity. Reducing either side by its unary quotient can merge components. Hence the quotient graph has at most two components, irrespective of $K_1,K_2$. A shared unreplicated tag of *any* degree is constant on each component. The raw witness has uniform separate marginals, as do its quotient images, so its independent collision probability is at least $1/2$. This rules out a growing saving from one shared, unreplicated tag. The span auditor computed rank $q-1$ in all 3,586 combinations with $2\le q\le9, 1\le s<q$, and every odd $h\bmod 2^q$.

The deterministic middle-bit observation does yield a cheap cover for special growing multipliers. For instance let $K_1\equiv1\pmod {2^p}$, with arbitrary odd $K_2$ and arbitrary $G$. At the $53+23$ proportions, both anchors know all positions $J=\{i:10n/64\le i<23n/64\}$ of their raw low word, and the long anchor also knows $a+J=\{i:40n/64\le i<53n/64\}$. These intervals avoid the images of the hidden top bits in $U_p,U_q$ near the historical balancing cut. Since $J\ge s$ positionwise, the long anchor knows both raw input substrings on $J,a+J$. Enumerating their two incoming carries predicts at most four short substrings on $J$. The short anchor carries one tag, so $L\le4, P_s\le4\,2^{-|J|}$ in this family. This example explains why a barrier for *each* multiplier is false. A uniform record for *arbitrary* growing multipliers requires handling odd units whose inverse multiplication propagates the hidden bits into $J$. This example makes no uniform solver claim.

## Exact finite quotient certificates

The CPU census enumerates every seed and constructs each actual long row's neighbor mask. It uses the Wave 4B width rounding and asymmetric cuts, including the actual quotient ranks. All four paired-key counts match the earlier independent census.

| $n$ | $p,q$ | $k_L,k_H$ | Long × short keys | True edges | Components | Best nonempty contiguous short window, $L^3P_s$ |
|---:|:---:|:---:|---:|---:|---:|---:|
| 16 | 14,6 | 2,3 | 4,096 × 16 | 18,372 | 1 | 4.66334 |
| 20 | 16,7 | 2,3 | 16,384 × 16 | 143,889 | 1 | 3.63112 |
| 24 | 20,9 | 2,3 | 262,144 × 64 | 4,909,842 | 1 | 8 |
| 28 | 23,10 | 3,4 | 1,048,576 × 64 | 33,243,931 | 1 | 8 |

No row at width 28 is monochromatic for any nonzero short-side linear functional. Connectivity covers even arbitrary nonlinear equality tags. The following stronger tests cover replication.

**All balanced one-sided hashes.** Partition the short alphabet into $m$ equal buckets in any manner, and give each long row every bucket it meets. Then $L$ is the mean number of buckets hit and $P_s=P_u=L/m$. Let $D_0=|E|/(|A||B|)$. Since a bucket contains $|B|/m$ vertices, $L\ge mD_0$. Choose a uniform long row and two independent uniform neighbors in that row. For an indicator of any short subset of uniform density $v$, the mean within-row variance is at least $g v(1-v)$, with **$g=9/20$** certified at all four widths. The chance the two neighbors fall in different buckets is at least $g(1-1/m)$, by summing the within-row variances. For a row hitting $t$ buckets, this chance is at most $1-1/t\le(t-1)/2$. Consequently $L\ge1+2g(1-1/m)$. The two bounds imply $L^4/m\ge1$ for every admissible $m\ge2$ at the four widths. This includes all affine coset projections, bit windows, and balanced nonlinear hashes of the short word, with unrestricted long-side memberships.

For the variance certificate, accumulate the off-diagonal short-pair weight $\lfloor2^{20}/d_x^2\rfloor$ for every co-neighbor pair in each row of degree $d_x$. These roundings decrease the Dirichlet form. Let $C$ be the symmetric accumulated weights, $Q=\operatorname{diag}(C\mathbf1)-C$, and $m_0=|B|$. In exact integer arithmetic the verifier proves $Q\succeq (g |A|2^{20}/m_0)(I-\mathbf1\mathbf1^T/m_0)$. Both sides kill constants. Positive definiteness of a deleted principal submatrix suffices by subtracting the last coordinate from each test vector. The verifier checks every leading minor of that submatrix by fraction-free elimination.

**Arbitrary fractional rectangles at all four widths.** Let $r$ bound the maximal correlation of a coupling supported on the true edges with uniform marginals on both alphabets. The verified rational bounds are

| Width | $r$ | Coupling |
|---:|---:|---|
| 16 | $51/100$ | Integer transport, denominator $2^{17}$ times row-class size |
| 20 | $3/5$ | Integer transport, denominator $2^{17}$ times row-class size |
| 24 | $7/25$ | Integer transport, denominator $2^{14}$ times row-class size |
| 28 | $31/100$ | Uniform physical seed |

For each transport certificate, group long rows with identical short-neighbor masks. A class of $w$ rows has an integer vector of masses $m_i$ of sum $Qw$, supported on its genuine neighbors. Each individual row in that class outputs short vertex $i$ with probability $m_i/(Qw)$. The verifier checks every support, the integer row and column masses and the uniform marginals. For $N=|B|$ and $A_0=|A|$, let $C=\sum_{\rm classes}mm^T/w$. It proves that $r^2 I-[NC/(A_0Q^2)-\mathbf1\mathbf1^T/N]$ is positive definite by clearing denominators and checking principal minors. The matrix in brackets is the covariance operator on the centered short-side functions. The 24-bit witness has 93,849 row classes and 1,760,837 supported entries. The compressed file contains unsigned 16-bit masses in increasing order of row mask and short index. [Width 16 transport](coupling_16.txt) · [Width 20 transport](coupling_20.txt) · [Width 24 transport](coupling_24.zlib)

At width 28 a uniformly sampled physical seed gives a sufficient coupling directly. The weight of a short pair $i,j$ in row $x$ is $c_{xi}c_{xj}$, with $c_{xi}$ the number of seeds realizing that edge. Every row has the same number $d$ of seeds. The preceding gap test with denominator $d^2$ and gap $1-r^2$ certifies the singular-value claim, since the short-to-long conditional expectation followed by its adjoint is the two-sample Markov kernel.

For any rectangle, $\mu(R)\le xy+r\sqrt{x(1-x)y(1-y)}$. Summing over a weighted cover and applying Cauchy–Schwarz gives $1\le P_s+r(L-P_s)$. Indeed the sum of the square roots is at most the geometric mean of the two sums of $x-x^2$ and $y-y^2$. Their arithmetic mean is at most $L-P_s$ by $x^2+y^2\ge2xy$. Also $P_s\ge D_0$. Thus it suffices to check $1\le L\le D_0^{-1/3}$. On this range $r\le (L^2+L+1)/(L^3+L^2+L+1)$ implies $P_s\ge L^{-3}$. The right side equals $1-1/(1+L^{-1}+L^{-2}+L^{-3})$ and decreases with $L$, and the verifier checks the upper endpoint with rational outward rounding at all four widths. The one-rectangle upper bound proves optimum 1.

**Deduplicated union at widths 24 and 28.** Apply the shared exponential-clock partition described above. For any fixed outcome there is one label per vertex, so the same maximal-correlation inequality bounds its physical collision probability by $r+(1-r)P_{\rm coll}\le r+(1-r)P_u$. Therefore

$$
 P_u\ge\max\left(D_0,\;\frac{1/(2L-1)-r}{1-r}\right).
$$

For $1<L\le D_0^{-1/3}$, the sufficient inequality for $P_u\ge L^{-3}$ reduces to
$$
 r\le\frac{L^2+L-1}{(2L-1)(L^2+L+1)}.
$$
With $r=7/25$ at width 24 this holds throughout $[1,1507/1000]$. With $r=31/100$ at width 28 it holds throughout $[1,158/125]$. Each interval contains the required range. After clearing the denominator the cubic in $h=L-1$ is concave on the nonnegative ray and positive at both endpoints. The verifier checks the signs as rational numbers. At $L=1$ the clock lower bound already gives 1. This proof allows arbitrary positive fractional weights, overlapping rectangles, and unrestricted false positives. It charges only the union.

[CPU census](quotients.cpp) · [All counts](quotient_results.jsonl) · [Rational verifier](quotient_certificate.py) · [Certified optima](spectral_results.jsonl)

## Reproduction and remaining scope

From this directory run

```bash
python verify_ribbon.py
python verify_block_union.py
python carry_audit.py
g++ -O3 -std=c++20 quotients.cpp -o quotients
for n in 16 20 24 28; do ./quotients "$n"; done > quotient_results.jsonl
python quotient_certificate.py
```

The C++ program regenerates the integer short-pair weight files consumed by the verifier. The exact verification uses the Python standard library. All calculations used CPU. The finite quotient results are specific to the supplied literal and stated cuts. They give no induction over growing word widths. The general replicated quotient cover, changes of cut, unbalanced or genuinely two-sided hash families beyond the certified cases, and the power-three union bound for the global carry language remain open. The multiplicity theorem also covers every unbalanced one-sided hash at these four widths, since a partition on one side makes the hit rectangles disjoint there. No end-to-end solver is claimed on the basis of these lower bounds.
