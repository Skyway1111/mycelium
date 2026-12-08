# Wave 14A · Adaptive affine flags and projected lattice joins

**Every odd multiplier pair and every stride.** A lattice join on the projected observation graph, followed by an exact high-digit lookup, gives a uniform-target exponent of **$55n/64$** on an invertible-halves family and **$53.5n/64$** on a family with four low-supported rows and six high-column dependencies per 64 bits. A third, interior-only family takes **$55n/64$** with zero low-supported rank and full high-column rank at every earlier cut. Neither optimized Wave 13A matrix bound crosses $56.5n/64$ on these families.

**Adaptive flags.** Tile-dependent phase cells give an $O^*(N)$ physical-tile reporter for every stride and arbitrary $K_2$ when the first inverse has a short rational representation. A separate graph-dependent flag uses fixed periodic cells on two signed/rational multipliers. Even with ordinary contiguous bins fixed in advance, $K_1=K_2=3^{-1}\bmod 2^n$ admits $O^*(N^{9/8})$ at $k=10n/64$, below the $N^{5/4}$ matching threshold. Both multipliers have asymptotic binary density $1/2$. The normalized XOR additive energy of their ordinary high-bin map is at most $2^{-0.070359r+O(1)}$.

**Graph-dependent partitions.** Two tile-dependent semantic cells suffice to give $O(N)$ mean matching capacity for *every* multiplier and stride at this cut. If separate connected partitions may be chosen for the canonical blocks, $3R$ arcs give $O(1)$ mean capacity per block on the Wave 13A hard-chart ensemble. Finding either partition by the implementations here takes quadratic tile work. A separate lower bound prices shared advice for an ideal permutation and identifies the extra hypothesis required for that argument.

## Setup

Let $P=2^n$, $s=n/64$, $a=\lfloor(30n+32)/64\rfloor$, $b=\lfloor(27n+32)/64\rfloor$, $I=K_1^{-1}$, $J=K_2^{-1}$, $A_j(x)=x\oplus(x\gg j)$, $F=K_2 A_b K_1 A_a$, and $V=I A_b^{-1}J$. Integers in these compositions act by multiplication modulo $P$. The rank-$n$ binary matrix $M$ and the arithmetic are fixed. The target $t$ is uniform. Every listing algorithm is exact for each $t$. In the fiber $M(x_L,x_H)=t$, a seed requires

$$
 \|V(x_H)-V(x_L)-G\|_P\le W=2(2^{n-a}-1),\qquad L_0=2W+1.
$$

Here $\|\cdot\|$ is circular distance to zero. This follows from $|A_a(u)-u|\le 2^{n-a}-1$. Check a surviving pair by $u=A_a^{-1}V(x_L)$ and $F(u+G)=x_H$. In all mean proofs a uniform target followed by a uniform point of its fiber is a uniform independent pair of words. $O^*$ omits polynomial factors in $n$. Scaled exponents allow bounded rounding.

A transverse physical tile has $k$ independent private directions on each side, their sum direct. The opposite raw word changes only in its top $k$ bits. Put $N=2^k$, $r=\lfloor a/4\rfloor$, $R=2^r$, with $r\le k\le2r$. The canonical cut partitions each side into affine $R$-point flats. Its **matching capacity** is the sum over canonical blocks of the maximum bipartite matching size among physical label pairs in the same phase cell. The phases are $V(x_L)$ and $V(x_H)-G$. A tile-dependent partition below may use its translation. The fixed partitions of Theorems 1 and 2 use only the arithmetic parameters. Capacity supplies a witness lower bound under the Wave 13A charging rules. Runtime also includes discovering blocks, building lists and checking proposals. Means for tiles average the tiles of a uniform target. [Wave 13A definitions and previous bounds](../xsetseed_astra_w13_densetile/REPORT.md) · [Campaign synthesis](../../MATH_AND_WAVES.md)

## 1. A physical affine flag for arbitrary stride

**Theorem 1.** Choose $m=2^e\le 2^{n-k}$ with $e\ge r$. Suppose signed odd integers $q,c,p$ satisfy

$$
 qI\equiv c,\qquad cJ\equiv p\pmod m.
$$

Put $E=2^{n-b}-1$ and $D=|q|W+2|c|E$. If $|p|=\mathrm{poly}(n)$ and $(D+1)/m=O^*(1/N)$, there is a graph-dependent affine flag using $R$ common phase cells that reports every deterministic interval hit in mean $O^*(N)$ per transverse tile, for **arbitrary $G$**. It explicitly builds both finer lists in every child of every live block. For every full-rank $M$, including overlapping private spaces, complete seed listing takes $O^*(2^{n-k}+2^n\min(1,(2D+1)/m))$ by a sorted join.

**Proof.** The upper $b$ bits of $A_b^{-1}(w)$ equal those of $w$. Thus for every raw word, with the ordinary signed difference $e_x=A_b^{-1}(Jx)-Jx$ taken between word representatives, $|e_x|\le E$ and
$$
 qV(x)\equiv p x+c e_x\pmod m.
$$
Every genuine interval hit therefore satisfies $\|p(x_H-x_L)-qG\|_m\le D$. Use the top $r$ bits of $qz\bmod m$ as the cell of a full phase $z$. This partition consists of $R$ semantic cells, each generally a union of arcs. Every same-cell edge obeys the same raw test with $D$ replaced by $m/R+2|c|E$.

Put $d=k-r$. On each side choose $r$ flag directions killing the top $d$ bits of its **own raw residue modulo $m$**. There are only $d$ linear equations on $k$ directions, and the opposite side leaves the residue unchanged. Extend to a basis. Each canonical block fixes a lower endpoint $x_i^0$ for the length-$T=m/2^d$ bin of each raw residue. Discard the block if

$$
 \|p(x_H^0-x_L^0)-qG\|_m>
 \max(m/R,|q|W)+2|c|E+|p|(T-1).
$$

The two within-bin offsets differ by at most $T-1$, so this preserves all same-cell edges and all interval hits. For any point of a live block the same bound holds on its raw difference with one more $|p|(T-1)$ of slack. Since $p$ is odd, that difference is uniform modulo $m$ on the ambient average. Consequently the live fraction is $O(1/R+(D+1)/m+|p|/2^d)$. This argument allows arbitrary ranks of the two private maps. Scan the $(N/R)^2$ block indices. Each live block splits once on each side. In each child, sort the right unary $p x_H\bmod m$ and query the interval of radius $D$ around $p x_L+qG$. Check the full phases and the seed equation. Finite ranges wrap and saturate in the usual circular metric. Child setup costs $O^*(R)$ per live parent. Expected proposals over the whole tile are at most $N^2\min(1,(2D+1)/m)$, since every pair has one child. Now $(N/R)^2\le N$, $1/R\le2^{-d}$ and $R2^d=N$.

For general $M$, project both raw words onto their low $n-k$ bits. Each connected component of this affine relation is a complete product of the two private projection spaces. Indeed divide its direction space by its left-only and right-only subspaces. The resulting cosets have disjoint projections on each side. Thus each projected word enters a sorted list once, across all components, for at most $2^{n-k+1}$ entries. On each returned projected pair, solve for all compatible high bits by Gaussian elimination. The displayed raw test is constant on those completions. Its expected full graph count is at most $2^n\min(1,(2D+1)/m)$. This proves the general bound. The balanced physical flag is a stronger statement about a prescribed transverse chart.

**Examples and the scope of the certificate.** If $K_i\equiv\epsilon_i\bmod 2^{n-h_i}$ with independent signs, take $q=1,c=\epsilon_1,p=\epsilon_1\epsilon_2$, $e=n-\max(k,h_1,h_2)$. At $k=10s$ the $O^*(N)$ flag works through $\max(h_1,h_2)=17s+O(\log n)$. It includes the binary-linear pair for every stride. Any fixed odd rationals for the two inverses modulo the same precision work by clearing denominators. The high bits of both multipliers are free. At $e=n-k$ the permissible growing heights include $|q|=O^*(2^{10s}), |c|=O^*(2^{7s})$, with polynomial $|p|$. This includes arithmetically dense reciprocals and an arbitrary $10s$-bit high suffix. For short first multipliers there are faster earlier whole-domain bounds. The result here supplies the flag and its list accounting on the physical tile. [Wave 7B companion solvers](../xsetseed_astra_w7_primal/REPORT.md)

The scarcity of this particular certificate is quantifiable. For independent uniform odd $I,J$, any fixed signed odd triple specifies one pair of residues modulo $2^e$. Under the displayed $O^*(1/N)$ noise condition, $|q|=O^*(2^{e-k-n+a})$ and $|c|=O^*(2^{e-k-n+b})$. Dividing the triple count by $2^{2(e-1)}$ and summing over $e$ gives probability $O^*(2^{a+b-2k-2n})=O^*(2^{-91s})$ at $k=10s$ for fixed polynomial slack. The exponent is attained already at $e=n-k,p=1$ using positive odd $q\lesssim2^{10s}$ and $c\lesssim2^{7s}$. Here $J=c^{-1}$ recovers $c$, then $I=c/q$ recovers $q$, so the pairs are distinct.

**Theorem 2 (ordinary contiguous bins).** Suppose $I\equiv c$ and $cJ\equiv p\pmod P$ with polynomial signed odd $c,p$. Use the ordinary equal contiguous $R$ bins on the full phase circle, independent of the graph and stride. At $k=10s$ a graph-dependent affine ordering reports all deterministic hits at mean cost **$O^*(2^{11.25s})=O^*(N^{9/8})$** per transverse tile. Its aggregate tile cost is $O^*(2^{55.25s})$.

**Proof.** Put $d=k-r$, $j=\lfloor d/2\rfloor$. On each side kill the top $j$ raw bits of **both** words. These at most $2j$ linear constraints leave at least $r$ directions. Now both raw words of a canonical block have fixed ordinary $j$-bit high bins. Use the block test of Theorem 1 with $q=1,m=P,T=P/2^j$. The live fraction is $O(1/R+(W+2|c|E+1)/P+|p|/2^j)$. For the finer unary lists use $m'=2^{n-k}$, which removes the opposite top changes, and radius $W+2|c|E$. The mean work is bounded by
$$
 O^*\big(N+(N/R)^2 + N^2/(R2^j)+N^2(1+W+2|c|E)/m'\big).
$$
In this regime the last term is $O^*(N)$ since $2k\le b\le a$. The third term is $2^{(3k-r)/2+O(1)}$. This uses precisely the original connected coarse cells, with at most $R$ matching edges per live block.

**Exponential XOR-energy decay on the escaping family.** Take $K_1=K_2=3^{-1}\bmod P$. Then $c=3,p=9$. For even $n$ the multiplier is $(2^{n+1}+1)/3$ and for odd $n$ it is $(2^n+1)/3$. For $H(x)=\operatorname{top}_r V(x)$ define the normalized energy
$$
 \mathcal E(H)=\Pr[H(X)\oplus H(Y)\oplus H(Z)\oplus H(X\oplus Y\oplus Z)=0]
$$
for three independent uniform words. For $r\le b-2$,
$$
 \mathcal E(H)\le (1-202353/524288)^{\lfloor r/10\rfloor}.
$$
To see this, $V(x)\equiv9x+3e_x\pmod P$. Above bit $j\ge n-b+2$ the effective incoming integer $\lfloor(9(x\bmod 2^j)+3e_x)/2^j\rfloor$ lies in $[-1,9]$. In a ten-bit block of raw value $z$, its highest output bit is therefore certified whenever $\lfloor(9z-1)/512\rfloor=\lfloor(9z+9)/512\rfloor$. Write $A(z)$ for this stability indicator and $B(z)=A(z)(-1)^{\lfloor(9z-1)/512\rfloor}$. For $m_0=1024$, the count of raw block triples with all four outputs stable and odd XOR is
$$
 \frac{1}{2m_0}\sum_\omega(\widehat A(\omega)^4-\widehat B(\omega)^4)
 =414418944
$$
with unnormalized binary Walsh transforms. The identity follows by expanding the fourth power and summing the character of the four-input XOR. Divide by $1024^3$. These obstruction events depend only on their ten local raw bits in each of the three independent words. Disjoint blocks are independent even though the carries of the arithmetic are correlated. Any obstruction disproves the high-bin equality. The bound has exponent $-0.07035900938r+O(1)$ in base two. Thus exponential energy decay alone cannot establish the proposed matching bound. At native $r=7$, a seven-bit block already gives the ambient bound $823/1024$. On the top-only seven-dimensional native flat the exact measured energy is $125/512$ over all $2^{21}$ triples. On that flat the phase bins are exactly $9x\bmod128$, since the shift corrections lie below the retained bits and cannot carry into them. The certificate recomputes the integer sums and compares the six-bit obstruction and native top-flat energy against every triple. [Energy and rank certificates](certificates.py) · [Exact values](certificates.json)

### One structured inverse suffices if the cells follow the tile

**Theorem 3.** Let $qI\equiv c\pmod m$ for signed odd $q,c$, $m=2^e\le2^{n-k}$, with **arbitrary odd $J$ and arbitrary $G$**. Put $L=|c|E$, $D=|q|W+2L$. With one tile-wide partition into at most $R$ semantic cells, any prescribed private affine ordering admits a reporter visiting every same-cell pair and every deterministic interval hit in mean time
$$
 O^*\left(N+N^2\min\{1,(2D+1)/m\}
       +N^2\min\{1,(1+N/R)(L+1)/m\}\right). \tag{1}
$$
For constant-height rationals and $m=2^{n-k}$ this is $O^*(N)$ through $k=(b+r)/3=11.5s+O(1)$ in the stated range. At $k=10s$, $|q|=O^*(2^{10s})$ and $|c|=O^*(2^{4.5s})$ suffice. In particular the second multiplier can be the production word or any growing dense family. For a signed first multiplier with arbitrary top $h$ bits, $h\le14.5s+O(\log n)$ suffices at this cut.

**Proof.** Compute the $N$ unary centers $l_i=cJx_{L,i}\bmod m$ and $h_j=cJx_{H,j}-qG\bmod m$. Each actual transformed phase $qz\bmod m$ lies within $L$ of its own center. All genuine pairs have $\|h_j-l_i\|_m\le D$, so a sorted circular join finds these proposals in the first two terms of (1). It remains to pay for all same-cell pairs, even those far outside this interval.

Merge the $N$ radius-$L$ left intervals into their ordered union $U$ on the discrete circle, cutting at zero. Let $v=\min(m,2L+1)$ and $H=\max(v,\lceil |U|/(R-1)\rceil)$. In increasing order within $U$, assign a color to each chunk of $H$ residues. Give its complement a separate color. The cell of phase $z$ is the color of $qz\bmod m$. The endpoints and cumulative lengths of the merged intervals implement rank in $U$ in logarithmic time. A unary radius-$L$ interval meets a constant number of colored chunks, since after closing gaps each of its two linear pieces has length at most $v\le H$. Post every right label to those colors, then query each left label's colors. Left phases always lie in $U$. Thus all same-cell pairs are explicitly visited, allowing the tree to stop above its canonical cut. Coincident proposals can be deduplicated per row.

Each colored chunk has circular $L$-neighborhood of size $O(H)$. Apart from a bounded number of end fragments and pieces touching the origin, it consists of whole components, each of length at least $v$. Dilation adds at most $2L$ per such component, with saturation at $m$ when $v=m$. A fixed left label has only constantly many colors. Conditional on the ambient left raw word, the entire left support in its tile is determined by that word and the fixed private directions. The right unary center of a uniform ambient pair is independent and uniform modulo $m$, since $cJ$ is odd. Its probability of intersecting a listed color is $O(\min(1,H/m))$. Finally $|U|\le Nv$ gives $H=O((1+N/R)(L+1))$. This proves the last term and prices the construction of the partition itself. More generally replace $R$ by **any $B\ge2$** in (1) and in the chunk construction. There are at most $O(N)$ nonempty chunks since $H\ge v$. At $k=10s$, $|c|=2^{6s+O(1)}$, $q=1$, $m=2^{n-k}$, taking $B=2^{9s}=R^{6/5+O(1/s)}$ gives $O^*(N)$, while (1) evaluated at $B=R$ gives $O^*(2^{11.5s})$. This is a selective fine-cell algorithm on arbitrary transverse dense charts with growing first-inverse height and unrestricted second multiplier. For an arbitrary full-rank fiber the projected-component argument of Theorem 1 applies directly to the unary $cJx$ interval and lists all seeds, including on nontransverse kernels. [Union reporter](guarded.hpp)

![Selective phase-cell bound at k=10s as the first inverse height grows.](fine-cells.svg)

## 2. All-multiplier joint matrix certificate

For $1\le w\le b$, delete both raw high $w$-bit digits. Set $m=2^{n-w}$, $z=2w-\operatorname{rank}M_{\rm high}$, $h=n-2b$, $v=\min(w,h)$. Let $\alpha_i$ be the dimension of the observation row subspace supported wholly on the **single** branch $i$ below $n-w$. These include low- or interior-supported one-branch equations. Define $B(w)=36^v10^{w-v}$.

**Theorem 4.** Every odd $K_1,K_2$, every $G$ and every rank-$n$ matrix admit complete listing in uniform-target time
$$
 O^*\left(
 B(w)+2^{n-w-\alpha_L}+2^{n-w-\alpha_H}
 +2^{n-z}\min\left\{1,\frac{(W+1)2^{w+v}}{m}\right\}
 + L_0 2^{2w-z}\right). \tag{2}
$$
Space for shared high tables is $O^*(B(w))$, plus the largest component lists and polynomial working storage if outputs stream.

**Proof.** Write $K'$ for the direction space of the projected graph. It has dimension $n-z$. Its branch-$i$ projection has dimension $n-w-\alpha_i$ by annihilator duality. Quotient $K'$ by its two private spaces $K'\cap (X_L\times0)$ and $K'\cap(0\times X_H)$. Each coset is a Cartesian product. Two different cosets cannot share a coordinate, as subtracting two such points would give a private vector. Across all cosets the number of input records is therefore exactly $2^{n-w-\alpha_L}+2^{n-w-\alpha_H}$.

For a low raw word $x$, use the anchor $I A_b^{-1}(Jx\bmod m)\bmod m$. Its high-digit completions change the inverse-shift word in two lower windows, of lengths $w,v$, at $s_i=\max(0,n-w-ib)$ for $i=1,2$. The top window disappears modulo $m$. Thus a true anchor difference after subtracting $G$ belongs to the image modulo $m$ of
$$
 e_0+C_1e_1+C_2e_2,\qquad C_i=I2^{s_i},\qquad
 |e_0|\le W,\quad |e_1|\le 2(2^w-1),\quad |e_2|\le2(2^v-1).
$$
The factors two allow both zero-high anchors to change their signed digits.

Here is the cost of reporting the coarse candidates without iterating over all projected pairs. With these three half-widths on the diagonal of $S$, reduce the row lattice with generators $(1,C_1,C_2),(0,m,0),(0,0,m)$ after scaling by $S/m$. Let $A$ be the unscaled reduced rows and $B=AS/m$. A true difference $u$ obeys $\|(Au e_0'/m)_j\|_{\mathbb R/\mathbb Z}\le\|B_j\|_1$ on each axis, where $e_0'=(1,0,0)^T$. Index right records by dyadic bins of width between one and two times each positive radius, and query adjacent bins from the left. Omit axes with radius at least $1/4$, or identically zero frequency. There are at most $3^3$ bins per query. A returned difference satisfies the same inequalities with factor four. If $g$ is the nearest integer vector to $Aue_0'/m$, then
$$
 y=ue_0'-mA^{-1}g=S B^{-1}(Aue_0'/m-g)
$$
is an integer representative of the same image coset. Indeed the inverse of the generator matrix times $m$ is integral and maps into the modular kernel, and LLL changes the basis unimodularly. The $j$th column of $B^{-1}$ has Euclidean norm at most the product of the two other row norms divided by $|\det B|$. In dimension three the LLL orthogonality defect is at most $2^{3/2}$ by size reduction and the successive squared Gram–Schmidt length ratio $\ge 1/2$. Thus every coordinate of $S^{-1}y$ is absolutely bounded by $12\sqrt3\,2^{3/2}$. At most $O((W+1)2^{w+v})$ residues can pass. The canonical anchor is a permutation on the low $n-w$ bits by triangularity of the padded inverse shift and odd multiplication. Lifting a uniform projected base to one of its $2^z$ graph points gives independent uniform ambient words on the target average. This gives the fourth term of (2). [Original lattice construction](../xsetseed_astra_w3_lll/REPORT.md)

Only on a returned projected pair perform the exact high lookup. Missing bits of $Jx$ run freely in each high digit. At bit $j$ the modular phase weight is $I(2^j\pm(2^j\gg b)\pm(2^j\gg2b))$, with signs read from the base inverse-shift bits. The variable copies have disjoint positions within one branch. Complement the left choices to put both sides' weights into a positive sum, adjusting the baseline. A two-copy position has two possible weights, a three-copy position four. Sort the two branch types. An equal-type pair has three choices $0,u,2u$, with the middle choice retaining its two labeled orientations. Unequal types have four choices. Across unordered profiles this gives $2\cdot3+4=10$ and $4\cdot3+6\cdot4=36$ terms respectively. Store the sorted modular sums per profile with codes to restore labels. One circular range query recovers exactly the raw interval hits, including both orientations and any coincident sums. Check $M$ and the seed. Over all targets each raw pair is expanded on exactly $2^{2w-z}$ targets if its interval passes, because the high columns span that many syndromes above its fixed low coordinates. There are $P L_0$ such raw pairs by bijectivity of $V$. Dividing by $P$ proves the final term. The projected-basis join, one-query table and labeled output costs have all been included. [Earlier high-table accounting](../xsetseed_astra_w13_densetile/REPORT.md)

**Two strict separations.** Take $n=64s$ and $j=0$ or $2s$. Make $j$ one-branch singleton rows on the low $j$ positions of each half. Omit $j$ columns starting at $32s$ in each half. Pair the top $6s$ positions in order. Pair the remaining positions in reverse order, one XOR equation per pair. Apply any invertible common row mixing. The first family has two invertible halves. The second has both half-ranks $n-j$. The upper matching and the low singletons survive arbitrary row mixing.

Through every pair of prefix cuts $p_L,p_H\le27s$ the maximum low-supported rank is $2j$. Through all high cuts $d_L,d_H\le27s$ the maximum high nullity is $6s$. Indeed the remaining reverse list has length $58s-2j$, and each bottom prefix contributes at most $27s-j$ list entries and each top suffix at most $21s$. The two ends cannot meet in either calculation. Both maxima are attained at the maximal symmetric cuts. Thus Wave 13A's forward candidate term is at least $2^{64s-2j}$ and its high projected-base term at least $2^{58s}$ for every allowed split. For $6s\le w\le10s$, $z=6s$, $\alpha_L=\alpha_H=j$. Balance record and coarse-candidate exponents at $w=(30s+6s-j)/4$. This gives

| Single-branch low rows per half | $w/s$ | Record and coarse exponent per $s$ | Table exponent per $s$ | Raw-output exponent per $s$ |
|---:|---:|---:|---:|---:|
| 0 | 9 | **55** | $9\log_2 36=46.5293$ | 46 |
| $2s$ | 8.5 | **53.5** | $8.5\log_2 36=43.9444$ | 45 |

**Interior-only separation.** Put $2s$ one-branch singletons on $[28s,30s)$ in each half, omit $[32s,34s)$, and reverse-pair all other $60s$ positions. An invertible within-middle column shear can fill the omitted positions with copies of nonzero middle columns, after which every column is nonzero. Through $27s$ the two bottom prefixes and the two top suffixes each use at most $54s$ indices of the $60s$ reverse list. Thus $r(p_L,p_H)=0$ and $z(d_L,d_H)=0$ for **all** Wave 13A cuts. The single-branch interior ranks are $\alpha_L=\alpha_H=2s$. At $w=7s$, (2) has record and coarse exponents $55s$, table exponent $7s\log_2 36$, and raw-output exponent $48s$. The two earlier bounds each charge at least $2^n$ on this example. For typical invertible dense halves $\alpha_i=z=0$ at these cuts and the balance gives the original $a/4$ saving.

**Sharp cost of explicitly filling a mixed deletion.** For disjoint low/interior coordinates $L$ and high coordinates $H$, let $z_U$ denote the nullity of the columns on $U=L\cup H$, and $z_H$ the high nullity. Each projected exterior base has exactly $2^{z_U-z_H}$ compatible $L$-fillings. Its fiber has dimension $z_U$ and the kernel of projection onto $L$ has dimension $z_H$. Consequently any method materializing all compatible low fillings before applying its arithmetic filter visits **exactly $2^{n-z_H}$** low-filled bases per target, even with a free exact mixed-syndrome index. This settles that specific order of operations. Equation (2) saves work by applying a batch arithmetic test to the projected components.

## 3. What a graph-dependent matching witness can prove

**Theorem 5 (two semantic cells, all arithmetic).** For any choice of private bases on a physical tile there is a single common two-cell partition which places the two phases of every genuine interval hit in the same cell. Its mean number of same-cell edges, hence its mean matching capacity, is at most
$$
 N^2\min(1,N^2L_0/P).
$$
At $k=10s$ this is $O(N)$, including for the production arithmetic. If the model gives separate partitions to the canonical blocks, the bound improves to $N^2\min(1,R^2L_0/P)$.

**Proof.** Let $A$ be the set of left phases of the entire tile. Take $C=A+[-W,W]\pmod P$ and its complement. Every left phase belongs to $C$, and every hit has its shifted right phase in $C$. For a uniform ambient graph point $(x,y)$, the raw left projection of its tile is $x\oplus\operatorname{pr}_L T$ for the fixed tile direction space $T$. Thus $C$ is determined by $x$, whereas $V(y)-G$ remains uniform. Its conditional probability of membership is at most $|A|L_0/P$. Sum over the $N^2$ edges. A fixed canonical block uses the same argument with $R^2$ possible left words. Sorting $A$ makes membership decidable by a predecessor and successor query, but constructing $A$ explicitly may take $N^2$ word evaluations. This distinguishes an unconditional refutation of a capacity lower bound from a uniform running-time improvement.

**Theorem 6 (separate connected partitions).** In the Wave 13A random-chart ensemble, for every fixed odd multiplier pair and stride, a fixed canonical subdivision admits graph- and block-dependent partitions into at most $3R$ **connected** phase arcs with expected total matching capacity
$$
 O\big((N/R)^2(1+R^3L_0/P)\big)=O((N/R)^2).
$$
Every genuine deterministic hit has phases in the same cell. This permits the block index to select a different partition. Theorem 2 uses one predetermined partition for the whole tile.

**Proof.** Start a canonical block with $R$ equal dyadic arcs, and let $X$ count its same-cell edges. Then $\mathbb E X=R$ and $\operatorname{Var}X\le R+O(R^2/2^{n-k})$. To see the second assertion, choose independent uniform affine own-low injections and independent affine own-top maps on the two sides, fix the opposite high contributions, and use uniform translation. For two edges with distinct column labels, condition on the left map. The two right words are independent uniform words conditioned on their own lows being distinct, with independent tops from the affine shear. Fixed opposite top contributions preserve this law. The success probability is at most $R^{-2}/(1-2^{-(n-k)})$ since each equal arc has size exactly $P/R$. For coincident column labels exchange sides. Summing covariances proves the bound. This is the ensemble in the earlier preselected-partition lower bound, where invertible opposite top tags permit invertible halves. [Wave 13A, Theorem 3](../xsetseed_astra_w13_densetile/REPORT.md)

If the block contains a true interval hit, give it one cell. Its capacity is then $R$, and this case has probability at most $R^2L_0/P$. Otherwise each of the $X$ same-cell pairs has distinct phases. Split between its two phases if still needed, up to $2R$ additional cuts. Each cut destroys at least one previously unseparated edge and introduces none. Remaining capacity is at most $(X-2R)_+\le(X-R)^2/(4R)$. Take expectations, then sum the blocks. Since $3r-a<0$ with linear slack, the contribution of true-hit blocks is bounded. Constructing these partitions by enumerating the initial pairs still incurs the discovery cost. A hard-matrix assertion outside this ensemble is a different quantifier.

### Shared preprocessing

**Literal physical caches.** Fix the preselected canonical subdivisions and partitions of the Wave 13A matching theorem on its invertible-halves hard charts. Permit arbitrary preprocessing selecting $S$ raw words for free, and exempt *every* charge on any witness incident to one of those words in either branch. For any target the resulting lower bound loses at most $2S$ from the sum of the block matching sizes. Indeed each word occurs at exactly one physical edge per branch, because both projections of the full graph are bijections. Different canonical blocks partition those edges. Delete the exempt edges from a maximum matching in each block. The same argument for $S$ arbitrary sets of at most $d$ raw words loses at most $2dS$. In particular a table of $2^{(56.5-\varepsilon)s}$ exact full-word evaluations cannot remove the earlier exponent under that accounting. Entries encoding a computational rule for many other words have additional power.

**Theorem 7 (preprocessing versus matching for a uniform permutation).** Replace the arithmetic $V$ by a uniform word permutation. Fix an invertible-halves full-rank matrix whose linear graph map is not the identity and a transverse physical tiling, $k-r=\Omega(n)$. The same permutation is used on both sides. For each target allow arbitrary private affine flags on every tile. A fixed decoder, independent of the sampled permutation, may use $S$ advice words of $O(n)$ bits to specify arbitrary per-block semantic partitions of at most $B$ cells. These partitions can depend on the graph, target, chosen flags and block index. Further allow $h_0$ bits of selector per tile, chosen after seeing the permutation. For $R\le B=o(P)$, if
$$
 nS+(k^2+h_0)P/N^2+n=o(P/B),
$$
then except with probability $\exp(-\Omega(P/B))$ over the permutation, **every target, every stride, every advice string and all permitted flags and selectors** have total matching capacity $\Omega(P/B)$. In particular $B=CR$ and $S=2^{(56.5-\varepsilon)s}$ are allowed at $k=10s$. Taking $h_0=O(nB)$ permits one arbitrary connected $B$-arc partition per tile, even chosen after seeing all tile phases. For $B=R^{1+\eta}$ the bound applies with $nB^2=o(N^2)$ for that last allowance. Equal fixed bins have expected $O(P/B+1)$ same-cell edges on graphs with $O(1)$ loops, so the exponent $P/B$ is sharp for the capacity statement on such graphs.

**Proof.** Fix the target, stride and every description choice first. The graph of raw pairs is a permutation of the $P$ word labels. Its nonidentity affine linear part gives at most $P/2$ loops for any translation. Greedily select $\lfloor P/16\rfloor$ nonloop edges with mutually disjoint word endpoints, since each nonloop in a permutation cycle conflicts with at most two other nonloops. Each $R\times R$ canonical block contains at most $R^2$ selected edges. For an absolute $\delta>0$, at least $\Omega(P/R^2)$ blocks contain $\ge\delta R^2$ selected edges, since all blocks below threshold together contain at most $\delta P$. Each dense block has at least $\delta R/2$ rows of selected degree $\ge\delta R/2$, up to harmless rounding.

In each dense block process $\lfloor\delta R/4\rfloor$ such rows, keeping a column-disjoint matching. At each row at least $\delta R/4$ eligible edges lead to unmatched columns. Reveal their phase pairs until finding a same-cell edge or exhausting them. All raw inputs on the selected edges are distinct. Each next pair consists of two distinct uniform samples without replacement from the remaining set $D_0$ of at least $7P/8$ residues. The unshifted and shifted pools share $T=D_0\cap(D_0-G)$ of size at least $3P/4$. For any fixed partition into $B$ cells $C_i$, the number of ordered good pairs is at least $\sum_i|T\cap C_i|^2-P\ge |T|^2/B-P$, where the subtraction excludes equal sampled outputs. Hence conditional success probability is always $\Omega(1/B)$. Each row succeeds with conditional probability $\Omega(R/B)$. Across $\Omega(P/R)$ rows, a lower-tail Chernoff bound gives at least $\Omega(P/B)$ successes except with probability $\exp(-\Omega(P/B))$. The conditional version follows by iterating $\mathbb E[e^{-X}\mid\text{past}]\le1-(1-e^{-1})p$ for indicators with conditional mean at least $p$.

There are at most $2^{O(k^2)}$ pairs of ordered affine bases and origins per tile, $2^{h_0}$ selectors, $2^{O(nS)}$ advice strings and $P^2$ target/stride choices. The stated entropy condition permits their union. If $n^2=o(P/B)$, the same union covers all $2^{O(n^2)}$ choices of matrix and common chart directions satisfying the hypotheses. A tile-wide connected partition is specified by its boundary residues in $O(nB)$ bits. For sharpness, on each nonloop two random distinct outputs have same equal-bin probability at most $P/(B(P-1))$ for any stride. Sum over all physical edges. Graphs with $I+B_0$ invertible have one loop per target for linear graph part $B_0$. Examples with transverse private spaces follow by acting on the paired top and next-to-top $k$ bands with the invertible map $(u,v)\mapsto(v,u\oplus v)$, and with no eigenvalue one on the remaining coordinates (e.g. copies of the same two-bit map at even residual dimension).

The advice may be calculated with arbitrary preprocessing. The decoder has access to that advice and the chart description, which determine its permitted partitions. A decoder evaluating further unrestricted permutation queries to *choose* block-specific cuts can implement Theorem 6's construction instead. For the actual arithmetic permutations the two multipliers are a succinct description, and the uniform-permutation counting argument supplies no lower bound on their complexity. For $B>R$ the $P/B$ barrier itself leaves room below $P/R$.

## Verification and reproduction

**All 104 whole-domain comparisons matched** at every integer width $12\le n\le24$. Independent forward scans made **268,402,688 seed evaluations** and recovered the same **1,195 seeds**. A second exhaustive traversal of the physical graph checked all **766,697 deterministic interval hits**. Each method also checked its normal seed-stream interface against Python at widths 12–14. The suite contains planted, independently chosen, empty and multiple-solution targets. Strides include the production truncation, zero, the half-word and all ones. First-multiplier choices include both Wave 5A denominator variants.

| Complete solver | Runs | Forward seeds checked | Recovered seeds | Deterministic interval hits |
|---|---:|---:|---:|---:|
| Projected lattice/high lookup, two matrix families | 26 | 67,100,672 | 814 | 193,217 |
| Interior-only rows, full high-column rank | 13 | 33,550,336 | 274 | 95,829 |
| Fixed periodic flags | 13 | 33,550,336 | 15 | 95,478 |
| Fixed ordinary bins, $K_1=K_2=3^{-1}$ | 13 | 33,550,336 | 24 | 95,880 |
| Sorted slopes on overlapping or one-sided graphs | 13 | 33,550,336 | 23 | 95,357 |
| Tile-dependent union, arbitrary second multiplier | 13 | 33,550,336 | 22 | 95,464 |
| Selective fine cells, growing first-inverse height | 13 | 33,550,336 | 23 | 95,472 |

The flag audits independently tested whether every actual same-cell pair belonged to a live block or the emitted color lists. An additional 26 reduced-width capacity diagnostics inspected 2,048 physical pairs, compared support membership with a literal left-phase scan, and computed exact maximum matchings. [Projected runs](quotient.jsonl) · [Interior runs](interior.jsonl) · [Flags](flag.jsonl) · [General slopes](slope.jsonl) · [One-sided union](guarded.jsonl) · [Fine cells](fine.jsonl) · [Capacity diagnostics](halo.jsonl)

**Native width.** The 30 native runs comprise **26 solver/reference comparisons and four partition diagnostics**. They checked **35,832,832 physical pairs**. The high-digit oracles additionally enumerated **671,088,640 raw pairs** before observation filtering and compared the complete sorted raw interval sets. Four pairs at offsets $-W-1,-W,W,W+1$ were tested with both the quotient solver and the physical flag. The high-rank interior example used a six-bit native cut. The nine-bit nullity-six examples used the analytical cut of the invertible family. One zero-stride component had 512 physical solutions. [Native checks](native.jsonl) · [Boundary checks](boundary.jsonl)

On the same native tile with $k=10$, $q=1$, $c=67$ and dense unrestricted second multiplier, increasing the color bits from seven to nine lowered distinct proposed pairs from **9,589 to 4,281** and increased posted/query tags from 2,247 to 3,275. Both recovered the single planted seed. On the native ordinary-bin inverse-three tile all 64 canonical blocks survived the coarse bound, and the finer join tested 103 pairs. The fractional exponents describe growth with word width. On the four dense production/hard-denominator capacity diagnostics, the separate adaptive connected partitions had matching sums **128, 0, 128, 0**, charging a full block on each of the two planted tiles. Their implementation scanned the entire tile to find the cuts.

Run from this directory with a C++20 compiler supporting unsigned 128-bit integers and Python 3.10+. The driver imports earlier matrix/oracle and exact rational LLL routines read-only. The energy and rank certificates use only Python's standard library. The optional figure uses Matplotlib.

~~~sh
export TMPDIR="$PWD"
c++ -std=c++20 -O3 -Wall -Wextra -Wpedantic research.cpp -o .research
python -B verify.py gate
for suite in quotient interior flag slope guarded fine halo native boundary
do
    python -B verify.py "$suite" > "$suite.jsonl"
done
python -B certificates.py > certificates.json
MPLCONFIGDIR="$PWD/.plot-cache" python -B certificates.py --figure
~~~

The normal **.research quotient**, **slope**, **flag** and **guarded** entries print each recovered seed. Append **audit** for exact comparison and counters. The common decimal input begins with $n,K_1,K_2,G,t$, then $n$ pairs of left/right row masks from row zero upward. For **quotient** append $w$, whole-fiber flag, origin words, axis count, and $(q,\log_2\text{ bin width})$ per axis. The Python **dual_grid** routine supplies the LLL axes. For **slope** use the same header with zero axes, then $e,q,c,p$. For **flag** append $k$, whole-fiber flag, ordinary-bin flag, $e,q,c,p$, the two origin words, then $k$ private direction pairs on each side. For **guarded** replace that tail with $k$, whole-fiber flag, $e$, cell bits, $q,c$, the origin words and the same private directions. A zero whole-fiber flag selects the specified chart or projected component. **Halo** takes $k$, the two origin words and the private directions. [Core implementation](research.cpp) · [Union index](guarded.hpp) · [Reproducible inputs](verify.py)

**Remaining openings.** The unrestricted all-multiplier, all-matrix uniform-target guarantee is **$O^*(2^{113n/128})$**. The new matrix certificate exploits partial high dependence, one-branch low or interior rows, and their joint effect. A purely mixed low-row relation with invertible halves and zero high nullity still has no gain from (2). A short first inverse handles arbitrary dense $K_2$ on the prescribed raw chart. For arbitrary dense $K_1$ and binary-linear $K_2$, the earlier whole-domain solver changes coordinates to the pre-second-shift word. A matching-efficient reporter on an arbitrary prescribed raw chart remains open. For two generic odd multipliers, the two-cell construction defeats an unrestricted semantic *capacity* lower bound, while computing its support in sub-$N^{5/4}$ time remains open. The ideal-permutation advice bound and literal physical-cache bound leave general arithmetic preprocessing, nonlocal shared entries and efficient selective fine partitions open in that case.
