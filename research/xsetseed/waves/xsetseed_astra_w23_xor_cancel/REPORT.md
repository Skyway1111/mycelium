# Track 23A · High-XOR cancellation on dense observation graphs

**The Wave 22 identity-minor family reaches $55.556132624T$ for every odd multiplier pair and every stride.** Allowing the same two identity minors to extend to $13.095826T$ gives **$55.536983430T$**. Both improvements use the arithmetic distribution of the high XOR mask among proposals. The proposal count still charges both downward-copy widths in full. The exact largest common identity minor is **$g=\lfloor n/3\rfloor$** for even $n\ge4$ with four invertible quadrants. A dense cyclic construction attains it. The larger cuts let a two-window stride filter reach **$49.471942643T$** on a family that includes odd strides, and exact displacement divisibility gives **$48.459803801T$** on a second stride family.

For full restoration of the high difference, the exact affine-product test below works modulo the native word, including its two exceptional top bits. A uniformly random invertible graph obeys a $4\varepsilon T-o(n)$ deficiency law on **pins and equalities of physical bit forms** in the fixed-width box certificate, even with target-dependent affine rectangles. This extends the earlier law on coordinate projections. Permutations illustrate the distinction. At a $12T$ cut, $5T$ displaced sites give $56.400874T$ with full crossed ranks. A permutation moving every site has a sharp half-bit-per-site replication cost in the integer separation model.

| Construction | Uniform-target time exponent per $T$ | Hypotheses beyond odd multipliers |
|---|---:|---|
| Adaptive omitted interval | 55.556132624 | Identity terminal minors through $11.556133T$, every $G$ |
| Adaptive high cut | 55.536983430 | Identity terminal minors through $13.095826T$, every $G$ |
| Two independent rank-$T$ repairs | 56.258639638 | $12T$ cut, every $G$ |
| Unequal cuts $12T,11T$ | 56 | Identity on $12T$, every $G$ |
| Interior omitted interval $0.6T$ | 55.9 | Identity on $11.3T$, every $G$ |
| Two short stride digits | 53 | $15.5T$ identity cut, two $20T$-bit stride digits of signed height $2T$ |
| Two $30T$ stride digits | 49.471942643 | $19.943886T$ identity cut, both signed heights $T$, including odd strides |
| Divisible displacement | 48.459803801 | Maximum identity cut, $2^{a+17T}\\mid G$ |
| Two longer stride digits | 52.435908688 | $15.875T$ identity cut, two $22T$-bit stride digits of signed height $2T$ |

The displayed upper bounds round upwards. Times are $O^*(2^E)$. Integer cut rounding changes $E$ by $O(1)$. “Signed height $h$” means magnitude $O(2^h)$. The structural construction in §2 supplies four invertible normalized quadrants, full joint rank on every cyclic half-word, and zero bottom-prefix equations through half width. Full square terminal minors have full row rank on every subset of their rows. [Rate enclosures](rates.txt)

## 1. The physical join and its accounting

Set $N=2^n, T=n/64, a=\lfloor(30n+32)/64\rfloor, b=\lfloor(27n+32)/64\rfloor$. Set $A_s(u)=u\oplus(u\gg s)$, $F=K_2 A_b K_1 A_a$, $I=K_1^{-1},J=K_2^{-1}\pmod N$. The output pair is $(x_L,x_H)=(F(u),F(u+G))$. Row operations on the observation and target normalize invertible halves to $[I_n\mid R]$. The implementation accepts the original rows.

Give the left record the low $p_L=n-g_L$ left output bits and the right record the low $p_H=n-g_H$ right output bits. In the target fiber the left-private directions keep the right prefix fixed and the right-private directions keep the left prefix fixed. Extend these spaces to a basis of the fiber and enumerate common cosets. For the dense charts here they have dimensions $g_H,g_L$ and trivial intersection. Full joint rank on the high half implies injectivity of every smaller high/high column cut. A native section can reduce the dimensions. Gaussian elimination performs the actual decomposition.

With $P_i=Jx_i\bmod 2^{p_i}$, put $C_i=A_b^{-1}(P_i)-P_i$ and $B_i(x_i)=I(Jx_i+C_i)\bmod N$. Each $B_i$ is a permutation. In $Jx_i$ coordinates, it permutes the low prefix and preserves the high digit before multiplication by $I$. The local $C_i$ is known on its own record. Thus it suffices to separate the signed retained high-word difference $D=x_{H,\rm retained}-x_{L,\rm retained}$ on each private product. When $D(v,w)=D(v,0)-D(0,0)+D(0,w)$, use these two unary summands in the two arithmetic keys. The physical test is $\|I(A_b^{-1}(Jx_H)-A_b^{-1}(Jx_L))-G\|_N\le W=2(2^{n-a}-1)$.

Write $g=\max(g_L,g_H)$ and let $h$ be the total length of a bounded number of intervals covering all omitted positions in either branch. In addition to the unit error of radius $W$, copy $s=jb<n$ has generator $I2^{(n-g-s)_+}$ and radius $2(2^{\min(g,n-s)}-1)$. An omitted interval $[d,d+l)$ adds generator $IJ2^d$ of radius $2(2^l-1)$. The full-anchor proposal exponent is

$$
 E_{\rm box}=n-a+g+\min(g,n-2b)+h+O(1).
$$

The implementation hashes adjacent cyclic bins of the reduced, scaled reciprocal lattice. For completeness, normalize a unit box generator to 1 after extracting the common power of two, and match the extracted residue exactly. For generators $1,c_1,\ldots$, the reciprocal rows are $(1,c_1,\ldots)$ and $N e_i$ for the other columns, scaled on the right by the diagonal radius matrix. Each reduced row gives a frequency and its $\ell_1$ norm bounds the phase change of every legal box point. Use the next power of two for the bin width. Discard rows whose norm reaches $N/4$. A neighbor hit bounds each wrapped row error by a dimension-only constant times the row norm, including discarded rows by the trivial circular bound. Lift by the nearest integer row multiples of $N$. The inverse basis divided by the radii carries these corrections into the modular kernel. The cofactor bound and the fixed-dimensional LLL orthogonality defect bound each corrected coefficient by a dimension-only constant times its radius. Restoring omitted coordinates enlarges the same intervals by another constant. Consequently all hits have a **full** anchor difference in a target-independent set of size $O^*(2^{E_{\rm box}})$. Every such difference occurs on exactly $N$ ambient pairs, and each ambient pair has one target. This gives the stated target mean, including false proposals. Each reporter inverts the left word and forward-checks the right word. [Original reciprocal-grid proof](../xsetseed_astra_w14_adaptiveflag/REPORT.md) · [Unequal cuts and union holes](../xsetseed_astra_w21_anchor_general/REPORT.md)

## 2. Independent terminal minors and paired sites

Here is a cyclic family with **arbitrary independently prescribed** $U=R_{\rm hi,hi}, V=(R^{-1})_{\rm hi,hi}\in\mathrm{GL}(g,2)$. In an active half of width $2g$, pick any $X,Y\in\mathrm{GL}(g,2)$ and use

$$
 R_0=\begin{pmatrix}I&B\\C&D\end{pmatrix},\quad
 B=\begin{pmatrix}I&0\\X&I\end{pmatrix},\quad
 C=\begin{pmatrix}I&Y\\0&I\end{pmatrix},\quad
 D=\begin{pmatrix}I&Y(U+V^{-1})\\0&U\end{pmatrix}.
$$

All quadrants are invertible. The upper-left block of $D+CB$ is $YX$. Its lower Schur complement is $I+U+X(YX)^{-1}Y(I+U+V^{-1})=V^{-1}$. This proves invertibility of the full matrix and the prescribed inverse minor. For every ordinary or wrapping half window the complementary minor is block triangular after reordering, thanks to the identity top-left quadrant. Its diagonal blocks are leading or trailing principal minors of $B,C$, all unit triangular. Direct-sum this cell, in matching half-index order, with a preceding Wave 22 cyclic cell of width $n/2-2g$ per half. A half window intersects each cell in its own prefix/suffix pair. At every reported asymptotic cut the residual width can be a positive fraction of $n$, so every normalized quadrant can have $\Theta(n^2)$ ones. A common dense row change makes both stored halves dense. The high-half window by itself excludes every equation supported on the two bottom half-prefixes. [Construction and rank audit](fixtures.py) · [Residual cyclic cell](../xsetseed_astra_w22_saddle_bridge/REPORT.md)

**Exact terminal width for the identity.** Let the normalized half quadrants be $A,B,C,D$ of width $w=n/2$, and let $E$ be the bottom-right half quadrant of $R^{-1}$. Schur complementation gives $E^{-1}=D+CA^{-1}B$. Thus $DE-I=(D+E^{-1})E$ is invertible. An identity cut reaching the whole half would give $DE=I$. Thus consider $g<w$ and write $r=w-g$ when both terminal $g$-square minors are identity. On a vector supported on the last $g$ coordinates, the first $r$ output coordinates of $DE-I$ have rank at most $r$. The remaining $g$ outputs are $D_{10}E_{01}v$ and also have rank at most $r$. Injectivity forces $g\le2r$, hence $g\le\lfloor n/3\rfloor$.

For equality at $n=6k$, start with a six-coordinate cell whose three-bit column encodings are
$$
 A=I_3,\quad B=(1,2,7),\quad C=(5,6,4),\quad D=(2,3,4),\quad (D+CB)^{-1}=(7,3,5).
$$
Both terminal two-square minors are identity. $B,C$ are unit triangular and $A=I_3$, giving all six local cyclic windows. Inflate each scalar to that scalar times $I_k$. In each of the six coordinate groups independently multiply rows by unit lower triangular $L_i$ and columns by unit lower triangular $S_i$. On the two terminal groups set $S_i=L_i^{-1}$. Both identity minors persist. At an arbitrary physical half-window start, each residue modulo $k$ sees three consecutive cell coordinates. In residue order its complementary minor is block lower triangular, with those invertible local three-square minors on the diagonal. The four full quadrants retain their ranks. For an explicit dense choice take all $L_i=I$, take $S_0,S_1,S_2,S_3$ equal to the lower triangle of ones, and set $S_4=S_5=I$. Each normalized quadrant then contains a full lower triangular block, including at equality. For $w=3k+2$ add one two-coordinate-per-half cell with one terminal identity site. For $w=3k+1$ replace one three-coordinate-per-half cell by two such two-coordinate cells. Interleave their half indices in the same order on both halves, putting all selected terminal sites last while preserving order inside each cell. A global half-window then restricts to a cyclic half-window in each cell. This attains the integer floor for all even $n\ge4$. At $n=64$ the two identity minors can both have **21** rows. [Extremal construction and independent inverse audit](fixtures.py)

On a balanced cut write the two private parameters as $v,w\in\mathbb F_2^g$. The variable parts of the high words are $Uv\oplus w$ and $v\oplus Vw$. A left site $j$ can share a right site $k$ when the two restricted physical forms agree on both private spaces. Their XOR $z$ is then known on that coset. Their joint contribution is
$$
 2^k z+\big((1-2z)2^k-2^j\big)x_{L,j}.
$$
For equal sites with $z=0$ it vanishes. Every displaced pair has a nonzero coefficient over the integers, even under a fixed shift or power-of-two scaling. For an active pair, pin its left-private form or its right-private form. The opposite record then owns the joint contribution. Balance the remaining dimensions. Unpaired retained sites are individual signed terms. Primitive pins are ordinary binary linear equations.

Suppose $U=P,V=P^{-1}=P^t$, with $d$ displaced sites and $f=g-d$ fixed sites. At a uniform ambient pair the fixed-site mismatches are independent fair bits. The exact exponential list charge for full restoration is
$$
 n-g+d/2+c f+O(1),\qquad c=\log_2((1+\sqrt2)/2)=0.27155330316\ldots .
$$
For a fixed coset with $m$ active edges the balanced cost is $2^{m/2+O(1)}$ times the original list length. To prove sharpness for affine rectangles, each edge carries one distinct coordinate on each private side. A surviving mixed character with a nonzero coefficient must share its restricted label with another edge. A unary singleton requires one independent pin. A mixed class of $k\ge2$ edges requires $k-1$ independent equalities on each shore. Distinct classes use disjoint coordinates. Total private codimension is at least $m$, and balanced pinning attains it up to one. The rectangle cost per covered pair is the sum of the inverse private list sizes, so an adaptive disjoint partition cannot reduce the exponential cost. The modular version loses at most $O(\log n)$ top edges by §4. On the identity alone, even nonlinear rectangles obey the integer law because the mixed difference on four points is a sum of distinct powers of two with digits in $\{-1,0,1\}$, so every active coordinate must be constant on one shore.

At fixed-cut balance the displaced fraction can approach
$$
 (2/5-c)/(1/2-c)=0.562261125309\ldots
$$
from below, taking $g\uparrow 12.5T$. A full derangement with up to $h$ common hole positions still has at least $g-h$ active edges. Its integer list exponent is at least $n-(g+h)/2$. This and the full box charge have minimum $56.5T$, achieved by omitting the entire $7.5T$ cut. For $g\le10T$ the box is at least $34T+3(g+h)/2$ since $h\le g$. For $g\ge10T$ it is $44T+g+h$. A perfect matching of transpositions is simultaneously symmetric, orthogonal and involutory and attains this obstruction.

For a proposed matching $P$, initially pin the row spaces of $U-P$ and $V-P^{-1}$ on their respective private parameters. Write their ranks $r,s$. Split the remaining active edges to balance final dimensions. The expected list exponent is at most
$$
 n-g+\max\{\max(r,s),\ (r+s+d)/2+c(g-d)\}+O(1).
$$
Indeed the larger initial codimension governs when the active pins cannot bridge the imbalance. Otherwise each new pin increases the balanced charge by half a bit. Averaging the sum of these two bounds uses the fixed-site XOR of a uniform ambient pair, even after the initial pins. This includes sparse repairs, dense low-rank repairs, unit triangular transvections, and rank-one symmetric orthogonal involutions $I+zz^t$ for even-weight $z$. With $P=I, r=s$, the strict fixed-cut rank allowance approaches $(5-12.5c)T=1.60558371045\ldots T$. The input can supply $P$ as a witness. Exact physical matchings are recognized from the private signatures.

For unequal cuts $g_L=g, g_H=g-d$ on an identity $g$-minor, the $d$ unpaired lower high sites on the left are already unary on the right. The balanced list charge is at most $\max(n-g+d,n-g+d/2+c(g-d))+O(1)$. Both full rectangular crossed minors have maximal rank. For a common omitted interval, even strictly inside the high digit, the list exponent is $n-g+c(g-h)+O(1)$, and the box adds $h$. These give the two geometries in the opening table. [Exact reporter and input options](solve.py)

## 3. Pricing the high XOR mask on actual proposal differences

On an identity-minor product, $Z=x_{L,\rm hi}\oplus x_{H,\rm hi}$ is constant. Over uniform targets and uniform fiber points its bits are iid fair. Wave 22 charged $2^{|Z|/2}$ per original record, with $|Z|$ the Hamming weight. Weighting the ambient measure by this factor makes the bits iid with probability $q=\sqrt2/(1+\sqrt2)$ of a one. Write $\gamma=1-c$. At a fixed cut the unconditioned list exponent is $n-\gamma g+O(1)$.

**Conditional arithmetic law.** Fix a full anchor difference $B_H-B_L$ and both low output prefixes at a balanced cut. Since $IJ$ is odd, $x_H-x_L$ is now fixed modulo $N$. If the prefixes are consistent, the right high word is the left high word plus a fixed offset $\delta$ modulo $2^g$, and the left high word is uniform. This remains true on an upper subdigit after fixing the lower carry. In adding $\delta$, the XOR at site $i$ is $\delta_i\oplus c_i$. If $Z_i=1$, the outgoing carry equals the fresh fair input bit. Thus $Z_{i+1}$ is fair conditional on the entire lower history after a mismatch, for **each** $\delta$. At $Z_i=0$ the next XOR bit equals $\delta_{i+1}\oplus\delta_i$.

On a public core of $k$ bits, low to high, define $L_t$ as the product of $1+t$ for transitions $11$ and $1-t$ for transitions $10$. All other transitions contribute one. For every fixed arithmetic offset, $\mathbb E L_t=1$. Consequently the fraction of proposals with $L_t\ge 2^j$ is at most $2^{-j}$ for each full difference separately. Under the iid tilted list law $Q$, the moment $\mathbb E_Q L_t^{-\lambda}$ is $\Theta(\rho_\lambda(t)^k)$, where $\rho_\lambda(t)$ is the Perron root of
$$
 \begin{pmatrix}1-q&q\\(1-q)(1-t)^{-\lambda}&q(1+t)^{-\lambda}\end{pmatrix}.
$$
Define $j=\lfloor\max(0,\log_2 L_t)\rfloor$. The reporter computes $j$ with integers. The public score table costs $O^*(2^k)$. There are $O(n)$ possible passes. It checks the selected pass on the common coset before building either list. Every physical pair enters exactly one pass.

**Original minor width.** Use $t=1/8$, fix $g$, and place the core at the top. Reserve the bottom $g-k$ positions of the high digit. Set $k=g/(1+\log_2(9/8))+O(1)$ so that the reserve always accommodates $j$. Omit its lowest $j$ positions in both branches. In this pass the full-difference envelope grows by $j$ bits and the conditional fraction is at most $2^{-j}$ for $j>0$. The target-mean proposal exponent stays $44T+g+O(\log n)$. The core and reserve are disjoint. Averaging over the reserve removes the list factor $2^{cj}$, giving
$$
 E_{\rm lists}\le n-\gamma g+k\log_2\rho_c(1/8)+O(\log n).
$$
Balancing gives $g/T=20/(1+\gamma-\log_2\rho_c(1/8)/(1+\log_2(9/8)))$. The exponent is **$55.556132623408\ldots T$**, using a slightly smaller minor than Wave 22's optimized $11.571082890T$. At strictly fixed $g=11.5T$, the upper bound also improves, from $55.622863\ldots T$ to **$55.597147766017\ldots T$**.

**Wider identity minor.** Use the rational $t=27/275$, a fixed top core $k$, and cut $g=k+j$. A cut at this width can always read the core. Here $h=0$ and the proposal exponent stays $44T+k+O(\log n)$. The remaining $g-k$ mismatch bits are independent of the core in the ambient average. Across all cuts the list bound is $2^{n-\gamma k}\mathbb E_Q 2^{-\gamma j}$ up to polynomial factors. It is at most $O^*(2^{n-\gamma k}\rho_\gamma(27/275)^k)$. Thus
$$
 k/T=\frac{20}{1+\gamma-\log_2\rho_\gamma(27/275)}
       =11.536983429117\ldots,\quad
 E/T=44+k/T=55.536983429117\ldots .
$$
The largest required minor has width $k(1+\log_2(302/275))+O(1)=13.095825222054\ldots T+O(1)$. Enumerating the common cosets of unused passes costs $O^*(2^{n-2k})$ on the full dense chart.

**Exact limit for public mask scores.** Fix $\lambda>0$ and allow any positive function $L(Z)$, even one using the whole core noncausally, subject to $\mathbb E_\delta L\le1$ for every offset. The infimum of $\mathbb E_Q L^{-\lambda}$ is $\Theta(\rho_*^k)$. Put $\alpha=1/(1+\lambda)$, $u=1-q$, and find $s>0$ with $v=qs$ and
$$
 \rho_*=u+v,\qquad s\rho_*=2^{-\lambda}(u^\alpha+v^\alpha)^{1/\alpha}.
$$
For uniqueness, divide the right side by $u+qs$. The logarithmic derivative of this expression with respect to $\log s$ is $v^\alpha/(u^\alpha+v^\alpha)-v/(u+v)<1$, whereas the left ratio $s$ has derivative one in log coordinates. The endpoint limits give a crossing. Bet $2u^\alpha/(u^\alpha+v^\alpha)$ and $2v^\alpha/(u^\alpha+v^\alpha)$ on the two successors of a mismatch. The moment transfer has right eigenvector $(1,s)$ with root $\rho_*$.

For the matching lower bound, sample an offset with independent successive bit flips of probability $v/(u+v)$ and a fair starting bit. Its XOR process $P$ has transition rows $(u,v)/(u+v)$ and $(1/2,1/2)$. Every allowed score has $\mathbb E_P L\le1$. Hölder gives $\mathbb E_Q L^{-\lambda}\ge(\sum_z Q(z)^\alpha P(z)^{1-\alpha})^{1/\alpha}$. The matrix with entries $Q_j^\alpha P_{ij}^{1-\alpha}$ has eigenvector $(1,s^\alpha)$ and Perron root $\rho_*^\alpha$. This proves the lower bound. At $\lambda=\gamma$, the best possible moment in this base-core tradeoff gives **$55.536983429004\ldots T$**. The rational implemented bet comes within $1.2\times10^{-10}T$. This exact limit prices the stated public score and Markov bound. It leaves joint record-dependent arithmetic keys open. [Integer offset audit](audit23.py) · [Rate certificate](rates23.py)

## 4. Exact separation and a random-matrix obstruction

On any supplied affine rectangle, each retained high bit has form $c_i\oplus a_i(v)\oplus b_i(w)$. Let $\sigma_i$ be $+1$ for left bits and $-1$ for right bits, and let $j_i$ denote the physical site. Group the signed characters by the ordered pair $(a,b)$ with
$$
 C_{ab}=\sum_{i:(a_i,b_i)=(a,b)}\sigma_i(-1)^{c_i}2^{j_i}.
$$
The mixed difference of $D$ at the two axes and the origin is $2\sum C_{ab} [a(v)][b(w)]$, with each bracket an ordinary zero or one. Consequently the lifted integer difference separates exactly when every mixed $C_{ab}$ is zero, by real character orthogonality. For the modular word the following criterion is exact in **both** directions. For every nonempty pair of coordinate supports $S,T'$ in the private parameters require
$$
 2^{|S|+|T'|-1}\sum_{a\supseteq S,\ b\supseteq T'} C_{ab}=0\pmod {2^n}.
$$
Expand each parity as a multilinear integer polynomial with degree-$j$ coefficient $(-2)^{j-1}$, and use integer Möbius inversion on the Boolean cube. This includes all carry cancellations and the exceptional top positions. For a concrete three-term cancellation, let $t=v_1\oplus w_1$, $(x_{L,j},x_{H,j})=(t,1-t)$ and $(x_{L,j+1},x_{H,j+1})=(1-t,0)$. The two sites together contribute exactly $-2^j$ at every vertex even though three physical bits are mixed.

The implementation tests the same condition in polynomial time per rectangle. Over $\mathbb Z/2^n$ span the vectors $([a_i(v)])_i$. On adding a private basis bit with parity vector $e$, the updated module is generated by the old module, its coordinatewise sign change $1-2e$, and $e$. A minimum-valuation pivot clears its column by row operations and leaves at most one generator per physical coordinate. Repeat on the other shore. The mixed difference vanishes iff every pair of generators has zero weighted inner product with the origin phase, with weights $\sigma_i2^{j_i+1}$. Precompute another row basis of these checks. On a valid rectangle the two actual axis evaluations supply the keys. The reporter can take arbitrary physical linear pin masks on either private space. It uses unary bit ownership on phases failing the test. In the integer case, an equivalent certificate chooses unary pins plus classes of identical mixed labels with signed coefficient sum zero. The annihilators of exactly those pins and character equalities give the maximal private spaces for that certificate. This is a recognition result on a supplied product. Finding the lowest-cost partition on an arbitrary fixed graph remains open. [Exact word-ring implementation](separation.py)

**The rank law.** Take a balanced or unequal cut and let $q_A,q_B$ count independent *formal* equations on the two private shores, treating each retained physical coordinate as a distinct formal variable on each shore. For any rectangle on which $D$ separates, the following certificate exists, up to $O(\log n)$ discarded terms. Assign every unary bit to a shore on which its form vanishes. Put terms with identical nonzero mixed labels into classes. A class of $k\ge2$ terms supplies $k-1$ independent equality equations on each shore. The pin and disjoint-class forest equations really are independent in the formal variables. Hence
$$
 q_A+q_B\ \ge\ g_L+g_H-2h-O(\log n).
$$
This counts both bits when both branches retain a site. To justify the singleton assertion modulo $2^n$, restrict each private space to $O(\log n)$ dimensions on which the at most $2n+1$ distinct characters on that shore, including zero, remain distinct. Random restriction and a pairwise collision bound give such spaces. Multiply the separability identity for $2D$ by each mixed character and sum on this small product. Then $2^{d_A+d_B} C_{ab}=0\bmod 2^{n+1}$. A singleton below $n-O(\log n)$ is impossible. At most $O(\log n)$ top occurrences are lost.

For the actual graph let $\delta_i=\min(g_i,q_i)-\operatorname{rank}(\text{physical forms of the equations})$ on shore $i$, using its private ambient dimension $g_i$. A rectangle with at least $l$ free dimensions on both shores needs $\max_i\delta_i\ge l-h-O(\log n)$. Indeed its two ranks sum to at most $g_L+g_H-2l$. If a formal count exceeds its ambient dimension, that shore alone has deficit at least $l$. Otherwise use the displayed sum bound. This proof allows new affine bases, unequal dimensions, arbitrary physical subsets, and different partitions or phases at different targets. The cyclic dense chart has no invisible lifts. For the random graph, an invisible high/high intersection of linear dimension also has probability $2^{-\Omega(n^2)}$ by the same rank tail. A sublinear intersection can change the per-pair charge by only $2^{o(n)}$.

To charge $2^{(56.5-\varepsilon)T}$ records, some covered rectangle must have at least $l=(7.5+\varepsilon)T-O(\log n)$ free dimensions on **each** shore. The number of records per covered pair in a rectangle of dimensions $u,v$ is $2^{-u}+2^{-v}$, and every target has $2^n$ pairs. The full geometric box at that time also requires $h\le(7.5-3\varepsilon)T+O(\log n)$ for $0<\varepsilon\le2.5$, using $g\ge l$ in §1 and the saturation at $10T$. Therefore some primitive physical system needs a capped deficit **at least $4\varepsilon T-O(\log n)$**. The crossed-zero-minor examples attain the constant across graphs. The examples at $g=(7.5+\varepsilon)T,\ h=(7.5-3\varepsilon)T$ use $4\varepsilon T$ single-site pins on each shore of rank zero. On Wave 22's identity graph the extra deficiencies live in equality equations even though ordinary crossed-coordinate projections have full rank.

For uniform $R\in{\rm GL}(n,2)$, uniformly over these certificates, $\delta_i=O(\sqrt{n\log n})$ with high probability. On one private shore the physical map of the formal variables has the form $[I\mid A^t]$, up to coordinate order, with $A$ a submatrix of $R$ or $R^{-1}$. The marginal law is dominated by a constant times iid binary entries, by conditioning an iid full matrix to be invertible. For a fixed $q_i$-space of formal constraints, divide off its intersection with the identity-coordinate space. The remaining generators have independent random images modulo the deterministic intersection. A rank loss of $z$ from the generic maximum has probability $O(2^{-z^2})$, by counting $z$-dimensional null subspaces on the smaller side of the rectangular map. There are only $2^{O(n\log n)}$ choices of coordinate masks, pins, and equality forests. Apply the union bound to the two marginal laws. At fixed positive $\varepsilon$ the chance of the required linear anomaly is $2^{-\Omega(n^2)}$. The same one-cut obstruction holds in the guaranteed-cyclic ensemble of §2 when $U,V$ are uniform invertibles. The latter statement samples the explicit cyclic ensemble.

This obstruction prices explicit affine-product lists and the **full fixed-width box**. The conditional proposal saving in §3 uses extra information outside that accounting. The complexity of the original random-graph problem with other arithmetic keys or data-dependent filters remains open. [Exhaustive small mixed-difference and monomial audits](audit23.py) · [Earlier coordinate deficit law](../xsetseed_astra_w21_anchor_general/REPORT.md)

## 5. Recovering displacement bits from the stride

If $2^{a+e}\mid G$ and $e\le\min(a,n-a)$, both raw digits at $0,a$ are unchanged modulo $2^e$. Hence $A_a(u+G)-A_a(u)-G$ is divisible by $2^e$. Replace the unit generator by $2^e$ with radius $\lfloor W/2^e\rfloor$. This directly saves $e$ proposal bits at the same high cut and needs no extra table of per-record tags. With $e=4T$ the balanced fixed-cut time is $(40+24/(1+\gamma))T=53.885299467971\ldots T$.

**Two separated stride digits, including odd strides.** Choose $0<d<e\le\min(a,n-a)$. Let $s,t$ be centered representatives of the low $e$ stride bits and the $e$ stride bits starting at $a$. Suppose $|s|,|t|+1=O(2^h)$ with $h<d$. Set $Q=2^d$. Enumerate exceptional raw seeds for which either the low $d$-bit raw digit exits $[0,Q)$ under the signed step $s$, or the raw digit at $a$ can exit under $t$ or $t+1$. On each lane this is a union of at most two endpoint intervals containing $O(2^h)$ values. Enumerate the other $n-d$ raw bits freely. The second lane skips seeds already covered by the first. This is an exact physical scan costing $O^*(2^{n-d+h})$. For a small supplied output section the implementation can enumerate that section and test the same exceptional predicate.

On every remaining seed the two raw additions leave positions $[d,e)$ unchanged in both lanes. Their XOR, the low $e$ bits of $A_a(u)$, therefore also agrees on $[d,e)$. Put $G_0=G-(G\bmod2^e)$. The physical displacement is in
$$
 G_0+2^e k+z \pmod N,\qquad
 |k|\le\lceil W/2^e\rceil+2,\qquad |z|\le 2^d-1 .
$$
Indeed the low-digit arithmetic difference has that representative $z$. Combine this congruence with the original circular displacement interval. Use these two generators for the regular reporter. Exclude exceptional seeds at emission, making the passes disjoint. The first-shift contribution to the box drops from $n-a$ to $n-a-e+d+O(1)$. At $g>10T$ the full cost is
$$
 \max\{n-\gamma g,\ 44T+g-e+d,\ n-d+h\}+O(\log n).
$$
With $(g,e,h,d)=(31/2,20,2,27/2)T$ the three exponents are $52.709076200T,\ 53T,\ 52.5T$. With $(127/8,22,2,109/8)T$ they are $52.435908688T,\ 51.5T,\ 52.375T$. At the wider cut $(g,e,h,d)=(20,30,1,31/2)T$, the costs are $49.431066064T,\ 49.5T,\ 49.5T$. Balancing all three yields $g/T=49/(1+2\gamma)$ and $d/T=(51-g/T)/2$, giving **$49.471942642320\ldots T$**. For bounded signed digits, the corresponding optimum is **$49.175451675836\ldots T$** at $g/T=50/(1+2\gamma)$. The raw bits above the second digit remain arbitrary, including at these two near-full digit lengths. All these cuts fit the extremal family. The divisible filter at $e=17T,\ g=\lfloor n/3\rfloor$ has box exponent $48\frac13T+O(1)$ and list exponent $(64-64\gamma/3)T$, or **$48.459803800823\ldots T$**.

Each shorter-window choice allows arbitrary intervening stride bits and arbitrary bits above the second digit. The regular filter acts on the displacement in the actual lattice join, so it works when the optimal cut hides the ordinary low first-shift tags.

The favorable stride family has density $2^{-2(e-h)+O(1)}$ in the uniform-stride model. The earlier iid literal covers read true low first-shift words. At $g>n-2b$, changing output bit $2b$ can toggle the missing low inverse-shift bit even at $J=1$. Combining those literal covers with the optimal high cut at positive iid stride density remains open. The universal all-stride bound here is $55.536983430T$ on the wider identity family. An all-stride $54T$ bound at zero crossed deficit remains open. [Prior physical carry split](../xsetseed_astra_w20_universal_stride/REPORT.md) · [Prior literal covers](../xsetseed_astra_w22_periodic_scores/REPORT.md)

## 6. Reproduction and coverage

From this directory, with Python 3.10 or newer, NumPy, and a C++20 compiler, run

~~~sh
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
python -B rates23.py | diff - rates.txt
python -B audit23.py | diff - audit.txt
python -B verify23.py | diff - verified.csv
python -B solve.py example.json --stats
~~~

The supplied example returns the complete sorted list **[10, 1084, 3292]**. The CLI takes $n,K1,K2,G$ and exactly $n$ rows containing the left mask, right mask, and target bit. Integers may use hexadecimal strings. Optional fields are listed below. The driver builds its C++ worker in a temporary directory here and accepts a prebuilt worker with **--worker**.

| Field | Meaning |
|---|---|
| **cut** | High width $g$ or two high widths $[g_L,g_H]$ |
| **adaptive** | **true** or **"cut"** enables the wider-cut policy and **"holes"** uses the fixed minor |
| **pairs** | Witness pairs $[j_L,k_H]$ in absolute physical bit positions. With this field absent the reporter recognizes exact matches and tries remaining positional matches |
| **omit** | Two integer bitmasks of omitted high positions, one per branch |
| **private_pins** | Two lists of binary forms, one list per private parameter, each specified by a pair of physical masks. This enables the exact modular axis test and its unary fallback |
| **stride_bits** | Number of exactly divisible displacement bits |
| **stride_window** | Two integers $[e,d]$ selecting the regular and exceptional stride passes |
| **section** | Left-output mask and value. Omit to solve the entire domain |

Every reduced-width oracle scans the entire raw seed domain. Each native oracle independently inverts the selected left-output words and forward-evaluates **both** mixer branches before applying the supplied observation rows. Native sections contain $2^{19}$ seeds. Sorted-list comparison retains duplicate emissions. The runs include all widths $12,\ldots,24$, native production multipliers, even, odd and zero strides, both adaptive selection branches, mixing with exact modular axis evaluations, and an engineered native target with two solutions. Extra $K_1=3$ cases exercise nontrivial reciprocal-bin pruning. Some small-word grids saturate and run a full candidate scan. Equal square quadrant claims apply at even widths. Odd-width cases extend the middle coordinate and directly check both terminal minors.

| Verification | Sorted lists | Independent oracle points |
|---|---:|---:|
| Full domains, widths 12–24 | 208 | 688,660,480 |
| Native 64-bit sections | 36 | 18,874,368 |
| **Total** | **244** | **707,534,848** |

Five lists were empty and 134 contained multiple answers. The reporters emitted 443 seed occurrences. The separate structural audit checks 109 matrices, 5,862 cyclic half windows, 436 quadrants, 2,931 bottom-prefix ranks, 218 terminal ranks and 6,768 crossed row subsets, including 19 maximum-width fixtures. It includes every pair of invertible $2\times2$ terminal minors independently. The arithmetic audits cover 699,048 offset/mask instances, 2,240 exact word-ring comparisons against brute mixed differences, 12,496 direction pairs for the sharp monomial count, and 17,891,328 physical stride/seed pairs. [Full answer-list results](verified.csv) · [Structural and arithmetic checks](audit.txt) · [Verification driver](verify23.py) · [Native worker](reporter.cpp) · [Supplied example](example.json)
