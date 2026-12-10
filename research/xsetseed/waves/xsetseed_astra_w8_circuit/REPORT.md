# Signed carry reporting and physical common-seed fibers

**The unrestricted minimum of $s^3P$ is $1/2$ at every alternating-carry length $3\le r\le12$. At $r=9$, even allowing false positives, every two-sparse factorization has $P\ge611/4608>1/8$. Exact support is impossible with two nonzeros per endpoint at every $r\ge5$, over the reals and even with signed final entries.**

**A full native physical fiber with 16,202 seeds spans all 108 available affine dimensions.** Its only XOR quadruples are trivial. The quadratic evaluation rank is 5,887, the full quadratic dimension on that hull. These three integers agree for the production multiplier and the Wave 7A tap multiplier. A growing family attains affine dimension $108m-O(1)$ at $n=64m$. A separate family needs exponentially many flats even after permitting target-normalized volume. A second full native fiber illustrates the distinction between a large hull and an expensive cover. Its dimension is 90 and its exact minimum charge is just $2+3/2^{20}$.

The exact-support carry barrier also extends to arbitrarily large real coefficients when at most three features are shared by any pair. None of these results gives a uniform time exponent below $113/128$. The proven barriers, finite optimization ranges, and outstanding cases are specified below.

## 1. Carry support and an exact two-sparse criterion

At length $r$, the alternating-stride relation consists of pairs $x,y$ with $d=x\oplus y$ odd and no consecutive zero bits. Leading zeros count. There are $F_{r+1}$ admissible masks, with $F_1=F_2=1$. Split the bipartite graph into its two opposite-parity components. Two-step walks generate every suffix translation because the all-ones mask and that mask with any one suffix bit cleared are admissible. A one-sparse dot product covering the edges therefore fills each entire component, so its minimum density is $1/2$. Two parity features attain it.

**Criterion.** Pad left supports of size less than two with private coordinates with nonzero coefficients unused on the right. For any selected left rows, give each row a pair of distinct feature names. On each identical pair partition the rows by parallel direction, treating opposite multiples as parallel. Let $S_a$ be all rows using name $a$. The possible *nonzero traces* of one right column are precisely

* the empty set or one $S_a$,
* $S_a\cup S_b$,
* $S_a\cup S_b$ with exactly one direction class on pair $\{a,b\}$ removed.

One common coordinate gives a nonzero product. With two in common, orthogonality erases exactly one projective direction or none. Conversely, choose different nonzero slopes for the classes on each pair. Any listed trace is realized by a single feature, a perpendicular, or a two-coordinate direction avoiding the finitely many perpendiculars. Right columns can be chosen independently. This is an exact real feasibility test for signed nonzero pattern. Infeasibility also excludes nonnegative outputs. Feasibility alone in this test does not certify output signs.

[carry.py](carry.py) exhausts feature names up to first occurrence and direction classes up to first occurrence within each pair. It prunes a partial assignment only if a required restricted trace is absent. At $r=5$ the six even left words $14,18,16,4,10,28$ already fail. Fix each additional high bit oppositely on the two sides to embed that obstruction at every larger width. For $r=3,4$ the signed-pattern test succeeds on one whole component. The two components can use disjoint names. The same test finds four rows can be shattered and five cannot, over every possible assignment of two-sparse real rows.

On $(J_4-I_4)^{\otimes2}$, use six base-four two-letter rows numbered $9,7,8,15,3,2$. Their 14 distinct column traces also fail. Fixing unequal letters embeds this obstruction in all higher powers. One letter itself has a nonnegative two-sparse realization, with a common unit feature and a symbol feature of opposite signs on the two sides. Tensoring gives exact nonnegative support with load $2^m$ per endpoint at $m$ letters. This misses the carry load budget.

**Nonnegative two-sparse factors admit constant-sized coefficients.** Fix an ordered pair $a<b$. Rescale each row on this pair by a positive scalar to $\epsilon(t,1)$, each column on this pair to $\eta(1,-c)$, where $\epsilon,\eta\in\{-1,1\}$ and $t,c\ne0$. Products on this pair have sign $\epsilon\eta\operatorname{sgn}(t-c)$. Within each choice of $\epsilon,\eta$, all row slopes are weakly on the prescribed side of all column slopes, by entrywise nonnegativity. Mark zero and the extrema of each of the four nonempty sign groups (two row signs and two column signs), at most nine marks. Compress each open interval of unmarked values to one level and each mark to its own level, using consecutive integers centered at the level of zero. A row slope and a column slope cannot lie in the same open interval because an extremum of one of their groups separates them. The compression preserves all cross-comparisons and the sign of every coordinate. It thus preserves every zero and every strict positivity, including overlaps of size one between different supports. Do this independently on each pair and normalize genuine singletons to unit magnitude. Absolute entries at most 18 suffice at every width and global feature count. This argument preserves the support of each endpoint. Arbitrarily large magnitudes confer no extra power in this particular nonnegative-output model.

## 2. False positives, finite optima and quotient tests

For a fixed ordered sample $x_1,\ldots,x_k$, form the frequencies of all true column traces, including the empty trace. For every possible two-sparse left configuration above, replace each observed trace by the smallest cardinality of a feasible **superset**. Sum over columns, minimizing over configurations to obtain $B$. This gives a rigorous lower bound even if one drops the final sign restriction. Translate the row sample by a uniformly random common XOR word. The frequencies of true traces are unchanged, and the expected nonzeros on these sampled rows across all columns are exactly $k2^rP$. Consequently $P\ge B/(k2^r)$. This argument charges actual output entries after cancellation.

[fill.cpp](fill.cpp) minimizes by depth-first enumeration. It computes minimal superset sizes by subset DP. Its pruning charge is the current constrained-row lower bound plus the number of true entries on the unassigned rows. For $r=9$ use $142,128,250,6,342,168,42,174,36$. At $r=10,11,12$ append 202. The listed minima are for the sample relaxation.

| $r$ | Admissible masks | $8P_{\rm true}$ | Certified $P$ lower bound at $s=2$ | Exact unrestricted $\min s^3P$ |
|---:|---:|---:|---:|---:|
|3|3|3|true density|1/2|
|4|5|2.5|true density|1/2|
|5|8|2|true density|1/2|
|6|13|1.625|true density|1/2|
|7|21|1.3125|true density|1/2|
|8|34|1.0625|true density|1/2|
|9|55|0.859375|611/4608|1/2|
|10|89|0.6953125|1159/10240|1/2|
|11|144|0.5625|1892/20480|1/2|
|12|233|0.455078125|3051/40960|1/2|

For $s\ge3$, already $s^3P\ge27(233/4096)>1$ throughout these widths. For $s=2$ the table gives $8P>1/2$ throughout, and $16P>1$ throughout. Along with the optimal one-feature-per-endpoint parity cover, this proves the last column. The half-density construction gains one mandatory boundary bit; it supplies no exponential saving at growing width. At length nine the tempting $440/512<1$ cannot be achieved even by filling some nonedges up to the $1/8$ budget. The bounds at lengths 10–12 leave room between their certified densities and $1/8$. At length 12 a three-sparse *exact* realization, should one exist, could not pass the proposed power-three threshold. We have no decision on existence of that standalone exact three-sparse representation.

For the physical $53+23$ quotient and the enumerable raw relaxation, take the first six **short** quotient keys and use long vertices as columns. Both fail the same exact two-sparse trace criterion at every measured width. Here are the numbers of distinct traces; the actual bit masks are in [quotient.txt](quotient.txt).

| $n$ | 16 | 20 | 24 | 28 |
|---|---:|---:|---:|---:|
| Physical | 63 | 64 | 64 | 64 |
| Enumerable cover | 57 | 25 | 64 | 64 |

The census uses the Wave 7C Gaussian quotient keys, shifts, asymmetric rounding and production literals. Its seed counts and distinct raw counts have identical support. These exact-support obstructions strengthen the previously computed finite optimum $1$ for $s^3P$, which allowed false positives.

## 3. Constructions and a magnitude-free bounded-overlap barrier

For a signed zero-test matrix $A$, squaring preserves support and gives a nonnegative matrix. The symmetric square actually takes at most $s(s+1)/2$ row features, using the diagonal monomials and one copy of each unordered cross-product with coefficient two on one side. In particular the possible three-feature lift from a two-feature signed zero-test is ruled out by section 1 at $r\ge5$.

We tested a different construction which uses all coefficient cancellations exactly. With parity matched, count the number $k$ of equal adjacent two-bit suffix windows. The true predicate is $k=0$. For the letter-product graph count equal letters instead. A factorization for $\binom{k}{j}$ uses one feature per $j$-subset of the $m$ tests together with the row's symbols on that subset. A column uses the corresponding symbols; exactly the subsets of matching tests contribute. For $f(k)$, the Newton coefficients $\Delta^j f(0)$ therefore give symmetric local load $\sum_{j:\Delta^j f(0)\ne0}\binom mj$ in this dictionary. Coherent overlapping windows are allowed.

[polynomials.py](polynomials.py) exhausts root sets $Z\subseteq[1,m]$, evaluates $\prod_{i\in Z}(k-i)$ and its square, keeps nonnegative outputs (up to an overall sign) and drops zero Newton coefficients. At $r=9,10,11,12$ the best **nonconstant** $s^3P$ in this sweep has $(s,2^rP)=(8,255),(9,511),(10,1023),(11,2047)$. At $m=1,2,3,4$ on the letter graph these pairs, with denominator $4^m$, are $(2,3),(3,15),(4,63),(5,255)$. The coefficient calculation uses exact integers. This is a construction-family result. For exact support, all $k=1,\ldots,m$ occur, so the Newton coefficients are all nonzero for every exact univariate weighting on this dictionary. More general endpoint dictionaries need separate bounds.

**Intersection multiplicity.** Write $I_{xy}=|\operatorname{supp}U_x\cap\operatorname{supp}V_y|$, $s=\max(s_U,s_V)$, and $Q=1_{UV^T\ne0}$. If every pair has $I\le2$, then, even for arbitrary signed real outputs,
$$
                 \gamma_2(Q)\le s+2\binom s2=s^2 .
$$
The indicator equals $I-\binom I2-Z$, where $Z$ is one exactly when a shared pair of features cancels. Count $I$ by shared feature names and $\binom I2$ by shared unordered pair names. For $Z$, tag each pair with the projective slope on the left and the perpendicular direction on the right. Equality of the two tags detects precisely a zero double overlap. These three dot-product kernels have factor row norms bounded respectively by $\sqrt s,\sqrt{\binom s2},\sqrt{\binom s2}$ on each side. Concatenation proves the bound.

**A stronger block dual.** Fix opposite endpoints on the first bit of every length-$\ell$ block, and fix all leftover bits oppositely. The resulting exact support is a tensor power of one suffix XOR matrix $H_\ell$, on $N=2^{\ell-1}$ suffix words. The compulsory one separates the blocks. Let $f$ be the suffix-mask indicator, $\lambda$ its unnormalized Walsh transform, and $h$ the unnormalized Walsh transform of $\operatorname{sgn}\lambda$, with sign zero at zero. The matrix $D_{xy}=h(x\oplus y)/N$ has operator norm one by Walsh diagonalization and pairs with $H_\ell$ to give its nuclear norm. Put $g_\ell=\sum|\lambda|/N$. The Frobenius product inequality bounds $\gamma_2$ below by the nuclear norm divided by $N$; it also bounds it below by the pairing with any operator-norm-one dual divided by $N$. Tensor these duals on successive blocks. For the indicator this gives $\gamma_2(Q)\ge g_\ell^{\lfloor r/\ell\rfloor}$. If $h$ is nonnegative on every true suffix mask then the tensor dual is nonnegative on every true entry, so **the same bound holds for every exact nonnegative weighting with entries at least one on the edges**. Off-support signs are immaterial since the weights there vanish.

| $\ell$ | $N$ | $\sum\lvert\lambda\rvert$ | Minimum $h$ on allowed masks |
|---:|---:|---:|---:|
|3|4|6|2|
|6|32|82|2|
|9|256|1142|6|
|11|1024|6576|8|
|12|2048|15976|−8|
|16|32768|539402|−82|

[spectral.py](spectral.py) verifies these signed integers by two butterfly transforms. At length 11 the positive edge signs improve the Wave 7C exact-weighting magnitude exponent from $0.1949875$ to $\log_2(6576/1024)/11=0.24390859\ldots$. At length 16 the **indicator** exponent is $\log_2(539402/32768)/16=0.25256258\ldots$. Using it in the two-overlap theorem gives $\log_2 s\ge0.12628129r-O(1)$, including for arbitrary real signed zero-test matrices.

**Three overlaps.** For nonnegative outputs with $I\le3$ one has
$$
 \gamma_2(Q)\le s+2\binom s2+(4+\sqrt3)\binom s3.
$$
Start with the same three kernels as for two overlaps. Inside each full triple their sum is $-Z_2$, where $Z_2$ counts cancelling subpairs. Correct with $Z_2$ plus the support indicator of the three-vector dot product. The three subpair equality tests each have norm at most one on that rectangle.

For the remaining indicator, each endpoint containing this triple contributes a three-vector. Their pairwise row-column products are nonnegative, since the overlap cap precludes all other shared features there. The cone of the row vectors is polyhedral. Quotient by its lineality and work in its span. All columns induce nonnegative functionals on the resulting pointed cone. Delete rows projected to zero and columns vanishing on the entire cone. These are all-zero rows and columns of the support indicator, so reinserting them costs no norm. The zero face of each remaining column is proper. A three-dimensional pointed cone has a polygonal section. A nonzero row on a ray belongs to that ray and two adjacent facets, a facet-interior row only to its facet, and an interior row to neither. Dimensions one and two only reduce the tag count. A column's one face tag therefore detects zeros using at most three row tags, giving $\gamma_2\le\sqrt3$ for the zero indicator on the retained rectangle. Its complement has norm at most $1+\sqrt3$. Balancing norms and concatenating all triple factors costs at most $\binom s3$ times the block bound. This proves the inequality.

Consequently every **exact nonnegative-output** candidate with at most three shared features per pair has $\log_2 s\ge0.0841875r-O(1)$, above the $0.06983786r$ carry budget, with no restriction on coefficient magnitude. A successful exact candidate needs some pair with at least four simultaneous features. In particular a fixed load $s=3$ is impossible at every $r\ge16$, since already $g_{16}=16.46124\ldots>3+6+4+\sqrt3$. The specific $r=12,\ s=3$ existence question does not follow from this certificate.

For polynomial-bit integers the following tradeoff covers **all** overlap caps $j_0$. Reduce entries modulo a uniformly chosen prime $p\le r^C$ with $C$ a sufficiently large fixed constant. If each dot product has polynomial bit length $L$, a nonzero product has at most $L$ prime divisors. There are at least $2L$ choices for $p$ for large $r$. Indeed, from $\binom{2m}m\ge4^m/(2m+1)$ and each prime-power contribution to the binomial being at most $2m$ (sum the floor differences for each prime power), one gets $\pi(2m)\ge(2m-\log_2(2m+1))/\log_2(2m)$. Thus the average modular nonzero indicator $D$ is zero on zeros and between $1/2$ and 1 elsewhere.

For each $p$, express that indicator as one minus the average of $e^{2\pi i a(U_x\cdot V_y)/p}$ over $a\bmod p$. Expand each character as a product of $1+(e^{2\pi i a u_fv_f/p}-1)$ over common features. The empty term cancels. For a $j$-subset tag its left residues explicitly; a right endpoint stores the product for all $p^j$ residues, with absolute value at most $2^j$. This gives
$$
 \gamma_2(D)\le\sum_{j=1}^{j_0}\binom sj(2r^{C/2})^j .
$$
Realification of complex factors preserves their norm bound for the real average. On exact support the positive-on-edges length-11 dual applies to $2D$. In particular $j_0(\log_2 s+O(\log r))\ge0.24390859r-O(1)$. This charges the number of simultaneously interacting features, without an exponential coefficient penalty. For false positives the averaged indicator is still bounded by one and its support is unchanged; the tensor-dual lower bound for exact support no longer follows. Unrestricted high-overlap, exponential-load factors at very low density remain open.

For a false-positive result that does survive, apply the Wave 7C noisy-mask dual to $Q$ itself under the three-overlap nonnegativity hypotheses. Average the opposite-parity suffix block over common suffix shifts, obtaining a kernel $f$ of mean at most $4P$, with entries in $[0,1]$ and $f=1$ on all allowed masks. Its Walsh $\ell_1$ norm is at most $\gamma_2(Q)$ by the normalized nuclear-norm bound. The true-mask distribution obtained by placing zeros at $01$ transitions of independent fair bits has Walsh moments at most $2^{-|S|/2}$ (the selected two-state transition matrix has operator norm $1/\sqrt2$). Splitting the sum for $\mathbb E f=1$ at degree $\delta(r-1)$ gives
$$
 1\le4P\,2^{(r-1)H_2(\delta)}+\gamma_2(Q)\,2^{-\delta(r-1)/2}.
$$
Thus at $P\le2^{-(0.2793514-o(1))r}$, $\delta=0.043$ forces $\log_2s\ge0.00716r-O(1)$ with three overlaps and $\ge0.01075r-O(1)$ with two. These coefficient-free false-positive bounds are weaker than the exact-support thresholds.

## 4. Counting complete physical fibers

Use word modulus $2^n$, shifts $a=\lfloor(30n+32)/64\rfloor,\ b=\lfloor(27n+32)/64\rfloor$, $q=\lfloor(n-a)/2\rfloor,\ p=n-q$. Write $A_s(x)=x\oplus(x\gg s)$ and $F(u)=K_2A_b(K_1A_a(u))$, with each multiplication truncated. The trailing production XOR-shift is absorbed by the observation matrix. Use raw prefixes of $v=A_a(u)$; multiplying either prefix by odd $K_1$ gives the equivalent middle-prefix label.

For a fixed long label $l$, visit exactly the $2^q$ words $v=l+2^p z$, invert $A_a$, and bin by the low $q$ bits of $A_a(u+G)$. Each bin consists of the actual paired outputs from the **same seed**. In particular, full 64-bit fibers at this cut can be generated in $2^{17}$ trials per chosen long label. The earlier language size $O^*(2^{49.8826n/64})$ is an upper bound on the number of labels. Its reciprocal times $2^n$ gives a lower bound on the mean fiber size at exponential precision; it is not an equality for each stride.

The complete small-width census uses the low bits of the production $K_1=\mathtt{bf58476d1ce4e5b9}$ and $G=\mathtt{9e3779b97f4a7c15}$. The two $K_2$ literals are $\mathtt{94d049bb133111eb}$ and $\mathtt{d1b54a32d192ed03}$. Below native width the latter is the truncated tap word, as in Wave 7A. The actual dilation is only defined at $n=64m$; its $m=1$ case and its growing case are both tested separately.

For a bin of $H$ points, let $c_z$ count unordered pairs with XOR $z\ne0$. Its ordered energy is
$$
 E=H^2+4\sum_{z\ne0}c_z^2=3H^2-2H+4\sum_z c_z(c_z-1).
$$
Binary elimination on differences from one point gives its affine dimension $d$. Let $h_e$ be the dimension of the evaluations on the bin of multilinear polynomials of degree at most $e$, including the constant. Thus $h_1=d+1$. Multiplying an evaluation basis by coordinate columns and adjoining the previous space gives the next one. Once $h_e=H$, it stays there. These ranks determine all polynomial relation-space dimensions by subtraction from the number of squarefree ambient monomials. The affine dimension of the degree-$e$ Veronese image is $h_e-1$.

Every attainable label at every integer width 12–24 was enumerated for both multipliers. The table gives the sum of the exact energies over bins, the maximum affine dimension over both families, and the number of bins exceeding dimension $n$. Full histograms indexed by size, dimension, individual energy, quadratic rank and first saturating degree are in [census.csv](census.csv). Columns are $n,\text{family},H,d,E,h_2,e_{\rm sat},\text{frequency}$. All small bins saturate by degree two except some 18-bit tap-word bins, which saturate at three.

| $n$ | Attained labels | Largest $d$ | $\sum E$, native | $\sum E$, tap | Bins $d>n$, native / tap |
|---:|---:|---:|---:|---:|---:|
|12|1,024|5|47,584|47,656|0 / 0|
|13|3,584|3|46,976|46,976|0 / 0|
|14|4,096|6|256,720|259,120|0 / 0|
|15|7,424|6|519,344|519,152|0 / 0|
|16|8,192|14|2,552,152|2,656,240|0 / 0|
|17|25,216|7|2,443,928|2,444,480|0 / 0|
|18|37,632|15|7,621,024|7,902,568|0 / 0|
|19|50,688|15|22,204,568|22,231,976|0 / 0|
|20|144,896|15|25,717,528|25,727,152|0 / 0|
|21|151,552|31|125,861,384|125,871,464|22,528 / 22,528|
|22|223,232|37|380,661,400|381,316,144|82,432 / 82,038|
|23|480,256|31|451,383,680|451,407,080|44,032 / 44,032|
|24|1,417,216|31|670,369,216|672,132,904|22,528 / 22,481|

**The energy inequality is vacuous at the proposed physical scale.** The Wave 7A inequality for a cover by $r$ flats of summed volume $V$ is $r^2 V\ge H^4/E$. Even at minimum energy its right side is $H^2/(3-2/H)$. Here $H\le2^q$, so $H^4/E\le H^2\le2^{2q}\le2^n$ for **every** fiber, stride and multiplier at this cut. The numerical budget $r=1,V=2^n$ always passes the energy test. Existence of the corresponding flat depends instead on whether $d\le n$. This is an all-width statement.

## 5. Exact cover charges and native algebraic ranks

For arbitrary fixed full-rank $M$ and uniform target $t$, visiting $r$ target-independent flats and enumerating their linear intersections has charge $C=r+V/2^n$, counting repeated visits. Each point has probability $2^{-n}$ of hitting the target. The exact finite optimum is a partition problem in the binary matroid of homogenized vectors $(1,x)$:
$$
  2^n C_{\min}=\min_{\mathcal B\ {\rm partition\ of}\ P}
         \sum_{B\in\mathcal B}\left(2^n+2^{\operatorname{rank}(1,B)-1}\right).
$$
Assign each covered point to one flat and shrink each nonempty flat to its assigned hull to prove equality. This characterization charges the flats themselves. Producing the cover or testing membership can cost more.

Whenever $d\le n$, the hull is optimal because every two-flat charge exceeds two. For the planted small-width bins which exceed $n$, and the 91-point native bin below, the dependency code has dimension at most one. An independent piece of size $j$ has dimension $j-1$. A piece containing the unique nonzero dependency of weight $w$ saves one dimension. For each split $j,H-j$, that dependency can be captured on either side large enough to contain all $w$ points. Minimize the two volumes over splits and compare with one hull. All reported two-flat candidates cost less than three, giving global optimality over all flat counts. For the 21-bit tap bin the dependence has weight 18, compared with weight 12 for production; the two optima differ despite identical size, energy and affine dimension.

Here the label contains the low bits of seed $\mathtt{61b984c9b31eec45}$. Entries $r,V$ give the exact minimum $r+V/2^n$. A slash separates native and tap values where they differ. Complete individual Hilbert functions and labels are in [planted.csv](planted.csv).

| $n$ | $H$ | $E$ | $d$ | Optimal $r,V$ |
|---:|---:|---:|---:|---:|
|12|5|65|4|1, 16|
|13|3|21|2|1, 4|
|14, 15|7|133|6|1, 64|
|16|15|645 / 669|14 / 13|1, 16384 / 8192|
|17, 18|8|176|7|1, 128|
|19, 20|16|736|15|1, 32768|
|21|32|3008|30|2, 49152 / 65536|
|22|32|3008|31 / 30|2, 65536|
|23|16|736|15|1, 32768|
|24|8|176|7|1, 128|

The explicit intersection verifier groups each physical bin into pieces of at most $n+1$ points, builds their binary affine hulls, solves $Mx=t$ on each hull by elimination and verifies both the inverse mixer and the assigned raw prefixes. Across all widths 12–24 it returned exactly the complete exhaustive seed list on 26 instances. One family has two regular halves and a planted target; the other has two rank-$(n-1)$ halves of joint rank $n$ and an unplanted target. These finite checks use production and tap-word multipliers respectively. Materializing all bins here visits all $2^n$ seeds before querying. It verifies intersection correctness without improving the complexity exponent. [Verifier](intersection.hpp) · [All comparisons](joins.csv)

The census, independently of these selected labels, gives exact minimum charges for **all** bins with $d\le n$. Exact partition optima have not been computed for every other bin.

At 64 bits keep the planted long raw prefix. The planted short raw key is 37462. Key 37453 is the numerically first smallest bin for that same long prefix. Both fibers below are complete. For the large bin the pair counter groups XORs by five varying bits of the first word and performs exact 128-bit comparisons within each group. For the small bin a Python integer difference histogram independently computes its energy.

| Short key | $H$ | $E$ | $d$ | $h_0,h_1,h_2,h_3$ | Cover |
|---:|---:|---:|---:|:---|:---|
|37462|16,202|787,482,008|108|1, 109, 5887, 16202|One hull costs $1+2^{44}$. General optimum $3<C_{\min}\le278.5$.|
|37453|91|24,661|90|1, 91, 91, 91|Exact $2+3/2^{20}$, using pieces of sizes 45 and 46.|

All entries hold for both multipliers. The upper limit 108 follows because $p-b=20$ low bits of the long output are fixed. On key 37462, $5887=1+108+\binom{108}{2}$, so no nonzero quadratic function on the hull vanishes on the fiber. In particular any two flats covering the fiber cover its entire hull. For a hull point outside their union one could choose a binary affine form vanishing on each flat and equal to one at that point. Their product would be the forbidden quadratic. With three or more flats $C>3$. Partitioning the 16,202 points into 268 groups of 60 and two groups of 61 gives $C\le278.5$. The exact multi-flat minimum on this large native fiber is open. The smaller fiber demonstrates how drastically that optimum can differ from its one-flat charge.

## 6. Asymptotically full available hull on an explicit growing family

**Theorem.** Let $n=64m$, with $m=8J,\ J\ge8$. There are growing odd $K_1,K_2$, a growing stride, and a physical $47m+17m$ prefix fiber with
$$
       108m-5184\ \le\ \dim\operatorname{aff}(P)\ \le\ 108m .
$$
Here $K_2$ is *exactly* the Wave 7A dilated tap word. Thus the fixed low output bits give an asymptotically sharp worst-case bound even with the common seed retained.

View a word as 64 base-$2^m$ limbs. Both XOR shifts act vertically by 30 and 27 limbs. Take $K_1=\sum_{j\in\{0,3,11,57\}}2^{jm}$. In limb $j$ take the stride to be byte $g_j$ repeated $J$ times, where the 64 bytes are specified by [periodic.py](periodic.py), seed 901. No multiplier is held fixed as an integer. The physical fiber contains the seed zero. Vary a byte column of the long raw word $v$ only in limbs 47 through 59, inclusive. Then $u=A_a^{-1}v=v\oplus(v\gg30m)$ differs from zero only in limbs 17–29 and 47–59. The latter two bands miss both raw input bands that define the low 17 limbs of $A_a(u+G)$. The state-reset condition below prevents any altered carry from crossing a limb boundary. All the resulting output points therefore belong to the same prefix pair.

**Period transducer.** Advance one byte horizontally in every limb at once. The state consists of the 64 addition carries for $u+G$, and the 64 multiplication carries for each of the four branch/multiplier instances. On each limb take the low byte of the tapped digit sum plus incoming carry, and propagate the quotient by 256. Apply the vertical XOR shifts between the corresponding stages. This is ordinary modular multiplication; the final carry of limb $j$ equals the initial carry of limb $j+1$ and the lowest entering carry is zero. A 16-bit lane per limb evaluates the exact digit sums in parallel, since even the 30-tap second multiplier has digit sums below $30\cdot256$.

For $J=8$ find initial carries satisfying that limb-boundary condition by iteration and check it directly. After four zero-input periods the internal state is fixed by one further zero-input period. Inserting any number of these periods preserves the complete initial and final states, hence gives the actual baseline computation at every $J\ge8$. The checker also compares the transducer directly with ordinary whole-word addition and multiplication on planted perturbations at three limb sizes.

Starting at the repeating state, inject a byte column in the 13 long-raw limbs, then zero columns until the state is again the repeating state. Discard trials without a timely reset. Every accepted pulse has finite XOR output difference from the zero-seed baseline. Record its consecutive output columns as a polynomial vector $b(z)=\sum_t b_t z^t$ over $\mathbb F_2$. The $44+64$ available output limbs provide 864 binary coordinates per byte. The integer certificate finds **864 independent vectors $b(1)$** from 866 reset pulses of duration at most three. The XOR of the emitted columns is exactly evaluation at one. This deterministic certificate consists of finite integer computations; randomness is used solely to specify a reproducible list of witnesses.

The 864 chosen polynomial columns are independent over $\mathbb F_2(z)$, since their evaluated determinant is nonzero. All their nonnegative shifts are therefore independent over $\mathbb F_2$ as long as the shifted responses fit in the word. A binary dependence would give polynomial coefficients in a dependence of the original columns. Starts numbered 4 through $J-3$, inclusive, all fit, giving $864(J-6)=108m-5184$ independent differences of *physical points from the same origin*. This rank argument does not require two overlapping input pulses to superpose linearly. Each basis difference is realized by its own single seed. The upper bound follows from the fixed $20m$ low bits.

The opposite behavior also occurs with fully growing constants. Set $K_1=K_2=1+2^{n-1}$, $G=2^{n-1}$. Multiplication and stride addition are binary-linear and binary-affine maps respectively. The short raw prefix is implied by the long one up to a fixed translation. Every nonempty fiber is an affine flat of dimension $n-p=q$. Quantifying over arbitrary growing constants thus requires an existential worst-case barrier, not a pointwise lower bound for every instance.

## 7. An exponential multi-flat obstruction for a true fiber

A high affine rank alone gives no exponential multi-flat lower bound. Here is a separate such bound with explicit constants. Set $m=24k$, use the two dilated tap multipliers from section 6, and in each limb repeat a 24-bit tile. In each tile the stride has random-looking but fixed 16-bit digits specified by seed 917 in [growing.py](growing.py). Every tile can independently vary 16-bit digits in limbs 47–59 of $v$, with all other raw digits zero. Addition uses at most one extra bit, the four-tap multiplier at most two more, and the 30-tap multiplier at most five more. The eight unused bits absorb all carries, including between adjacent limbs. The XOR shifts preserve tile positions. As in section 6 the two short-prefix input bands never vary. The physical fiber contains a Cartesian product $T^k$ of independent paired-output tiles.

At tile width 24, exact ordinary-word computation on 2,880 inputs certifies $\dim\operatorname{aff}T\ge2079$. Widths 16 and 32 give 1212 and 2948. The checker also verifies direct rank doubling on two 16-bit tiles. Retain a simplex $S\subseteq T$ of 2080 affinely independent points. A flat of dimension $e$ contains at most $e+1$ of them.

More generally, if $a_T(e)$ is the largest occupancy of an $e$-flat by $T$ (allowing dimension at most $e$), then the exact maximal occupancy of a dimension-at-most-$d$ flat by $T^k$ is
$$
     \max_{\sum e_i\le d}\ \prod_i a_T(e_i).
$$
Project a flat successively onto its first $i$ coordinate blocks. The conditional fibers are translates of fixed-direction spaces of dimensions $e_i$, the successive rank increments. Their sizes inside $T$ are bounded at every step. Conversely, a product of maximizing flats attains the bound. Applying this to $S^k$ and using AM–GM shows that one dimension-$d$ flat covers at most fraction $((1+d/k)/2080)^k$ of $S^k$.

* If the summed volume is at most $2^{n+6.6174m}$, each flat has $d\le(64+6.6174)24k$. It takes at least $(2080/(1+70.6174\cdot24))^k>2^{0.01227m}$ flats just to cover this subset.
* Unconditionally $C=r+V/2^n\ge2^{0.018m}$. Otherwise $d\le(64+0.018)24k$ for every flat, and the same occupancy bound requires $\log_2r/m\ge\log_2(2080/(1+64.018\cdot24))/24>0.018$, a contradiction.

These are per-fiber asymptotic lower bounds for a particular growing family. The second exponent is far smaller than $6.6174m$, and the proof concerns one label. It gives no matching aggregate lower bound over the $47m+17m$ labels. The computational cost of synthesizing a target-independent cover, sharing work between labels, and solving target-dependent nonlinear intersections are separate questions.

## Reproduction

Run in this directory with Python 3 and a C++20 compiler. The small-width files contain whole-fiber results for every label. At widths 12 and 16, an independent forward-seed implementation recomputes each entire histogram for both families. The full large native bin is measured by two independent programs for energy/dimension and algebraic evaluation rank respectively. The zero placeholders in columns 6 and 7 of the C++ native output mean that those ranks are computed by the separate native Hilbert program.

~~~bash
set -eo pipefail
export TMPDIR="$PWD"
python -B carry.py
python -B polynomials.py
python -B spectral.py
g++ -O3 -march=native -std=c++20 fill.cpp -o fill
{
  ./fill 9 142 128 250 6 342 168 42 174 36
  for n in 10 11 12; do ./fill "$n" 142 128 250 6 342 168 42 174 36 202; done
} | diff - fill.txt
g++ -O3 -march=native -std=c++20 census.cpp -o census
./census 12
{ for n in {12..24}; do ./census "$n"; done; } | diff - census.csv
{ for n in {12..24}; do ./census "$n" join; done; } | diff - joins.csv
./census 64 | diff - native64.csv
python -B fibers.py | diff - planted.csv
python -B native_hilbert.py | diff - hilbert64.txt
python -B audit.py
python -B periodic.py
python -B growing.py
g++ -O3 -march=native -std=c++20 ../xsetseed_astra_w7_signed/census.cpp -o qcounter
{
  for n in 16 20 24 28; do ./qcounter "$n" >&2; python -B quotient.py "$n"; done
} | diff - quotient.txt
rm -- seed.bin raw.bin cover.bin pre.bin short_keys.bin
~~~

Prior definitions, rounding conventions and reporter cost models are in the [Wave 7 signed report](../xsetseed_astra_w7_signed/REPORT.md), [Wave 7 affine report](../xsetseed_astra_w7_affine/REPORT.md), and [Wave 4 paired-language report](../xsetseed_astra_w4_ylang/REPORT.md).
