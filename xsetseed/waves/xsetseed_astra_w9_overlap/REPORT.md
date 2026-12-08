# Wave 9B. Sparse signed carry reporting

**Three features per endpoint cannot realize the exact alternating carry support at width 12 over the reals. The obstruction already occurs at width 11.** At width 12 an integer Walsh certificate forces a factorization norm of at least $14856/2048>7.25$, against an upper bound of 6. A second certificate gives $6150/1024>6$ at width 11.

**Four shared features still force exponential local load on exact carry support, with no coefficient bound.** The exponent proved here is $0.0240781$ per bit. A stronger bound of $0.1219542$ applies at *arbitrary* overlap if every zero dot product cancels by matching equal magnitudes. The latter bound exceeds the $0.06983786$ carry budget. Nonnegative four-dimensional dot products on a single rectangle have bounded support norm. Six common coordinates already allow that norm to grow without bound, using squared integer point-line evaluations.

**Four features cannot beat $s^3P=1/2$ at any width from 9 through 16.** At width 16 the true edges alone give $64P=1.5595703125$. Their density first passes below $1/128$ at width 22. The four-feature *exact feasibility* problem is stronger than the density comparison. At widths 15 and 16 an exact four-sparse solution would require off-edge cancellations with **exactly three** shared features, even if all four-feature cancellations are available. General four-sparse existence and its minimum output density remain open in the tested range.

## Model

The word mixer is $F(u)=K_2 A_b(K_1 A_a(u))$, with word arithmetic modulo $2^n$, $A_j(z)=z\oplus(z\gg j)$, and shifts nearest to $30n/64,27n/64$. The goal is to list every $u$ satisfying $M'_LF(u)\oplus M'_HF(u+G)=t$ for growing odd multipliers, arbitrary growing stride, arbitrary full-row-rank $M$, and uniform target for time accounting. The alternating-stride subproblem uses $G=2^a h$ with alternating low bits of $h$ starting at one. The two raw limbs are independent in the available prefix. For raw keys $x=u_0\oplus v_0, y=u_0\oplus(v_0+h)$, binary addition gives the following exact support. The discrepancy $x\oplus y$ is odd and its $r$-bit representation has no adjacent zeros, counting leading zeros. Odd first multipliers permute the keys. This is a worst-stride subproblem within the requested regime.

A reporter uses $W=UV^\top\ge0$, strictly positive on every true edge. Let $s$ bound nonzeros in every row of either factor, $I_{xy}$ count common coordinates, and $P$ denote the fraction of **all ordered pairs** with positive output. Exact support means no false positives. The opposite-parity components each have $N=2^{r-1}$ vertices on each side and suffix adjacency $Q_{xy}=1_S(x\oplus y)$, where $S$ consists of all $(r-1)$-bit strings without consecutive zeros. Each row has $D=F_{r+1}$ neighbors, so the full true density is $D/2^r$. Fixing extra high bits oppositely embeds each smaller-width relation into every larger one.

For a numerical matrix $A$, write $\gamma_2(A)=\inf_{A=LR^\top}\max_x\|L_x\|_2\max_y\|R_y\|_2$. Balanced concatenation gives subadditivity, restriction decreases the norm, and replicating rows or columns preserves the upper bound. For a square $N\times N$ block and operator-norm-one $H$,
\[
 \gamma_2(A)\ge \langle H,A\rangle/N
\]
by the Frobenius product inequality. Walsh diagonalization gives an XOR matrix with mask $f$ normalized nuclear norm $\sum_\chi |\sum_d f(d)\chi(d)|/N$. The same Walsh factorization with square roots of eigenvalue magnitudes realizes this value as $\gamma_2$. All finite norm lower bounds below use integer Walsh arithmetic.

## 1. A bounded matrix detecting positive signed sums

For a given pair, group its nonzero coordinate products by their absolute value $a>0$. Write $d_a$ for the number of positive terms minus the number of negative terms in that group. Form
\[
 K_{xy}=\sum_a d_a(d_a+1)/2.
\]
This is a nonnegative integer for *arbitrary* real coefficients and either sign of the final dot product. If $W_{xy}>0$, at least one $d_a>0$, hence $K_{xy}\ge1$. On a zero of $W$, $K=0$ precisely when every $d_a=0$. Indeed $K=0$ requires every $d_a\in\{0,-1\}$, and $\sum a d_a=0$ then forces all to vanish.

**Factorization.** Expanding the formula gives one unit for each positive single term, plus ${\rm sgn}(t_it_j)$ for each pair of terms with equal magnitudes. The single term uses feature name and endpoint sign as an equality tag. For $i<j$ tag the feature pair by $|u_i/u_j|$ on the left and $|v_j/v_i|$ on the right. The two coefficients of that tag are ${\rm sgn}(u_i u_j)$ and ${\rm sgn}(v_i v_j)$. Each endpoint writes at most $s+\binom s2$ unit-magnitude entries. In particular
\[
 \gamma_2(K)\le {s+1\choose 2},\qquad 0\le K_{xy}\le {s+1\choose 2}.
\]
The tags are a proof device and need no real-number encoding assumption.

Every zero with at most two terms disappears. At a zero with three terms, the isolated sign has magnitude equal to the sum of the other two, hence strictly larger than either. Only the like-sign pair can match. This gives $K\le3$. With four terms at a zero, three terms of one sign again give at most three equal pairs on that side and $K\le6$. With two of each sign, at most two like-sign pairs can contribute, giving $K\le4$.

**An overlap-free class excluded at the carry threshold.** Suppose every off-edge zero pairs its positive and negative terms at equal magnitudes. The matrix $K$ then has exactly the desired support, with true weights at least one. On an 11-bit block the Walsh dual constructed below has nonnegative edge entries and pairs with the indicator to give $6576/1024$ after normalization. Restrict successive 11-bit blocks by fixing their first bits oppositely. Mandatory one separators make the restricted indicator a tensor product. The tensor dual still has operator norm one, is nonnegative on all edges, and certifies
\[
 {s+1\choose 2}\ge(6576/1024)^{\lfloor r/11\rfloor},\qquad
 \log_2s\ge0.1219542\,r-O(1).
\]
This includes unrestricted numbers of equal-and-opposite cancellations, arbitrary ratios between distinct magnitudes, and any local overlap. A carry-threshold construction must use genuine additive relations between *different* absolute magnitudes on some off-edge. A radix construction whose zero digits cancel independently falls under this result when the digit classes are equal-magnitude term classes. A radix scheme using carries needs its own analysis.

## 2. The width-11 and width-12 infeasibility certificates

The columns of a component have distinct, equal-cardinality supports. Distinctness is equivalent to trivial XOR stabilizer of $S$, certified at widths 9–16 by the nonzero Walsh frequencies spanning the suffix space. A period must be orthogonal over $\mathbb F_2$ to every such frequency. In any nonnegative exact weighting, **any three different columns are linearly independent**. A dependence must have both signs. Moving one column to one side would give its support as a union of the others. Equal cardinality would make the supports identical. This also proves pairwise independence. The corresponding three rows of $V$ must consequently be independent.

Fix a left row of a candidate of load three. An off-edge on which $K>0$ must have three common coordinates. The right vector then lies entirely in the left support triple and in the two-dimensional plane perpendicular to the left vector. By independence there are at most **two** such columns in the entire component. This controls the amount of norm that can leak off support without any coefficient bound.

For $d\in\{0,1\}^{r-1}$, let $w$ be the unnormalized Walsh transform of $1_S$, $z={\rm sgn}(w)$ with zero ties initially, and $h$ the unnormalized transform of $z$. The matrix $H_{xy}=h(x\oplus y)/N$ has eigenvalues $z$ and norm one. Put
\[
 A=\sum_{d\in S}h(d),\quad E=\sum_{d\in S}(-h(d))_+,\quad
 B_1,B_2=\text{the two largest values of }(-h(d))_+\text{ outside }S.
\]
Every true weight in $K$ is in $[1,6]$. Every leaking zero contributes at most 3, with at most two per row. Consequently
\[
             6\ \ge\ \gamma_2(K)\ \ge\ (A-5E-3(B_1+B_2))/N .
\]

| Width | $N$ | $A$ | $E$ | $B_1+B_2$ | Lower numerator | Upper numerator |
|---:|---:|---:|---:|---:|---:|---:|
|11, modified ties|1,024|6,576|0|142|6,150|6,144|
|12, original ties|2,048|15,976|32|320|14,856|12,288|

The modified dual changes only 25 entries with $w=0$, to signs explicitly listed in the verifier. This preserves both the operator norm and the indicator pairing. The six-unit integer gap at width 11 suffices. The induced restriction extends infeasibility to every larger width. At width 12 the previously unresolved exact three-sparse case is therefore impossible.

The argument also requires some false positives if load three is retained. In a component call a column clean if its support there is still exact. Set the other columns of $K$ to zero, preserving the norm upper bound. The clean columns keep the three-column independence argument and each clean column earns at least $(A-5E)/N$ in the edge sum. If $b$ is the dirty fraction, then $6\ge(1-b)(A-5E)/N-3(B_1+B_2)/N$. At width 12 this gives $b\ge2568/15816$ in **each** opposite-parity component. Each dirty column contributes at least one false positive. This lower bound is for actual output entries after cancellation.

## 3. Four sparse coordinates and finite density

| $r$ | $D$ | $27P_{\rm true}$ | $64P_{\rm true}$ |
|---:|---:|---:|---:|
|9|55|2.900391|6.875000|
|10|89|2.346680|5.562500|
|11|144|1.898438|4.500000|
|12|233|1.535889|3.640625|
|13|377|1.242554|2.945313|
|14|610|1.005249|2.382813|
|15|987|0.813263|1.927734|
|16|1597|0.657944|1.559570|

These are lower bounds even for signed final weights on the true edges, with any false positives. A four-feature upper bound on minimum $P$ is $9/32$ throughout the table. Condition on opposite first bits and enforce unequal letters on two disjoint two-bit windows. The single-letter matrix factors using a common unit feature and an equal-symbol feature with opposite signs. Tensor two copies and use disjoint parity palettes. Exactly a fraction $(1/2)(3/4)^2$ survives. The full feasible interval proved by these two arguments is $D/2^r\le P_{\min,\le4}\le9/32$. A candidate of actual load three or four cannot beat $1/2$ in any listed row. The previously known unrestricted optimum through width 12 includes the one-feature parity cover and allows smaller loads.

**Where a four-sparse exact representation must cancel.** Any three-dimensional subspace contains at most four columns of any nonnegative exact weighting of the component at each listed width. Here are the details of the finite certificate.

Normalize the columns in that subspace to have coordinate sum one. They are extreme points of their convex hull, since taking a positive convex combination unions their equal-sized, distinct supports. In dimension at most three their normalized hull is a polygon, segment or point. Suppose it contains at least five vertices. For each two-bit suffix window, either its symbol is constant across these columns or each symbol occurs at most twice. Given a different symbol in a chosen column, put the tested symbol in the query row there and set every other query bit opposite the chosen column. This row is a neighbor of the chosen column and vanishes on all columns with the tested symbol. A proper zero face of the polygon is a vertex or an edge. In particular two occurrences of that symbol must be polygon neighbors. If any one bit is fixed and a contiguous bit varies, their window has only two possible symbols, accommodating at most four vertices. Thus all bits vary. Every window is nonconstant. Any polygon diagonal therefore joins columns $y,z$ whose discrepancy $d=y\oplus z$ has no adjacent zeros anywhere in the suffix.

Pick a crossing diagonal. Their positive convex combinations agree at the crossing, so the two pairs of endpoint columns have equal unions of supports. For every such nonzero diagonal difference $d$, the only periods of $S\cup(S\oplus d)$ are 0 and $d$ itself. The verifier checks this by finding $r-2$ independent nonzero Walsh frequencies, each orthogonal to $d$; characters of degree at most **two** suffice at every tested width. The other diagonal difference, itself a nonzero period of the common union, must also be $d$. The translation taking one endpoint of the first diagonal to an endpoint of the second must now be a period, hence 0 or $d$. The two diagonals would have the same endpoints. This contradiction proves the subspace bound.

In a full four-feature zero, the column vector lies in the three-dimensional subspace of its shared four coordinates perpendicular to the row. Its numerical $W$-column is in the image of that subspace under $U$, also of dimension at most three. There can therefore be at most **four** such columns per row. Let $L_3$ denote the mean number per row of off-edges with exactly three common coordinates and $K>0$. With $B=B_1$, the proxy norm gives
\[
      10\ge (A-9E)/N - (3 L_3+24) B/N .
\]
At widths 15 and 16 this forces $L_3\ge2.38414$ and $L_3\ge19.29910$, respectively (rounded down). Thus a four-sparse construction using only single/double overlaps and full four-way cancellations fails at these widths. This condition concerns the actual additive cancellations, so a large raw count of shared names alone does not satisfy it.

## 4. Four overlaps with no magnitude restriction

**A nonnegative rank-four rectangle has bounded support norm.** Consider finite row vectors $u_i\in\mathbb R^4$ and column functionals $v_j$ with all $u_i\cdot v_j\ge0$. Work in the span of the rows, take their generated polyhedral cone, and quotient by its lineality. All functionals descend. Remove zero projected rows and functionals vanishing on the entire cone, which contribute all-zero support rows or columns. A positive linear section of the remaining pointed cone is a polytope of dimension at most three. Each row is tagged by the unique minimal face containing its section point and each column by its exposed zero face. Interior rows and empty zero faces have no incidences. Among the other tags, orthogonality is face containment.

In a three-polytope the same-dimension containment blocks for vertices, edges and facets are equality matrices of norm at most one each. Vertex-edge and edge-facet incidence have norm at most $\sqrt2$ each by storing at most two endpoint names per edge, or two incident facets per edge. The vertex-facet graph is planar: place a node inside each face of the spherical embedding and draw its radial edges inside that face. Every subgraph of this simple bipartite planar graph has a vertex of degree at most three by Euler's bound. Orient incidences toward the later endpoint in minimum-degree peeling order. The two matrices of incidences going from rows and from columns each have norm at most $\sqrt3$ by listing outgoing neighbors against a singleton. Duplicate face tags cost no extra norm. Lower-dimensional sections use a subset of these cases. Adding the all-ones matrix for the complement gives the universal constant
\[
             C_4=1+3+2\sqrt2+2\sqrt3 .
\]
All-zero support rows or columns can now be reinserted. A four-dimensional **cone** has a three-dimensional section. The cyclic *four-polytope* with $v(v-3)/2$ facets gives a five-dimensional cone. Each such facet has just four vertices, so its vertex-facet matrix has norm at most 2. The facet count alone does not obstruct this method. The finite checks use moment-curve supporting polynomials, verifying signs at every remaining vertex.

**Proper triples require a separate estimate.** If $I\le4$, endpoints containing a specified triple can still share a fourth name. The triple dot on that rectangle can have either sign. Adding one sufficiently large constant coordinate makes an arbitrary finite signed three-dimensional block positive. Applying the preceding cone proof to the partial triple would give an invalid inference.

For at most $N$ endpoints per side, the nonzero indicator of an arbitrary signed three-dimensional dot product has norm $O(1+N^{1/6})$. Delete zero vectors and identify proportional vectors on each side. The zeros are point-line incidences in the real projective plane. Choose the line at infinity avoiding these finitely many points and distinct from each of the lines. For $p$ points and $l$ lines, draw edges between successive incident points on each line. The simple drawn graph has at least $I-l$ edges and at most $\binom l2$ crossing edge pairs away from vertices. For $e\ge4p$ edges, sampling vertices with probability $4p/e$ in the planar deletion inequality $e'\le3p'+\mathrm{cr}'$ gives $\mathrm{cr}\ge e^3/(64p^2)$. Multiple crossings may be counted by crossing pairs and no incident edges cross internally. Hence $I=O(p+l+(pl)^{2/3})$. Every subgraph of incidence has at most the edges of its containing induced subgraph, so its degeneracy is $O(1+N^{1/3})$. Orient by peeling as above and take the complement to obtain the norm bound. For one or two coordinates the partial zero predicate is empty or equality of projective/perpendicular tags and costs $O(1)$.

For every nonempty subset $T$ of at most four names take the rectangle of rows and columns containing $T$. On it let $H_R$ indicate nonzero partial dot on $R\subseteq T$, with $H_\varnothing=0$. Give this rectangle the kernel
\[
          \sum_{R\subseteq T}(-1)^{|T|-|R|} H_R .
\]
Summed over $T$, this is exactly $Q=1_{W\ne0}$ by Boolean-lattice inversion on each actual intersection. At $|T|=4$ the full term uses $C_4$. Every proper term uses at most the signed-three bound. For $|T|\le2$ all costs are constant. Concatenate balanced rectangle factors. Each endpoint occurs in at most $\binom sj$ rectangles of size $j$. Thus
\[
 \gamma_2(Q)\le C\left[s+\binom s2+
 (1+N^{1/6})\left(\binom s3+\binom s4\right)\right].
\]
Here $N$ counts endpoints in the restriction being tested. In the tensor of $k=\lfloor r/16\rfloor$ separated 16-bit carry blocks, $N=2^{15k}$ and $\gamma_2(Q)=(539402/32768)^k$. Therefore
\[
 \log_2s \ge
 \frac{\log_2(539402/32768)-15/6}{64}\,r-O(1)
 = 0.0240781460\ldots\,r-O(1).
\]
This magnitude-free exponential obstruction applies to the full overlap-four class. Its exponent leaves part of the symmetric reporter budget open. The positive-on-edges modular reduction for polynomial-bit integers in Wave 8 gives a stronger exponent in that coefficient model.

**An absolute constant at fixed load four.** For each $T$, color all other feature names red or blue independently. Keep a row containing $T$ when its other names are all red, and a column when its other names are all blue. The common features on the kept rectangle are exactly $T$, so its support costs at most $C_4$ for $|T|\le4$. In the average multiply a kept row by $2^{|\operatorname{supp}u|-|T|}$ and similarly for columns. A pair with exact intersection $T$ contributes its indicator in expectation. Every other pair contributes zero. In a balanced direct sum over colors, the expected squared row norm per eligible $T$ is at most $C_4\,2^{s-|T|}$, and likewise for columns. Consequently, under the overlap cap four,
\[
           \gamma_2(Q)\le C_4\sum_{j=1}^{\min(4,s)}\binom sj 2^{s-j}.
\]
This separates constant-load classes. Its exponential dependence on $s$ makes the incidence estimate preferable for growing load.

## 5. How nonnegativity separates support classes

For integer $q\ge2$ take $2q^3$ grid points $(x,y)$ with $1\le x\le q,\ 1\le y\le2q^2$ and $q^3$ lines $y=ax+b$, $1\le a\le q,\ 1\le b\le q^2$. Let $Z$ be incidence and $Q=J-Z$. The expression $ax+b-y$ gives $Q$ as the nonzero pattern of a signed three-feature dot. Its square is a nonnegative six-feature dot with factors
\[
 (x^2,xy,y^2,x,y,1),\qquad (a^2,-2a,1,2ab,-2b,b^2).
\]
The entries have $O(\log q)$ bits. This is an explicit high-overlap sum-of-squares separation on a different support from carry.

There are $q^4$ incidences. Each line contains $q$ points, each point lies on at most $q$ lines, and distinct lines meet at most once. The squared Frobenius norm of $Z^\top Z$ is at most $q^3q^2+2q^3q^2=3q^5$ by counting diagonal terms and ordered pairs of distinct lines through a point. Hölder on singular values gives $\|Z\|_*\ge \|Z\|_F^3/(\sum_i\sigma_i^4)^{1/2}$. Dividing by $\sqrt2q^3$ gives $\gamma_2(Q)\ge\sqrt{q/6}-1$. The signed three-sparse class thus realizes supports that **no nonnegative-output four-sparse factorization** realizes for large $q$, even with unrestricted names. Nonnegative six-sparse factors suffice. The five-coordinate case is not decided here. For a nonnegative rank-five block the section can be a four-polytope; vertex-facet incidence is one specific subproblem, and its face counts alone do not determine its factorization norm. [Ziegler on vertex-facet incidence complexity](https://arxiv.org/abs/math/0208073)

## 6. What sign counting and circuit lower bounds imply

**Counting.** Let both alphabets have size $n_0$ and let $p=2n_0s$ bound the coefficient slots. Delete unused features and canonically relabel the rest. At most $n_0s$ names occur on both sides. With padded ordered slots there are at most $(1+n_0s)^p$ choices of names. For fixed names the $m=n_0^2$ output entries are polynomials of degree at most two in at most $p$ real variables. The number of distinct nonzero sets is at most $\binom{2m+p}p$. For each realized support $A$ take the product of its indexed polynomials, evaluated at one witness per support. Its value at witness $B$ is nonzero precisely when $A\subseteq B$. Ordering by cardinality gives a triangular evaluation matrix with nonzero diagonal. These products are linearly independent in the space of polynomials of degree at most $2m$. This proof handles zeros directly; strict-sign Warren bounds require care at zero. [Rónyai, Babai and Ganapathy](https://people.cs.uchicago.edu/~laci/papers/zero.pdf)

Thus all realizable labeled supports together have $O(n_0s\log n_0)$ bits of entropy for $1\le s\le n_0$. Almost all dense Boolean matrices need $\Omega(n_0/\log n_0)$ local load, regardless of coefficient precision. For a random pattern of prescribed size $e$ in $m$ cells, compare instead with $\binom me$. Even allowing a superset of size $b$, each output pattern covers at most $\binom be$ underlying patterns. These statements require a count or distribution of targets. One particular explicit XOR support does not become a random member of that class. Row and column relabeling supplies at most $2\log_2(n_0!)$ bits. Density alone cannot give a growing load bound: the identity has density $1/n_0$ and load one.

For a sample of $k$ fixed rows, at most $ks$ feature names are visible. For a fixed choice of $j\le s$ column names, the column coefficient vector is in $\mathbb R^j$. Its set of zero rows is determined by a basis of the corresponding vanishing linear forms, of size at most $j$. The forms in that span give exactly those zeros. An upper bound on traces is
\[
 \sum_{j=0}^s \binom{ks}{j}\sum_{i=0}^j\binom{k}{i}.
\]
Column trace counting can reject a prescribed finite sample if the count is violated. It does not yield exponential load merely from the $2^r$ carry columns. One can decide finite real feasibility in principle by enumerating the slot patterns and testing the associated existential polynomial systems. Counting those systems is not a feasibility certificate.

**Sign rank and rigidity.** An exact nonnegative $W$ gives a strict sign matrix for edge versus nonedge by subtracting half the smallest positive entry from every entry, costing one rank. A Forster sign-rank lower bound would bound global rank and feature count first. Signed zero tests can be squared entrywise, increasing per-endpoint load to at most $\binom{s+1}2$. Identity shows why rank and local load can have different orders. The six-feature construction proves a separation of local support models, in addition to this upper-bound conversion.

For ordinary numerical rigidity $R_W(k)$ put all middle gates with more than $\tau=T/(2k)$ neighbors on both sides into a rank-$k$ part, where $T$ is the total wire count and $k\ge1$. Each other gate changes at most $a_fb_f\le\tau(a_f+b_f)$ entries, giving $R_W(k)\le T^2/(2k)$. A pattern-rigidity argument for arbitrary exact positive weights must lower-bound the minimum rigidity over all such $W$. The rigidity of a single supplied numerical matrix does not settle the optimization over weights or the allowed enlargement of support.

**Explicit numerical circuit implication.** Let $D_{xy}$ count the raw witnesses of the alternating carry mask. Then $D\ge0$, its exact support is the carry graph, and common XOR translations preserve $D$. A general depth-two linear circuit computing the numerical $D$, with signed gates and $T$ wires, is already a factorization with nonnegative output. Clip endpoint rows on both sides above $4T/2^r$, making incident outputs zero. For any fixed pair a random common XOR translation loses either endpoint with probability at most $1/2$. Sum $O(r)$ independently translated clipped products using disjoint names. A union bound gives a choice covering every true edge, zero on every nonedge, and maximum load $O(Tr/2^r)$. Coefficient domains of the factors are preserved. An all-load, all-overlap exact-support bound $s^3P\ge c$ for nonnegative outputs would thus force
\[
              T=\Omega\big((2^r)^{1+(1-\log_2\varphi)/3}/r\big)
\]
for circuits computing this specific numerical matrix. The implication needs neither signed final entries nor a lower bound for every numerical matrix. A capped-overlap, restricted-coefficient, or paired-magnitude result cannot be transferred to an unrestricted circuit by this argument. The clipping sum itself may increase intersection multiplicity.

## 7. Construction tests and reporting costs

**Crown tensor and carry.** On $(J_4-I_4)^{\otimes m}$, tensoring the common-feature/symbol-feature construction gives exact positive output at load $2^m$. The Vandermonde realization $\prod_i(x_i-y_i)^2$ gives positive output with at most $3^m$ local monomials and $O(m)$-bit coefficients for symbols $0,1,2,3$. Both were checked exhaustively through $m=3$. A dense common dictionary needs dimension at least $2^m$ for any exact weighting: restrict both sides to two letters per position and the permitted pairs form a permutation. On carry there is a direct permutation restriction of size $2^{\lfloor(r-1)/2\rfloor}$. Duplicate a bit in each disjoint suffix pair on the left and use the complemented code on the right. Fix remaining discrepancy bits to one. Only equal source messages avoid a whole forbidden pair. Dense common high overlap, even over unrestricted reals, is therefore outside the carry budget. These rank arguments leave open sparse usage of a much larger dictionary.

If positive, distinct scalar column codes are supplied to a row-specific polynomial, a $k$-monomial polynomial with distinct nonnegative integer exponents has at most $k-1$ distinct positive roots. Divide by the lowest power, differentiate and apply Rolle's theorem inductively. Vanishing on every forbidden column of a component therefore costs at least $N-D+1$ such monomials. A Cauchy sum of $k$ simple fractions with distinct poles off the code set has numerator degree at most $k-1$ after clearing denominators, giving the same obstruction for a nonzero row. Each summand of a sum of real squares must itself vanish on all nonedges. Summands can distribute the edges among themselves, so a lower bound for a single exact summand does not cover every such dictionary. Encoding a vector into one integer and reading a digit or residue of its product introduces a nonlinear operation. Small moduli can erase positive subtree counts, while a product of moduli larger than the subtree bound preserves exact zero testing. Neither observation supplies a sparse real bilinear expansion. Section 1 covers exact digitwise cancellations when opposite equal magnitudes pair, even with arbitrarily large coefficients.

**The $53+23$ quotient.** For a nonnegative matrix supported on density $P$ and containing a coupling of uniform marginals, global rank is at least $1/P$. Here is a proof for rectangular alphabet sizes $B,C$. Diagonally scale $W$ to approach marginal sums $1/B,1/C$. For existence, the convex function $\sum W_{ij}\exp(u_i+v_j)-\sum u_i/B-\sum v_j/C$ is bounded below by distributing the linear term over the supported coupling. Minimize after adding $\epsilon\|(u,v)\|^2$. The minimizer has norm $O(1/\sqrt\epsilon)$, hence the original gradient tends to zero. The scaled matrix has operator norm at most the geometric mean of the largest row and column sums and squared Frobenius norm at least its squared mass divided by $PBC$. Their limiting ratio proves the claim. Physical seed pairs supply the coupling since the two quotient keys are uniform marginally, also for their enumerable cover. At the fixed asymptotic $53+23$ projection with the proved cover density at most $2^{-(5.1174-o(1))n/64}$, even a dense dictionary of that inverse density exceeds the target $2^{0.819n/64}$. The optimized nearby projection has its own parameters. At widths 16, 20, 24 and 28 the measured physical densities exceed $1/8$, and connectivity forces density one at load one. The all-ones matrix already attains the unrestricted finite $s^3P$ optimum of one. High-overlap polynomial or Cauchy encoding cannot improve those finite optima. No asymptotic rigidity or four-sparse infeasibility for the physical quotient follows from the alternating-stride certificates. [Quotient construction and joint density](../xsetseed_astra_w4_ylang/REPORT.md) · [Finite counts and connectivity](../xsetseed_astra_w7_signed/REPORT.md)

**Higher depth and active cells.** In a layered linear circuit choose a cut. Summing path products on either side produces a depth-two factorization, even with cancellations. If each inserted short key can reach $L$ cut coordinates and each requested long key needs $R$, the effective supports are at most $L,R$. Storing cut values at a cell-tree node and reading those needed by a query gives the same $O^*(H(L+R)+JR)$ accounting as the two-factor reporter, plus construction. Here $H$ bounds side incidences and $J$ counts accepted completions. Only the effective nonzero coordinates are necessary; enumerating paths can add work. This conclusion applies to the chosen implementation. An adaptive algorithm need not materialize a common cut.

For an explicit alternative on the alternating XOR graph, a node holding $m$ active short keys can evaluate its count vector either directly for $q$ requested long keys or by two fast Walsh transforms on the whole suffix alphabet with a precomputed diagonal multiplier. Choose the cheaper, processing nodes level by level so requests are known and only positive parents descend. The arithmetic charge per requested node is $O^*(m+q+\min(mq,N))$; repeated keys retain multiplicities. At a singleton a full transform produces $D$ nonzero outputs even when only one key was queried. In a balanced node with $m=q<\sqrt N$, the dense transform provides no improvement over testing the requested pairs. Dense nodes can amortize the full transform. For general growing strides the low predicate need not even be an XOR convolution. The joint distribution of node occupancies and requests would be needed for a uniform exponent. Neither global wire count nor shallow depth supplies this bound.

In the symmetric low-prefix accounting the available density exponent is $d=2-\log_2\lambda$, where $\lambda$ is the largest real root of $X^4-3X^3-2X-4$. Improvement requires $4h<d$, including the per-output query charge. The best established uniform-target time in the stated mixer regime remains $O^*(2^{113n/128})$.

## Reproduction

Run inside this directory with Python 3. The checks use the standard library, exact integers and fractions. The polygon computation checks every candidate diagonal mask at each width.

~~~bash
python -B certificates.py | diff - certificates.txt
python -B periods.py | diff - periods.txt
~~~

[Finite certificate checker](certificates.py) · [Integer outputs](certificates.txt) · [Diagonal stabilizer checker](periods.py) · [Stabilizer outputs](periods.txt) · [Wave 8 carry baseline](../xsetseed_astra_w8_circuit/REPORT.md)
