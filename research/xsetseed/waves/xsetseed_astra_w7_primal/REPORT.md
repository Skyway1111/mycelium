# Wave 7 Track 2 · Primal witnesses and translated XOR permutations

**The unrestricted fixed-leaf problem contains Orthogonal Vectors.** A pair of masks on \(d\) coordinates maps to two translated XOR permutations on \(d+1\) bits. Their graphs intersect exactly when the masks are disjoint. Even at \(r=\log_2 N+2\), a distinct-label example with zero answers forces the literal prefix trie to process \(\Theta(N^{\log_2 3})\) label occurrences at one depth.

**The lattice dichotomy has a genuine intermediate regime.** On the growing Wave 5A denominator family, at \(k=a/4+\Delta\) in the two-full-window range, two scaled primal minima are \(2^{-\Delta+o(n)}\). The image contracts by \(2^{2\Delta+o(n)}\), while the coarse grid needs more than \(2^{3\Delta}\) contraction. Explicitly expanding all aliases on each anchor costs \(2^{2\Delta+o(n)}\) replicas, while even a linear reporter has a budget below \(2^\Delta\). The short-rational companion also misses this family. These are barriers for the specified strategies. A width-restricted or chart-specific reporter that shares work across aliases remains open. The established uniform exponent for arbitrary growing odd multipliers is \(113/128\).

## Problem and work units

Word arithmetic is modulo \(2^n\). Put \(A_j(z)=z\oplus(z\gg j)\), \(F=K_2 A_b K_1 A_a\), with odd multipliers acting by modular multiplication. The shifts are \(a=\lfloor(30n+32)/64\rfloor,\ b=\lfloor(27n+32)/64\rfloor\). We seek every \(u\) satisfying \(M'_L F(u)\oplus M'_H F(u+G)=t\) for arbitrary \(G\), full-row-rank \(M\), and uniform \(t\). Runtime exponents concern this target average unless stated otherwise. \(O^*\) suppresses polynomial factors.

Eliminating the observation rows gives an affine \(n\)-space in the \(2n\) output bits. Each low \(n-k\) bit projection has a kernel of dimension at least \(k\). Choose \(k\) directions in each kernel. If the two chosen spaces overlap in dimension \(c\), quotient the intersection. There are \(2^{n-2k+c}\) blocks with two lists of \(2^{k-c}\) entries and \(2^c\) common completions per pair. Building both lists costs \(O^*(2^{n-k})\). Averaging a uniform graph point over uniform \(t\) gives independent uniform output words because the affine fibers partition the product space. This includes singular half-matrices. [Wave 3 lattice and chart theorem](../xsetseed_astra_w3_lll/REPORT.md)

Let \(m=2^{n-k}\), \(I=K_1^{-1}\), \(W=2(2^{n-a}-1)\), \(s_j=\max(0,n-k-jb)\), \(h_j=n-jb-s_j\), \(d_j=2^{h_j}-1\), \(c_j=I2^{s_j}\bmod m\). Consider \(1\le k<b\) with disjoint windows. Write \(Y=A_b^{-1}(K_2^{-1}x)\). Given the low \(n-k\) bits of \(K_2^{-1}x\), choosing its top digit \(T\) gives the two lower digits of \(Y\) as \(T\oplus\alpha_j\) for full windows. A clipped window keeps the corresponding high \(h_j\) bits. Clearing the two lower windows and top digit gives a unary word \(C\). Set \(A_H=IC_H-G,\ A_L=IC_L\). The noise bound follows from \(|A_a(u)-u|\le2^{n-a}-1\).

## Exact volume, multiplicity and alias accounting

Define \(\phi(v)=v_0+c_1v_1+c_2v_2\bmod m\), \(S=\operatorname{diag}(W,d_1,d_2)\), \(\Lambda=\ker\phi\), and \(U=[-1,1]^3\). Let \(\lambda_j\) be the successive sup-norm minima of \(S^{-1}\Lambda\), in increasing order. For positive integral weights, including clipped windows,
\[
 H=\prod_{j=1}^3\max(1,\lambda_j^{-1}),\qquad
 |\phi(SU\cap\mathbb Z^3)|=\Theta(Wd_1d_2/H).
\]
The constants are absolute and any fixed constant enlargement has the same order. This is an image-cardinality statement. Its upper bound transfers to graph-point probabilities by one additional enlargement.

Choose independent scaled lattice vectors attaining the successive minima. Every represented point in \(SU\) has \(\Omega(H)\) representatives in \(2SU\) by adding integral multiples of magnitude up to \(\lfloor1/(3\lambda_j)\rfloor\) in direction \(j\). Conversely a reduced basis gives \(O(H)\) representatives per fiber in \(SU\). In detail, the scaled dual LLL basis has bounded orthogonality defect in dimension three. Its inverse columns form a primal basis with bounded defect by the cofactor formula. For such a basis each inverse row norm is within absolute factors of the reciprocal length of its column. The sorted column lengths agree up to constants with the successive minima. The shortest \(j\) columns give one inequality. Among any \(j\) independent vectors one has a nonzero integral coefficient on a column at least as long as the \(j\)-th, giving the other. Applying the inverse rows to the box bounds the number of integer coefficient choices by \(O(H)\), uniformly over translates. Euclidean and sup norms differ by fixed factors in this dimension.

The dual grid probes a constant enlargement of this box by the Wave 3 lifting lemma. A returned cleared pair implies that the actual, uniform full difference modulo \(m\) belongs to a further enlargement after restoring its digits. Thus the coarse work is
\[
 O^*\left(2^{n-k}+2^n\min(1,Wd_1d_2/(mH))\right).
\]
For full windows and \(k=L+\Delta,\ L=a/4+O(1)\), the output term is at most \(O^*(2^{n-L+3\Delta}/H)\). A sufficient one-minimum condition is \(\ell=\lambda_1<2^{-3\Delta}\), with linear slack in the exponent and \(\Delta=\Omega(n)\) for a strict improvement of the asymptotic rate. The sharper condition uses \(\log_2 H>3\Delta\) with the same slack. For clipped windows replace \(3\Delta\) by \(k+h_1+h_2-a+L\).

The difference of two fundamental-parallelepiped remainders has coefficients in \((-1,1)\). Translating it into the box uses one of \(O(H)\) coefficient offsets by the inverse-row bound. Thus \(\ell=\Omega(1)\) gives \(O(1)\) offsets even when other directions are long. Conversely the zero difference already admits \(\Omega(H)\) offsets, using independent vectors with sufficiently small integer coefficients. For explicit replication on the entire list, the input cost of \(H\) offsets is of order \(2^{n-k}H\), even before a superlinear join. Its budget at this cut is \(H<2^\Delta\). A method sharing computation among occupied cells or offsets has a different cost.

For full windows let \(B=2^b\). Each noise coordinate is divisible by \(m/B^2\). Writing it as \((m/B^2)v\) leaves the congruence \(v+I(Bu_1+u_2)=0\bmod B^2\), independent of \(k\). At fixed \(n,I\), increasing the cut by one divides all scaled lengths by two, up to the exact \(2^k-1\) digit correction.

## Two short directions on the Wave 5A family

Choose the same family for all cuts at one width. Wave 5A takes \(L=\lfloor a/4\rfloor\), a prime \(Q=2^{2L-o(n)}\), and \(1\le r_1,r_2\le\sqrt Q\) with \(r_1\) odd. For any desired subexponential wrapped-palette budget it supplies an odd \(I\) satisfying
\[
 QI\equiv Br_2+r_1\pmod{B^2},\qquad
 I/B=p_1/Q+\epsilon_1,\quad I/B^2=p_2/Q+\epsilon_2\pmod1.
\]
Here \(\epsilon_1=r_1/(BQ)\), \(\epsilon_2=(Br_2+r_1)/(B^2Q)\), and \(\eta=m2^k(\epsilon_1+\epsilon_2)/W=2^{-\Omega(n)}\). The line through \((p_1+p_2,p_1-p_2)\) in \(\mathbb F_Q^2\) contains no nonzero point whose two normalized coordinates both have sparse leading \(L\)-bit prefixes. In particular it avoids pairs of constant prefixes. [Wave 5A, sections 1–5](../xsetseed_astra_w5_omegak/REPORT.md)

Let \(D=\{(u,v):p_1u+p_2v=0\bmod Q\}\). Its index in \(\mathbb Z^2\) is \(Q\). If \(t\) is its shortest nonzero sup norm, pigeonholing a square gives \(t=O(\sqrt Q)\). Also \(t\ge Q/2^{L+1}\) up to endpoint rounding. A smaller kernel vector would give the point \((u-v,-u-v)\) on the good line, since \((p_1+p_2)(u+v)+(p_1-p_2)(u-v)=0\). Both signed coordinates would have magnitude below \(Q/2^L\), hence constant leading prefixes. The point is nonzero since \(Q\) is odd and the vector is small. A shortest Euclidean vector is primitive in \(D\) and extends to a basis. Reducing its companion along it gives length \(O(t+Q/t)\) by the determinant-area identity. Both independent digit lengths are therefore \(2^{L+o(n)}\).

For \(L\le k\le n-2b\), \(QW/m=2^{k-2L+o(n)}=2^{-\Omega(n)}\). A unit-box lattice vector must have digit part in \(D\). A nonintegral rational phase has distance at least \(1/Q\) while noise and approximation errors together contribute at most \((1+\eta)W/m\). Conversely each vector in \(D\) lifts by cancelling its approximation error in the noise coordinate. Its lift is integral since the actual phase has denominator dividing \(m\). The scaled noise is at most \(\eta\|(u,v)\|_\infty/2^k\). The zero-digit nonzero noise period has length \(m/W\). The same test in concentric boxes gives
\[
 \lambda_1,\lambda_2=2^{L-k+o(n)},\qquad
 \lambda_3\ge m/((1+\eta)QW).
\]
For the last inequality, every vector of smaller norm must be the unique small-noise lift in the same rank-two plane. At positive linear \(\Delta=k-L\) this proves \(H=2^{2\Delta+o(n)}\). At \(k=L\) the exponential rate of \(\ell\) is zero. The numerical shortest length there depends on the particular good line.

Two consequences survive choosing the cut after inspecting the multiplier.

* The standard grid includes all pairs passing the corresponding wrapped axes. Wave 5A gives target-mean passing fraction \(\Omega(\min(1,QW/m))\) on this family for every stride and odd second multiplier in the covered range. The coarse branch therefore pays at least \(2^{n-L-o(n)}\) for \(k\ge L\). Smaller cuts already pay \(2^{n-k}\) in input.
* Write \(h=\min(k,n-2b)\). With clipping, the second rational digit coefficient becomes \(2^{k-h}p_2/Q\). Pigeonhole a rectangle of \(\Theta(2^{k+h})\) unsigned digit pairs by \(p_1u+2^{k-h}p_2v\bmod Q\), then subtract one member of its largest class. At least \(\Omega(2^{k+h}/Q)\) different translations have zero rational phase. Their noise fits in \(W\) by the same \(\eta\) bound. Replicating each anchor for all of them costs at least order \(2^{n+h}/Q\), reaching the old exponent for every \(k\ge L\), including clipped cuts. Selecting one representative of the quotient can change compatibility. For example, with both lower masks zero the signed differences must satisfy \(x_1=x_2\). A nonzero small vector of \(D\) cannot be diagonal since \(p_1+p_2\ne0\bmod Q\) by the good-line condition. The zero representative passes this digit test and the translated representative fails. An implicit search of the fiber remains possible.

## Unary recovery, including the top carry

Use the unscaled dual matrix \(D_0\) with rows \((q,e_1,e_2)/m\), where \(e_j=q c_j\bmod m\) are lifts from the reduced basis. Then \(P=D_0^{-1}\) is an integral primal basis. For a unary cleared full anchor \(A\), put
\[
 v=(A\bmod m,0,0)^T,\qquad p(A)=v-P\lfloor D_0v\rfloor.
\]
This is an integral representative with \(\phi(p(A))=A\bmod m\). For an integer offset \(j\), each box witness is \(x=p(A_H)-p(A_L)+Pj\). Use \(x_i=\mathrm{digit}_{L,i}-\mathrm{digit}_{H,i}\) for \(i=1,2\), with signed noise \(x_0\). Define the unary quotient
\[
 q(A)=\frac{K_1(p_0(A)-A)+2^{s_1}p_1(A)+2^{s_2}p_2(A)}m \pmod{2^k}.
\]
The numerator is divisible by \(m\). The expression with \(p=Pj,A=0\) gives \(q_j\). Restoring both signed lower differences in the full congruence gives \(T_H-T_L=q(A_H)-q(A_L)+q_j\bmod 2^k\). Keeping \(A\) at full precision in this quotient is essential.

Absorb the unary first-digit labels into each graph's argument and the second-digit labels into its value. Modular two-window compatibility is exactly agreement at some \(z\bmod2^r\) between two maps \(z\mapsto B+((z+A)\oplus\gamma)\). A prefix test may overaccept signed bounds or the top difference. The prototype imposes all three differences with a low-first borrow automaton. At each position it propagates the reachable subset of eight borrow triples using the four choices of the two top bits. Emitted bits must agree with the desired differences, the two terminal lower borrows must equal the prescribed signs, and the top borrow is free. With clipping, the second lower lane starts at top-bit position \(k-h_2\) with zero borrow. This handles wrap and multiple noise representatives. [Primal prototype](audit.cpp)

## What the join can encode

Let \(M_0=2^{d+1}\) and \(0\le x,y<2^d\). Use triples \((0,x,x)\) on the left and \((0,-y,y)\) on the right. Their ordinary integer values satisfy
\[
 f_x(z)=z+2(x\mathbin{\&}\neg z),\qquad
 g_y(z)=z-2(y\mathbin{\&}z).
\]
The difference lies in \([0,M_0-2]\) since the two masked summands use disjoint bits of \(z\). It vanishes modulo \(M_0\) iff \(z\) contains every bit of \(x\) and excludes every bit of \(y\). There are exactly \(M_0/2^{\mathrm{popcount}(x\lor y)}\) fixed leaves when \(x\mathbin{\&}y=0\), and zero otherwise. The embedding also works with signed digit comparisons. Set the first digit difference to zero, the two masks to \(x,y\), and require the signed second-digit difference \(-x-y\) in high-minus-low orientation. A duplicate first lane gives a redundant third constraint in the abstract unary-label model.

Consequently an unrestricted \(O^*(N^{1+\delta}+Z)\) worst-case pair reporter with \(\delta<1\) contradicts the low-dimensional bichromatic OV hypothesis for sufficiently large constant \(d/\log_2 N\). Here \(Z\) counts pairs. A total-time guarantee suffices for decision without delay guarantees. Run for the zero-output bound, answer yes on any report or timeout, and no on certified empty completion. Expected time gives the analogous randomized implication using a constant-factor timeout and Markov's inequality on empty instances. The disjointness submatrix is a tensor power of the nonsingular matrix with rows \((1,1),(1,0)\), so its real rank is \(2^d\) and deterministic two-party communication costs at least \(d\) bits by the monochromatic rectangle rank bound. [Orthogonal Vectors conjecture](https://arxiv.org/abs/1709.05294)

Whole tiles may have \(N=2^k,\ r\le k\), while an occupied cell can have far fewer labels. The reduction supplies no construction realizing arbitrary OV lists with their input distribution inside actual affine mixer blocks. In fact the embedded disjointness subfamily has an \(O^*(N+2^d+Z)\) reporter. Build a binary trie of right masks. At each prefix precompute feasible subsets of the remaining suffix by a Boolean subset zeta transform. Each depth needs at most \(2^d\) entries. A query restricts common-one bits to zero and descends only if a suffix table certifies a compatible descendant. Visiting nodes, including failed child probes, costs \(O(d(1+Z_x))\). This resolves the gadget when \(d\le\log_2 N\). For arbitrary triples at very short width, grouping equal types gives an elementary \(O^*(N+2^{6r}+Z)\) reporter after precomputing the relation by mask pair, input translation difference and \(z\) in \(O^*(2^{4r})\).

**Radix and midpoint costs at tile-scale width.** Set \(N=2^{r-2}\) and use all masks \(x,y\in[N,2N)\) in the gadget. Every pair conflicts on the high mask bit. Modulo \(2^{r-1}\) that bit disappears from the displacement. At each common prefix point \((z,z)\) whose lower \(r-2\) bits have weight \(s\), there are \(2^s\) left labels and \(2^{r-2-s}\) right labels. There are two choices of the remaining input-prefix bit. Summing gives exactly \(4\cdot 3^{r-2}\) resident labels in common penultimate nodes and zero answers. A trie materializing those lists exceeds both proposed exponents. A midpoint split processing each anchor at every low input of length \(\lfloor r/2\rfloor\) already spends \(\Omega(N2^{\lfloor r/2\rfloor})\). Conditioning on that input gives correct upper subproblems by passing both addition carries into the upper translations. Both algorithms passed literal graph comparisons. A compressed trie or algebraic procedure can share work absent from these counts. [Reporter implementations](reporters.py) · [Finite counts](reporters.jsonl)

**Which input exponent suffices.** With a constant number of offsets and an exact reporter per block the input contribution is at most \(O^*(2^{n-(1-\delta)k})\). The reduced witness bound contributes \(O^*(2^{n+(3-\sigma_2)k-a})\), with \(\sigma_2=-\log_2(959/2048)/6=0.182435\ldots\). Balancing gives \(0.877212\ldots n\) at \(\delta=0\), but beating \(113/128\) using only the reduced count requires \(\delta<\sigma_2/3=0.06081\ldots\). The larger budget uses the full-word predicate. Its bound is \(O^*(2^{n+2k-a-\sigma_3 h})\) with \(\sigma_3=-\log_2(29615/32768)/6=0.0243266\ldots\). The full cut \(k=a/3+O(1)\) permits \(\delta<1/4\). Optimized clipping permits \(\delta<(a+4\sigma_3(n-2b))/(3a+4\sigma_3(n-2b))=0.3405\ldots\). A prefix reporter needs a separate output bound on its own prefixes. [Wave 4 witness bounds](../xsetseed_astra_w4_setjoin/REPORT.md)

## Exact graph density, Fourier rank and rectangle costs

Use independently uniform triples on each side, including duplicate functions with their natural multiplicity. The adjacency depends on the two masks and the difference of the two translations in each coordinate. For \(m_r=2^r\), fix masks \(g,e\) and the input translation difference \(a\). The allowed output translation differences are exactly \(\{(z\oplus g)-(((z+a)\bmod m_r)\oplus e):0\le z<m_r\}\bmod m_r\). Handling the top mask bit as an output translation halves the number of mask representatives on each side.

| \(r\) | True ordered pairs of triples | Density | Real rank | Maximal correlation |
|---:|---:|---:|---:|---:|
| 2 | 1,536 | \(3/8\) | 8 | 1 |
| 3 | 75,776 | \(37/128\) | 48 | 1 |
| 4 | 3,784,704 | \(231/1024\) | 352 | 1 |
| 5 | 190,054,400 | \(725/4096\) | 2,752 | 1 |
| 6 | 9,566,158,848 | \(9123/65536\) | 21,888 | 1 |

There is an exact all-depth density recurrence. If \(\rho_r\) is the density, put \(C_r=16^r\rho_r\). Then \(C_1=8,\ C_2=96\) and \(C_{r+2}=18C_{r+1}-68C_r\) for \(r\ge1\). Consequently the exponential decay factor is \((9+\sqrt{13})/16\) per bit. To prove it, use the two-lane borrow subset automaton with all nonempty terminal subsets assigned weight one. For each state, each pair of mask bits and each emitted pair of difference bits determines one successor subset. Keep nonempty successors, with multiplicity. The resulting integer matrix \(T\) counts successful choices out of 16 per bit. There are fourteen reachable nonempty states and \(T^3{\bf1}=18T^2{\bf1}-68T{\bf1}\) entrywise. The certificate constructs these fourteen rows from the four choices of the two input bits, checks every integer identity, and compares with the independent word enumeration above. This density is for uniform abstract triples. Cleared mixer labels conditional on a lattice cell need a different distributional argument. [Recurrence certificate](density.py) · [Borrow transitions](../xsetseed_astra_w3_lll/coupling.py)

For the rank, Fourier transform the two cyclic translations. Each frequency yields a matrix of dimension \(h=m_r/2\) on mask representatives. Ranks sum over frequencies; duplicating rows and columns by reinstating top mask bits leaves the rank unchanged. The integer verifier computes these ranks over primes \(p>2^{28}\), \(p=1\bmod64\), with all \(m_r\)-th roots in the field. To certify characteristic-zero upper bounds, any size-\(j\) minor is an algebraic integer in \(\mathbb Z[\zeta_{m_r}]\). Under every complex embedding its magnitude is at most \((m_r^2\sqrt h)^j\) by Hadamard's inequality. The coefficients in the power basis modulo \(X^h+1\) obey the same bound, by normalized Fourier inversion over the odd embeddings. The program checks the same modular rank at every prime and throughout each Galois orbit of frequencies. Every oversized minor thus vanishes at every primitive root modulo each prime, so each coefficient is divisible by their product. The product exceeds twice the coefficient bound, forcing all those minors to vanish over \(\mathbb C\). A nonzero modular minor certifies the reverse inequality. This exact rank concerns linear representations of the adjacency matrix. It gives no time lower bound for sparse or sign-based reporters. [Fourier verifier](spectrum.cpp) · [Integer results](spectrum.jsonl)

Every edge preserves the parity of \(A+B+\gamma\), so any true-edge coupling with uniform marginals has maximal correlation one. The uniform-edge law has the same nonconstant shared parity. There are exactly two components. Each function meets some translation \(z\mapsto z+d\), and mask \(1\) gives a function meeting both translations \(d,d+2\) for a suitable output translation. Hence any common unreplicated equality tag is constant on each parity component. Its optimum independent passing fraction is \(1/2\), achieved by parity.

### Exact fractional cover optima through six bits

For **each** \(r=2,3,4,5,6\), the exact optimum of both \(L_R^3P_s\) and \(L_R^3P_u\) is **\(1/2\)**. Here \(L_R\) is the larger mean side load, \(P_s=\sum_R w_R x_Ry_R\) counts tag hits with multiplicity, and \(P_u\) is the independent measure of their deduplicated union. Each true edge must receive weight at least one. Rectangles may include false positives. The two parity rectangles attain both values.

The lower bounds use a balanced coupling within each parity component. In the reduced-mask alphabet \(h=2^{r-1}\), write \(T_{ge}\) for the number of allowed translation-difference pairs for masks \(g,e\). Solve
\[
 (\operatorname{diag}(T{\bf1})+T)u={\bf1}.
\]
From a vertex with mask \(g\), give every compatible vertex of mask \(e\) transition probability \(u_g+u_e\). At the five widths these rational weights are positive. The equations normalize every row, symmetry normalizes columns, and all edges preserve parity. Within a parity component let \(\nu\) be the uniform product law and \(\mu\) the stationary edge law. Directly \(\mu\le K\nu\) with \(K=h\,2^{2r}\max_g u_g\). The five values of \(K\) are below 1.334, 1.815, 2.489, 3.419 and 4.696 respectively. The maximal correlation **within** each component is at most \(0.376\) for this coupling.

The correlation certificate Fourier-transforms both cyclic translations, multiplies each mask-pair block entry by its rational weight, and removes the constant and parity projections. The largest remaining absolute eigenvalue bounds the conditional correlation. The two parity components are isomorphic under a common unit output translation. The code encloses each sine and cosine by exact dyadic half-angle square-root bounds. It rounds the weights and entries to fixed-point integers. At root, weight and entry scales \(R,V,E\), the row and column error bound is \(4/R+2h\,2^{2r}/V+2h/E\). The first term uses row stochasticity and the error of the product of two approximate roots. The second bounds weight rounding and the last covers entry rounding. Hermitian symmetry is imposed by reflecting the upper triangle. Scale each approximate block by \(8/3\), then bound its norm by row sums of repeated Hermitian squares. Rounding a square costs at most \(2h/E\) in spectral norm. Starting with \(b_0=1\), round \(b_{i+1}=b_i^2-2h/E\) down. A certified row bound at level \(i+1\) implies the preceding norm bound \(b_i\). At most four squarings suffice. The stated rational correlation bound includes initial scaling and rounding. Reinstating duplicate classes by independent uniform replication preserves the bounds. [Integer verifier](rectangles.py) · [Rational certificates](rectangles.jsonl)

For a rectangle of side measures \(x,y\) in one component write \(p=xy\). The density and correlation bounds give
\[
 \mu(R)\le\min(Kp,\ p+\rho\sqrt p(1-\sqrt p))\le p^{5/8}.
\]
The first term suffices at \(p\le K^{-8/3}\). Otherwise \(t=p^{1/8}\ge5^{-1/3}>7/12\), and the second term suffices whenever \(\rho\le(t+t^2+t^3)/(1+t+t^2+t^3)\), already true at \(7/12\). Mixing the two components gives \(\mu(R)\le 2^{1/4}(x_Ry_R)^{5/8}\) globally by Cauchy–Schwarz and the \(\ell_{5/4}\) bound by \(\ell_1\). Integrate edge coverage, then apply Hölder to obtain \(1\le2^{1/4}L_R^{3/4}P_s^{1/4}\).

For the union objective restrict the cover to one parity component and let \(l\) be the arithmetic mean of its two mean side loads. Give each tag an independent exponential clock of rate its weight. Each vertex chooses its earliest incident tag. Under \(\mu\) the collision probability \(c\) is at least \(1/(2l-1)\) because the intersection rate on any edge is at least one, and Jensen applies to the two endpoint loads. Under \(\nu\) let \(p_c\) be the collision probability. For every clock realization sum the correlation bound over the induced tag classes. The inequality \(\sqrt{x(1-x)y(1-y)}\le(x+y)/2-xy\) gives \(c\le\rho+(1-\rho)p_c\). Also \(P_u-p_c\ge(1-c)/K\), since every edge is covered and \(\nu\ge\mu/K\). Hence
\[
 P_u\ge 1-\big((1-\rho)^{-1}-1/K\big)(1-1/(2l-1)).
\]
If \(l\ge D^{-1/3}\), the component's true density \(D=2\rho_r\) already gives \(l^3P_u\ge1\). For \(1\le l\le D^{-1/3}\) the displayed bound suffices when \((1-\rho)^{-1}-1/K\le(l^2+l+1)(2l-1)/(2l^3)\). The right side decreases for \(l\ge1\). The verifier checks this at a rational upper bound on \(D^{-1/3}\) separately at each width. If the two component loads are \(l_0,l_1\), global union measure is at least \((l_0^{-3}+l_1^{-3})/4\ge1/(2L_R^3)\) by Jensen. This proves the second optimum. The finite certificate gives no all-depth replicated-cover bound. [Exponential-clock cover argument](../xsetseed_astra_w5_biclique/REPORT.md)

## Companion algorithms and the hard family

**Short rational first multiplier.** Suppose \(qK_1=p\bmod m\) with signed integers \(p,q\) and \(q\ne0\bmod m\). Write \(v=A_a(u)\), \(y=K_1v\), \(w=A_b(y)=K_2^{-1}x\). True branch differences satisfy
\[
 \big|q(w_H-w_L)-pG\big|_{\rm circ,m}\le R,\qquad
 R=2|p|(2^{n-a}-1)+2|q|(2^{n-b}-1).
\]
Indeed \(v_H-v_L-G\) has signed error at most \(W\) modulo the word, and \((w_H-w_L)-(y_H-y_L)\) has the analogous error for shift \(b\). This uses the congruence only modulo \(m\). The low \(w\) words are unary on each tile. Sort \(qw_L\bmod m\) and query the circular interval around \(qw_H-pG\), splitting at wrap and handling saturation. Verify actual leaves by inverting one branch and evaluating the other. In the target mean \(w_H-w_L\) is uniform modulo \(m\). Even \(q\) costs at most \((2R+\gcd(q,m))/m\) in passing fraction since its image is a uniform subgroup, translated by \(-pG\). Thus the work is \(O^*(2^{n-k}+2^n\min(1,(2R+\gcd(q,m))/m))\). This proof covers arbitrary growing \(G,K_2\).

At each cut, a useful relation can be found in polynomial time by reducing the two-dimensional lattice generated by \((m,0),(K_1,1)\) in the two error weights. A constant-factor shortest pair suffices for exponential rates. A vector with \(q=0\bmod m\) is too long whenever the desired interval gives an exponential gain. In the special case \(K_1=-1\bmod 2^n\), take \((p,q)=(-1,1)\), \(k=\lfloor b/2\rfloor\). The two work terms give \(O^*(2^{n-b/2})=O^*(2^{101n/128})\). For general heights the natural balanced cut is half of \(\min(a-\log_2|p|,b-\log_2|q|)\), rounded to an integer, when the relation holds at that cut. Growing first multipliers that equal \(3/5\) only modulo \(m\) are also checked experimentally.

**Why this companion misses the Wave 5A family.** A short-relation certificate beating \(n-L\) in the displayed accounting requires \(k>L+O(1)\), \(|p|\lesssim 2^{a-k-L}\), \(|q|\lesssim 2^{b-k-L}\), with exponential slack for a strict exponent. Combine \(q=pI\bmod m\) with the defining denominator congruence. It yields
\[
 qQ=p(Br_2+r_1)\pmod{\min(m,B^2)} .
\]
Under the required size bounds both sides, and their difference, have magnitude \(o(\min(m,B^2))\). For instance \(|p|(Br_2+r_1)=O(2^{a+b-k+o(n)})\) and \(|q|Q=O(2^{b+L-k+o(n)})\), where \(a+b<n-\Omega(n)\) and \(a+b-L<2b-\Omega(n)\). Thus integer equality holds. If the prime \(Q\) divided \(Br_2+r_1\), then \(p_2=0\bmod Q\) and the good line would contain \((1,1)\), violating prefix avoidance. Hence \(\gcd(Q,Br_2+r_1)=1\). Integer equality then forces \(|q|\ge Br_2+r_1>B\), contradicting the required bound. This applies to clipped cuts and every word lift of \(I\bmod B^2\).

**Binary-linear second multiplier.** For \(K_2=1+2^{n-1}\), multiplication toggles the top bit precisely when the low bit is one. It and \(A_b\) are invertible binary-linear maps. Transform both halves of the observation to the \(y\) coordinates before building the affine chart. The exact necessary test becomes \(|I(y_H-y_L)-G|_{\rm circ,m}\le W\) with unary low \(y\) words and a uniform difference. The same sorted join costs \(O^*(2^{n-k}+2^n\min(1,(2W+1)/m))\). Taking \(k=\lfloor a/2\rfloor\) gives \(O^*(2^{n-a/2})=O^*(2^{49n/64})\) for arbitrary growing \(K_1,G\). Either companion streams verified seeds and uses \(O^*(2^k)\) space.

## Verification and reproduction

The end-to-end runs compare sorted lists of actual seeds. At each width 12 through 24 the full-domain reference scans all forward seeds and independently checks the affine observation. At width 64 the reference scans every point of a specified affine slice, inverts the high branch, subtracts \(G\), and checks the low branch. The primal prototype computes the dual remainder for each unary anchor, enumerates potential offsets for each pair, checks the *exact* primal box, then applies the signed three-lane DFA. It deliberately tests pairs directly to audit the proposed algebra. Its timings would not measure the performance of a hypothetical batch reporter. The companion prototypes perform sorted range queries. There were 84 end-to-end comparisons and 582 independent pairwise checks of the primal/DFA result against explicit completion search. All agreed. [Prototype](audit.cpp) · [Full counts, multipliers and chart dimensions](audit.jsonl)

The first four solution columns below use a planted observation in the indicated graph family. The last column uses an independently uniform observation in a doubly singular graph. The negative, rational and linear columns use their respective parameter families.

| \(n\) | Planted graph | Primal verified leaves | Primal seeds | \(K_1=-1\) seeds | \(q=5,p=3\) seeds | Linear \(K_2\) seeds | Uniform primal seeds |
|---:|---|---:|---:|---:|---:|---:|---:|
| 12 | Regular | 2,554 | 2 | 4 | 3 | 2 | 0 |
| 13 | Singular | 5,214 | 1 | 1 | 2 | 1 | 1 |
| 14 | Overlap | 4,984 | 1 | 1 | 3 | 3 | 0 |
| 15 | Regular | 23,170 | 4 | 1 | 3 | 2 | 0 |
| 16 | Singular | 12,595 | 2 | 1 | 2 | 4 | 2 |
| 17 | Overlap | 83,152 | 1 | 2 | 1 | 35 | 1 |
| 18 | Regular | 42,722 | 3 | 2 | 1 | 3 | 1 |
| 19 | Singular | 152,246 | 3 | 5 | 3 | 2 | 1 |
| 20 | Overlap | 323,928 | 3 | 6 | 5 | 24 | 0 |
| 21 | Regular | 358,965 | 4 | 3 | 1 | 1 | 1 |
| 22 | Singular | 2,068,717 | 2 | 2 | 3 | 2 | 1 |
| 23 | Overlap | 481,072 | 1 | 7 | 1 | 2 | 0 |
| 24 | Regular | 5,025,895 | 1 | 1 | 3 | 2 | 1 |

With \(G=0\) at \(n=12\), two overlapping-chart targets returned all 4,096 seeds and zero seeds respectively. At \(n=64,k=10\), the production-multiplier singular primal slice had \(2^{20}\) points, 59,473,214 offset visits, 16,748,461 in-box visits, 1,668 leaf verifications and one seed. A fully overlapping \(2^{18}\)-point slice had 1,024 verifications and one seed. At their theoretical cuts the two rational companions used \(k=13\) on overlapping \(2^{18}\)-point slices and returned one seed each. The linear companion used \(k=15\) and returned twelve. On fresh singular \(2^{20}\)-point uniform slices at cut 7 the rational, negative and linear branches verified 25, 5 and 3 leaves respectively, with zero seeds in each. Five additional primal slices use a clipped lower window at widths 12, 16, 20, 24 and 64. Each returned one seed. The \(n=64,k=11\) slice verified 2,048 leaves. All native counts are restricted to the indicated slices.

At native width the exact production \(\ell\) is \(75788133152/17179869183\) at \(k=7\) and \(9473516644/17179869183\) at \(k=10\). On the finite Wave 5A example with \(Q=193,r_1=3,r_2=2\), the corresponding values are \(11/127\) and \(1/93\). Its denominator is smaller than the asymptotic construction's prescription. The primal enumerator also passed full forward checks at widths 16, 20 and 24 on finite denominator multipliers, returning 1, 1 and 3 seeds. On the native denominator example a doubly singular slice of 65,536 points gave 4,680 offset visits, four leaf verifications and one seed. These shortest lengths come from exact primal LLL and exhaustive coefficient enumeration inside the best known vector radius. The inverse basis bounds each coefficient rigorously. The data include the published finite denominator examples through 224 bits. [Exact geometry generator](geometry.py) · [Shortest lengths](geometry.jsonl) · [Native and small-width basis data](basis.txt)

Run the commands in this directory with the earlier wave directories alongside it. The rectangle certificate uses NumPy for bounded 64-bit integer matrix arithmetic. The remaining Python programs use the standard library. C++ requires a C++20 compiler with 128-bit integer support.

~~~sh
python -B geometry.py
g++ -std=c++20 -O3 spectrum.cpp -o spectrum
for r in 2 3 4 5 6; do ./spectrum "$r"; done > spectrum.jsonl
python -B density.py
OPENBLAS_NUM_THREADS=1 python -B rectangles.py > rectangles.jsonl
python -B reporters.py > reporters.jsonl
bash run_audit.sh
~~~
