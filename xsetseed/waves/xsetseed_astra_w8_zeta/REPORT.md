# Wave 8A · Reporting translated XOR graphs and searching primal aliases

**An exact full-word test can share all aliases.** One table for the multiplier handles every tile and every target. If the second lower window retains \(h\) of the \(k\) top bits, its construction costs \(O^*(36^h10^{k-h})\) time and space. Each supplied anchor pair takes one circular binary search, independent of the number of primal lattice representatives. At the full cut \(k=10n/64\) the construction exponent is \(51.6993/64\). At \(k=11.37n/64\) it is \(56.2503/64\). The implementation matched independent forward enumeration at every integer width 12 through 24.

**Implicit search still has a reporting obstruction.** The three-window relation contains tensor powers of the edge-intersection graph of the ordinary three-dimensional cube. Among fixed, exact bucket indexes that explicitly assign tags to input labels, the optimum mean replication is **exactly \(2^d\)** on this subproblem. A strengthened Wave 5A family preserves the embedding even after taking the union over all aliases and allowing the physical word-error tolerance. Here \(d=a/4-o(n)\) throughout the proposed full and clipped cuts. This obstruction applies to abstract unary translations. Realizability of these lists as the cleared anchors of one mixer tile is a further restriction.

For the two-window relation, a suffix-table reporter achieves \(O^*(N+8^r+Z)\) for arbitrary triples. A direct embedding of unrestricted \(3r\)-dimensional OV by one triple per vector is impossible. Exact dense Fourier expansions and fixed tag indexes have stronger lower bounds than the original binary OV gadget gives.

**The uniform solver exponent remains \(113/128\).** Neither the fixed-index barriers nor the finite tile measurements settle arbitrary sparse, input-dependent reporting. The missing step is finding compatible *pairs* at the required cost. Searching all representatives *of a supplied pair* is settled within the stated preprocessing budget.

## Coordinates and cost model

Words have \(n\) bits. Let \(A_s(u)=u\oplus(u\gg s)\), \(F=K_2 A_b K_1 A_a\), with multiplication modulo \(2^n\), \(a=\lfloor(30n+32)/64\rfloor\), \(b=\lfloor(27n+32)/64\rfloor\). The inputs include arbitrary odd word multipliers, stride \(G\), full-row-rank binary \([M'_L\mid M'_H]\), and uniform target \(t\). Exact enumeration seeks all \(M'_LF(u)\oplus M'_HF(u+G)=t\). The work bounds below suppress polynomial factors in word width. \(Z\) counts reported label pairs, once per pair.

Put \(m=2^{n-k}\), \(I=K_1^{-1}\), \(W=2(2^{n-a}-1)\), \(s_1=n-k-b\), \(s_2=\max(0,n-k-2b)\), \(h=\min(k,n-2b)\), \(c=k-h\). We use \(k<b\) with disjoint windows. In an affine tile of the output fiber, each anchor fixes one low output word. Multiplication by \(K_2^{-1}\) preserves this unary dependence. Undoing \(A_b\) with a variable high word \(T\) gives, after scaling by \(I\), the branch completion
\[
 Y(T)=I\big[C+2^{n-k}T+2^{s_1}(T\oplus a_1)
                  +2^{s_2}((T\gg c)\oplus a_2)\big]\pmod {2^n}.
\]
Here \(C\) clears the three windows of the zero-top inverse shift, and \(a_1,a_2\) are its lower window contents. A pair passes the full-word predicate if some independent \(T_H,T_L\) give \(|Y_H(T_H)-Y_L(T_L)-G|_{\rm circ}\le W\). It is necessary because \(|A_a(u)-u|\le2^{n-a}-1\). Exact seed verification uses the actual paired affine output words.

At zero overlap a tile has \(N=2^k\) labels per side, and there are \(2^{n-2k}\) tiles. The existing grid balances input \(2^{n-k}\) and coarse output \(O^*(2^{n+3k-a})\) at \(k=a/4+O(1)\). At greater cuts an exact per-pair test still pays for every pair supplied by the grid. On the Wave 5A family the coarse target-mean output is at least \(\Omega(2^n\min(1,QW/m))\) in the specified wrapped-axis model. A run that builds that entire output before testing pairs therefore still misses the desired improvement. The argument does not charge unvisited pairs to an adaptive reporter. [Wave 7B](../xsetseed_astra_w7_primal/REPORT.md) · [Wave 5A](../xsetseed_astra_w5_omegak/REPORT.md)

## One search over all full-word aliases

For a bit \(i\) of \(T\), let \(w_i\) be the change in \(Y\) when this bit goes from zero to one. The top coefficient is \(I2^{n-k+i}\). The other two coefficients are \(\pm I2^{s_1+i}\) and, for \(i\ge c\), \(\pm I2^{s_2+i-c}\). Each sign is determined by the corresponding unary mask bit. Thus the bit has four available *types* in the common window and two in the clipped tail. The choices at different bit positions add exactly, including through word wrap.

Complement the selection bits of the low branch. Every possible word difference minus stride is
\[
 Y_H(0)-Y_L(2^k-1)-G+
       \sum_{i=0}^{k-1}(u_i w_{i,H}+v_i w_{i,L}),\qquad u_i,v_i\in\{0,1\}.
\]
The sumset depends only on the **unordered** pair of types at each position. Store a sorted array of distinct modular sums for every such profile. An equal pair contributes at most three sums, and an unequal pair contributes at most four. Summing these local bounds over profiles gives \(4\cdot3+6\cdot4=36\) for a common bit and \(2\cdot3+1\cdot4=10\) for a clipped bit. Multiplying the bounds proves the claimed construction cost, including sorting and all intermediate prefix expansions up to polynomial factors. For a query, build the profile in \(O(k)\) and locate the first entry of the circular radius-\(W\) interval around \(G+Y_L(2^k-1)-Y_H(0)\). Check the minimum entry at wrap. If the radius covers the circle the answer is immediate. This handles arbitrary odd multipliers, coincident sums, both signs of physical differences and all top carries.

For the **reduced congruence alone** use \(x=T\oplus a_1\) as argument at full width. The completion has form \(p_1x+p_2(x\oplus g)\bmod Q\). Each bit has two types \(p_1\pm p_2\), hence three unordered profiles. Boolean residue tables for all profiles cost \(O^*(3^kQ)\) by shifting and unioning predecessor bitsets. A supplied pair then needs one membership lookup after its unary translation. The full-word construction above works without a rational approximation.

The table trades space for query time. At the two cuts its exponential space can greatly exceed the Wave 3 grid's space. It is shared across tiles, so its construction is charged once. The test returns existence and the final verified output is a seed, not the list of existential completions. [Exact prototype](profiles.cpp) · [Forward comparisons](profiles.jsonl)

## Two-window fixed leaves

Write \(D=2^r\), \(H=D/2\). A triple is \(w=B+((z+A)\oplus g)\pmod D\). Set \(p=(B-A+g)\bmod2\). On this parity component, quotient simultaneous translation of \(z,w\) by \(H\), and use
\[
 U=(z+w-p)/2\pmod H,\qquad V=(z-w+p)/2\pmod H .
\]
This is a bijection on the quotient. Its inverse gives \(z=U+V,\ w=U-V+p\) modulo the simultaneous top-bit ambiguity. Both lifts belong to the graph whenever either does. With \(x=z+A\), write \(x=u+v\), \(u=x\mathbin{\&}\neg g\), \(v=x\mathbin{\&}g\). Then \(x\oplus g=g+u-v\). The graph becomes the Cartesian product of the submask sets of \(\neg g\) and \(g\) on the low \(r-1\) bits translated by \((B-A+g-p)/2\) and \((-A-B-g+p)/2\), respectively. Intersection factors into parity and two independent translated submask tests.

**A four-letter submatrix.** At each of \(d=r-1\) positions choose to free \(U\) and fix \(V\) to one of two values, or vice versa. These four letters are the four edges of a square. For a word of letters let \(g\) indicate the positions freeing \(V\). Let \(u_0,v_0\) hold the fixed-one bits of \(U,V\), respectively. The triple \((A,B,g)=(-u_0-v_0,u_0-v_0-g,g)\) realizes its Cartesian product in the even component. Each letter conflicts with exactly its opposite parallel edge. Relabeling the right alphabet gives the tensor \((J_4-I_4)^{\otimes d}\). Its real rank is \(4^d\), and under independent uniform words its density is \((3/4)^d\).

The two-window universe contains at most \(D^2/2\) potential common witness points after identifying simultaneous top flips over both parity components. In a direct OV embedding, the \(2^s\) positive pairs \((x,\bar x)\) for \(s\)-bit masks need distinct witness points. A shared witness for distinct \(x,y\) would accept both cross pairs, requiring \(x\subseteq y\) and \(y\subseteq x\). Therefore \(s\le2r-1\). This excludes a direct \(3r\)-coordinate OV encoding by one label per vector. It does not bound general list reductions.

**Fourier support even for a single mask.** Fix both masks to \(D/4\) for \(r\ge2\). At input displacement \(a\), the possible displacements of the masked outputs are \(a\) and \(a+H\). The first occurs except when \(a=H/2\bmod H\); the second occurs except when \(a=0\bmod H\). This follows by comparing bit \(r-2\) before and after cyclic translation by \(a\). At every odd output frequency the two contributions cancel when both are present. After removing the diagonal phase the remaining input signal is one at \(0\bmod H\), minus one at \(H/2\bmod H\), and zero elsewhere. It has \(D/4\) nonzero frequencies (indices \(2\bmod4\)). Thus there are at least \(D^2/8\) nonzero two-dimensional Fourier coefficients already for one mask pair, including over splitting fields of odd characteristic. Enumerating all nonzero modes or writing a dense 2D FFT grid costs \(\Omega(D^2)\) at full width. A data-dependent sparse convolution need not enumerate these modes. Indeed this *single mask* admits simple grouping by \(A+B\bmod H\) and range reporting on \(A\) with the two exceptional residues handled separately.

**Arbitrary triples, including duplicates.** Read bits low first. For a fixed common input bit, a state stores the carry of \(z+A\) and of adding \(B\) on each branch, sixteen possibilities. An unequal output bit removes that transition. A trie's alphabet on the right is the eight choices of the three unary bits. For each right prefix of depth \(j\) and each possible *left suffix* of length \(r-j\), store the set of individual entering states from which some right descendant and common input suffix succeeds. The terminal set consists of all sixteen states. At an internal node take the union of the transition preimages of the child entries for the first left suffix letter and each right child letter. At each depth there are at most \(8^j8^{r-j}=8^r\) entries. At query time pass the actual reachable prefix-state set down the trie, continuing exactly when it meets the stored suffix set. Each surviving node belongs to a path to an actual reported label and has at most eight child probes. This proves \(O^*(N+8^r+Z)\) including preprocessing, also for signed terminal tests with a specified final-state predicate. For the stated two-window relation it meets the input exponent \(1.25\) whenever \(r/\log_2N\le5/12\), and \(1.3404\) whenever that ratio is at most \(0.4468\). Strict inequalities give exponent slack. It does not give either bound at ratio one.

## All-depth bounds for fixed two-window indexes

For the four-letter submatrix put independent uniform measure on each side. On a true rectangle the projected letter sets at each position are disjoint after relabeling. Their size product is at most four; hence a rectangle \(X\times Y\) has \(|X||Y|\le4^d\). In a fractional pure cover with edge coverage at least one, the \(12^d\) true pairs require mean side load at least \((3/2)^d\), using \(|X||Y|\le2^d\sqrt{|X||Y|}\) and AM–GM. The load here is the larger of the two mean loads. All balanced two-against-two letter cuts, each with weight one half, attain that value by taking products. Even on *empty* lists of size \(N=2^r\), a fixed index that emits all its tags can owe \(\Omega(N(3/2)^d)\). Fix a uniform common forbidden letter at one position after right relabeling and draw the remaining letters uniformly; the marginal labels on both sides are uniform. Distinct samples on each side are possible for large widths. The adversary changes the input lists, not the index.

There is also an all-depth result allowing false positives. Let \(T=(J-I)/3\) and let the edge law be its stationary one-step coupling. On normalized four-point spaces,
\[
                 \|Tf\|_3\le\|f\|_{3/2}.
\]
Positivity reduces to \(f_i=y_i^2\ge0\). Cubing the inequality reduces it exactly to
\[
 27(\textstyle\sum y_i^3)^2-4\sum_i(\sum_{j\ne i}y_j^2)^3\ge0 .
\]
Order the \(y_i\) decreasingly and substitute \(y_i=\sum_{j\ge i}v_j\) with \(v_j\ge0\). Of the 84 degree-six monomials, 80 have positive coefficients and four have zero coefficient. The integer expansion in the linked verifier gives a reproducible certificate. The inequality tensorizes: apply it in one coordinate at a time and interchange the mixed norms by Minkowski since \(3\ge3/2\). Hölder now gives \(\mu(X\times Y)\le(xy)^{2/3}\) for side measures \(x,y\) in every dimension.

Let \(L\) be the larger mean side load, \(P_s=\sum_R w_R x_Ry_R\), and \(P_u\) the product measure of the union. Edge coverage and Hölder give \(1\le L^{2/3}P_s^{1/3}\), since \(\sum_R w_R\sqrt{x_Ry_R}\le L\). For the union, assign independent exponential clocks of rate \(w_R\) to tags; each endpoint picks its earliest tag. The average edge collision probability is at least \(1/(2L-1)\): the common rate is at least one, the union rate is at most the sum of endpoint loads minus one, and the marginals are uniform. For each realization the disjoint tag classes have summed edge collision probability at most \(\sum_i(x_iy_i)^{2/3}\le(\sum_i x_i y_i)^{1/3}\le P_u^{1/3}\) by interpolation with \(\sum_i\sqrt{x_i y_i}\le1\). Consequently \(L^2P_s\ge1\) and \((2L-1)^3P_u\ge1\). These inequalities involve a chosen subalphabet distribution. In particular its own true density can dominate a proposed output-sensitive budget. [Exact certificates and trie](fixed_leaf.py) · [Counts through eight bits](fixed_leaf.jsonl)

## Sparse three-window instances and the exact cost of pure buckets

A primal record with free unary shifts has three coordinates
\[
       (T+s_0,\ (T\oplus a_1)+s_1',\ (T\oplus a_2)+s_2').
\]
The top coordinate can wrap; the construction works for either signed exact or modular lower-coordinate comparison. Use the columns
\[
 v_0=(1,1,1),\qquad v_1=(1,1,-1),\qquad v_2=(1,-1,1).
\]
At a bit, the two mask bits select any of these three directions. Write the resulting coordinates as
\[
 (t,x,y)=(O+P+R,\ O+P-R,\ O-P+R).
\]
Each of the twelve edges of the unit cube on \((O,P,R)\) frees one coordinate and fixes the other two bits. Select that edge's direction with the masks. A unary shift in each of the three physical coordinates supplies the fixed bits in this basis and subtracts the constant mask offsets at \(T=0\). Summing these shifts over bits realizes exactly the product of the specified edges. Above the \(d\) encoded positions, choose direction \(v_0\) and fix both other coordinates to zero. Thus \(O\in[0,2^k)\), \(P,R\in[0,2^d)\). Equality in the three physical coordinates modulo \(2^k\) forces equality of \(2P=t-y\) and \(2R=t-x\) modulo \(2^k\). For \(d\le k-1\) this fixes \(P,R\), then \(O\). Matching coordinates are equal as integers as well.

The local relation \(E\) is intersection of two cube edges, including an edge meeting itself. Each edge has five compatible edges out of twelve. At dimension \(d\) the true density is \((5/12)^d\). Its exact Boolean adjacency matrix has real rank \(12^d\). For the vertex-edge incidence matrix \(V\), local adjacency is \(V^\top V-I\). The matrix \(VV^\top=3I+A_{\rm cube}\) has eigenvalues \(6,4,2,0\) by the eight binary characters. Therefore one is absent from the spectrum of \(V^\top V\).

**Sharp fixed-index bound.** A pure tag may only accept true pairs. Give unit mass to each of the four *distinct* neighbors of each edge, and zero mass to itself. Call the resulting local 0/1 matrix \(J\). On any true local rectangle, \(\|J_{X,Y}\|_2\le2\).

- A singleton side sees at most four nonzeros. If both sides have at most two members the bound follows from the Frobenius norm.
- Two adjacent distinct edges have as their common meeting edges precisely the three-edge star at their shared vertex, by triangle-freeness. If both sides have size at least two and one contains an adjacent pair, both are subsets of that star. The off-diagonal star matrix has norm two.
- Two disjoint edges have at most two common meeting edges: a connector must join endpoints of opposite bipartite colors. This covers the remaining case.

For a true rectangle of words, every pair of its projected letter sets is a true local rectangle. Tensor the restricted local matrices, then restrict to the actual word sets. Operator norm is at most \(2^d\). Thus the rectangle covers at most \(2^d\sqrt{|X||Y|}\) of the \(48^d\) ordered pairs that meet in distinct edges at every position. Sum over any fractional pure cover of all true pairs and use AM–GM. Dividing by the side alphabet size \(12^d\) gives mean side load \(L\ge2^d\). The matching upper bound uses one tag per common vertex word. Each edge word belongs to exactly \(2^d\) such tags. This proves equality for fractional and ordinary covers. Rank also yields a deterministic pair communication lower bound of \(d\log_2 12\) bits for the Boolean relation under the standard monochromatic-rectangle convention.

At \(r=k=\log_2 N\), take \(d=k-1\). Independent uniform lists have expected \(N^2(5/12)^d=O(N^{0.7370})\) answers. Explicitly assigning the tags of an exact fixed index costs \(\Omega(N^2)\) in expectation. The expected output is small enough here that an additive output term cannot absorb the cost. Alternatively, condition both sides at one common position on two uniformly chosen disjoint edges, common to their respective lists, leaving other positions free. This produces empty instances with uniform endpoint marginals and the same expected tag-assignment lower bound. Fixed pure bucket emission is a much narrower model than general pair reporting.

## The denominator family retains the sparse obstruction after merging aliases

The reduced alias question by itself can embed the four-letter relation. A stronger construction for the **full word** retains the twelve-letter relation with essentially \(a/4\) independent positions, even with a clipped window.

Let \(L=\lfloor a/4\rfloor\), \(B=2^b\). Choose a Wave 5A prime \(Q=2^{2L-o(n)}\) as follows. For its sparse-prefix threshold, let \(S=2^{o(n)}\) count the sparse \(L\)-bit prefixes. Choose a prime between \(X\) and \(2X\) for \(X=\lfloor4^L/(4096 S^2)\rfloor\). There are at most \(4 S^2 Q^2/4^L\le Q/512\) nonzero projective lines spoiled by some point both of whose normalized coordinates have sparse prefixes. Each prefix interval has at most \(2Q/2^L\) residues for large widths. This is the good-line property needed from Wave 5A.

Take primitive \(1\le r_1,r_2\le\lfloor\sqrt Q\rfloor\) with \(r_1\) odd and **\(r_2\) even**. There are at least \((1/72-o(1))Q\) such pairs. The initial count is \(Q/4-O(\sqrt Q)\); discard at most \(Q\sum_{j\ge1}(2j+1)^{-2}\) for a common odd divisor. Comparison to \(1/(4j(j+1))\), retaining the gap \(1/8-1/9\) at \(j=1\), gives the bound. Put
\[
 QI_0\equiv Br_2+r_1\pmod{B^2},\quad 0\le I_0<B^2,\qquad
 I=I_0+B^2v,\quad 0\le v<2^{n-2b}.
\]
\(I\) is odd. Define exact integers \(P_2=(QI-Br_2-r_1)/B^2\) and \(P_1=BP_2+r_2\). Modulo \(Q\), these give \(P_1=-r_1/B,\ P_2=(P_1-r_2)/B\). Thus the projective direction \((P_1+P_2,P_1-P_2)\bmod Q\) depends by an invertible linear map on the primitive pair. The primitive pairs give distinct directions because their cross determinants have magnitude less than \(Q\). The lift \(v\) preserves the direction.

Consider all cuts \(L\le k\le 2L-\epsilon n\) for any fixed positive \(\epsilon\), including the two proposed cuts if \(\epsilon\) is chosen small enough. Let
\[
 d=\left\lfloor(\log_2 Q-6\log_2 n)/2\right\rfloor=L-o(n).
\]
In particular \(d\le h-1\). Choose letters on \(d\) common positions, with fixed high padding as above. Before applying the coefficients, include the \(c\) low top bits via
\[
 T=u+2^c(O+P+R),\quad x=u+2^c(O+P-R),\quad
 y=O-P+R,\qquad 0\le u<2^c .
\]
Here \(O\) has \(h\) bits and \(P,R\) have \(d\) bits. These are *translated* digits. The same \(u\) enters the top and first lower digit, as required by clipping. The rational numerator of the full word phase is
\[
     \Psi=QI T+P_1 x+2^c P_2 y\pmod {Q2^k}.
\]

**One good direction and lift make \(\Psi\) injective on the whole box at every covered cut.** To prove it, start with any nonzero difference of box points. Modulo \(2^c\), equality requires \((r_1+r_2)\delta u=0\); consequently \(\delta u=0\). Divide out the common \(2^c\). Denote the differences of \(O,P,R\) by \(o,p,r\), and write \(X'=o+p-r\), \(Y'=o-p+r\). They have magnitude less than \(Q\) for large widths. If \(X'=Y'=0\), then \(o=0,p=r\). The remaining phase modulo \(2^h\) is \(r_1(2p)\). Oddness and \(d\le h-1\) force \(p=0\), contrary to a nonzero difference.

Otherwise the equation \(P_1 X'+P_2 Y'=0\bmod Q\) can spoil **at most one** primitive pair. For that pair, the remaining equation modulo \(2^h\) is affine in \(v\) with coefficient \(QY'\). Indeed \(QI\equiv r_1,\ P_1\equiv r_2\pmod{2^h}\) while \(P_2=P_2(0)+Qv\). A uniform lift is uniform modulo \(2^h\), even with clipping. Its bad fraction is at most \(\gcd(Y',2^h)/2^h\), with the bound one at zero. For fixed \(p,r\), varying \(|o|<2^h\) uses each residue \(Y'\bmod2^h\) at most twice. Summing the fractions costs at most \(2(1+h/2)\), by grouping residues by their 2-adic valuation. There are fewer than \(4\cdot4^d\) choices of \(p,r\). Summed over \(O(n)\) cuts, the spoiled measure, in units of one primitive pair with all its lifts, is \(O(n^2 4^d)=o(Q)\). Removing both this measure and the original \(Q/512\) bad directions leaves some good primitive pair and lift.

The physical word phase, divided by \(2^n\), is
\[
 2^{-k}I(T+x/B+2^c y/B^2).
\]
Replacing it by \(\Psi/(Q2^k)\) introduces at most
\(O(r_1/(BQ)+(Br_2+r_1)/(B^2Q))\) circular error because the translated digits are \(O(2^k)\) after alignment. In word units this is \(O(W 2^{a-b}/\sqrt Q)=o(W)\), since \(L>a-b+\Omega(n)\). Distinct rational values have word spacing at least \(m/Q\gg W\) in the covered range. Equal tuples give exactly equal physical values. The word-error tolerance therefore accepts exactly intersecting cube-edge words. One can choose the integer unary word translation by applying the same physical coefficients to the digit shifts; the fixed stride can be absorbed into one side. This construction allows arbitrary unary translations in the join. It does not prove that an actual cleared tile can choose them at will.

For the full cut \(k\sim10n/64\), \(d/k\to 0.75\). The mean tile tag cost is at least \(N^{1.75-o(1)}\) and the expected output exponent is approximately \(1.053\). At \(k\sim11.37n/64\) the corresponding exponents are about \(1.660\) and \(1.167\). In exact form they are \(1+d/k\) and \(2-(d/k)\log_2(12/5)\). This rules out the desired pair guarantee for compulsory exact-bucket replication even when the predicate already unions the entire alias plane.

For growth of the inverse multiplier, the counting proof leaves \(\Omega(Q2^{n-2b})\) choices of \(I\) (the primitive pair is recovered from \(QI\bmod B^2\)). Inversion is a permutation of the odd words. Excluding, for example, all \(K_1<2^L\) still leaves choices. No condition on \(K_2\) or \(G\) enters the rational line proof.

**The reduced congruence in isolation.** Without the top term use the square-edge embedding. Use \(X=u+2^c(U+V)\), \(Y=U-V\), with \(U\) on \(h\) bits, \(V\) on \(d'\le h\) bits. Distinct tuples give distinct integer \((X,2^cY)\): reduce the first coordinate modulo \(2^c\) and invert the two real linear forms. Their coordinate differences have magnitude less than \(Q\) in the same cut range. At most \(O(2^{k+d'})\) difference tuples each spoil at most one projective line for the map \(P_1X+2^cP_2Y\bmod Q\). Taking \(d'=\min(h,\lfloor\log_2Q-k-4\log_2 n\rfloor)\) leaves only \(o(Q)\) spoiled lines over all cuts with \(d'\ge1\). This avoidance can be imposed along with the preceding construction. The reduced congruence then contains the four-letter tensor with dimension \(d'\), even though it is a single scalar congruence. The same injection also survives consistent top translations. Its communication and pure-bucket costs follow from the tensor, while the three-window theorem gives the stronger full-word conclusion. [Reduced congruence checks](coset.py) · [Full-word construction and checks](cube3.py)

## Actual tile distributions and finite checks

A single uniformly chosen graph point at uniform target does give independent uniform output words: the equal-size affine fibers partition all output pairs. On one side the low word after \(K_2^{-1}\) and the zero-top inverse shift is uniform. Thus the two disjoint mask windows are independent of each other and of the cleared word. A primal remainder and its cell depend only on that cleared word (and the specified branch shift). In the full case \(\gamma=a_1\oplus a_2\) is uniform even conditional on the cleared data of that one point. In fact it is exactly the corresponding window of the low word *before* undoing \(A_b\): \(Y\oplus(Y\gg b)\) cancels the first mask. The two translation coordinates are functions of cleared data. Neither this one-point law nor target averaging makes the lists within a tile iid.

There is also a direct obstruction to realizing the synthetic construction verbatim. For a physical low output anchor, the completed words over all top choices form one part of a partition of the word space. Indeed the completed inverse shift and odd multiplication are permutations, and the low and top pre-shift words specify disjoint domains for distinct low anchors. Hence two distinct same-side physical anchors never share an exact completed residue. In the cube-edge construction, adjacent same-side letters intentionally share completed residues. Transfer of its *pair graph* to actual inputs would need another realization, for example using nonzero distances allowed by the noise. This is stronger than the mere observation that data in a tile can be dependent.

For an exact example choose \(K_2\equiv1\bmod m\), which permits growing odd multipliers. Let \(V\) be the top-\(k\) subspace. Pick a low \(k\)-space \(U\) whose zero-top inverse shift varies only the first lower mask. This exists by invertibility on the low word. Use an invertible binary map swapping \(V\) and \(U\) and fixing a complement, with observation graph its affine translate. The two private spaces are disjoint. Each tile has one cleared word on each side, so all \(N\) unary labels of that side share both translation coordinates and one grid cell for **every** target. Conversely, whenever there are at least \(k\) cleared bits one can put \(U\) in their preimage and make the masks constant across the tile. The first choice already disproves a universal iid-triple assumption. Both constructions have nonsingular halves.

For native multipliers the experiment instead constructs a fixed swap chart with \(k\) independent random upper parts on low-space generators and deterministic independent low pivots. Four uniform translates per cut sample uniform targets. It measures the **zero primal offset** only. For each anchor the curve is \((T-q, p_1+(T\oplus a_1), p_2+((T\gg c)\oplus a_2))\), where \(p_i,q\) are the fundamental remainder coordinates and quotient. The low-first trie keeps common prefix cells and checks signed lower equality at the terminal level. A second count merges identical tuples of remaining parameters *within the same side and node*, accounting for both lower carries and the clipped start. Distinct tuples can still describe equivalent functions. The noise radius enters the basis and grid scale. These signed-digit counts precede the in-box noise check. Grid bins use the exact dual row radii from the three-coordinate box.

| Native \(k\) | Occupied bins per side | Largest common-bin list sizes, range over trials | Resident occurrences, whole tile | Within-node distinct suffix tuples, whole tile | Distinct zero-offset pairs |
|---:|---:|---:|---:|---:|---:|
| 9 | 4 | 331–362 per side | 56,332–57,914 | 56,332–57,914 | 46–51 |
| 10 | 1 | 1,024 per side | 163,758–166,826 | 163,755–166,826 | 187–198 |
| 11 | 1 | 2,048 per side | 654,742–660,584 | 654,742–660,570 | 702–737 |

At \(k=9\) the largest common bin alone used 30,710–32,377 resident occurrences. At \(k=10\), all 1,024 lower XOR masks were distinct on each side in each trial, as follows from the low pivots and odd multiplication at this aligned cut. Within-node suffix deduplication removed at most three occurrences at that cut. The trials are operation counts for this specific compression, with selected pair results checked independently by enumerating the common top coordinate. They do not give an asymptotic target-mean bound or test arbitrary randomized sketches. [Tile experiment](tiles.py) · [Per-cell and per-tile counts](tiles.jsonl)

The following finite denominator cases check injectivity of the entire three-dimensional embedding box by enumerating its rational phases and sorting its actual modular word values. Each listed minimum includes the wraparound gap. All twelve local edge letters were compared pairwise, followed by multidigit comparisons. The finite good-line test excludes simultaneous constant prefixes; the asymptotic proof imposes the stronger Wave 5A sparse-prefix condition.

| \(n\) | \(k\) | \(d\) | \(Q\) | Distinct tuples | Minimum physical gap | \(W\) |
|---:|---:|---:|---:|---:|---:|---:|
| 48 | 6 | 3 | 509 | 4,096 | 17,280,071,024 | 67,108,862 |
| 64 | 9 | 4 | 8,191 | 131,072 | 35,188,667,056,128 | 34,359,738,366 |
| 64 | 11 | 4 | 8,191 | 524,288 | 7,697,190,388,324 | 34,359,738,366 |

The reduced experiment separately compares 256, 4,096 and 16 ordered letter-word pairs at widths 48, 64 and 64. At abstract widths \(r=2,3,4\), all 64, 512 and 4,096 triples passed literal graph rotation checks; at each width 5–8 the program checked 1,000 triples and 6,400 ordered word pairs. The exact suffix-table reporter also agreed with literal fixed-leaf searches on duplicate-permitting lists at widths 2–4. [Reduced results](coset.jsonl) · [Full physical gaps](cube3.jsonl)

The end-to-end profile prototype traverses all pairs in its chart, tests the full existential predicate, expands any shared affine directions, and verifies the actual seeds. Even widths use regular matrices; odd widths use full-rank matrices with both halves singular. The deterministic instances use independently drawn odd multipliers, even and odd strides, uniform targets or planted targets according to width, and four cuts with a clipped window. There were 27,963,392 pair queries and 3,206 separate literal Cartesian completion checks across the 13 widths. The sorted solution lists matched independent forward scans in all 13 cases (15 solutions total). This verifies the filter's normal use in an all-solutions solver. The traversal still visits all chart pairs.

## Reproduction

Run from this directory with the neighboring Waves 2, 3 and 7B present. The programs use Python's standard library and a C++20 compiler. The tile code imports the Wave 7B exact basis routine read-only. The JSONL files record the deterministic inputs or seeds in the associated source.

~~~sh
python -B fixed_leaf.py > fixed_leaf.jsonl
python -B coset.py > coset.jsonl
python -B cube3.py > cube3.jsonl
python -B tiles.py > tiles.jsonl
g++ -std=c++20 -O3 profiles.cpp -o profiles
./profiles 12 12
./profiles 12 24 > profiles.jsonl
~~~

The per-pair profile oracle removes the explicit \(H\) factor at both proposed cuts. The sparse three-window tensor rules out fixed pure emission even on good-line cosets, and the two-window tensor limits dense spectral and replicated-tag alternatives. A compressed, input-dependent reporter inside actual mixer cells remains open.
