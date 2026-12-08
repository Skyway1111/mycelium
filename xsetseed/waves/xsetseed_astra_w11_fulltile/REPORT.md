# Wave 11B · Exact reporting on full-span physical tiles

At the clipped cut \(k=11.37n/64\), **every** odd multiplier pair, stride and full-rank observation has uniform-target mean existential output at most \(O^*(2^{56.02814n/64})\). At \(k=10n/64\) the bound is \(O^*(2^{53.59828n/64})\). Thus the actual output fits under \(113/128\) throughout the requested window, even for an adversarial stride. The general **time** bound remains \(O^*(2^{113n/128})\).

Three results locate the reporting cost.

- At the full cut, reporting all pairs that pass a depth-\(0.4k\) modular three-window test can cost \(\Omega(N^{1.55113})\) per tile in the target-and-tile mean, including on well-conditioned physical instances. The exact modular rejection rate is \(1.1221696693\) bits per common column. A suffix test from the high end has the same exponential rate.
- On random affine tiles, **every ordering** of the explicit mask bits has a cut where a literal right-residual-by-left-suffix table needs \(N^{2-o(1)}\) entries at the full cut. A typical tile also needs \(\Omega(N^2)\) pieces in a decomposition into the Wave 10A independent cleared-word/mask products at that cut.
- For the deterministic predicate, even choosing a different raw-prefix depth in each recursive block and using **exact** independent-window box membership costs \(\Omega(2^{n-a/4})\) on some legal graphs in the explicit expansion model below. The proof finds disjoint surviving pairs in the blocks at the balancing cut. It covers \(k=15n/64\), where the true interval output still has mean \(2W+1\).

Two new exact implementations recover existential and deterministic pairs. The deterministic solver matched 26 complete forward seed sets at all widths 12–24. The native deterministic tests included six exhaustive \(32{,}768^2\)-pair comparisons at \(k=15\). The unrestricted data-dependent reporting problem remains open. [Wave synthesis](../../MATH_AND_WAVES.md) · [Wave 10A](../xsetseed_astra_w10_disjoint/REPORT.md)

## Physical model

Let \(P=2^n\), \(N=2^k\), \(m=P/N\), \(I=K_1^{-1}\), \(J=K_2^{-1}\), and \(A_j(w)=w\oplus(w\gg j)\). The mixer is \(F=K_2 A_b K_1 A_a\), with \(a=\lfloor(30n+32)/64\rfloor\) and \(b=\lfloor(27n+32)/64\rfloor\). A graph point satisfies \(M'_L x_L\oplus M'_H x_H=t\). Its candidate seed is \(F^{-1}(x_L)\). We check \(F(F^{-1}(x_L)+G)=x_H\) before emitting it. A uniform point on a uniform target is a pair of independent uniform words for every full-rank \(M\). This is the averaging measure unless another parameter is named.

Write \(h=\min(k,n-2b)\), \(c=k-h\), \(s_1=n-k-b\), \(s_2=\max(0,n-k-2b)\), and \(W=2(2^{n-a}-1)\). At the cuts here the inverse-shift bands are disjoint. One fixed low output word allows the following decoded words, with \(T\) the top of \(Jx\) and \(C,A,B\) the cleared word and the two masks:
\[
 Y(T)=C+mT+2^{s_1}(T\oplus A)+2^{s_2}((T\gg c)\oplus B).
\]
Indeed \(A_b^{-1}(w)=w\oplus(w\gg b)\oplus(w\gg 2b)\) in this regime. Multiplication by \(J\) followed by zero-top inverse shift permutes the \(n-k\) low bits. In a uniform graph point both sides' mask bits are mutually independent and independent of both clears. The existential predicate allows both top digits to vary and requires \(\|I(Y_H-Y_L)-G\|_P\le W\). The deterministic predicate uses the actual two top digits. The interval follows from \(|A_a(u)-u|\le 2^{n-a}-1\). Its deterministic mean count over a whole fiber is exactly \(2W+1\).

A zero-overlap chart has \(P/N^2\) tiles, each with \(N\) private labels per side. Its input budget for an \(O^*(N^\alpha+Z)\) reporter is \(\alpha<2-a/(4k)\) with constant slack. At normalized cuts \(10,11.37,15\) this gives \(1.25,1.34037,1.50\). The lower-bound charts below can have invertible halves. The end-to-end tests also include singular halves and shared directions. Exponents are written for \(n=64s\). Bounded rounding of all cuts changes only constant factors. \(O^*\) suppresses polynomial factors in word width.

## Exact modular prefix laws

For one primal offset, let the three prescribed differences be \(d_0=T_H-T_L\), \(d_1=(T_H\oplus A_H)-(T_L\oplus A_L)\), and, on common bits, \(d_2=(T_H\oplus B_H)-(T_L\oplus B_L)\). For a prefix of width \(r\) take all active differences modulo their prefix moduli. First give \(e=2\) or \(3\) lanes a homogeneous block, independent uniform masks, and independent uniform residue differences. Let \(p_e(r)\) be the fraction with at least one witness. The upper digit counts as a lane.

For \(r\ge1\), put \(D=2^r\). Use \(T\oplus A=T+A-2(T\mathbin{\&}A)\). After removing constants, the differences specify the top sum modulo \(D\) and \(e-1\) masked sums modulo \(D/2\). Complement the low branch's top word to turn subtraction into addition. Each bit now contributes two independently selected directions of the form \((1,A_i,B_i)\) with uniform masks. For any attainable residue through bit \(r-2\), either high top bit can be attained by changing one input's last bit. The lower masked coordinates have already terminated. The raw difference support therefore has exactly twice the transformed modular support at width \(r-1\).

Here is the complete small transfer for that transformed support. Encode a coordinatewise carry vector by an integer and its reachable set by a bit mask. For selected directions \(x,y\) and incoming carry \(g\), the output is \(x\oplus y\oplus g\) and the next carry is \((x\mathbin{\&}y)\mathbin{|}(x\mathbin{\&}g)\mathbin{|}(y\mathbin{\&}g)\). For each ordered pair of directions and output letter, union next carries over all choices, discard empties, then count successor classes. In two lanes the classes are \(\{1,2\}\) and \(\{3,9\}\). In three lanes they are \(\{1,2,8,32,128\}\) and \(\{3,9,33,129\}\). The row matrices are
\[
 B_2=\begin{pmatrix}10&2\\6&8\end{pmatrix},
 \qquad B_3=\begin{pmatrix}52&4\\66&20\end{pmatrix}.
\]
These are the transformed support matrices from Wave 10A. Accounting for the missing top bits of the masked coordinates gives the following **exact raw prefix** numerator, with \(p_e(0)=1\):
\[
 p_e(r)=\frac{C_e(r)}{2^{(3e-2)r}},\qquad
 C_e(r)=2^{2e-1}(1,0) B_e^{\,r-1}(1,1)^\top.
\]
In particular \(C_3(1)=32,\ C_3(2)=1792\), and \(C_3(r+2)=72C_3(r+1)-776C_3(r)\) for \(r\ge1\). The two-lane initial values are 8 and 96 with recurrence coefficients \(18,-68\). The positive eigenvalues give \(p_e(r)=\Theta(2^{-\delta_e r})\), where
\[
 \delta_2=-\log_2((9+\sqrt{13})/16)=0.3440126925\ldots,\qquad
 \delta_3=-\log_2((18+\sqrt{130})/64)=1.1221696693\ldots .
\]
This uses existential cardinality. Counting successful choices of a common top coordinate instead gives mean \(2^{-r}\) in three lanes.

**High end and separated chunks.** A direct subtraction machine has \(2^e\) possible borrow vectors. In a column with mask letters \(a_S\) whose top-lane bit is zero, choose two input bits \(u_L,u_H\). In each lane \(j\) form
\[
 z_j=(u_H\oplus a_{H,j})-(u_L\oplus a_{L,j})-g_j.
\]
Its parity must equal \(d_j\) at that column and the outgoing borrow is \([z_j<0]\). Determinize by unioning successor states. For an MSB-first block with unknown lower input and free terminal state, start from all final states, read high to low and take transition preimages. Its exact density \(p_e^{\rm hi}(r)\) is between \(p_e(r)\) and \(2^e p_e(r)\). A fixed entering borrow translates the uniform residue vector by a constant, so each of the \(2^e\) possible starts has density \(p_e(r)\). With an independent uniform terminal-sign specification the free-terminal union loses at most another constant factor in the mean. The code counts high-end words directly.

| \(r\) | Two-lane low | Three-lane low | Three-lane high, free boundary |
|---:|---:|---:|---:|
| 1 | \(1/2\) | \(1/4\) | \(1\) |
| 2 | \(3/8\) | \(7/64\) | \(43/64\) |
| 3 | \(37/128\) | \(407/8192\) | \(677/2048\) |
| 4 | \(231/1024\) | \(373/16384\) | \(20201/131072\) |
| 5 | \(725/4096\) | \(175369/16777216\) | \(297949/4194304\) |

A low and a high chunk separated by an unread common column have product density \(p_e(l)p_e^{\rm hi}(u)\) when the filter observes only those chunks. Even the projection allowing arbitrary missing mask and difference letters attains this product. One unconstrained column can send any entering borrow vector to any specified outgoing vector by choosing the two top input bits to force the top borrow and using independent mask bits to force the other borrows. Hence changing scan direction or using two ends with the same total number of observed common columns gives the same exponential rejection rate. A filter using the intervening mask information imposes a different test.

For a clipped low prefix, read two lanes for \(\min(r,c)\) bits, then three for \((r-c)_+\). Initialize the third borrow at zero when it starts. This is an exact finite recurrence. A successful bottom prefix offers between one and four possible starts for the high chunk. Independence of upper letters and invariance under the entering borrow give
\[
 p_2(\min(r,c))p_3((r-c)_+)
 \le p_{r,c}\le 4p_2(\min(r,c))p_3((r-c)_+).
\]
The independent borrow calculation checks the homogeneous formula through width 15 and direct word enumeration at small widths. [Prefix counter](prefix.py) · [Exact counts including clipped widths](density.jsonl)

### From the automaton to physical tiles

The primal congruence for cleared labels is
\[
 e\equiv I(C_H-C_L+2^{s_1}x+2^{s_2}y)-G\pmod m.
\]
The signed lower differences obey \(|x|<N,\ |y|<2^h\). Adding \(Imd_0\) recovers the full-word equation modulo \(P\). Write \(L_0=2W+1\), \(V=WN2^h/m\). For **any fixed** odd \(I,J\), uniform \(G,t\) and a uniform graph point, the expected number of primal aliases surviving the modular prefix is \(\Theta(Vp_{r,c})\). To see the lower bound, take \(0\le x<N,\ 0\le y<2^h,\ 0\le d_0<N,\ |e|\le W\). Every such tuple names exactly one \(G\bmod P\) for fixed clears. The low residues are uniform over this rectangle, and the masks are independent uniform at a uniform graph point. The sum of the probabilities is exactly \(N^2 2^h L_0 p_{r,c}/P\). Enlarging each lower signed range uses at most four residue rectangles. Distinct \(e,d_0\) for a fixed \(G,x,y\) are impossible here since \(2W<m\) and \(I\) is odd.

At the full cut \(V=\Theta(1)\). If the shortest nonzero primal sup length after scaling by \((W,N-1,2^h-1)\) is \(\ell\ge\eta>0\), packing bounds the total aliases of **every** pair by \(O_\eta(1)\). Thus the mean number of **distinct** prefix-surviving pairs per tile is \(\Theta_\eta(N^2p_{r,c})\). This assertion averages over \(G,t,\text{tile}\). In particular some fixed growing stride attains the lower exponent. The proof does not presume that primal remainders are independent uniform coordinates on a fixed production tile. To insist on a growing stride one may discard \(\|G\|_P<2^{n/2}\), whose contribution to the pair probability is at most \(O(2^{-n/2})\).

The clipped cut has a related lower bound. For a positive fraction of odd \(I\), \(\ell\ge\eta V^{-1/3}\), hence any pair has \(O_\eta(V)\) aliases and the mean distinct passing fraction is \(\Omega_\eta(p_{r,c})\). For the length bound put \(\tau=\eta V^{-1/3}\). Nonzero \((x,y)\) in the \(\tau\)-scaled box have nonzero \(2^{s_1}x+2^{s_2}y\bmod m\) by band spacing. A uniform odd unit sends such a residue uniformly over its valuation class. Its probability of lying within \(\tau W\) of zero is \(O(\tau W/m)\), or zero when that valuation is too high. There are \(O(\tau^2 N2^h)\) digit pairs here, since both shrunken digit widths grow. The expected exceptions are \(O(\eta^3)\). The zero digit pair has no nonzero noise in the box. Small \(\eta\) and packing give the claim. One can also exclude small inverse or forward multipliers at negligible measure. At linearly clipped cuts the lattice volume itself forces \(\ell=O(V^{-1/3})\).

In the following table \(K=k/s,F=r/s\). The required rejection is \(7.5s\) bits because the original fiber has \(2^n\) points. The last column gives the best global exponent allowed by these **lower bounds** for an index that writes an \(8^r\) table per tile and materializes all passing pairs. It minimizes \(\max(64-2K+3F,\ 64-\delta_2\min(F,c/s)-\delta_3(F-c/s)_+)\).

| \(K\) | Global candidate exponent at \(F=0.4K\) | \(F\) needed to reach 56.5 | Largest \(F\) for per-tile \(8^r\) at budget | Optimized exponent |
|---:|---:|---:|---:|---:|
| 10 | 59.51132 | 6.68348 | 4.16667 | 58.55544 |
| 11.37 | 59.96245 | 7.63349 | 5.08000 | 58.58540 |

At \(K=10\) the first entry means \(N^{1.55113\ldots}\) distinct pairs per tile. At native \(k=10,r=4\), the independent-displacement single-offset expectation is **23,872** pairs out of 1,048,576. The production tile has 23,841 at offset zero. The exact two-window suffix reporter costs \(O^*(N+8^r+Z_r)\) for *two* lanes. At \(r=0.4k\) those lanes alone leave exponent \(2-0.4\delta_2=1.86239\ldots\) in the independent model. The three-lane table in the comparison is already optimistic. A cascade that hands the first passing list explicitly to the second stage incurs its size. Sharing a precomputation across tiles or combining stages before reporting changes this accounting. [Wave 8A reporter](../xsetseed_astra_w8_zeta/REPORT.md)

The low-completion join has a separate balance. For **fixed** clear-coordinate translations, a common low coordinate fixes both top prefixes. In each of the two lower lanes the independent masks make the two translated digits uniform, so the mean number of matched low witnesses per pair is \(2^r/2^{2r}=2^{-r}\) at the full cut. This also follows from the physical alias count by counting witnesses instead of distinct prefixes. An index that emits \(N2^r\) low records and visits each witness collision therefore incurs \(\Omega(N2^r+N^2 2^{-r})=\Omega(N^{3/2})\) in this model. The exact trie below removes that low-record expansion. Its cost moves to suffix construction and distinct pair proposals.

## A uniform upper bound on the actual existential output

Fix a full decoded difference \(\Delta=Y_H-Y_L\bmod P\). Its allowed values number \(L_0\), for every \(I,G\). Partition the \(c\) bottom columns into two-lane blocks and the \(h\) common columns into three-lane blocks. On an \(r\)-bit block let \(D=2^r\), and fix the effective increments \(\mathbf d\) including the entering carries. The left lane words \(\mathbf x\) give \(y_i=x_i+d_i\bmod D\). Keep as a signature the \(e-1\) XORs with lane zero on **each** side and the \(e\) outgoing wrap indicators \([y_i<x_i]\). If adding the entering carry made an effective increment equal to \(D\), its known extra carry is restored. Define \(P_e(r)\) as the maximum signature count over \(\mathbf d\), divided by \(D^e\).

For a fixed increment, the raw subtraction machine above counts these signatures exactly. Read the \(2(e-1)\) mask bits, keeping the set of possible borrows. At the end count the individual possible terminal vectors in each set. A particular mask word and terminal vector is counted once, irrespective of its number of witnesses. This gives integer matrices \(M_d\), one per column of increment bits, and signature count \({\bf e}_{\{0\}}^\top M_{d_0}\cdots M_{d_{r-1}} v\) with \(v(S)=|S|\). There are 14 reachable nonempty sets for two lanes and 68 for three. Cache the two half-products of this expression. Permuting lanes changes the reference XORs by an invertible map. Complementing both words in one lane replaces its increment by its negative and bijects the signatures. It suffices to look at sorted increments from \(0\) to \(D/2\). The last three-lane maximum checks **180,007,425** representatives.

| \(r\) | \(\max\) two-lane images out of \(2^{2r}\) | \(\max\) three-lane images out of \(2^{3r}\) |
|---:|---:|---:|
| 6 | 1,918 | 236,920 |
| 7 | 6,326 | 1,817,800 |
| 8 | 20,854 | 13,962,632 |
| 9 | 68,726 | 107,157,112 |
| 10 | 226,502 | 823,240,008 |
| 11 | 746,518 | 6,323,599,352 |

At width eleven the maximizing representatives include \((614,819)\) and \((569,796,882)\). At width six the results reproduce \(959/2048\) and \(29615/32768\) from the earlier reciprocal-multiplicity enumeration. An independent program generates the full integer signatures for **every** increment through width three. [Signed block counter](collisions.cpp) · [All maxima and witnesses](signed.jsonl) · [Independent check](signed_check.py) · [Wave 4A block count](../xsetseed_astra_w4_setjoin/REPORT.md)

To globalize the count, first fix all left word bits outside the \(2k+h\) band positions. Guess the entering addition carry at the start of each of the three physical bands, at most eight possibilities. Traverse the aligned columns, starting the shorter band at \(c\). In each block the increments are now known from the previous outputs and \(\Delta\). Its signature specifies both sides' local masks and enough to propagate the carries. Once the band-end carries are known, the right outside bits follow from \(\Delta\) and the fixed left outside bits. Thus the signatures determine both cleared words and both pairs of masks, equivalently both low output anchors. Counting inconsistent initial carries only enlarges the bound. With \(j=11\), the number of anchor pairs that can realize this one \(\Delta\) is at most
\[
 8\,2^n P_2(j)^{\lfloor c/j\rfloor}P_3(j)^{\lfloor h/j\rfloor}.
\]
This count handles the apparent dependence of the upper band's incoming carry on later aligned bits in the lower band. The carry guess is paid once per band.

For a uniform target graph point each low pair has probability \(1/m^2\). Multiply by the \(P\) graph points and the \(L_0\) possible differences. In units \(s=n/64\) the uniform existential upper exponent for \(10s\le k\le15s\) is therefore
\[
 34+(2-\epsilon_3)10+(2-\epsilon_2)(k/s-10),\qquad
 \epsilon_2=0.2263802253\ldots,\quad \epsilon_3=0.0401728346\ldots,
\]
where \(\epsilon_e=-\log_2(P_e(11))/11\). This gives the upper bounds in the opening paragraph and a crossover at **11.63604871** for this upper certificate. Wave 10A's *lower* wall for explicit existential outputs is at **12.24741861**. Between these cuts the two bounds leave a gap. At the requested \(11.37\), the joint-mean exponent \(55.04701\) and the all-parameters upper exponent \(56.02813\) both fit.

![Expected existential output exponents across normalized physical cuts](output-bounds.svg)

## What a random physical tile does to suffix tables

Let \(A\) be a uniformly random affine \(k\)-flat in \(\mathbb F_2^m\) in this paragraph only, where \(m\) is a **bit dimension**. Let \(H\) be any fixed permutation of that space. With probability \(1-2^{-\Omega(m)}\), **simultaneously for every subset of \(d\) output coordinates and every value on them**, its fiber in \(H(A)\) has at most
\[
 2^{(k-d)_++O(\sqrt m)}
\]
points. When \(d-k=\Omega(m)\) the bound improves to \(O(1)\).

For a particular value, its inverse image has \(2^{m-d}\) elements. Any ordered affinely independent \((u+1)\)-tuple belongs to \(A\) with probability at most \(2^{-(m-k)(u+1)}\). Fix its first point, then include its independent differences using the ratios \((2^k-2^i)/(2^m-2^i)\). A fiber of size at least \(2^u\) contains at least \(2^{u(u+1)}/4\) such tuples, by successively avoiding the preceding affine span. Thus the probability of any bad fiber at depth \(d\) is at most \(4\,2^{m+d+(k-d-u)(u+1)}\). Choose \(u=\lceil(k-d)_++3\sqrt m\rceil\), or a sufficiently large constant when \(d-k=\Omega(m)\), and sum over \(d\). Values \(u>k\) are trivial. The proof needs no independence between elements of the decoded list.

This applies directly to the physical zero-top decoder with bit dimension \(n-k\), including nonlinear \(J\). For a uniformly random full-rank observation, its kernel and annihilator are uniform \(n\)-spaces in \(2n\) bits. Projection of the kernel onto either side's \(n-k\) low bits fails to be surjective with probability \(O(2^{-k})\), by counting nonzero annihilators supported there. A nonzero kernel vector with both low words zero has probability \(O(2^{2k-n})\) by the same first moment. Off these exceptions, the private kernels have dimension \(k\) and inject into their own low words. Independent changes of basis on the two low-word spaces act transitively on pairs of their \(k\)-subspaces. A uniform target and tile supply the affine translates, equivalently use a uniform ambient translation and average over the tile partition. This proves the random-flat marginal for each side. It also gives fixed physical observations with the stated property on a large fraction of target/tile pairs.

**Literal residual languages.** Keep the actual five normalized fields \((q,p_1,p_2,A,B)\), or any records retaining the explicit \(D=k+h\) mask bits. Let a right prefix's residual language be its set of actual remaining raw tuples, with identical sets shared. A literal table pairs each such right language with each distinct left suffix. Choose the cut in any coordinate order where roughly half of the \(D\) mask bits have been read. This works even for an ordering chosen after seeing both lists. Reading whole columns overshoots by at most one bit. Put \(c=k-h\). On the high-probability event above, a fixed prefix and a fixed suffix each occur on at most \(B_*=2^{c/2+O(\sqrt n)}\) rows by their mask bits alone.

In any supplied right group \(R'\) there are at least \(|R'|/B_*\) prefixes. If several have the same nonempty residual language, choosing any one suffix in it shows there are at most \(B_*\) of those prefixes. Any left group \(L'\) has at least \(|L'|/B_*\) suffixes. The table for that group pair has at least \(|L'||R'|/B_*^3\) entries at this cut. Thus for complete lists the lower exponent is
\[
 2k-\tfrac32c-O(\sqrt n)=(k+3h)/2-O(\sqrt n).
\]
It is \(2k-o(k)\) at the full cut, \(20.685s-o(n)\) at \(11.37s\), and \(22.5s-o(n)\) at \(15s\). The same inequality sums over blocks that **materialize** these raw Cartesian tables, even with different orders in different blocks. Their covered pair area matters. It does not charge a reporter for omitted blocks or for a quotient by actual predicate equivalence.

The assertion “\(\Omega(N)\) at every cut” fails already in the first column, where at most 32 right prefixes exist. At the other end a well-conditioned full-cut fundamental basis can be chosen with bounded normalized column lengths by fixed-dimensional lattice reduction and bounded determinant, leaving only \(O(1)\) possible upper quotients and last letters. Native \(k=10\) production has 32 residual languages after one bit and 48 after nine, versus 1,024 at the midpoint.

| \(k\) | Balanced column subsets per multiplier | Minimum literal entries, production | Minimum literal entries, denominator |
|---:|---:|---:|---:|
| 9 | 252 | 261,120 | 260,608 |
| 10 | 252 | 1,047,552 | 1,046,528 |
| 11 | 504 | 4,190,208 | 4,173,848 |
| 15 | 32 sampled | 1,072,889,856 | 1,067,361,550 |

The first three rows enumerate every column subset with mask imbalance at most two. They compare the actual signed raw suffixes, including the high integer parts of \(p_1,p_2\). The last row uses all 32,768 anchors per side and samples the cuts. [All-cut audit](languages.py) · [Extremizers and endpoint counts](languages.jsonl)

**Independent cleared-word/mask products.** The clear has \(D_C=n-2k-h\) bits and the masks have \(D=k+h\). Two distinct points of the random affine flat are uniform distinct ambient points. After any fixed decoder permutation their chance of equal projection on \(d\) bits is at most \(2^{-d}\). The expected fraction of labels with a clear collision or a mask-pair collision is at most \((N-1)(2^{-D_C}+2^{-D})=2^{-\Omega(n)}\) throughout \(10s\le k\le15s\). Markov gives exponentially few such labels as a fraction, with high probability.

A product group containing a label unique in both projections has size one. A second clear would repeat its mask, and a second mask would repeat its clear. Hence a rectangular cover by the Wave 10A independent products at the **original physical cut** needs a singleton pair-piece for every pair of doubly unique labels, or \((1-o(1))N^2\) pieces. On both native \(k=10\) lists all 1,024 anchors were doubly unique and all 34 cleared dimensions were attained. At \(k=15\) the two counts were 32,700 and 32,668, both with cleared rank 24. This prices decomposition into products of physical clears and masks. Recoding a correlated field into extended digits can change the problem.

## Deterministic raw-prefix expansion has a matching obstruction

On each side a deterministic top digit has the form \(T=D_S+J(B_S\oplus P_{\rm opp})\bmod N\). Here \(D_S\) is the carry from the low product, \(B_S\) is the own raw top, and \(P_{\rm opp}\) the opposite affine contribution. Revealing \(f\) low bits of the opposite raw top leaves residual width \(r=k-f\). At this residual cut, relax the top and the two lower decoded bands to **independently arbitrary** words. Let \(E_r\) be the resulting pair event. Its full-word condition reduces modulo \(m_r=2^{n-r}\) because the top can absorb any remaining quotient. Free positions are exactly the union of the top \(r\) bits and their shifted copies. These binary envelopes are nested on each actual graph point, so \(E_r\subseteq E_{r+1}\). This nesting concerns physical boxes before any lattice approximation.

**Model.** A recursive block fixes equally many low bits of the two opposite raw tags. It may choose its depth after inspecting its lists, jump over depths, use exact membership in \(E_r\), and stop at its own depth. A stopping block that relies on this predicate visits the pairs in \(E_r\). Continuing below a cut by explicit expansion charges the anchor incidences in the finer blocks. Different original labels paired with different opposite prefix values are distinct incidences. The claim is about this accounting, including nonuniform choices inside the same tile.

Let \(r_*=\lfloor a/4\rfloor\), \(R=2^{r_*}\), \(m_*=P/R\). At this residual cut both lower windows have width \(r_*\). For all but \(O(1/R)\) of odd \(I\), independently varying digits \(0\le x,y<R/4\) give disjoint circular radius-\(W\) intervals around \(I(2^{s_1(r_*)}x+2^{s_2(r_*)}y)\bmod m_*\). Indeed an overlap forces one of \(O(R^2)\) nonzero small signed differences within \(2W\). Band spacing and the valuation bound give total probability \(O(WR^2/m_*)=O(1/R)\). In particular the multipliers can simultaneously be well-conditioned at \(k=10s\).

For such a fixed \(I\), **every** \(G,J\) gives
\[
 \mu=\Pr(E_{r_*})=\Theta(1/R)
\]
on an independent ambient pair. For the upper bound, the actual full difference \(I(Y_H-Y_L)-G\bmod m_*\) must lie within \(W\) of a center with each signed digit of magnitude at most \(2R\). It is uniform even conditional on one entire branch, since the other is uniform. Both conditional row and column acceptance probabilities are therefore at most \(C/R\). For the lower bound the two lower digits of \(Y_L\) both lie in the middle half of their ranges with constant probability. This event is independent of the uniform actual difference. Vary **only the left** digits by the \(R/4\) offsets above, leaving the opposite lower digits fixed. Their disjoint intervals have measure \(\Theta(WR^2/m_*)\). The free top supplies the exact circular lift.

Construct a physical chart with arbitrary independent affine injections of \(p,q\) into their own \(n-k\) low words, uniform random own top linear maps, and invertible cross top maps, which may be the identity. Extend the two private low bases with the same \(n-2k\) outer labels in independent complements. Both full word projections are bijections, so these charts are kernels of full-rank observations with invertible halves. Average over uniform ambient translation, equivalently over target and tile/index translations.

Fix a canonical \(r_*\) block of \(R\) rows and \(R\) columns inside one larger tile. Each side's residual low word is uniform. Two different indices on one side are distributed as two independent residual low words conditioned on their original \(n-k\) low coordinates being distinct. This follows from uniform affine injection in those low coordinates and the independent affine own top values. The opposite prefix is fixed throughout the block. The two sides use independent maps. Thus two different edges sharing a row have joint probability \(O(R^{-2})\) by the conditional row bound and conditioning on distinct low coordinates, a factor at most \(1/(1-2^{-(n-k)})\). The same holds for a shared column.

Consider the bipartite graph of \(E_{r_*}\) inside the block. Its edge count \(Z\) has \(\mathbb E Z=\Theta(R)\), and its degrees satisfy \(\mathbb E\sum_v d_v^2=O(R)\) by the incident-edge bounds. It has a matching of expected size \(\Omega(R)\). For a fixed graph, give the edges independent random priorities and keep the minimum at both endpoints. The selected edges form a matching with mean \(\sum_{ij\in E}1/(d_i+d_j-1)\ge Z^2/\sum_v d_v^2\). Cauchy–Schwarz once more over the chart gives the stated expectation, defining the ratio to be zero for an empty block.

Charge one operation per edge of this matching. If a containing block stops at \(r\ge r_*\), nesting forces it to visit that edge. If the algorithm refines below \(r_*\), the disjoint edges require distinct anchor incidences there. Different canonical blocks of the original tile have distinct pairs and distinct tagged incidences of a given side. Summing over the \(2^{n-2r_*}\) canonical blocks gives \(\Omega(2^{n-r_*})\) expected total work. Averaging fixes a full-rank observation with this uniform-target lower bound. It holds for each original \(10s\le k\le15s\), with the same balanced residual width. It permits arbitrary growing \(J,G\) and a \(1-O(1/R)\) fraction of first multipliers. The classical balanced box bound attains this exponential order. The true deterministic predicate can be much sparser than the matching. Algorithms that reason jointly about the two actual top digits, use another emptiness certificate, or implicitly share the finer incidences can escape this theorem.

## Constructive reporters and finite checks

### All aliases with a reusable prefix trie

The homogeneous lattice in remainder coordinates is \(u_0+I(2^{s_1}u_1+2^{s_2}u_2)=0\bmod m\). The horizontal coordinates of a matched right-minus-left remainder are \(-x,-y\) for the physical signed digit differences. Let \(D\) be a dual basis divided by \(m\) in the unary remainder convention of Wave 7B and \(U=D^{-1}\) its primal basis. For a side with full phase \(L=IC-G{\bf1}_{H}\), put
\[
 p=(L\bmod m,0,0)^\top-U\lfloor D(L\bmod m,0,0)^\top\rfloor,\qquad
 q=[K_1(p_0-L)+2^{s_1}p_1+2^{s_2}p_2]/m\bmod N .
\]
The quotient is integral by the primal congruence. The right-minus-left remainder plus a lattice shift \(v=Uz\) ranges over the required coset. Shifting the right remainder by \(v\) adds \([K_1 v_0+2^{s_1}v_1+2^{s_2}v_2]/m\) to its \(q\). Equivalently subtract these translations from the left once per query. A witness exists at that shift iff the two lists share a point
\[
 ((T-q)\bmod N,\ p_1+(T\oplus A),\ p_2+((T\gg c)\oplus B))
\]
and \(|p_{0,H}-p_{0,L}|\le W\) after translation. Subtracting the two lower coordinates gives the signed digit differences. The first coordinate fixes the full top difference modulo \(N\), exactly the remaining lift to the circular noise.

For \(w=(W,N-1,2^h-1)\) each shift coefficient obeys \(|z_j|\le\lceil\sum_i|D_{ji}|w_i\rceil\), since the remainder difference has coefficients strictly between \(-1\) and \(1\). Enumerate these shifts and intersect with the measured coordinate ranges of the actual lists. Bin the right coordinates in integer cells of widths \(W+1,N,2^h\). Only neighboring cells can contribute. The right trie in an occupied cell stays fixed across all offsets.

Read a common bit of \(z=(T-q)\bmod N\) low first. Each branch stores three carries for forming \(T=q+z\), \(p_1+(T\oplus A)\) and \(p_2+((T\gg c)\oplus B)\). Compare the two lower output bits at every active position and start the third lane at column \(c\). Thus the pair machine has 64 states. For each right trie node and each queried left suffix cache the 64-bit set of entering states that admit a descendant. Its recurrence unions transition preimages over its children. A query follows a child only when its remaining suffix is reachable. At prefix width \(f\), the full-universe table bound per indexed list is \(O^*(8^{\min(f,c)}32^{(f-c)_+})\), obtained by multiplying the right-prefix and left-suffix alphabet sizes at each depth. Memoization builds only queried entries. The prototype uses a direct check for cells with at most eight labels. After prefix recovery it checks the exact noise, the signed digit ranges, and the complete three-borrow predicate, then deduplicates pairs. This reporter constructs zero low-completion records per anchor. Its measured offset, suffix and candidate costs are all charged. [Implementation](existential.cpp) · [Geometry and chart driver](audit.py) · [Unary-coordinate derivation](../xsetseed_astra_w7_primal/REPORT.md)

There is also an exact full-width version of the suffix bound. Index the right noise coordinate in a range tree and split each left interval into \(O(\log N)\) canonical lists. Group each right list by the integer quotients \(\lfloor p_1/N\rfloor,\lfloor p_2/2^h\rfloor\). Only nine quotient differences are possible, since the remaining integer additions produce one carry each. Set the terminal state mask to require equality of each quotient plus its respective final carry. The first coordinate wraps. The same preimage recurrence now reports precisely the signed, noise-compatible pairs. For \(O(1)\) offsets its work is \(O^*(N+Z+\sum_{g,j}P_{g,j}S_{g,j})\), where the last sum is over the actual assigned lists, levels and terminal classes, using distinct right prefixes and left suffixes. The range tree counts each anchor polynomially often and each surviving path has an output descendant. This gives an input-dependent extension to correlated clears with small suffix tables. The finite prototype below uses shorter tries and the signed fallback.

| Multiplier | \(k\) | Tested label pairs | Left offset queries | Suffix entries | Proposals | Exact existential pairs |
|---|---:|---:|---:|---:|---:|---:|
| Production | 9 | 262,144 | 22,016 | 21,134 | 223,315 | 112 |
| Production | 10 | 1,048,576 | 132,096 | 8,192 | 5,982,387 | 1,714 |
| Production | 11 | 4,194,304 | 745,472 | 2,048 | 182,900,468 | 23,181 |
| Production | 15 | 256 | 326,016 | 920 | 2,215,376 | 92 |
| Denominator | 9 | 262,144 | 288,256 | 0 | 1,080,903 | 98 |
| Denominator | 10 | 1,048,576 | 1,942,528 | 47,356 | 11,641,255 | 1,565 |
| Denominator | 11 | 4,194,304 | 7,438,336 | 16,360 | 105,018,090 | 21,904 |
| Denominator | 15 | 256 | 834,592 | 480 | 4,094,267 | 86 |

Every reported **set** equals an independent sort-and-sweep over actual complete branch words, including 26 small tiles at widths 12–24. Native \(k=9,10,11\) use full tiles. Native \(k=15\) uses 16 sampled anchors per side for this all-alias existential sweep. At \(k=10\) the right-cell trie table on production is small, yet many translated queries submit the same labels under different offsets. A small table alone did not deliver \(N^{1.25}\). [All-alias results](existential.jsonl)

The independent zero-offset prefix audit gives the following counts. Rows through \(k=11\) use every anchor pair. The \(k=15\) row uses a separate 384-by-384 sample. “Model” applies \(p_{r,c}\) to that many pairs. The final column uses complete signed differences and exact noise at offset zero.

| \(k\) | \(r\) | Model distinct prefix pairs | Physical prefix pairs, production / denominator | Physical prefix witnesses, production / denominator | Full signed pairs, production / denominator |
|---:|---:|---:|---:|---:|---:|
| 9 | 3 | 13,024 | 13,010 / 12,985 | 32,740 / 32,738 | 38 / 1 |
| 10 | 4 | 23,872 | 23,841 / 23,735 | 65,486 / 65,174 | 187 / 4 |
| 11 | 4 | 182,336 | 183,379 / 182,239 | 526,954 / 523,418 | 737 / 41 |
| 15 | 6 | 13,322.25 | 13,330 / 13,283 | 74,768 / 73,626 | 8 / 4 |

This audit groups by the common low coordinate, counts collisions before deduplication, and checks sampled pairs by an independent per-pair top walk. The \(k=10\) production tile has 187 full signed pairs at offset zero and 1,714 across all offsets. [Measurements at every tested depth](prefixes.jsonl) · [Audit](prefixes.cpp)

### Deterministic exact-box index

Partition the left and right labels by their **actual** opposite raw prefix contributions. In each pair of groups one partially expanded cleared phase per label suffices. For residual width \(r\), build the exact circular interval union for every signed lower difference
\[
 I(2^{s_1(r)}x+2^{s_2(r)}y)+[-W,W]\pmod {m_r},
 \quad |x|<2^r,\quad |y|<2^{\min(r,n-2b)} .
\]
Sort and merge inclusive intervals. An array indexed by leading difference bits gives the first possible interval and a short exact scan finishes membership. A low-memory implementation can binary-search the same sorted endpoints. For each group, pack up to 64 right labels into one machine word. Each dual axis \(q\) gives a necessary circular arc of radius \(|q|W+\sum_j |qI2^{s_j}|_{m_r}(2^{h_j}-1)\), using its signed representative from the dual basis. Intersect axis-bin bit masks, check the exact union, reconstruct both physical full words and test the interval and seed. A pair belongs to exactly one pair of groups. Wrapped bins and equality at the interval boundary are included. Right panels and bit masks give a finite-width speedup. Their asymptotic work must count every panel inspected.

Here both runs of each original native tile use production \(J,G\). The denominator inverse is \(31489458901606399\). The table uses the residual-7 run on the original unplanted charts. Times in seconds include C++ construction of the shared exact interval index and the reporting pass. Python chart generation and lattice reduction are outside both timed loops. The oracle scans every deterministic chart pair and independently evaluates the inverse shift. The recorded matching is the sum of greedy matching sizes **inside the prefix blocks**.

| Multiplier | \(k\) | Expanded records | Exact box pairs | Matching | Deterministic pairs | Index + report / oracle seconds |
|---|---:|---:|---:|---:|---:|---:|
| Production | 9 | 4,096 | 8,016 | 1,645 | 0 | 0.013 / 0.001 |
| Production | 10 | 16,384 | 32,314 | 6,573 | 0 | 0.016 / 0.003 |
| Production | 11 | 65,536 | 129,436 | 26,445 | 0 | 0.023 / 0.011 |
| Production | 15 | 16,777,216 | 33,289,630 | 6,775,964 | 5 | 3.010 / 2.763 |
| Denominator | 9 | 4,096 | 1,023 | 702 | 0 | 0.010 / 0.001 |
| Denominator | 10 | 16,384 | 4,173 | 2,724 | 0 | 0.011 / 0.003 |
| Denominator | 11 | 65,536 | 16,461 | 10,885 | 0 | 0.011 / 0.011 |
| Denominator | 15 | 16,777,216 | 4,227,686 | 2,789,652 | 2 | 0.367 / 2.747 |

At \(k=10\) the production matching at residual width seven already exceeds the finite input benchmark \(2^{12.5}\approx5,793\). At \(k=15\), residual width eight reduced records to 8,388,608 and increased the exact box counts to 267,389,184 and 8,486,869 on the same two tiles. Warm or cold timings alone do not establish a better exponent. Each of eight additional planted tiles recovered its planted seed at a randomized row and column, with scrambled cross maps and own top contributions. Two complete prefix blocks per native run are checked against direct interval-union membership for every pair, with independent signed-digit enumeration on a selected pair in each. [Index](tiles.cpp) · [All 24 native comparisons, timings and operation counts](native.jsonl)

The full small-width solver visits every tile including each shared completion. Its reference enumerates every **forward** seed and evaluates the observation independently. Odd widths use an observation with both halves singular. Two first-multiplier families are checked at each width. These whole graphs use the bit-reversal observation, while the native and small existential tests use affine private low-word generators.

| \(n\) | \(k\) | Tiles per graph | Shared bits | Seeds, production / denominator |
|---:|---:|---:|---:|---:|
| 12 | 2 | 256 | 0 | 2 / 3 |
| 13 | 2 | 512 | 0 | 0 / 0 |
| 14 | 2 | 1,024 | 0 | 1 / 1 |
| 15 | 2 | 2,048 | 0 | 3 / 2 |
| 16 | 3 | 1,024 | 0 | 1 / 0 |
| 17 | 3 | 4,096 | 1 | 0 / 1 |
| 18 | 3 | 4,096 | 0 | 1 / 3 |
| 19 | 3 | 16,384 | 1 | 1 / 1 |
| 20 | 3 | 16,384 | 0 | 1 / 2 |
| 21 | 3 | 65,536 | 1 | 1 / 3 |
| 22 | 3 | 65,536 | 0 | 1 / 2 |
| 23 | 4 | 65,536 | 1 | 3 / 1 |
| 24 | 4 | 65,536 | 0 | 2 / 2 |

Totals are **615,936 tiles**, 190,971 deterministic interval passes, 67,100,672 forward seeds checked, and 38 exact solutions across 26 graphs. The native runs cover individual tiles. [Whole-graph results](small.jsonl)

## What batching changes for OV

There is a counting extension for **row-routed pair-preserving** reductions. Suppose \(b_0\) independently described tiles of side at most \(S=2^{k'}\) each cost at most \(B\) description bits. Use \(d\) diagnostic columns that recover a source vector, allowing an independent choice of their \(d\) column indices in each tile. A source row may select one vertex in any tile. After descriptors and diagnostics are fixed there are at most \(b_0S\) row profiles. For \(b_0S\le2^d\), the fraction of \(L\)-element source lists represented is therefore at most
\[
 2^{b_0(B+dk')}\frac{\binom{b_0 S}{L}}{\binom{2^d}{L}}
 \le 2^{b_0(B+dk')-L(d-k'-\log_2 b_0)}.
\]
Absent diagnostic vertices can be allowed at cost \(d\log_2(S+1)\) per tile in place of \(dk'\). If each row combines up to \(w\) selected vertices by a fixed decoder, replace \(b_0S\) in the binomial by \((1+b_0S)^w\), counting ordered selections with a blank. Hence a sublinear description budget does constrain small batches. With one routed vertex, \(k'+\log_2 b_0\) must supply essentially \(d\) bits when \(b_0(B+dk')=o(L)\). Growing fanout, arbitrary pair routing, instance-specific external decoders, and decision reductions have different information budgets. The physical sparse-list OV embedding in Wave 10A also uses a selected hard target. Neither count transfers its worst-sparse-list hypothesis to the uniform-target running time of a full tile. [Original single-tile capacity and sparse OV reduction](../xsetseed_astra_w10_disjoint/REPORT.md)

## Reproduction

Run from this directory with Python 3.10+ and a C++20 compiler supporting 128-bit integers. The neighboring geometry, chart header and parameter generators are read-only dependencies. The native measurements used one CPU thread on an AMD Ryzen 7 7800X3D with GCC 16.2.1. Integer counts are reproducible. Timings depend on the host.

~~~sh
export TMPDIR="$PWD"
c++ -std=c++20 -O3 -Wall -Wextra -Wno-misleading-indentation tiles.cpp -o .tiles
c++ -std=c++20 -O3 -Wall -Wextra -Wno-misleading-indentation existential.cpp -o .existential
c++ -std=c++20 -O3 -Wall -Wextra prefixes.cpp -o .prefixes
c++ -std=c++20 -O3 -Wall -Wextra collisions.cpp -o .collisions

python -B prefix.py 3
./.collisions 6
python -B audit.py gate

python -B prefix.py 15 > density.jsonl
./.collisions 11 > signed.jsonl
python -B signed_check.py > signed_check.jsonl
python -B audit.py small > small.jsonl
python -B audit.py existential > existential.jsonl
python -B audit.py prefixes > prefixes.jsonl
python -B audit.py native > native.jsonl
python -B languages.py > languages.jsonl
~~~

The remaining algorithmic question is whether a reporter can combine the upper and lower constraints **before** enumerating prefix pairs, constructing a raw suffix cross-product, or expanding true opposite-tag incidences. The results above settle the costs of those representations. General target-aware indexes and direct deterministic seed reporters remain possible.
