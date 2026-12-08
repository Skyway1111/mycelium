# Wave 10A · Adaptive reporting and the information in a physical tile

**A complete physical tile can have two varying masks and a growing cleared word and still admit an exact $O^*(N+Z)$ reporter.** For well-conditioned first multipliers, one such construction gives a uniform-target all-seeds solver in $O^*(2^{54n/64})$ at $k=10n/64$ on an explicit family of full-rank observations. A second construction works on strengthened Wave 5A denominator lines, including clipped cuts, for every stride and arbitrary subsets of its labels.

**There is an unconditional output-size barrier at the larger cuts.** For $n=64s$, $10s\le k\le15s$, the mean total existential output over a uniform odd inverse first multiplier, uniform stride and uniform target is
\[
 \Theta\!\left(2^{34s}\left(\frac{18+\sqrt{130}}8\right)^{10s}
                    \left(\frac{9+\sqrt{13}}4\right)^{k-10s}\right).
\]
Consequently some growing parameters force more than $2^{113n/128}$ expected explicit reports when $k/s>12.247419$ with constant slack. At $k=15s$ the exponent is $61.05824n/64$. The corresponding deterministic interval output has mean exactly $2W+1$. The output obstruction leaves both the full cut $10s$ and the clipped cut $11.37s$ open.

**Arbitrary OV lists and structured feature dimension have different answers.** A physical cleared word attains binary affine-hull dimension at least $7\lfloor k/3\rfloor$ at the full cut. Nevertheless a single tile universally embedding arbitrary lists of $L$ distinct $d$-bit vectors by vertex selection needs ambient side at least $2^d$ at logarithmic widths. This holds for both predicates, even with instance-dependent parameters and arbitrary selections. Conversely, one explicit physical chart realizes the same disjointness restriction for *both* predicates. It gives a genuine OV-conditional lower bound in the size of **supplied sparse lists**. Its ambient side is exponential in $d$. The general uniform-target bound for arbitrary full-rank observations remains $113/128$.

## Physical words and cost

Use $P=2^n$, $a=\lfloor(30n+32)/64\rfloor$, $b=\lfloor(27n+32)/64\rfloor$, $A_b(x)=x\mathbin\oplus(x\gg b)$, $I=K_1^{-1}$ and $J=K_2^{-1}$ modulo $P$. The mixer is $F=K_2 A_b K_1 A_a$. The final linear shift is absorbed into $M$. A graph point $(x_L,x_H)$ solves the observation equations. It represents a seed precisely when $F(F^{-1}(x_L)+G)=x_H$.

Write $N=2^k$, $m=P/N$, $h=\min(k,n-2b)$, $c=k-h$, $s_1=n-k-b$, $s_2=\max(0,n-k-2b)$ and $W=2(2^{n-a}-1)$. We work at the stated cuts with three disjoint inverse-shift windows. Each branch fixes $x\bmod m$. Apply $J\bmod m$ and undo $A_b$ with top digit zero. The two lower windows contain masks $A,B'$ and the remaining bits give $C$. Allowing top digit $T$ of the multiplied word to vary gives the unscaled word
\[
 Y(T)=C+mT+2^{s_1}(T\oplus A)+2^{s_2}((T\gg c)\oplus B').
\]
The existential predicate asks whether two independent completions satisfy $\|I(Y_H-Y_L)-G\|_P\le W$. The deterministic predicate supplies the actual two top digits from the chart. Exact seed verification follows. The $n-k$ fixed low **output** bits include the information used to obtain both masks. The window-cleared $C$ itself has $n-2k-h$ available bits. At $n=64,k=10$ the two counts are 54 and 34.

A zero-overlap chart has $P/N^2$ tiles, each with $N$ anchors per side. A uniform point of a uniform target fiber is uniform in the ambient pair of words, since all rank-$n$ fibers have size $P$. The two low words are then independent uniform. The map from a low word to its zero-top $Y$ is a bijection. This proves all one-point averaging assertions below without an independence assumption on anchors in a list. A per-tile input term $N^\alpha$ requires $\alpha<2-a/(4k)$ with constant slack. At $k/s=10,11.37,15$ the thresholds are $1.25,1.34037,1.50$. $Z$ denotes the distinct pairs for the predicate in question. $O^*$ suppresses polynomial factors in $n$. [Synthesis](../../MATH_AND_WAVES.md) · [Wave 8A](../xsetseed_astra_w8_zeta/REPORT.md) · [Wave 9A](../xsetseed_astra_w9_adaptive/REPORT.md)

## Two constructive families

### Well-conditioned multipliers and an independent cleared digit

Suppose the complete lists have the following form. A cleared label is $C=C_S^0+D U$ on side $S$, with the same integer step $D$ on both sides and $0\le U<H_0=2^u$. Independently, the two masks are chosen from a coordinatewise product of local alphabets. A position may carry two independent mask bits. If the alphabet sizes are $b_i$ on each side, require $\prod_i b_i=N/H_0$. The two sides may use different letters of those sizes, including XOR translates. These are conditions on physically decoded lists.

For the cut, let $d_1=N-1,d_2=2^h-1$. Scale the lattice
\[
 e-I(2^{s_1}x+2^{s_2}y)=0\pmod m
\]
by dividing its three coordinates by $(W,d_1,d_2)$. Let $\ell$ be its shortest nonzero sup norm. **For $\ell\ge\eta>0$, all existential pairs can be reported in $O_\eta^*(N+Z)$.**

1. For each of the $2H_0-1$ possible signed differences $U_H-U_L$, absorb the cleared difference into $G$. In the resulting lattice coset enumerate $|e|\le W,|x|\le d_1,|y|\le d_2$. Here $x,y$ are signed high-minus-low window differences. There are $O_\eta(1)$ points by packing translates of an $\ell/2$-cube. Enumeration also takes $O_\eta^*(1)$. For example, LLL-reduce the row basis of the scaled lattice. The Gram–Schmidt lengths are at least $2^{-(i-1)/2}\eta$ by size reduction and the Lovász condition with parameter $3/4$. Its unit triangular factor and inverse are bounded in dimension three. The columns of the inverse basis therefore have $O(1/\eta)$ one-norm. Enumerate the integer coefficients in the box obtained by centering at the negative coset representative times this inverse and extending by these three one-norms. Test the original inequalities exactly. All rational data have polynomial bit length.
2. For each surviving tuple, division of the full-word residual by $m$ fixes $\Delta T\bmod N$ uniquely since $I$ is odd. Read $\Delta T,x,y$ low bit first with a borrow in each lane. Choose the low branch's $T$ bit. The top difference bit and incoming borrow force the high branch's bit. Subtract the two XOR-decoded window bits and their incoming borrows, checking the two wanted parity bits. Start the second lower lane at position $c$. Initial borrows are zero, final lower borrows equal the signs of $x,y$, and the top borrow is unrestricted. This eight-state machine enforces both signed boundaries and top wrap.
3. Insert right mask labels into a trie. For each right prefix at depth $j$ and each possible left suffix store the set of incoming states admitting a match. Take unions of transition preimages from the children. The number of entries per level is at most $\prod_{i<j}b_i\prod_{i\ge j}b_i=N/H_0$. A query follows live children using its reachable state set. Each live node has a reported descendant. This costs $O^*(N/H_0+Z_{\rm mask})$ per tuple, including construction. Identical right suffix subtrees can share their tables.
4. Every emitted mask pair lifts to $H_0-|U_H-U_L|\ge1$ actual pairs. Enumerate those pairs directly. A final pair has one cleared difference and occurs under at most $O_\eta(1)$ aliases for this difference. Thus all table construction costs $O_\eta^*(N)$ and all visits and emissions cost $O_\eta^*(N+Z)$. This charge uses the complete Cartesian product. Arbitrarily deleting different mask subsets in each cleared group loses the lifting argument.

**Physical realization and whole solver.** Choose $K_2=1+m$ so $J=1\bmod m$. In the zero-top $Y$ word put the cleared digit in a free contiguous band and put the independent mask bits in the two windows. Choose local alphabets that are binary affine spaces. Map the low words through $A_b$, an invertible binary map on the low word. This gives a private low $k$-space per side. In $x$ coordinates use each side's index in its own private low space and the opposite index as its top digit. Extend the private bases to low-word bases with $n-2k$ common outer indices. Both word projections of the resulting affine $n$-space are bijections, so it is the fiber of a full-rank observation with invertible halves. Any translation and any outer index XOR-translates the two local alphabets and permutes the complete cleared-digit values, preserving the hypotheses. A supplied chart or this explicit construction suffices.

For $n=64s,k=10s$, independent uniform completed words give mean total existential output at most $N^2(2W+1)$ by counting all completion witnesses. The total input term is $P/N$. Both are $O^*(2^{54s})$. Verify the actual two words for each emitted pair to list every seed, for arbitrary $G$. Well-conditioned growing multipliers exist here. For random odd $I$, a fixed nonzero $v\bmod m$ gives a uniform residue of its 2-adic valuation, with $\Pr(\|Iv\|_m\le T)\le4T/m$ by counting nonzero multiples of $2^{\nu_2(v)}$. For any $(x,y)\ne(0,0)$ with $|x|,|y|\le\eta N$, $2^b x+y$ is nonzero modulo $m$. A union bound costs $O(\eta^3 WN^2/m)=O(\eta^3)$ for fixed small $\eta$ and large $s$. The zero digit pair contributes only the zero noise in this box. A positive fraction of odd multipliers qualify.

There is a geometric limit on using this hypothesis farther out. Pigeonholing an integer box into $m$ residues, or taking two lattice points with the same residue, gives $\ell=O((m/(Wd_1d_2))^{1/3})$ at these growing cuts, where the shrunken side lengths remain at least one. For $k>10s$ the ratio $Wd_1d_2/m$ grows as $2^{2k-20s}$ up to constants. A finite $k=11$ example has a positive measured minimum, while a growing clipped cut with linear excess cannot have $\ell=\Omega(1)$. [Product reporter and exact coset enumeration](product.py) · [Whole-chart checks](product_whole.jsonl)

### Two varying masks and cleared bands on a denominator line

Wave 9A's one-mask proof set the second mask to zero. Its lower digit was then a truncation of the top digit, and one constant cleared difference selected a common rational numerator for both lists. General labels remove both equalities. The following physical family recovers a common numerator by absorbing the cleared data into *extended* digits.

Write $B_0=2^b$ and take a Wave 5A line $QI=P_2B_0^2+B_0r_2+r_1$, $P_1=B_0P_2+r_2$, with prime $Q=2^{2\lfloor a/4\rfloor-o(n)}$, primitive small $r_1,r_2\le\sqrt Q$, $r_1$ odd. Place the same independent $u$-bit cleared digit $U$ directly above both lower bands. Define
\[
 X=(T\oplus A)+NU,\quad V=((T\gg c)\oplus B')+2^hU,\quad E=2^cV-X.
\]
Above the bottom $v$ common positions require $B'=A\gg c$ bitwise. On those $v$ positions the two masks are independent. Thus $X$ has $k+u$ bits and each branch's $E$ lies between $-2^c(2^v-1)-(2^c-1)$ and $2^c(2^v-1)$. Write $X_* =2^{k+u}-1$, $E_*=2^{c+1}(2^v-1)+2^c-1$. To obtain $k$ independent label bits, freeze $u+v$ high mask bits, keep the other first-mask bits and the $v$ private second-mask bits, and supply all $u$ cleared bits. The local alphabet sizes multiply to $N$. The extended bands fit when $k+u\le b$. The same low-word affine chart construction realizes the tile, with the nonlinear unit $K_2=1+m$.

The unscaled word is $mT+2^{s_1}X+2^{s_2}V$. Its difference after scaling by $I$ is within
\[
 E_0=\frac{P2^u}{Q}\left(\frac{r_1}{B_0}+\frac{B_0r_2+r_1}{B_0^2}\right)
\]
of the rational grid point with numerator
\[
 z=QI\Delta T+(P_1+P_2)\Delta X+P_2\Delta E\pmod{QN},\qquad\text{spacing }P/(QN).
\]
This follows by substituting $I/B_0=P_1/Q+r_1/(B_0Q)$ and the analogous formula for $I/B_0^2$. Both $|\Delta X|$ and $2^c|\Delta V|$ are below $N2^u$. Thus $2(W+E_0)<P/(QN)$ permits at most one grid numerator near any stride.

Require that $(P_1+P_2)x+P_2e=0\bmod Q$ has no nonzero solution with $|x|\le2X_*,\ |e|\le2E_*$. Then there is at most one signed $(\Delta X,\Delta E)$ for this numerator. Enumerate the $2E_*+1$ small differences, solve for $\Delta X$ modulo $Q$, check the signed bounds, and recover $\Delta V=(\Delta X+\Delta E)/2^c$. Divide the remaining congruence by $Q$ to obtain $\Delta T\bmod N$. Check the *actual circular word distance*, including equality at $W$. Run the same borrow trie on the extended digits. Past position $k$ the top lane ends and both lower lanes read the private cleared bit. The product of the per-level alphabet sizes is still $N$. For supplied lists of lengths at most $N$, arbitrary deletions and repetitions work in $O^*(N+Z)$ if $E_*=O(N)$. Finite widths with several numerators or tuples enumerate them all and deduplicate the true pairs.

**Compatibility with the Wave 5A good-line requirement.** Modulo $Q$, $(P_1,P_2)=(-r_1/B_0,-(r_1+B_0r_2)/B_0^2)$ is an invertible projective transformation. Distinct primitive candidates in the square have nonzero determinant of magnitude below $Q$, hence distinct rays. Each excluded homogeneous pair removes at most one ray if its two coordinates are below $Q$ and at least one is nonzero. The additional exclusions cost $O(2^{k+u+c+v})$ rays. For completeness, the original good-line count retains $\Omega(Q)$ rays. Among the $\lfloor\sqrt Q\rfloor$ square consider odd $r_1$ and even $r_2$. Removing common odd factors discards at most $Q\sum_{j\ge1}(2j+1)^{-2}+o(Q)$, leaving at least $(1/72-o(1))Q$ by comparison with $1/(4j(j+1))$ and the strict first-term gap. If $S_0=2^{o(n)}$ leading prefixes of length $L=\lfloor a/4\rfloor$ are forbidden, choose a prime between $X_0$ and $2X_0$ for $X_0=\lfloor4^L/(4096S_0^2)\rfloor$ in the good-line construction. At most $4S_0^2Q^2/4^L\le Q/512$ rays contain a nonzero point in two forbidden intervals after the invertible $(P_1+P_2,P_1-P_2)$ transform. These estimates allow the extra exclusions on the same family. [Original line construction](../xsetseed_astra_w5_omegak/REPORT.md) · [Wave 9A strengthened line](../xsetseed_astra_w9_adaptive/REPORT.md)

For $n=64s$, $9s\le k\le11.37s$ and $u=v=s$ up to rounding, $k+u+c+v\le14.74s<15s$. The additional exceptions are $o(Q)$ even if all those cuts must work simultaneously. Also $E_0/W=O(2^{u+a-b}/\sqrt Q)=o(1)$ and $P/(QN)\gg W$. Thus independent mask discrepancies and independent cleared information can both grow linearly with $k$. An arbitrary graph translate can change the mask difference far above the $v$ special positions. This theorem applies to the specified physical lists. A 256-bit certificate checks the complete signed exclusion rectangle through $k=45$ with $u=v=4$. Its finite checks cover transversality and grid separation. [Reporter](structured.py) · [Integer certificate](line.jsonl)

## An output barrier from the actual full-word difference set

Fix two low anchors. Let $S$ be the distinct raw residues $Y_H-Y_L\bmod P$ from their $N^2$ independent top completions. Both a lower and an upper estimate on the mean of $|S|$ follow from an eight-carry automaton. Constants in the estimates are independent of all word widths.

**Recovering signed digits.** At $n=64s,10s\le k\le15s$, $2(2^h-1)<2^{s_1-s_2}$ and $2(N-1)<2^{n-k-s_1}$. Subtract the fixed cleared difference. Reducing successively at the band boundaries determines the signed second lower difference, the signed first lower difference and $\Delta T\bmod N$. There are at most two signed choices for $\Delta T$. Introduce the virtual full lower digit $T\oplus (B'2^c)$, whose bottom $c$ bits are $T\bmod 2^c$. Its signed difference is $2^c$ times the physical lower difference plus the signed difference of those tails. The latter has at most two values given $\Delta T\bmod 2^c$. One raw residue therefore has at most four different virtual difference triples. Conversely a virtual triple gives at most two physical lower differences and thus at most two raw residues. Signed intermediate carries and word wrap have only a constant effect on cardinality.

**Counting virtual triples.** Apply the injective rational linear map $(t,x,y)\mapsto(t,(t-x)/2,(t-y)/2)$ to the virtual triple. Complement the selection bits of the low branch to turn subtraction into summation, translating the full set by a constant. A single branch bit at position $i$ now inserts either zero or $2^i(1,A_i,(B'2^c)_i)$. This follows by subtracting the values at $T_i=0,1$, so fractional constants cancel. The two branch directions are independent and uniform among two types at the bottom $c$ positions and four types at the upper $h$ positions. This assertion averages the two independent uniform zero-top words. Bits at disjoint mask positions are independent.

Let $A_e(j)$ be the expected number of distinct sums modulo $2^j$ in each of the three coordinates for a homogeneous $j$-bit chunk, $e=2$ or $4$ types. For fixed masks in each chunk the number of *integer* sums is between its modular cardinality and eight times that cardinality. Each of the three integer coordinates is in $[0,2(2^j-1)]$. Choose one representative per low-chunk residue and one per high-chunk residue. Adding low plus $2^c$ times high gives distinct integer triples, by reducing first modulo $2^c$ and subtracting the chosen low representative. The upper bound multiplies the two integer cardinalities. Taking expectations and using the preceding physical recovery proves
\[
 \tfrac14 A_2(c) A_4(h)\ \le\ \mathbb E|S|\ \le\ 128 A_2(c)A_4(h).
\]
This also works for an empty bottom chunk with $A_e(0)=1$.

**Exact two-state recurrences.** Encode a carry triple as the three bits of an integer $g\in[0,8)$ and a set of such triples as an eight-bit mask. Initially this mask is 1. For a pair of direction words $v,w$ (three-bit integers $1,3$ or $1,3,5,7$), choose $l,h'\in\{0,1\}$ and set $x=lv,y=h'w$. The emitted residue bits are $o=x\oplus y\oplus g$. The next carry is the bitwise majority $(x\mathbin\&y)\mathbin{|}(x\mathbin\&g)\mathbin{|}(y\mathbin\&g)$. For fixed $(v,w,o)$ union the next carries over all choices and entering carries. Discard the empty set. This determinization counts a profile and a residue prefix exactly once, however many completions realize it.

The two columns in each matrix below count the nonempty successor masks, with multiplicity over the ordered directions and output letter. All masks in one displayed class have the same two counts. These small tables can be reproduced by the three-bit formulas above. The verifier checks every class member and independently enumerates complete integer words through chunk length three.

| Directions | Class 1, class 2 (decimal state masks) | Transition count matrix |
|---|---|---|
| 2 | $\{1,2\}$, $\{3,9\}$ | $\left(\begin{smallmatrix}10&2\\6&8\end{smallmatrix}\right)$ |
| 4 | $\{1,2,8,32,128\}$, $\{3,9,33,129\}$ | $\left(\begin{smallmatrix}52&4\\66&20\end{smallmatrix}\right)$ |

For matrix $B_e$, $A_e(j)=(1,0)(B_e/e^2)^j(1,1)^\top$. Both matrices are positive. Solving their quadratics, or sandwiching the all-ones vector between constant multiples of the positive leading eigenvector, gives $A_e(j)=\Theta(\lambda_e^j)$ with
\[
 \lambda_2=(9+\sqrt{13})/4=3.1513878189\ldots,\qquad
 \lambda_4=(18+\sqrt{130})/8=3.6752192814\ldots .
\]
For example the two exact six-bit numerators are $3{,}677{,}248$ over $4^6$ and $38{,}803{,}488{,}256$ over $16^6$. [Recurrence and raw-word checks](output.py) · [Exact integer counts](blocks.jsonl)

**Turning support into output.** For these fixed anchors choose independent uniform odd $I$ and uniform $G$. Set $L_0=2W+1$ and let $X$ count the members of $IS$ in the circular target interval. Its mean is $\mu=|S|L_0/P$. For distinct residues with difference $v$, overlap requires $\|Iv\|_P\le2W$. Counting nonzero residues of the valuation of $v$ gives probability at most $8W/P$, including the case where its least possible distance already exceeds $2W$. Conditional on $I$, the probability of covering both is at most $L_0/P$ if their arcs overlap. Hence $\mathbb E X^2\le\mu+4\mu^2$ and Cauchy–Schwarz gives $\Pr(X>0)\ge\mu/(1+4\mu)$. The union bound gives the other direction. Since $|S|\le N^2$ and $N^2L_0/P=O(1)$ for $k\le a/2+O(1)$, the probability is $\Theta(|S|W/P)$. Multiply by the $P$ chart points and average over low words to obtain the claimed formula.

The average over $I,G$ fixes some pair giving at least the mean over $t$. The latter expectation is the same for every odd $K_2$ and every zero-overlap chart with the stated distinct anchors. Excluding, for example, either $K_1$ or $G$ within $2^{n/2}$ of zero on the circle changes the normalized average by at most $O(2^{-n/2})$. The bad parameters can be taken growing. In fact $\mathbb E_{G,\mathrm{low}}X$ is independent of $I$. Markov applied to $\mathbb E_{G,\mathrm{low}}X^2$ shows that at least half the odd $I$ admit a stride giving the same exponent, losing at most another factor two in the lower bound. Allowing a $2^{\sqrt n}$ loss gives a $1-2^{-\sqrt n}$ fraction of first multipliers. This prices listing every existential pair tile by tile. In the deterministic test the actual $v$ words at a uniform point are independent uniform, giving exactly $L_0$ expected reports across the entire fiber for every $I,J,G$. A procedure that skips existential pairs and directly finds seeds has a different output requirement.

| $k/s$ | Joint-mean existential output exponent in units of $s=n/64$ |
|---:|---:|
| 10 | 52.77830 |
| 11.37 | 55.04701 |
| $10+(22.5-10\log_2\lambda_4)/\log_2\lambda_2=12.24741861\ldots$ | 56.50000 |
| 15 | 61.05824 |

**Native endpoint.** At $n=64,k=15$ the constants in the proof already give a joint mean exceeding $2^{56.5}$. Here $A_4(10)=463959530091544576/16^{10}$ and $A_2(5)=291936/4^5$. Substitution into $L_0 A_4(10)A_2(5)/(4(1+4N^2 L_0/P))$ gives the exact lower bound $8876621127410787276879463713/73014444029$, or $2^{56.75460634}$ pairs across the graph. This is a bound on candidate count. Eight separate native samples with random odd $I,G$ and independently chosen 16-by-16 sublists of legal $k=15$ affine tiles gave 805 positives in 2,048 pairs by full completion sweeps. The rational inequality gives the bound independently of sampling. [Endpoint certificate and samples](endpoint.jsonl)

The exact support-growth result is a joint mean and a worst-parameter lower bound. A worst-stride upper bound at the smaller cuts would require additional control of the arc locations. Small-width checks enumerated all $N^2$ completions of four independent low pairs per width, validated the bounded virtual multiplicity, and computed exact arc-union lengths. At $n=12$ the second-moment inequality was also checked over every odd multiplier and every stride for each of those four pairs. [Width checks](output.jsonl)

## What a physical chart can encode

### More than two feature bits per address bit

Take $n=64s,k=10s$, $J=3+2^{n-k}$, and use low **output** $x$ blocks with binary generators $2,9,21$. In one seven-bit block, the eight images under multiplication by 3 are $0,6,27,33,63,69,84,90$. Their seven nonzero vectors are linearly independent by binary elimination. Every block product fits in seven bits, so independent blocks add with no inter-block carry. Place $g=\lfloor k/3\rfloor$ such blocks in the two cleared gaps $[10s,27s)$ and $[37s,54s)$. There is room since $2\lfloor17s/7\rfloor\ge g$. Complete the remaining at most two low input axes to a private $k$-space. On the subspace with those extra inputs zero, $Jx\bmod m=3x\bmod m$ has rank $7g$ in the linear span of its values. On the selected support the inverse shift followed by clearing has an upper-triangular principal matrix with unit diagonal. It preserves that rank. Extend the two private spaces to a legal graph as above.

Thus the **cleared** words already have affine-hull dimension above $2k$ for large $k$. Within each block a binary change of output coordinates makes the seven nonzero choices the seven unit vectors. The eight choices still encode only three input bits. For instance, testing orthogonality of these *extracted features* is an eight-letter coordinatewise relation and the suffix-table construction takes $O^*(8^g+N+Z)$. This fact about the features does not identify the physical word predicate with their dot product. Native unrestricted low-word samples also attained the entire 34-dimensional cleared span at $k=10$. [Rank certificates](hardness.py) · [Finite ranks](hardness.jsonl)

### A counting theorem for arbitrary input lists

Let a source instance have $L$ distinct row vectors from $\{0,1\}^d$ and include the $d$ coordinate unit vectors as diagnostic columns, padding the column list as needed. Their disjointness answers recover every row vector, up to row permutation. Let the ambient physical side be $S_0=2^{k'}$. Allow arbitrary row and column selections, arbitrary relabeling, and a different chart, target, multipliers and stride for each source instance. Let $B_*$ bound the bit description of the physical predicate on its indexed tile. Valid overcounts are
\[
 B_E=2(n-k')(k'+1)+3n,\qquad B_D=2n(2k'+1)+3n.
\]
For existence, encode two low-word offsets and their $k'$ binary generators. For the deterministic predicate encode the full $2n$-bit chart offset and its $2k'$ generators. Three words cover both multipliers and the stride. The tile description absorbs its target and outer index. Counting illegal descriptions only enlarges the bound.

For one description and $d$ ordered diagnostic columns there are at most $S_0$ different $d$-bit row profiles. Across all their choices at most $2^{B_*} S_0^d\binom{S_0}{L}$ unordered lists are represented. The ambient number is $\binom{2^d}{L}$. For $S_0\le2^d$, the ratio of binomials is at most $(S_0/2^d)^L$. The fraction of representable lists is therefore at most
\[
                      2^{B_*+dk'-L(d-k')} .
\]
In particular, for $n,k',d=O(\log L)$, **universality requires $k'\ge d$ for all sufficiently large $L$**. Even a one-bit deficit ultimately fails. When $L=2^{k'}$ this excludes arbitrary lists already at $d=k'+1$. If $d>2\log_2 L$, explicitly building the full ambient side required by this direct embedding costs more than $L^2$. Nonlinear feature extraction, choosing the target, selecting sparse cell members or permuting the input lists were all allowed in the count.

The same obstruction applies to pair-preserving encodings of **3SUM membership** $(a_i+b_j\in C)$ using three lists of length $L$. Use $m_0=\lfloor L/d\rfloor$ diagnostic rows $a_i=i(d+1)$ and columns $b_j=j$ for $0\le j<d$. All diagnostic sums are different. Select an arbitrary distinct $d$-bit profile for each row by inserting its one-bit sums into $C$, using at most $m_0d\le L$ entries. Pad the input lists with distinct integers outside the diagnostic ranges. Values with $O(\log L)$ bits suffice for $d=O(\log L)$. Replace $L$ by $m_0$ in the exponent of the counting bound, keeping the ambient side available to the entire length-$L$ instance. For a sparse triangle or Boolean-product adjacency, give each row a private middle vertex with edges to the diagnostic columns selected by that profile. Include all $m_0d$ closing query edges when actual triangles are required. This uses $O(L)$ edges and has the same count. These are obstructions to preserving the diagnostic **pair graph** in one tile. A decision reduction, several calls with instance-dependent routing, or additional pair-dependent decoding can transmit information outside that model.

At $n=64$, $L=S_0=2^k$, $d=2k+1$, the logarithms of the representable fractions are at most the negatives of the following integers.

| $k$ | Existential | Deterministic |
|---:|---:|---:|
| 9 | 3,657 | 2,325 |
| 10 | 9,674 | 8,174 |
| 11 | 22,859 | 21,187 |

### An explicit sparse-list OV reduction for both predicates at once

For source dimension $d\ge1$ take $n=64d,k=10d,b=27d$, so $m=2^{54d}$ and $s_2=0$. Put $j=7d$, $B_0=2^b$, $I=2^{n-j}-1$, $K_2=1+2^{n-j}$, and $D=\sum_{i<d}2^{j+3i}$. Both multiplier words grow, including in least-absolute-representative magnitude. Set $G=-B_0D\bmod P$. In the first lower mask, at position $j+3i$, put the digit $2x_i$ on the left and $1+6y_i$ on the right. All other first-mask bits and the entire second mask are zero. A low pre-shift word is $A_b(B_0 A)$, a binary affine encoding on each side. Its low $j$ bits vanish. Multiplication by $K_2$ acts identically on every one of these completed pre-shift words.

Write $\Delta t=T_H-T_L$ and $\Delta x=(T_H\oplus A_H)-(T_L\oplus A_L)$. For arbitrary completions, the residual is exactly
\[
 m(2^{k-j}-1)\Delta t-\Delta t-B_0(\Delta x-D)\pmod P .
\]
The coefficient of $m\Delta t$ is odd. A nonzero $\Delta t\bmod N$ is at circular distance at least $m$ before the remaining terms, whose magnitude is below $3\cdot2^{n-b}$. The remaining gap exceeds $W$. With common $T$, the low $j$ bits cancel and the lowest active digit difference is odd. Thus $\Delta x-D$ is a multiple of $2^{j+1}$. Since $B_0 2^{j+1}=2^{n-a+1}>W$, acceptance is equivalent to the integer equality $\Delta x=D$.

A local three-bit signed difference that equals 1 modulo 8 can be $1$ or $-7$. The latter sends $-1$ into the next digit, which then has the wrong parity, or fails the final boundary. Every active digit must contribute $+1$. Consecutive three-bit integers have XOR in $\{1,3,7\}$. The local mask XOR is $1,7,3,5$ on $(x_i,y_i)=(0,0),(0,1),(1,0),(1,1)$. Only the last is impossible. Furthermore a **single affine formula** supplies a valid deterministic common $T$ for every disjoint pair. Take $T$'s digit to be $3(x_i\oplus y_i)$. On the first three inputs the lower digit differences are exactly $+1$, while the last input is already existentially impossible.

Each branch has independent private low columns and independent cross top columns on these active bits. Complete the private low bases to $k$ columns, the cross projections to bases of the top $k$ bits, and use a common low complement for $n-2k$ outer coordinates. This construction is affine in the physical $x$ words. Both projections are invertible by first recovering the own and outer labels from the low word and then the opposite label from the top. The displayed $2^d$-by-$2^d$ restriction is obtained by fixing the extra coordinates. Supplying only the input vectors as row and column indices takes $O^*(L)$ for $d=O(\log L)$, with polynomial-in-$d$ chart construction. No large prime, direction search or advice is needed.

Under the bichromatic low-dimensional OV hypothesis (for every $\epsilon>0$ there is a constant $c$ ruling out $O(L^{2-\epsilon})$ decision at $d=c\log_2 L$), a worst-case $O^*(L^{2-\epsilon}+Z)$ reporter for arbitrary **sparse lists**, including preprocessing the succinct chart, refutes that hypothesis for either predicate. Run the reporter to its zero-output time bound. A report or a timeout certifies a yes instance, and completion with no output certifies no. For a Las Vegas expected bound use a constant-factor timeout and Markov's inequality on no instances, under the randomized hypothesis. The constructed full tile has side $2^{10d}$. A bound that charges this ambient size, or a guarantee averaged over all targets, gives no such contradiction. [OV conjecture context](https://arxiv.org/abs/1709.05294)

**Well-conditioned sparse variant.** Keep $n=64s,k=10s$ and allow up to $\lfloor k/3\rfloor$ active digits starting at bit zero, with the same masks and common $T$. Use the binary-linear $K_2=1+2^{n-1}$ to prescribe the affine chart in pre-shift coordinates and set $G=I B_0D$. Separation now follows if every nonzero pair $|u|<N,|v|<2N$ has $\|I((m+1)u+B_0v)\|_P>W$. The unmultiplied residue is nonzero by band spacing. The valuation bound and a union bound exclude only $O(N^2W/P)=2^{-10s+O(1)}$ of odd $I$. Intersect with the positive fraction having $\ell\ge\eta$ proved above. If an efficiently generated choice is needed, sample units and LLL-reduce the two scaled three-dimensional lattices. A first reduced Euclidean length greater than $2\sqrt3$ certifies absence of a nonzero vector in the unit cube. Use threshold $2\sqrt3\eta$ on the original lattice. The same probability estimates for suitably enlarged constant boxes give constant success, since the first length is at least the shortest length. This gives an expected-polynomial-time certified sampler. The explicit deterministic reduction above already suffices for general multipliers. At native $k=10$ both the production inverse and the Wave 9A denominator inverse pass the signed kernel certificate and have 27 positives in 64 checks of **each** predicate. [Physical gadget, both native certificates and counting checks](hardness.py) · [Results](hardness.jsonl)

## Unrestricted tiles and finite-width comparisons

**Prefix expansion with exact recovery.** Split off $s_0$ low bits of the otherwise unknown top **raw output** digit on each side, creating $N2^{s_0}$ records per side. Each record is a physical low word at remaining cut $r=k-s_0$. Recompute its cleared word, masks, and the Wave 3 lattice axes at $r$. For an axis $(q,e_1,e_2)$ the circular distance between the projected cleared labels is at most $R=|q|W+|e_1|d_1+|e_2|d_2$ on a true pair. Hash the right records by dyadic bins, query every bin intersecting the left radius and check all exact axis inequalities. On the denominator family also use $q=Q$ with its exact centered residues. In the deterministic version key by the two opposite affine top contributions modulo $2^{s_0}$. A physical pair then appears in exactly one compatible expansion and can be checked directly using its chart words. The existential version allows all expansions.

For exact existential recovery, a shared sorted table stores $I(2^{s_1}x+2^{s_2}y)\bmod m_r$ with the two signed digits at cut $r$, where $m_r=2^{n-r}$. A circular range search for a supplied pair gives all possible signed noise aliases. Recover its top difference at full precision and use the eight-state borrow test from the product theorem. In the tested regime $2W<m_r$. The table takes $O^*(2^{r+\min(r,n-2b)})$ to build once for the cut. Signed tuple counts, branch visits, hash postings and duplicate proposals are charged in the recorded work. Changing to Wave 8A's common profile table can make the per-pair existence query cheap after its larger shared construction. It still receives the coarse pairs if used at this stage. This method accepts arbitrary unary masks and clears. [Exact implementation and independent word sweep](tiles.cpp) · [Chart generator and exact lattice parameters](investigate.py)

**A separate two-ended join on the full $r=k$ automaton.** Test the exact zero primal offset in Wave 7's unary remainder coordinates. For clarity, with dual rows divided by $m$ forming $D_0$, $P_0=D_0^{-1}$, and cleared full label $A_S=IC_S-G\mathbf1_{S=H}$, put $p=(A_S\bmod m,0,0)^\top-P_0\lfloor D_0(A_S\bmod m,0,0)^\top\rfloor$. The unary top quotient is $q=[K_1(p_0-A_S)+2^{s_1}p_1+2^{s_2}p_2]/m\bmod N$. The numerator is divisible by $m$ by the primal congruence. Match the triple
\[
 ((T-q)\bmod N,\ p_1+(T\oplus A),\ p_2+((T\gg c)\oplus B'))
\]
and check $|p_{0,H}-p_{0,L}|\le W$. With horizontal equality the two lower signed differences and the top congruence reconstruct the full signed noise. Other offsets change the unary translations. They are included in the preceding complete reporter.

At the midpoint $f=\lfloor k/2\rfloor\ge c$, hash the low parts modulo $(2^f,2^f,2^{f-c})$. Record the outgoing top borrow and two lower carries. Conditional on these three bits, a high common top coordinate fixes both high window values in each branch. Hash that pair into 64 slots **separately for each possible high common coordinate** and share the resulting fingerprints across equal high suffix parameters. A common set bit proposes one high coordinate. Check its two signed values exactly. Collisions increase work only. A separate unbroken walk enumerates all common top coordinates and compares the complete pair set. This tests complementary halves with the boundary states and exact fallback on actual physical data. Here the lower half determines the carries entering the upper half. [Bidirectional join](middle.py) · [Offset measurements](middle.jsonl) · [Unary coordinate derivation](../xsetseed_astra_w7_primal/REPORT.md)

### General native physical tiles

For the first chart, the native low lists and translates are exactly the first Wave 9A lists. Both multipliers and $G$ are the production values in the production rows. The denominator rows replace $I$ by $31489458901606399$ and keep production $J,G$. All left cleared words were distinct. At $k=9,10,11$ the left mask-pair counts were 511, 1,024 and 2,048. At $k=10$ the first and second masks alone took 659 and 661 different values. A second chart scrambles cross maps and includes own top contributions. Six additional native trials plant a seed at nonzero-capable independently chosen row/column indices and verify recovery.

The last two columns give the **minimum of input records plus coarse hits** over $s_0\in\{0,1,2,3,\lfloor k/2\rfloor\}$. They omit preprocessing, bin probes, exact queries and output, giving these methods a favorable comparison. This is a finite operation count. At $k=10$, $N^{1.25}=5{,}792.62$. Neither an exponent nor a lower bound on other reporters can be inferred from that comparison.

| First multiplier family | $k$ | $\ell$ at original cut | Existential pairs | Deterministic pairs | Min existential work | Min deterministic work |
|---|---:|---:|---:|---:|---:|---:|
| Production | 9 | 1.10286 | 112 | 0 | 125,241 | 11,709 |
| Production | 10 | 0.55143 | 1,714 | 0 | 1,050,624 | 67,291 |
| Production | 11 | 0.27572 | 23,181 | 0 | 4,198,400 | 187,211 |
| Denominator | 9 | 0.12720 | 98 | 0 | 5,156 | 4,102 |
| Denominator | 10 | 0.06354 | 1,565 | 0 | 35,378 | 16,504 |
| Denominator | 11 | 0.03175 | 21,904 | 0 | 270,650 | 65,959 |

Every existential pair set was checked against an independent sweep that generates and sorts all actual branch completions. Every deterministic set was compared with all $N^2$ chart words. Each planted run returned one deterministic pair and its seed. [Full counts](native.jsonl) · [Second chart](extra.jsonl) · [Planted checks](planted.jsonl)

| Zero-offset full-width join | $k$ | Low records | High-coordinate evaluations | Fingerprint intersections | Exact high probes | Pairs |
|---|---:|---:|---:|---:|---:|---:|
| Production | 9 | 16,384 | 123,680 | 13,940 | 7,322 | 38 |
| Production | 10 | 65,536 | 261,152 | 32,915 | 17,252 | 187 |
| Production | 11 | 131,072 | 1,103,232 | 262,165 | 265,895 | 737 |
| Denominator | 9 | 16,384 | 11,200 | 237 | 129 | 1 |
| Denominator | 10 | 65,536 | 42,976 | 1,021 | 513 | 4 |
| Denominator | 11 | 131,072 | 712,640 | 16,283 | 16,628 | 41 |

For a literal suffix table at this same midpoint, group right prefixes by their *sets* of remaining raw parameter tuples $(q,p_1,p_2,A,B')$ after removing the relevant low digits. The number of distinct remaining right languages was $N$ in every row, and so was the number of distinct actual left suffixes. Their Cartesian table already has $N^2$ entries at that single depth, after sharing identical right subtrees. This diagnoses that concrete representation. Distinct tuples or subtrees can still be equivalent for the physical predicate. The forward/backward fingerprint join avoided building that table but paid $2N2^{\lfloor k/2\rfloor}$ low records before upper matching.

### Native constructive examples

The first table uses four independent cleared values and completely free pairs of mask bits on selected positions, including high common positions. Values below use the positive boundary stride and full lists. “Peak” counts aliases for a single cleared difference. At $k=10$, the factor of 18 from a well-conditioned finite box is visible in the operation count.

| $k$ | Mask words per cleared value | Box coefficients tested | Total aliases | Peak | Suffix entries | Reported pairs |
|---:|---:|---:|---:|---:|---:|---:|
| 9 | 128 | 45 | 16 | 3 | 4,176 | 768 |
| 10 | 256 | 380 | 111 | 18 | 48,507 | 1,536 |
| 11 | 512 | 2,032 | 449 | 68 | 612,885 | 5,120 |

The next table uses the actual Wave 9A line, both independently varying masks at one common position and one independent cleared bit repeated in the two bands. Its finite doubled signed rectangle contains nonzero kernel vectors, so the implementation keeps every possible tuple. The uniqueness hypothesis used in the growing theorem is stronger than what this specific native line satisfies.

| $k$ | Nonzero vectors in doubled box | Boundary tuples | Suffix entries | Boundary pairs | Random-stride pairs | Zero-stride pairs |
|---:|---:|---:|---:|---:|---:|---:|
| 9 | 4 | 1 | 771 | 768 | 0 | 512 |
| 10 | 8 | 2 | 3,078 | 1,536 | 0 | 10,688 |
| 11 | 40 | 4 | 14,348 | 31,632 | 0 | 87,136 |

Comparisons include inclusive positive/negative radius boundaries, wrap, random and zero strides for the denominator construction, full lists and lists containing repetitions. The independent word oracle materializes a byte per pair for verification. The reporters use sparse output sets and emit actual label pairs. [Product counts](product_native.jsonl) · [Denominator counts](structured_native.jsonl)

### Every width from 12 through 24

For each general graph, the first tile's existential and deterministic sets were compared exhaustively. The full solver then visited **every tile** using its deterministic prefix groups and compared the complete recovered seed list with a separate forward scan of all $2^n$ seeds. The two instances per width use the production-truncated and denominator first multipliers and production-truncated second multiplier. Every third width has a planted target. These are invertible-half charts. The general full-rank frontier includes singular halves as well.

| $n$ | $k$ | Tiles per instance | First-tile existential, production / denominator | Whole-graph seeds, production / denominator |
|---:|---:|---:|---:|---:|
| 12 | 2 | 256 | 11 / 8 | 4 / 3 |
| 13 | 2 | 512 | 14 / 11 | 0 / 0 |
| 14 | 2 | 1,024 | 4 / 3 | 1 / 2 |
| 15 | 2 | 2,048 | 7 / 3 | 1 / 2 |
| 16 | 3 | 1,024 | 31 / 39 | 0 / 1 |
| 17 | 3 | 2,048 | 37 / 36 | 0 / 2 |
| 18 | 3 | 4,096 | 35 / 31 | 2 / 3 |
| 19 | 3 | 8,192 | 25 / 25 | 1 / 2 |
| 20 | 3 | 16,384 | 24 / 20 | 2 / 2 |
| 21 | 3 | 32,768 | 15 / 16 | 5 / 3 |
| 22 | 3 | 65,536 | 11 / 10 | 1 / 3 |
| 23 | 4 | 32,768 | 73 / 46 | 0 / 3 |
| 24 | 4 | 65,536 | 65 / 42 | 1 / 3 |

Totals are 26 exact seed-set matches, 464,384 tiles and 47 solutions. The constructive product reporter also solved four complete translated product graphs at widths 12–15, recovering 5, 1, 2 and 2 seeds. Both structured reporters independently compared full pair sets at each width 12–24. The explicit sparse reduction checked all deterministic pairs through $d=8$ on the listed widths, including 6,561 positives in 65,536 checks at $n=512$. At larger widths the existential certificate uses the proved separation and the eight local top choices. The native minor additionally has a full physical completion sweep. [General checks](small.jsonl) · [Product charts](product_small.jsonl) · [Denominator charts](structured_small.jsonl) · [Sparse restrictions](hardness.jsonl)

## Reproduction

Run from this directory with Python 3.10+ and a C++20 compiler supporting `__int128`. The geometry helper imports the existing Wave 7 primal and Wave 3 lattice code read-only. The gates take a few seconds on the reference machine. The native pair sweeps are correctness oracles and are excluded from reporter operation counts.

```sh
export TMPDIR="$PWD"
c++ -O3 -std=c++20 -Wall -Wextra tiles.cpp -o .tiles
python -B investigate.py gate
python -B middle.py gate
python -B structured.py gate
python -B product.py gate
python -B hardness.py --gate

python -B investigate.py small > small.jsonl
python -B investigate.py native > native.jsonl
python -B investigate.py extra > extra.jsonl
python -B investigate.py planted > planted.jsonl
python -B middle.py native > middle.jsonl
python -B product.py small > product_small.jsonl
python -B product.py native > product_native.jsonl
python -B product.py whole > product_whole.jsonl
python -B structured.py small > structured_small.jsonl
python -B structured.py native > structured_native.jsonl
python -B structured.py line > line.jsonl
python -B hardness.py > hardness.jsonl
python -B output.py blocks > blocks.jsonl
python -B output.py > output.jsonl
python -B output.py native > endpoint.jsonl
```

An optional independent C++ enumeration computes the raw ordered-profile counts through length six. Its numerators match the determinized recurrence at all twelve entries.

```sh
c++ -O3 -std=c++20 -Wall -Wextra blocks.cpp -o .blocks
./.blocks 2
./.blocks 6
```

The unresolved constructive case is an arbitrary affine chart at $k/s$ near 10–11.37, where the cleared and mask coordinates may have full observed span and the joint-mean existential output still fits the budget. The sparse OV reduction charges the selected-list size, the capacity theorem charges the ambient side, and the large-cut obstruction charges actual existential output. None supplies a uniform-target lower bound on finding seeds directly at the smaller cuts.
