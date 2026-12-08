# Wave 13B — Full carry cubes and the final multiplier

For arbitrary odd $K_1$, arbitrary stride and every full-rank observation, a polynomial-size odd rational on the **low half** of $K_2$ gives expected time **$O^*(2^{233n/288})$**, improving $167/192$. Agreement on just the low $b\simeq27n/64$ bits gives **$O^*(2^{13n/16})$**. Agreement at any precision above **$5n/128$** by a linear margin suffices for a strict improvement over $113/128$. A separate theorem covers **every fixed bound on the signed binary weight of either $K_2$ or its inverse**, uniformly in digit positions. Its guaranteed saving can be very small.

On the physical product gadget, allowing false positives costs exactly **$H^{(\log_2 5)/4+o(1)}$** in endpoint records plus distinct false pairs at the disjointness target. The parity cost is **$\Theta(H^{3/4})$**. Under a uniform **full** target the same gadgets admit polynomial expected time. There is also a growing saddle-size cube with **full affine syndrome span**, two invertible observation halves, and polynomial expected time. On two native saddle cubes with production multipliers and bit-reversed observations, every nontrivial positional partition has mixed rank 64. The general $H^{.555}$ refined-cube and $H^{.6380}$ raw-cube reporters remain open.

Word arithmetic uses $N=2^n$, $a=\lfloor(30n+32)/64\rfloor$, $b=\lfloor(27n+32)/64\rfloor$, $A_j(x)=x\oplus(x\gg j)$, and $F(u)=K_2 A_b(K_1 A_a(u))$. List every $u$ with $S(u)=M_LF(u)\oplus M_HF(u+G)=t$, where $M$ has rank $n$. Only $t$ is random in the solver bounds. Write $J=K_2^{-1}$ and $I=K_1^{-1}$. A refined cube has $d$ free raw bits, $H=2^d$, and both middle words $y_i=K_1 A_a(u_i)$ are integer-affine on it. The band proofs use $n=64m$ for legibility. Rounding a bounded number of endpoints by $O(1)$ changes only constant factors. [Campaign ledger](../../MATH_AND_WAVES.md) · [Refinement](../xsetseed_astra_w11_carrycube/REPORT.md) · [Wave 12A](../xsetseed_astra_w12_affinesplit/REPORT.md)

## 1. False positives on the full ordered product

For a Boolean relation on a $2^r$ by $2^r$ table, cover every true pair by rectangles $A_i\times B_i$. Charge $L=\sum_i(|A_i|+|B_i|)$ and $F_0=|(\bigcup_i A_i\times B_i)\setminus R|=HP$, where $P$ is the probability that a uniform pair is a false positive. Deduplication across rectangles is free. The same exponents hold if every false occurrence is charged. Enumerating true outputs incurs its own charge.

**Theorem 1.** For $X\mathbin{\&}Y=0$, the minimum of $L+F_0$ is $(\sqrt5)^{r+o(r)}$. For either truth value of $X\cdot Y\bmod 2$, the minimum is $\Theta(2^{3r/2})$ as $r$ grows. Constant recall per true pair under random covers gives the same exponential lower bounds in expectation.

*Disjointness lower bound.* Restrict to $k$-sets on both sides, $k=2r/5$ up to rounding. Write
$$
 N_k=\binom rk,\quad E=N_k\binom{r-k}k,\quad B=\binom{\lfloor r/2\rfloor}k.
$$
An all-disjoint rectangle has disjoint unions of its two coordinate supports. Its area is at most $\binom jk\binom{r-j}k\le O(B^2)$ by the decreasing successive ratios of binomial coefficients. Assume $F_0<E/B$, as the other case already gives the bound. Discard rows meeting more than $T=4F_0/N_k$ distinct false columns. At most a quarter of the rows disappear. Regularity leaves at least $3E/4$ disjoint edges. In a surviving rectangle of $u$ rows and $v$ columns with $v>16r^2T$, its bad density is $\epsilon\le T/v<1/(16r^2)$. Each coordinate has row and column marginals $p_j,q_j$ with $p_jq_j\le\epsilon$. Assign that coordinate to the side of larger marginal and delete endpoints using it on the other side. At most $r\sqrt\epsilon$ of either side disappear. The pure rectangle retains at least $9uv/16$ edges, so $uv/(u+v)=O(B)$. If $v\le16r^2T$, the efficiency is at most $16r^2T$. Here $T=O(B)$ for all sufficiently large $r$, since
$$
 r^{-1}\log_2\binom{r-k}k\longrightarrow .6h(2/3)<h(.8)
 =\lim r^{-1}\log_2 B^2
$$
with $h$ binary entropy. Summing gives $L\ge E/(B\,\mathrm{poly}(r))$. Stirling gives $r^{-1}\log_2(E/B)\to .8+\tfrac12 h(.8)=\tfrac12\log_2 5$. The trimming uses distinct false columns globally.

*Disjointness upper bound on all layers.* Fix left and right weight fractions $a_0,b_0$ with $c=1-a_0-b_0\ge0$. A uniform partition giving fractions $a_0+t,b_0+c-t$ of the coordinates to the two sides yields a pure rectangle with side sizes $U,V$. Each of the $E'$ disjoint pairs in this layer has coverage probability $UV/E'$. Taking $O(rE'/(UV))$ rectangles covers the layer with positive probability, at cost $O(rE'/\min(U,V))$. There are polynomially many layers.

Use natural logarithms in the optimization. Put $g(x,y)=(x+y)\ln(x+y)-x\ln x-y\ln y$ and $D=-\sum_{v\in(a_0,b_0,c)}v\ln v$, with the three masses counted by position. The cost exponent per coordinate is
$$
 D-\max_{0\le t\le c}\min\{g(a_0,t),g(b_0,c-t)\}.
$$
At the crossing of the increasing and decreasing functions, some convex combination with weights $\lambda,1-\lambda$ has derivative zero. Its concave maximum there equals the displayed maximum of the minimum. Boundary cases follow by continuity. For fixed $0<\lambda<1$, maximizing the weighted sum subject to the two slack lengths summing to $c$ gives the minimum over $\mu>0$ of
$$
 \mu c-\lambda a_0\ln(1-e^{-\mu/\lambda})-(1-\lambda)b_0\ln(1-e^{-\mu/(1-\lambda)}).
$$
Indeed $\partial_tg(a_0,t)=\ln(1+a_0/t)$ and the maximizing marginal values equal $\mu$. Maximizing $D$ minus this expression over the three masses gives the logarithm of the sum of their exponential weights, by the entropy inequality. Thus it suffices to bound
$$
 x+(1-x^{1/\lambda})^\lambda+(1-x^{1/(1-\lambda)})^{1-\lambda},
 \qquad x=e^{-\mu}.
$$
Hölder applied to $((1-x^{1/\lambda})^\lambda,x)$ against $(1,\lambda)$, and to the other pair against $(1,1-\lambda)$, bounds it by $f(\lambda)+f(1-\lambda)$, where $f(t)=(1+(1-t)^{1/t})^t$. This is at most $2f(1/2)=\sqrt5$ by concavity. To check concavity set $s=1-t$, $w=(\ln s)/t$, $z=e^w\le1/e$, $P=z/(1+z)$, $A=-tsw'=1+(s/t)\ln s\in[0,t]$. With $j=(\ln f)'=\ln(1+z)+tPw'$, differentiation gives
$$
 s^2 f''/(Pf)=s^2j^2/P-1+(1-P)A^2/t .
$$
Since $sj=s\ln(1+z)-PA$ and $\ln^2(1+z)\le z^2\le P$, the first term is bounded by $\max(s^2,PA^2)$. Adding $(1-P)A^2/t$ gives at most one, using $s^2+t\le1$ and $Pt^2+(1-P)t\le1$. Rounding the partition changes binomial exponents by $O(\log r)$. This proves the pure upper bound. Alman and Li give the same all-layer rate in Appendix C. [Original theorem](https://arxiv.org/abs/2509.14489)

*Parity.* Write $V=2^r$. The sign matrix $W_{xy}=(-1)^{x\cdot y}$ satisfies $WW^\top=V I$, so the difference between the two color counts in a rectangle of area $uv$ is at most $\sqrt{Vuv}$. If $F_0<V^{3/2}$, remove rows of false degree above $8F_0/V$. This loses at most $V^2/8$ edges and leaves $\Omega(V^2)$ true pairs for either color. In a remaining rectangle with $v>32F_0/V$, fewer than a quarter of pairs are false. The discrepancy bound forces $uv\le4V$. Otherwise $v\le32\sqrt V$. Each endpoint accounts for $O(\sqrt V)$ edges. For the upper bound split the coordinates into two equal parts. Index a rectangle by the first half of $x$, the second half of $y$, and the bit $x_1\cdot y_1$. Membership of $x$ checks $x_2\cdot y_2$ against the required parity, and membership of $y$ checks its specified bit. There are $O(V)$ rectangles of side sizes at most $O(\sqrt V)$. For randomized lower bounds take the union of $O(r)$ independent repetitions. A union bound covers all true pairs with probability at least $3/4$, and Markov bounds its charge by four times its mean with probability at least $3/4$. ∎

Thus the disjointness index meets $.6380$ and misses $.555$. Parity misses both. Actual listing adds $3^r$ disjoint pairs or $(4^r\pm2^r)/2$ parity pairs.

**Full targets.** Wave 12A's physical gadgets have, up to an injective affine encoding of their informative rows, $S=X\mathbin{\&}Y$ or $S=X\cdot Y$. The filler equations are constant. At informative product target $v$, force both input bits to one on $\operatorname{supp}v$. The remaining $r-|v|$ coordinates are exactly disjointness. Restricting any cover to those endpoints proves the lower bound, and embedding a cover proves the upper. The optimal **mean variable cover charge** over all $2^n$ targets is therefore
$$
 2^{-n}(1+\sqrt5)^{r+o(r)}\quad\text{or}\quad \Theta(2^{3r/2-n})
$$
for product or parity. The binomial sum preserves the subexponential factor uniformly over the smaller dimensions. Inconsistent targets have zero charge. A constructive reporter reads the filler equations, then assigns one of three bit pairs at every free product coordinate. For parity, fix $X$, solve one pivot of $Y$ when $X\ne0$, and handle $X=0$ directly. The time is $O^*(1+Z_t)$, with mean $O^*(1+H/2^n)$.

**Dense observations and the cost model.** For any fixed physical cube the $H$ two-word outputs are distinct, as $F$ permutes words. Under a uniform full-rank $M$, each nonzero difference is killed with probability $(2^n-1)/(2^{2n}-1)=1/(2^n+1)$. Thus $S$ is injective with probability at least $1-\binom H2/(2^n+1)$. For $M=[I\mid B]$ with uniform invertible $B$ the analogous denominator is $2^n-1$. If the unprojected physical differences span $v\ge n$, the exact probability of full affine syndrome span under uniform full-rank $M$ is $\prod_{i=0}^{n-1}\frac{1-2^{i-v}}{1-2^{i-2n}}$. Restrict independent uniform matrix rows to that span, then condition on full row rank. On **every injective cube** the optimal target-dependent cover charge is exactly $2H/2^n$ in uniform-target mean. Each nonempty fiber requires two endpoints and has a singleton rectangle. With one unit of query overhead the exponent is zero at the saddle. Finding those rectangles is the reporting question.

A second interpretation charges target-independent endpoints once but permits free arbitrary target labels on rectangles. Then all $2\sqrt H$ endpoints are needed for a balanced cube. One full rectangle labeled by the image has precisely that load and mean false work at most $H^2/2^n$. For $n\ge3d/2$ the sharp exponent is $1/2$. Building or storing its image label can cost $H$. If each prebuilt rectangle must instead have one syndrome label, an injective cube needs at least $2H$ endpoints and singletons attain this. These different optima specify where a target-label computation must be charged in an LSH reporting claim.

## 2. An inverse chart with overlapping shifted bands

Here a chart varies output bits, and runs over the complete observation graph. It applies to every stride and every odd $K_1$. A band is a half-open interval of bit positions. Write $V_D$ for the binary space supported on $D$. The downward closure of $D$ is $E=\bigcup_{j\ge0}(D-jb)\cap[0,n)$, so $A_b^{-1}(V_D)\subseteq V_E$.

**Index lemma.** Let $S$ be a bounded union of output bands, $k=|S|$, and $e=|E|$ for a bounded union of middle bands $E$. For each coset of $V_S$ suppose one can generate at most $D_x$ candidate words with $E$ cleared, containing every true cleared $Y(x)=A_b^{-1}(Jx)$. Each candidate word occurs on at most $D_y$ cosets. The expected time and space for complete reporting are
$$
 O^*(2^{n-k}D_x+2^{n-a+e}(2^{k-e}D_y)^2),\qquad O^*(2^kD_x).
$$

*Proof.* The exact graph $M(x_L,x_H)=t$ has dimension $n$. Projecting either branch outside $S$ gives a kernel of dimension at least $k$. Choose $k$ directions from each kernel, split out their common $c$ directions, and complete the basis. There are $2^{n-2k+c}$ tiles with two lists of $2^{k-c}$ private directions and $2^c$ shared completions. A branch's coset depends on just one private list. This costs $O^*(2^{n-k}D_x)$ records altogether.

For a physical seed, $I(Y_H-Y_L)-G$ has circular absolute value at most $W=2(2^{n-a}-1)$, since $A_a$ changes only the low $n-a$ bits. Clearing middle bands $[s_i,s_i+l_i)$ gives anchors $C_L,C_H$ whose residue $I(C_H-C_L)-G$ lies in the modular image of a fixed-dimensional symmetric box with radii $(W,2^{l_1}-1,\ldots)$ and coefficients $(1,I2^{s_1},\ldots)$. This box has $O(2^{n-a+e})$ integer points.

For clarity, such pairs can be **found** in time linear in the list lengths plus reported pairs, up to polynomial factors. Put $S_0=\mathrm{diag}(\text{radii})$ and let $\mathcal L$ have generating rows $(1,I2^{s_1},\ldots)$ and $N e_j$ for coordinates after the first. LLL-reduce $\mathcal L S_0/N$ to row basis $B$. If $q_i$ is the first unscaled coordinate in row $i$, a true residue $v$ has $\|q_i v/N\|_{\mathbb R/\mathbb Z}\le\|B_i\|_1$. Bin the corresponding coordinates of $IC_L,IC_H-G$ on the torus at rounded-up dyadic widths, probing adjacent bins. Saturate widths at one. Any reported residue obeys these inequalities with a bounded constant on the right. Conversely, for $y=S_0^{-1}(v,0,\ldots)^\top$, round $By$ componentwise to $z$. Then $S_0 B^{-1}z$ lies in the integral kernel of the modular coefficient map, by testing against the original generating rows divided by $N$. The representative $S_0(y-B^{-1}z)$ lies in a constant enlargement of the box. Indeed the cofactor bound on $B^{-1}(By-z)$ is $O_D(\prod\|B_i\|_2/|\det B|)$ in fixed dimension $D$. LLL size reduction and successive Gram–Schmidt squared lengths decreasing by at most a factor of two bound this ratio by $2^{D(D-1)/4}$. Thus filling either anchor's cleared bands still puts the residue in a constant enlargement. Among all middle-word pairs at most an $O(2^{e-a})$ fraction pass, because their modular difference after scaling by odd $I$ is uniform. Each anchor pair has $2^{2e}$ completions, giving $O(2^{2(n-e)+e-a})$ passing anchor pairs. Each can generate at most $(D_y2^k)^2$ full output pairs. Each full pair specifies exactly one $t$. Divide by $2^n$ and check the actual two anchors before inverting the left branch and comparing the right. This counts even repetitions before the final checks and emits each seed once. ∎ [Earlier lattice index](../xsetseed_astra_w3_lll/REPORT.md)

**Sparse-digit chart lemma.** Include a top band $[n-\delta,n)$ in $S$. Put $D=n-\delta$ and partition the rest of $S$ into intervals $[s_i,s_i+l_i)$. It suffices to know
$$
 QJ=\sum_h c_h 2^h\pmod{2^p},\qquad p\ge D-\min s_i,\quad Q>0\text{ odd}.
$$
For no lower bands the precision is zero. For each $(i,h)$ with $s_i+h<D$ put into $W_0$ the band beginning at $s_i+h$ of width $l_i+\lceil\log_2|c_h|\rceil$, clipped at $D$. Ignore zero coefficients. Include the top band in $W_0$ and let $E$ be its downward closure. With $T$ active pairs and boundedly many bands and digits, put $A=(O(Q+1))^T$ (constant base factor independent of $n$). One can use
$$
 D_x=O(A),\qquad 2^{k-e}D_y=O(A^2).
$$
In particular the expected time is $O^*(2^{n-k}+2^{n-a+e})$ for polynomial $Q$ and fixed $T$. Polynomial coefficients enlarge endpoints by only $O(\log n)$.

*Proof.* Fix the input $x_0$ with all varied bits zero. In $w=Jx\bmod 2^D$, a varying digit $v$ of length $l_i$ contributes a sum of terms $2^{s_i+h}c_h v/Q$ interpreted modulo $2^D$. For a given term write $P'=2^{D-s_i-h}$. Its digit is contained modulo $P'$ in the union of the real intervals $(c_h[0,2^{l_i}-1]+jP')/Q$ for $0\le j<Q$. Use the aligned blocks of the stated width meeting any integer in these intervals, reducing modulo $P'$. There are $O(Q+1)$ blocks, also when clipping makes the block the whole residue space. Guess the blocks independently. Including arbitrary top bits only increases the cover.

For each of the $O(A)$ choices all words lie in $Jx_0+$ a fixed translation plus sums of interval digits supported on $W_0$. Enumerate the gaps between connected components of $W_0$. A gap's value equals its fixed digit plus an incoming carry in $[0,T+1]$, reduced modulo the gap length in bits. Guess these finitely many carries. Each resulting label represents an entire binary $V_{W_0}$-coset. Applying $A_b^{-1}$ and clearing $E$ gives a single anchor.

For the reverse multiplicity, fix a cleared anchor $C$. The set $U=A_b(C\oplus V_E)$ is a union of $2^{e-|W_0|}$ cosets of $V_{W_0}$. If an input coset lists $C$, one of its listed pre-shift planes lies in $U$. Relative to any word of that plane, every actual $Jx$ of the input coset lies in one of $O(A^2)$ translates of a bounded enlargement of the same arithmetic digit box on $W_0$. To see this, subtract the two guessed sums. There are $O(A^2)$ differences of aligned block offsets. A changed component $[s,s+l)$ contributes $2^s$ times an integer of magnitude $O_T(2^l)$, including its guessed outgoing carry at $s+l$. Reducing a gap carry modulo that gap can add one unit at the next component's start, which obeys the same bound. Free top digits wrap modulo $N$. Adding one such enlarged box to a $V_{W_0}$-coset gives $O_T(2^{|W_0|})$ words, by the product of component widths. Thus all actual $Jx$ from cosets listing $C$ occupy $O(A^2 2^e)$ words. Distinct cosets have disjoint $2^k$-element images under the permutation $J$, proving the claim. ∎

**Theorem 2.** Suppose $QJ\equiv c\bmod 2^p$ for polynomial-value odd $Q,|c|$. Equivalently $cK_2\equiv Q$ at that precision. The following base-two exponents hold for time, up to $O(\log n)$ in the exponent. Space is $O^*(2^k)$ in each row.

| Known precision or family | Independent output bits $k$ | Uncertain middle bits $e$ | Time exponent |
|---|---:|---:|---:|
| $p=n/2$ | $110m/9$ | $160m/9$ | **$466m/9=233n/288$** |
| $p=b$ | $12m$ | $18m$ | **$52m=13n/16$** |
| $5m/2<p\le10m$, $v=10m-p$ | $(2a-v)/7$ | $a-k$ or fewer | **$n-(2a-v)/7$** |
| $J=1+2^{2m}D_1\bmod 2^{4m}$, $1\le|D_1|\le2^{\eta m}$ | $84m/11$ | $\le246m/11+3\eta m$ | **$\le(620/11+3\eta)m$** |

The last row applies equally to $K_2=1-2^{2m}D_1\bmod 2^{4m}$, with arbitrary upper $60m$ bits. It beats $56.5m$ whenever $\eta<1/22$. Taking $D_1=1$ gives a multiplier outside the polynomial-rational class at every precision exceeding $2m$ by a linear margin. Indeed a purported polynomial certificate forces its two signed constants equal modulo $2^{2m}$, hence equal as integers for large $m$, and the discrepancy then has valuation exactly $2m$.

*Cuts and proofs.* For $p=b$ vary a top band of width $\delta=a/5$ and its copy shifted down by $b$. The correction above precision $p$ lands in the top band. Its three downward copies already contain both bands and all their copies. Thus $k=2\delta$ and $e=3\delta$.

For the half-precision row use $\delta=50m/9$, $l=\delta-5m=5m/9$. Vary the top band, its copy one shift below, $U=[b-l,b)$ and $U+b$. The lowest start is $n-p-\delta=b-l$. The two added bands contribute only $2l$ bits to $E$, since the downward image of $U+b$ is $U$. Thus $k=2\delta+2l$, $e=3\delta+2l$, and $k+e=a$.

For the third row use $\delta=(a+3v)/7$, $l=\delta-v$, and add $[2b-l,2b)$ below the top band. Its lowest start gives exactly the required precision. It has only two copies. Hence $k=\delta+l$, $e\le3\delta+2l$ and $4\delta+3l=a$. For $p>10m$ one may always weaken precision to $10m$.

For the sparse row put $l=6m/11$, $\delta=72m/11$ and $U=[2b-l,2b)$. Vary the top band, $U$, and $U+2m$. The next copy $U+4m$ starts at the top band. Only $4m$ multiplier bits are needed. For the unit coefficients $E$ has at most $3\delta+5l$ bits, because $U$ has only two downward copies. A larger $D_1$ extends the single active shifted interval beyond $U+2m$ by at most $\eta m+O(1)$ bits with at most three copies. Squaring $2^{2m}D_1$ gives zero at precision $4m$, proving the reciprocal assertion. In all rows apply the chart lemma and the index lemma. For rational coefficients use the displayed nominal cuts with $O(\log n)$ width padding in $W_0$. Integrality and endpoints can always be arranged by shortening lower input bands or increasing the top band by $O(1)$. ∎

**Two sharp boundaries inside this chart model.** Consider coordinate masks $S$ containing a top $\delta$, with the other varied positions at or above $n-p-\delta$, charging the full downward closure $E$ of $S$. A polynomial rational at precision $p$ incurs at most logarithmic padding. The best saving in this model is $\min(k,a-e)$.

If $p\le n-2b-a/4=5m/2$ and $\delta\le a/4$, every varied bit lies at or above $2b$. Such positions have three disjoint copies, so $e=3k$. A larger top band already forces $e\ge3a/4$. Thus $p>5n/128$ is the sharp threshold for linear improvement in this model.

At $p=n/2$, the four-band half-precision row is optimal in the same model. Group positions by residue mod $b$. For $\delta\le5m$, the lowest bit of each column is inaccessible, and at most two of three closure positions can be selected, so $e\ge3k/2$. For $\delta\ge6m$, copies of the last $6m$ positions force $e\ge18m$. Both regimes save at most $12m$. For $5m<\delta<6m$ only $\delta-5m$ columns have an accessible lowest bit, and each such column has length two. Thus $e\ge3k/2-(\delta-5m)$. Also each of the $\delta$ forced top columns has an inaccessible lowest bit, so $e\ge k+\delta$. The saving is at most
$$
 \min\{(a+\delta-5m)/(5/2),\ (a-\delta)/2\},
$$
maximized at $\delta=50m/9$. This proves optimality for the support charge, without restricting other algorithms.

**Exact curve in the coordinate-support model.** More generally write $P=p/m$ and denote the optimal saving in units of $m$ by $\sigma(P)$. The exact curve is linear between the following vertices. The global expected time is $O^*(2^{(64-\sigma(P))m})$ at any fixed $P$ with polynomial rational coefficients.

| $P$ | $0$ | $5/2$ | $20$ | $71/3$ | $27$ | $31$ | $89/2$ | $64$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $\sigma(P)$ | $15/2$ | $15/2$ | $10$ | $10$ | $12$ | $12$ | $15$ | $15$ |

![Optimal low-precision rational chart runtime across precisions](cuts.png)

Here is the finite rational proof of the curve. Scale positions by $m$ and take $0\le\delta\le15/2$. Larger $\delta$ cannot improve on the top-only baseline. A column of residue $j\in[0,27)$ has positions $j+27v<64$. Count its available positions $k_j$ at or above $64-P-\delta$, and let $e_j$ be the total column length. A forced top selects its whole available tail at no extra closure cost. Let their accumulated values be $k_0,e_0$. For an optional column, using all $k_j$ has closure cost $e_j$. Using part has cost per bit at least $e_j/k_j$, since the inaccessible prefix costs the same. For a positive length $c_j$ of columns of one type any fractional proportion of full columns realizes this rate. Equal types occupy boundedly many intervals. Selecting a contiguous part of each realizes the optimum by a bounded-band chart. Integral rounding costs $O(1)$ positions. Zero top width can be replaced by one bit.

Optional columns form a fractional knapsack with costs per bit $1,3/2,2,3$. A saving $s$ requires at least $s$ input bits and closure at most $30-s$. At fixed $(P,\delta)$ the greatest allowed $s$ is the minimum of the following six capacities, omitting optional types with $k_j=0$:
$$
 k_0+\sum c_jk_j,\qquad
 \frac{30-e_0+\lambda k_0+\sum c_j(\lambda k_j-e_j)_+}{1+\lambda},
 \quad \lambda\in\{0,1,3/2,2,3\}.
$$
Necessity follows by pricing each chosen bit at $\lambda$. Sufficiency follows by filling optional columns in ascending order of cost per bit, with the last type used fractionally.

For reproducibility, the only remaining optimization has two real variables and rational affine pieces. Column counts are affine wherever the order of $0,27,64-27v,64-\delta-27v,64-P-\delta-27v$ for $v=0,1,2$ stays fixed. Intersect each of the seven claimed $P$ intervals with these order lines in the $(P,\delta)$ strip. This produces respectively $1,3,2,2,2,2,4$ convex cells. In each clip the polygon successively to the six half-planes “capacity at least the claimed saving.” In any nonempty result its vertex centroid has a tight capacity. Thus no point satisfies all six strictly. This last test works also for segments and points, since a nonnegative affine function vanishing at the vertex centroid vanishes throughout the polygon. For lower witnesses interpolate $\delta$ between the endpoint pairs $(15/2,15/2),(15/2,0),(0,0),(20/3,6),(6,6),(6,0),(0,0)$ on the seven segments. All six capacities meet the claimed saving at every crossing of an order line and at both ends, hence throughout by affinity. The exact-arithmetic clipping certificate and a separate optimizer over $\delta$ are executable. The integer implementation also agrees with exhaustive enumeration of all 63,483 nontrivial masks containing the top bit at widths 12 through 16. [Certificate](cuts.py) · [Integer-precision values](cuts.csv)

## 3. A uniform saving for bounded signed weight

**Theorem 3.** For fixed $s$, suppose either $K_2$ or $J$ is a sum of at most $s$ signed powers of two modulo $N$. There is an explicit $\epsilon_s>0$ and a complete solver in $O_s^*(2^{(113/128-\epsilon_s)n})$ expected time. Other multiplier bits may be dense in the ordinary unsigned representation. No assumption is made on $K_1,G,M$. The following deliberately conservative constant works. Put $\alpha=30/64$, $\eta_0=1$. For $i=0,\ldots,s-1$ set
$$
 L_i=\lceil1/\eta_i\rceil,\quad C_i=(L_i+1)^{s+1},\quad T_i=C_i(C_i+1),
 \quad l_i=\alpha/(8C_i),\quad
 \eta_{i+1}=l_i/[64T_i(L_i+1)].
$$
Take $\epsilon_s=\min_i l_i/8$.

*Proof.* Combine equal powers in the certificate first, carrying or cancelling until the positions are distinct. Oddness requires a term at position zero. At most $s-1$ positive positions remain, so one open interval $(\eta_{i+1}n,\eta_i n)$ contains none. Omit subscripts for this interval. Classify shifts at least $\eta n$ as large and the rest as small. The small signed sum $C_0$ is odd, with $\log_2|C_0|\le\eta_{i+1}n+O_s(1)$. Let $\Gamma$ be all nonnegative sums of the large shifts below $n$, including zero. Each uses at most $L$ summands and $|\Gamma|\le C$. It can be generated in polynomial time for fixed $s$.

If the sparse multiplier is $J$, keep its large shifts and its single small coefficient $C_0$. If it is $K_2=C_0+B$, multiply the finite geometric inverse by $Q=|C_0|^{L+1}$. Up to an overall sign the numerator is $\sum_{j=0}^{L}(-B)^j C_0^{L-j}$. Terms past this point vanish modulo $N$. In either case there is a certificate with shifts in $\Gamma$ and
$$
 \log_2\max(Q,\max_h|c_h|)\le (L+1)\eta_{i+1}n+O_s(1)=g.
$$
Cancellation only decreases the required bound.

Start with the interval $U$ of $\lfloor ln\rfloor$ bits ending just below $2b$. Form the union of $U+\gamma$ for $\gamma\in\Gamma$, clipping at $n$. Its size is at most $C|U|\le a/8+O(1)$. Add a top band of just sufficient width that the resulting set $S$ has
$$
 k=\lfloor(a+|U|)/4\rfloor .
$$
The size changes by at most one at each step. Every positive macro shift sends $S$ inside itself after clipping, since the initial union is closed upwards under those shifts and the top interval has the same property. There are at most $C+1$ input bands and $T$ active band-digit pairs. Without coefficient padding the pre-shift uncertainty is inside $S$. Padding introduces at most $T(g+1)$ positions. Each position has at most three downward copies, and every position in $U$ has at most two. It follows that $e\le3k-|U|+3T(g+1)$. The chart lemma contributes at most $Tg+O_s(1)$ setup exponent and $4Tg+O_s(1)$ verification exponent. Both time exponents are bounded by
$$
 n-a/4-|U|/4+7Tg+O_s(\log n)
 \le n-a/4-l n/8+O_s(\log n).
$$
For fixed $s$ the number of bands and all indexing dimensions are constants. A supplied signed representation suffices. Alternatively enumerate the $O_s(n^s)$ signed descriptions for $K_2$ and $J$ and compare them to the actual input. This proves the uniform bound including families whose digit positions approach zero as a fraction of $n$. ∎

**Generator-related inverse.** For any polynomial-value odd $H_0$, let $R$ be a signed representative of $J(2^b-H_0)\bmod 2^{2b}$ and set $g=\lceil\log_2|R|\rceil$. Modulo $2^b$ this supplies $|H_0|J\equiv\pm R$. The two bands separated by $b$ in Theorem 2 still need just this precision. The lower pre-shift band can grow upwards by $g$ bits. For $g<3a/16$ it ends below $2b$, so the expansion adds at most $2g$ middle bits. With $\delta=(a-2g)/5$ one obtains $k=2\delta$, $e\le3\delta+2g$, and time $O^*(2^{n-(2a-4g)/5})$. Thus even an exponentially large residual with $\limsup g/m<45/8$ beats $113/128$. All bits of $J$ above precision $2b$ can be arbitrary.

Fixing an arbitrary high half of $K_2$ alone leaves every odd low residue available. For linear $p$ the polynomial-value one-band rational certificates with any fixed polynomial bound cover only polynomially many low residues, out of $2^{p-1}$. Likewise a fixed number of shifts with polynomial coefficients gives polynomially many at that precision. The two-band construction in Theorem 2 allows a linearly wide dense interior band. The broader mirror promise with a free dense low half, and the full thick generator promise $|J(2^b-H_0)|_{2^{2b}}\le2^{24m}$, have no all-matrix improvement established here.

## 4. A forward refined-cube reporter without constant filler rows

**Theorem 4.** Suppose $qK_2=c\bmod 2^p$ with $q>0$ odd and $c$ odd. For each branch on a refined cube, take signed representatives of its integer-affine coefficients $\lambda_j$. Set $\ell_i=\min(n,\lceil\log_2(1+\sum_j|\lambda_j|)\rceil)$, and $l_i=\min(\ell_i,p)$. Let $V_i$ be supported on $[0,l_i)\cup[p,n)$ and $\rho=\dim(M_LV_L+M_HV_H)$. A direct forward reporter takes expected time
$$
 O^*\!\left((q+|c|)^2+H\min(1,|\Lambda|2^{\rho-n})\right),
 \qquad |\Lambda|=O((q+|c|)^2),
$$
where $\Lambda$ is its actual deduplicated set of quotient values. The first multiplier may be arbitrary.

*Proof.* Base and singleton evaluations give the exact coefficients in polynomial time. The possible integer sum fits an interval of length at most $2^{\ell_i}$ or the whole word. At most two aligned $\ell_i$-bit blocks suffice in the former case. The invertible $A_b$ maps each such block to another aligned block, since its linear action preserves the space of low bits. For a low-$p$ input block, the $q$ lifts $(cw+j2^p)/q$, $0\le j<q$, meet $O(q+|c|)$ aligned output blocks of width $2^{l_i}$ after reduction. If $\ell_i\ge p$ a single unrestricted lower residue space suffices. High bits above $p$ are free. Map both branch block labels to the quotient by $M_LV_L+M_HV_H$ and form their possible XORs $\Lambda$. Test that quotient before scanning the cube. The pass probability is exactly $|\Lambda|2^{\rho-n}$, and the scan checks the original observation. ∎

This direct construction uses the refined carry property. In the half-precision case $M=[I\mid\mathrm{bitreverse}]$ the independent high halves already span the entire syndrome space. Even perfect modeling of the low halves alone then gives no full-target rejection as long as the high halves are independently relaxed. The faster all-$K_1$ half-precision bound in Section 2 uses their dependencies.

**Theorem 5.** For $d=\lfloor .313983n\rfloor+O(1)$ there is a physical refined cube, a growing odd final multiplier, and a full-rank observation with both halves invertible such that

- the syndrome image spans all $n$ affine coordinates and all $H$ syndromes can be distinct,
- the ordered forward reporter takes $O^*(1+2^{3d-n})$ expected time for **every** observation matrix on this family.

*Construction and running time.* Use $u=z\in[0,2^d)$, $G=N-2^d$, $K_1=1$, $K_2=\pm q^{-1}\bmod N$. Choose $q=3^j$ with $j$ minimal subject to $2\cdot3^{j-2}>n$. Thus $q=O(n)$. The stride addition is the exact zero-carry trace with the low $d$ positions free and all others pinned zero. No free positions are $a$ apart. Since $d<b<a$, both branches' middle words are fixed outside their low $d$ bits, and those bits are $z$ or its complement. Their coefficient spreads are $2^d-1$. Theorem 4 with $p=n$ has $\rho\le2d$ and $|\Lambda|=O(q^2)$. This proves the reporting bound. The union of polynomially many affine spaces can be exponentially sparse while its affine hull is the whole target space.

*Full affine span before choosing the right observation.* The low branch output is $\pm q^{-1}z$. Put $l=\lceil\log_2 q\rceil+2$. For large $n$, $q2^l<2^d$. Taking $z=q t$, $0\le t\le2^l$, supplies independent differences spanning the bottom $l$ unit coordinates, for either sign (for the negative sign use the interval $[-2^l,-1]$). Taking $0\le z<q$ supplies $\lceil vN/q\rceil$ for the positive sign and $\lfloor vN/q\rfloor$ for the negative sign, $0\le v<q$, by reducing $qx=\pm z\bmod N$. At positions $i\ge l$, for $v\ne0$ their bits coincide with those of $\lfloor vN/q\rfloor$. The distance of $vN/q$ to a multiple of $2^i$ is at least $2^i/q>1$.

Take $v=2^h\bmod q$. The high $n-l$ bits are consecutive digits of the cyclic binary expansion of $1/q$, with initial position shifted by $h$. Its least period is $P=\operatorname{ord}_{3^j}(2)=2\cdot3^{j-1}$. Indeed $4-1=3$ and cubing a number congruent to one modulo three increases the three-adic valuation of its difference from one by exactly one. The minimal binary shift polynomial of that sequence divides $X^P-1=(X^{3^{j-1}}-1)^2$. It has a root of order exactly $3^{j-1}$. Without such a root it divides $X^{2\cdot3^{j-2}}-1$, contradicting the least period. The root's degree over $\mathbb F_2$ is $\operatorname{ord}_{3^{j-1}}(2)=2\cdot3^{j-2}>n$, by its Frobenius orbit. A nonzero affine relation on the high digits would therefore be impossible, as multiplying its shift polynomial by $X+1$ kills its constant and gives an annihilator of degree at most $n$. Together with the low units this proves left affine span $n$.

*Invertible halves and injectivity simultaneously.* Choose $n$ paired differences whose left parts are a basis. In its coordinates the tested syndrome differences for $[I\mid B]$ define $I+BT$, with $T$ the fixed linear map to their right parts. Let $B$ be uniform invertible. If $\operatorname{rank}T=h$, inclusion-exclusion on subspaces gives
$$
 \Pr(I+BT\text{ invertible})=\sum_{i=0}^h(-1)^i a_i,\qquad
 a_i=\frac{2^{i(i-1)/2}\binom hi_2\,2^{(n-h)i}}
               {\prod_{v=0}^{i-1}(2^n-2^v)} .
$$
Only subspaces disjoint from $\ker T$ can lie in the kernel. Their number is the Gaussian binomial times the number of lifts into $\ker T$. On each, the images under $B$ of a prescribed ordered basis are fixed. The Möbius coefficient $(-1)^i2^{i(i-1)/2}$ follows by expanding $\prod_{v=0}^{i-1}(1-2^v x)$ at $x=1$, equivalently by the Gaussian binomial recurrence. Consecutive ratios equal $(2^h-2^i)2^{n-h}/[(2^{i+1}-1)(2^n-2^i)]\le1/(2^{i+1}-1)$. For $h\ge2$, $a_1\in[3/4,1]$, $a_2/a_1\ge1/6$, and $a_3\le a_2/7$ (absent terms are zero). Thus the probability is at least $3/28$. For $h=0,1$ it is at least $1/3$ for $n\ge2$. Meanwhile a collision has probability at most $\binom H2/(2^n-1)$ by Section 1, which tends to zero. Some invertible $B$ satisfies both conditions. This last selection is an existence proof. The reporter accepts the supplied matrix without searching for $B$. ∎

## 5. Dense saddle cubes, dissection keys and transforms

Take the production $K_1,K_2$, $M=[I\mid\mathrm{bitreverse}]$, and the production or alternating stride. Sample an actual addition trace at a raw seed, pin the middle member of every $a$-chain with adjacent free vertices, and retain the first refined cube of the requested dimension. Every vertex was checked against the original trace and both integer-affine middle sums. At $n=64,d=20$, $H=1,048,576$.

| Exact native result | Production stride | Alternating stride |
|---|---:|---:|
| Distinct full syndromes | 1,048,576 | 1,048,576 |
| Affine span of the two **unprojected** output words | 128 | 128 |
| Evaluation rank of degree $\le2$ on those 128 coordinates | 8,257 / 8,257 | 8,257 / 8,257 |
| Min / max degree of a nonzero syndrome row combination | 18 / 20 | 18 / 20 |
| Nonzero vector ANF coefficients | 1,048,576 | 1,048,576 |
| Mixed rank on every nontrivial positional split | 64 | 64 |
| Mixed rank on top $b$ bits of both middle words, balanced split | 54 / 54 | 54 / 54 |
| Exact binary rank of the bit-zero communication matrix | 1,023 / 1,024 | 1,023 / 1,024 |
| Distinct canonical four-list correction values | 1,048,452 | 1,048,452 |
| Distinct 27-bit projections of sampled four-point differences | 81,587,629 | 81,577,632 |
| Walsh support of bit zero / middle bit / seeded dense parity | 1,046,940 / 1,048,576 / 1,046,947 | 1,046,995 / 1,046,921 / 1,046,965 |
| Longest propagated carry in middle list addition, left / right | 25 / 22 bits | 25 / 24 bits |
| Longest propagated carry in final multiply split, left / right | 22 / 23 bits | 22 / 24 bits |

The paired quadratic rank counts $1+128+\binom{128}2$ evaluation columns over $\mathbb F_2$. A polynomial of degree at most two vanishing on all paired outputs has zero multilinear coefficients. Pullback under a surjective linear $M$ preserves nonzero Boolean polynomials and degree at most two. Therefore **every full-rank observation matrix** on either of these two native cubes lacks even a quadratic equation capable of rejecting a single target by vanishing on the image. This holds simultaneously for all matrices, and permits verification of the certificate from a subset of physical vertices. Full paired affine span already rules out any constant filler equation. [Deterministic cube masks, counts and lower-width results](dense.csv)

For a positional cut $X\mid Y$, the span of the four-point differences of $S$ equals the span of its ANF coefficients meeting both blocks, by Boolean Möbius inversion. A complete set of unary XOR keys for a projected syndrome exists precisely when this span lies in the projection kernel, by evaluating the two axis restrictions. For each $j\ne0$, the coefficient vectors containing both free bits $0,j$ span 64 on both cubes. Every cut separates some such pair. Grouping parts of a $k$-list partition therefore also forbids any nonzero exact additive projected row. For the four-list test split consecutive free variables into four equal blocks, take the unary axis evaluations, and compute the cardinality of the residual palette on every vertex. The axis assignments alone force 125 values of the input to share one residual. All other residuals were distinct.

For arbitrary two-list unary keys with a residual palette of size $s$, a four-point difference is an XOR of four palette members. Its possible values number at most $1+\binom s2+\binom s4$, since repetitions cancel. The table counts distinct projected differences by taking every row against the first row and every column against 128 anchor columns, marking the low 27 bits. Thus either cube requires **at least 212 corrections** even with arbitrary unary keys, since $1+\binom s2+\binom s4\ge81{,}577{,}632$. Explicitly expanding these corrections at each of 1,024 endpoints costs at least 217,088 records or probes, also for a uniform full target. An implicit correction or a deliberately lower-dimensional projection has a different cost. Bit $i\ge n-b$ of $A_b(y)$ is exactly $y_i$. The top middle coordinates reach degree 20. Their certificates show that those bits still have jointly nonlinear dependence on the two lists. The carry statistic uses a generate followed by zero or more propagate bits, truncated at the word boundary. For the last multiplication the two addends are the products of $K_2$ with the low and high halves of the post-shift input. The depth statistic depends on the specified implementation.

**Uniform-target transform bounds.** On any injective cube, form the $H$ by $2^n$ kernel $D(z,t)=[S(z)=t]$. Its rows are different unit vectors. Thus its rank is $H$ in every field, and every real rank-$m$ representation incurs relative squared error at least $1-m/H$ under the **uniform joint distribution** of $z,t$. For an explicit Walsh expansion, even target-dependent choice of $m$ frequencies has that same relative lower bound. Every nonempty target is a point mass with all $H$ normalized coefficients of magnitude $1/H$. Real polynomial spaces of degree $j$ have at most $\sum_{i\le j}\binom di$ such frequencies. Randomizing these expansions preserves the squared-error bound by expectation. These conclusions hold for typical dense observations as quantified in Section 1 and for the two native cubes.

For an exact one-sided binary polynomial filter of degree $j\le d$, the best possible mean number of false candidates with free target-dependent polynomial choice on an injective cube is exactly $H(2^{d-j}-1)/2^n$. A nonzero degree-$j$ Boolean polynomial has weight at least $2^{d-j}$. Split on a variable in a top monomial and induct on its degree-$j-1$ derivative, each nonzero derivative contributing at least one point in the two slices. A constant nonzero polynomial starts the induction. On each nonempty target fix $j$ literals of its unique input to attain equality, using zero on empty targets. Similarly, full explicit ANF expansion of the target-specific equality predicate has mean $3^d/2^n$ monomials, by summing $2^{d-|z|}$ over all singletons. These small absolute means explain why full-target reporting does not inherit a time lower bound from relative-energy or planted-syndrome arguments.

If the physical formula is replaced by a value oracle for an arbitrary injective table of full affine span, there is a sharp $\Theta(H)$ uniform-target query bound at $2d<n$. Choose a table with two disjoint affine bases among its values, possible for $H\ge2(n+1)$ and large $n$ (a translate of a basis can avoid the first basis). On an absent target, replacing any unqueried entry by the target preserves injectivity and at least one basis. An always-correct algorithm must query every position. Such targets have probability $1-H/2^n$. The physical formula supplies information that this oracle removes. Neither this argument, the rank proofs, nor the finite carry measurements settle unrestricted dissection or probabilistic-polynomial batching for dense physical cubes.

## 6. Reproduction and remaining openings

**All 277 solver answer lists matched exhaustive oracles**, with 4,397 listed seeds and 64 empty lists. The drivers cover every width from 12 through 24 and native 64-bit slices. Counts below distinguish oracle domains from targets sharing a single oracle pass.

| Solver or audit | Exact comparisons | Oracle work |
|---|---:|---:|
| Inverse charts, including automatic rational and sparse orbit selection | 129 target lists | 122,339,328 points, 472,312 additional anchor containments |
| Ordered saddle reporter, both signs | 84 target lists on 28 cubes | 2,099,104 raw seeds, three targets per cube |
| Half-precision forward refined reporter | 56 target lists on 28 cubes | 2,099,104 raw seeds, two targets per cube |
| Supplied row masks and streamed seeds | 8 target lists | 16,384 raw seeds, two targets per instance |
| Additional physical product/parity fibers | 86 target lists on four physical gadgets | All informative targets, including all 64 product targets of the wide native gadget |
| Separate dense transforms | 28 complete cubes | 2,099,104 vertices |

The inverse audits include 66 entire seed domains and ten native graph slices totaling 18,128,896 points. Whole-domain oracles mix both branches at every raw seed. Native graph-slice oracles invert the right branch and subtract the stride. The indexed solver checks from the left. The implementation includes independently invertible halves, jointly full-rank singular halves, identical halves, even and odd strides, and a 4,096-hit zero-stride control. It made 1,899,921,769 candidate checks, including repeated anchor combinations before checking true anchors. These finite counts measure work. All 20 width-12 and width-64 inverse runs also reproduced their output with undefined-behavior traps enabled. [Inverse lists and counts](atlas.csv) · [Executable join](atlas.cpp) · [Chart selection, input generation and exact LLL](atlas.py)

The native full-span ordered examples both had $2^{20}$ distinct syndromes, rank 64, and a forward quotient of codimension 24. Their union guards accepted respectively 522,880 and 524,396 of the $2^{24}$ quotient values. The degree and span claims for the growing example are asymptotic. At $n=14$ the negative-sign ordered test had affine span 12, and its answer lists still matched. On the native half-precision control with a dense first multiplier and bit reversal, the independent high-bit relaxation accepted every target. The aligned-halves example instead had 19 allowed cosets of dimension 52. [Ordered reporters](cubes.py) · [Full-span cases](ordered.csv) · [Half-precision cases](partial.csv)

The rectangle audit optimizes over **every union of rectangles** at $r=1,2$ with arbitrary overlap and distinct false positives. It also checks the output-sensitive enumerator on all informative fibers of the physical gadgets after verifying their actual mixer predicates. Finite small optima supplement the asymptotic proof. [Enumeration](covers.py) · [Exact finite optima and fiber checks](covers.csv)

Run from this directory with a C++20 compiler, Python 3 and NumPy 2. Python reads the earlier carry and lattice primitives with bytecode writes disabled. The phase builder updates exact Gram–Schmidt coefficients incrementally and independently checks the final reduced basis. The graph implementation includes the earlier physical mixer and chart geometry. Pillow is used only to regenerate the figure.

~~~sh
set -eo pipefail
TMPDIR="$PWD" g++ -std=c++20 -O3 -march=native atlas.cpp -o .atlas
python -B atlas.py 12
python -B atlas.py supplied-audit
python -B atlas.py | diff - atlas.csv
python -B cubes.py dense | diff - dense.csv
python -B cubes.py ordered | diff - ordered.csv
python -B cubes.py partial | diff - partial.csv
python -B covers.py | diff - covers.csv
python -B cuts.py check
python -B cuts.py | diff - cuts.csv
python -B cuts.py figure
~~~

To stream the complete graph's seeds, pass one left and right row mask per input line in least-significant syndrome-bit order. Integers accept decimal or a zero-prefixed hexadecimal representation. The finite C++ verification backend supports widths up to 64 and uses signed-int digit coefficients and denominators. The driver takes the universal top-band chart if a supplied certificate exceeds that native representation. The direct rational option takes $Q,c$ with $QJ=c\bmod 2^p$. The orbit option accepts signed binary digits of the indicated multiplier. The first invocation below uses a supplied output mask and a general shifted numerator. The supplied-input audit generates concrete instances for all three forms and checks their streamed outputs.

~~~text
python -B atlas.py solve n K1 K2 G target output_mask Q h0:c0 h1:c1 ...
python -B atlas.py solve-rational n K1 K2 G target p Q c
python -B atlas.py solve-orbit n K1 K2 G target direct|inverse h0:sign0 h1:sign1 ...
~~~

The sharp rectangle thresholds concern a fixed predicate or an explicitly priced target-label interface. The exact precision curve prices downward-closed coordinate supports. General dense full-target reporting still needs a way to construct its rare hits cheaply. The empirical quadratic obstruction applies even before choosing $M$, while the polynomial-time ordered example shows that full affine span alone permits cheap rejection. The unrestricted all-instance uniform-target exponent established in the campaign remains $113/128$.
