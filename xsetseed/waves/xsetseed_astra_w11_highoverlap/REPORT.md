# Wave 11C. Rational quotient joins, physical inner sets, and signed carry

For $QI\equiv R\bmod 2^P$ at the balanced long-prefix width, the whole family $\log_2|QR|\le 9.52111n/64$ admits an exact solver in **$O^*(2^{54.98497n/64})$**. A separate constant-load construction allows two dense, separated bands in the inverse, with arbitrary higher bits. For that particular raw-substring hashing mechanism the density exponent of the admissible multipliers is sharp.

On the Wave 5C physical example, large clusters of cells can share a single short-key coset. Thus the proposed expansion for every cluster is false. Nevertheless, processing one complete input neighborhood per requested entry with the published prescribed-entry multiplication charges costs at least **$2^{(56.68958-o(1))n/64}$**, even with arbitrary outer tiles and a choice of input endpoint for each request in a fixed rotation. Joint pruning from both inputs and unrestricted dispatch between rotations have different accounting.

Exact four-feature nonnegative-output carry factors are impossible from **width 17** onward. A separate argument gives a stretched-exponential local-load lower bound for logarithmically growing overlap caps below half the binary logarithm of the carry width.

All bit-count exponents quoted per 64 bits below are multiplied by $n/64$. Constant roundoff in positions is harmless. The shifts are $a=\lfloor(30n+32)/64\rfloor$, $b=\lfloor(27n+32)/64\rfloor$, $A_i(z)=z\oplus(z\gg i)$, and $F(u)=K_2 A_b(K_1 A_a(u))\bmod 2^n$. Both multipliers are arbitrary growing odd units unless a theorem specifies the first or second one. The stride $G$ is arbitrary in the algorithms. Every reported seed is checked against $M'_LF(u)\oplus M'_HF(u+G)=t$. Time is averaged only over the uniform target for each given full-row-rank $M$. [Problem and uniform bound](../../MATH_AND_WAVES.md) · [Wave 10C](../xsetseed_astra_w10_frontier/REPORT.md)

## 1. A rational relation can eliminate a whole lattice dimension

Choose a top chart width $k\le n-2b$ in the two-full-window range. Put $m'=2^{n-k-\Delta}$, $s_i=n-k-ib$ for $i=1,2$, $N=2^k$, and $W=2(2^{n-a}-1)$. Here $0\le\Delta<b$ is a freely chosen loss of precision. Write $I=K_1^{-1}\bmod 2^n$. Given a low output word, multiply by $K_2^{-1}$ and apply $A_b^{-1}$ with a zero top completion, then clear both intervals $[s_i,s_i+k)$ to obtain $C$. Every true $y=K_1A_a(u)$ has

$$
 y=C+2^{s_1}z_1+2^{s_2}z_2\pmod {2^{n-k}},\qquad 0\le z_i<N.
$$

For an integer $Q>0$, let $R_i$ be the centered representative of $QI\bmod 2^{ib-\Delta}$. Choose a set $J\subseteq\{1,2\}$ of windows to keep as separate digits. A necessary test on two unary anchors is membership of $QI(C_H-C_L)-QG\pmod {m'}$ in the image of the box

$$
 [-A,A]+\sum_{i\in J}2^{s_i}R_i[-N+1,N-1],\qquad
 A=QW+(N-1)\sum_{i\notin J}2^{s_i}|R_i|.                         \tag{1}
$$

Indeed $A_a(u)-u$ is a signed integer of magnitude at most $2^{n-a}-1$ modulo the word, so the raw difference lies within $W$ of $G$. Each remaining digit difference has magnitude at most $N-1$. Equation (1) charges the magnitude of a discarded window once. The same scaled test works for even $Q$.

**Reporting.** A fixed-dimensional grid gives constant probes per unary anchor. The kernel of the map $z\mapsto z_0+\sum c_i z_i\bmod m'$ is an integer lattice. Scale its axes by the reciprocals of the box radii, and reduce a primal basis $b_i$ by LLL. In fixed dimension its orthogonality defect is bounded, so its reciprocal basis satisfies $\|b_i\|\,\|b_i^*\|=O(1)$ by the cofactor formula. Hash the point representing an anchor, $(x/A,0,\ldots,0)$, by its fractional reciprocal coordinates. Choose circular bin widths within a factor of two of $\min(1,c\|b_i^*\|)$, with $c$ large enough for the scaled box diameter. A box match lies in neighboring bins on all axes. Conversely a neighboring-bin hit has signed coordinate differences $O(\|b_i^*\|)$ modulo integers, hence an integral lift in a constant enlargement of the box after unscaling. Zero coefficient axes can be dropped. Each anchor uses one bucket and a constant number of probes. For $J=\varnothing$, sorting a circular interval suffices.

Rank-nullity in the affine output graph supplies two $k$-spaces fixing opposite low outputs. If they intersect in dimension $c$, use $2^{n-2k+c}$ blocks with $2^{k-c}$ anchors per side. Their shared $2^c$ completions are expanded after a bucket hit. This makes the build $O^*(2^{n-k})$, the working space $O^*(2^k)$, and the leaves unique after deduplicating neighbor bins. Averaging over $t$ visits every full output pair with weight $2^{-n}$. The two raw words are then independent uniform words. For a grid hit, restoring its actual digits in (1) places their *scaled full difference* in an enlarged box of the same widths. Any arc of length $O(A)$ has probability $O((A+\gcd(Q,m'))/m')$ under the uniformly distributed subgroup translate, and $A\ge QW\ge\gcd(Q,m')$. Taking the union over the retained digits proves the all-solutions bound

$$
 O^*\!\left(2^{n-k}+2^n\min(1,A N^{|J|}/m')\right).                 \tag{2}
$$

The argument handles singular observation halves and $G=0$. Each anchor still occupies one bucket with a retained digit. [Underlying inverse-chart construction](../xsetseed_astra_w3_lll/REPORT.md)

**Heights and discovery.** For a desired balance $64-k$, write $x=\log_2 Q$ and $y_i=\log_2\max(1,|R_i|)$ in the same units. Equation (2) reaches the balance when

$$
 x\le 30-(|J|+2)k-\Delta,\qquad y_i\le 27i-(|J|+2)k-\Delta\quad (i\notin J).       \tag{3}
$$

For a supplied congruence $QI=R\bmod 2^P$ take $\Delta=(2b-P)_+$, so both bounds satisfy $y_i\le y=\log_2\max(1,|R|)$. The sign of $R$ is immaterial. One can also search (3) directly. Use the lattice of $(Q,QI-2^{ib-\Delta}z_i:i\notin J)$, with the coordinates scaled by the desired heights. A shortest nonzero vector in dimension at most three, or fixed-dimensional integer feasibility with the added bound $1\le Q\le Q_{\max}$, suffices. The latter enforces a nonzero denominator even in degenerate boxes. Constant-factor slack is free in the exponent. Enumerating integer $k,\Delta$, retained subsets, and dyadic heights is polynomial. Thus an approximate rational with a certified small **modular residual** is handled directly with its actual bounds in (1). The required approximation metric is circular magnitude at the indicated dyadic precision. [Fixed-dimensional integer feasibility](https://doi.org/10.1287/moor.8.4.538)

At $k_*=(64-8\gamma)/7=8.31925878\ldots$, where $\gamma=\log_2\lambda-1$ and $\lambda^4=3\lambda^3+2\lambda+4$, the balanced $q_0=34-k_*-4\gamma$ gives $P=30+q_0=52.79814696\ldots$ and $\Delta=1.20185304\ldots$. Both absorbed windows in (3) allow $x\le12.15963$, $y\le9.15963$ to displayed precision. Retaining only the upper window allows $x\le3.84037$, $y\le27.84037$. Their union covers every $\log_2 |QR|\le12.159629n/64$ at this time target. Equation (3) gives the exact boundaries.

For the entire proposed hyperbola $x+y\le H=q_0-10-(4k_*-30)=9.5211118\ldots$, optimize $k$ first. Two valid cuts, capped at 10, are

$$
 k_0=\tfrac12(\min(30-x,27-y)-\Delta),\qquad
 k_1=\tfrac13(\min(30-x,54-y)-\Delta).
$$

Use the larger cut. On $y=H-x$, its minimum occurs at $x=(3H+\Delta-21)/5=1.75303770\ldots$, $y=7.76807412\ldots$. This follows by intersecting the increasing branch of $k_0$ with the decreasing $k_1$ and checking both endpoints and the other, decreasing branch of $k_0$. The resulting time exponent is **54.98496358**. At $x=y=H/2$, the earlier Wave 7B interval test at precision $P$, cut $64-P$, already gives about **52.96241**. Its general cost at that cut is the maximum of $P,64-P+34+x,64-P+37+y$. Thus the improvement depends on the heights and the precision at which the relation holds. For full $P\ge54$, (3) with just the upper digit retained gives **54** at $Q=1, |I|_{2^{2b}}\le2^{24n/64}$. [Wave 7B companion and modulus](../xsetseed_astra_w7_primal/REPORT.md)

There is an exact count for the primitive short-rational input class itself. With odd positive denominator, signed odd numerator and product bound $X$, it is $2\sum_{d\le X,\ d\text{ odd}}\#\{1\le e\le X/d:e\text{ odd},\gcd(d,e)=1\}$ distinct residues modulo $2^P$ if $2X^2<2^P$. Equal residues would give a cross determinant divisible by $2^P$, hence zero, and reduction and sign normalization give uniqueness. The count lies between $\Omega(X)$ and $O(X(1+\log X))$. A relation with both integers even can instead be divided by their common power of two with the corresponding loss of modular precision.

## 2. Two inverse bands and a matching raw-tag density theorem

Use the **whole** available long prefix $p=n-k$, $q=p-a$, $j=n-2b$, $s=j-k$. The long unknown windows start at $s,s+b$. Only the first is present in the short prefix. The earlier requirement that an entire enumerable quotient cover fit in memory is unnecessary for this unary hash. Choose a raw query band $[t,q)$ of width $d=q-t>0$, with $t=j+u$, $u\ge0$. The other long band is $[a+t,p)$. Assume the displayed balanced proportions or their small perturbations, so $2a+t\ge n$, $q\le n-k-b$, and $q\le n-a$.

For a bounded positive integer $Q$, suppose

$$
 |QI|_{2^b}=O(2^u),\qquad |QI|_{2^{2b}}=O(2^{a+u}),                 \tag{4}
$$

where circular magnitude is the least absolute residue. Clear the variable windows in a representative of each coset. On the short prefix all scaled raw values $Qv$ differ from the scaled cleared anchor by $O(2^t)$ modulo $2^q$. On the long upper prefix the error is $O(2^{a+t})$ modulo $2^p$. Indeed the two errors are at most $N2^s|QI|_{2^{2b}}+N2^{s+b}|QI|_{2^b}$ for the upper band, and at most $N2^s|QI|_{2^{q-s}}$ for the lower, where $q-s=2b-a<b$. The inverse image of the corresponding circular interval under ordinary multiplication by $Q$ has $O(Q)$ possible tags after binning. Enumerate the intervals by ordinary division for each possible wrap. With $Q=1$ and the constants in (4) small enough, each interval meets at most two bins.

The long endpoint tries its two raw slices $l,h$. The original seed slices there are $l\oplus h,h$. Guess the two entering carries in adding $G$ and emit the XOR of the updated slices. The short endpoint emits its candidate raw slices. The true tag is shared, also for the independent-entering-carry cover. In the two-bin case the loads are at most 16 and 2. A shared label confines the *actual* short raw slice to $O_Q(1)$ possibilities given the long candidates. Indeed, any two compatible short candidates have difference, in units of a tag, within $O_Q(1)$ of some $z2^d/Q$, $0\le z\le Q$, by subtracting their scaled interval constraints. The actual short raw slice is uniform for a uniform independent full short word. Hence the passing fraction is $O_Q(2^{-d})$. A canonical first shared label removes duplicates. Conditional on the whole long word and short $y\bmod2^q$, the remaining raw difference is uniform on one class modulo $2^q$. In the ordinary two-window grid each fixed digit pair has $O(W/2^q+1)$ allowed error values on that class because $2^q\le W$. Thus the time including verified leaves is $O^*(2^{n-k}+2^{n+3k-a-d})$, with $O^*(2^k)$ space. This also works with subexponential $Q$ at a subexponential overhead. [Conditional grid counting](../xsetseed_astra_w4_ylang/REPORT.md)

At $k_*$, $d=4k_*-30=3.27703513\ldots$ suffices for 55.68075. Now $u=54-5k_*=12.4037061\ldots$. Modulo $2^{2b}$, (4) allows each of a signed low band of about **12.4037** bits and a signed coefficient of $2^b$ of about **15.4037** bits to vary freely. Higher inverse bits are unrestricted. For example at $n=64m$, $I=1+2^{41m}$ passes with $Q=1$. Wave 7B's short-relation accounting requires heights $x<22.5-k, y<19.5-k$ to beat 56.5 for $k>7.5$. Reducing $QI=R\bmod 2^{64m-km}$ modulo $2^{41m}$ gives $Q=R$, which requires $y\ge23-k$. This includes even $Q$.

**Converse for listing these raw slices.** Suppose every short key and every long key can list *all actual values* of its respective raw tags using at most $L=2^{o(n)}$ labels per tag. A progression $0,z,\ldots,(N-1)z\bmod M$, translated arbitrarily, meeting only $L$ bins of width $B=M/2^d$ admits $1\le h\le L$ with 
$$
 |hz|_M=O(LhB/N).
$$
Two of its first $L+1$ terms occupy the same bin, giving step magnitude at most $B$. The subsequence at multiples of $h$ cannot traverse more than $(L+1)B$ in that signed direction without visiting more than $L$ bins, since it cannot skip a bin. Here $L+2<2^d$ and $N\gg L$. The argument includes zero steps.

The short coset has a free $k$-bit digit, yielding this progression with step $I\bmod 2^{2b-a}$ after division by $2^s$. On the long side choose the two legal cosets whose copied digit masks are identical or complements. Both exist because low canonical $y\bmod2^{n-k}$ is a bijective coordinate of the low output. Their upper raw slices give progressions with steps $I(1+2^b)$ and $I(1-2^b)\bmod2^{2b}$, up to a translate and sign. The three applications give small denominators $h_0,h_+,h_-$. Taking $Q=2h_0h_+h_-$, adding and subtracting the two upper congruences, proves (4) up to factors polynomial in $L$, except that the immediate bound modulo $2^b$ is $O(\mathrm{poly}(L)2^{a+u-b})$. Its reduction modulo $2^{2b-a}$ is $O(\mathrm{poly}(L)2^u)$ from the short progression. Since $a+u-b<2b-a-\Omega(n)$ here, the centered representatives agree, proving the sharper low bound.

For each $Q\le2L^3$, there are $O(\mathrm{poly}(L)(1+2^u)(1+2^{a+u-b}))$ residues mod $2^{2b}$ satisfying these bounds, counting the kernel size of multiplication by $Q$. Conversely $Q=1$ and two independent odd-low and arbitrary high band choices with small constants achieve that exponential rate, even with two labels per slice. Thus the fraction of odd multipliers is **$2^{-(26.192588\ldots)n/64+o(n)}$** at this $k,d$. The exponent is $2b-(2u+a-b)$ in actual bits. This is an exact exponential density for the literal raw-slice mechanism, including arbitrary methods of finding the labels. A two-tap inverse need not have small raw lists. For example, take $I=1+2^{t-s}$ and the zero short coset. As the free digit $z$ varies the raw tag is $z\bmod2^d$, realizing all $2^d$ values when $d\le k$. There is also a short rational specifically separating the two algorithms. Take $Q=1+2^{\lfloor4n/64\rfloor}$ and $QI=1\bmod 2^{2b}$. If a subexponential $Q_1$ gave the necessary low-band residue $c$ in (4), then $Qc=Q_1\bmod 2^b$. Both sides are $o(2^b)$ in magnitude, forcing $Q\mid Q_1$, impossible. Thus small rational product alone does not give small lists of these literal raw tags, even though (2) solves the case.

**Wave 5A denominators.** Their prime $D=2^{15n/64-o(n)}$ satisfies $DI=r_1+2^br_2\bmod2^{2b}$, $1\le r_i\le\sqrt D$, $D\nmid r_1(r_1+2^br_2)$. For a raw-list inverse, let $c=QI\bmod2^b$ be centered as above. Then $Dc=Qr_1+h2^b$, with $|h|\le 2^{(15+12.403706-27)n/64+o(n)}$. For each $Q=2^{o(n)}$ and $h$ there are $O(1)$ possibilities for $c$, since $Q\sqrt D=o(D)$, and hence for $r_1$. At most $2^{(0.403706+7.5)n/64+o(n)}$ pairs qualify out of the $\Omega(D)$ primitive choices surviving the good-line construction. In particular an exponentially overwhelming fraction of its good choices defeats these raw lists, independently of the lift. This does not identify every good choice as a raw-list obstruction.

For the scaled-box bound (2) the exclusion is stronger. A strict exponent gain in (2) requires $k>7.5$. With one retained window, (2) requires $x\le7.5-\Delta$ and the discarded residue has height at most $27i-22.5-\Delta$, with strict exponential slack for the gain. Multiply this residue by $D$. It is congruent to $Qr_1$ for $i=1$, or to $Q(r_1+2^br_2)$ for $i=2$, modulo $2^{ib-\Delta}$. Both sides are strictly smaller in magnitude than this modulus by an exponential factor, so integer equality forces $D\mid Q$, impossible. With both windows absorbed, $x<15-\Delta$ and $y_1<12-\Delta$. The same low congruence and $15+12=27$ force the same contradiction. Retaining both digits already misses the exponent by (2). This checks the two-full-window certified accounting. An actual instance may pass fewer candidates than its box bound. [Denominator construction](../xsetseed_astra_w5_omegak/REPORT.md)

## 3. Physical short-key sets and the cost of an inner slice

Here $A$ contains (left block, occupied grid cell) pairs, $B,C$ are the long and short quotient alphabets, and $R\subset B\times C$ is the cover. A right word is copied to the neighboring left cells. At the balanced split write $B_0=44.478888\ldots, C_0=14.478888\ldots, w=B_0+C_0=58.957776\ldots, h=64-k_*$, $d=w-h=3.277035\ldots, t_0=10-k_*=1.680741\ldots$. The number $2^{dn/64}$ is an order of local population for a typical **long word** on the constructed family. It is neither an exact cell degree nor a distribution over independent random subsets. [Physical construction and moments](../xsetseed_astra_w5_sparse/REPORT.md)

**Exact law.** The chart uses surjections $H_L,H_H:\mathbb F_2^{n-k}\to\mathbb F_2^{n-2k}$. If the left block is $v$, its right words are $H_H^{-1}(v\oplus T)$ for uniform target portion $T$. For left grid address $g$ and key subset $S\subseteq C$, let $D(g,S)$ be the low right words with a short key in $S$ whose grid address neighbors $g$. These sets depend only on the word maps, the lattice grid and $G$. For **any** fixed list of potential left cells $(v_i,g_i)$, conditional on the maps, the exact distribution of the union $U$ is specified by

$$
 \Pr[U\cap S=\varnothing]=1-2^{-(n-2k)}\left|\bigcup_i\big(v_i\oplus H_H(D(g_i,S))\big)\right|.       \tag{5}
$$

Membership of $T$ in that union is exactly a hit. Subset inversion gives point probabilities. The left occupancies can be fixed first. For cells required to be live, condition the same formula by inclusion–exclusion on their emptiness. For a target-dependent clustering, use its actual list inside the indicator for each $T$ before averaging. Formula (5) works for every odd $K_2$. Wave 5C defines a family of maps and multipliers, so numerical populations depend on these choices.

Take the growing $K_2=1+2^{n-1}$, permitted in the *same physical hard family*. The low pre-multiplication word then equals the low output. Both quotient maps $\pi_B,\pi_C$ on low words are surjective binary-linear maps. A right block lies in one coset of $V_C=\pi_C(\ker H_H)$. Every cell of that block has all its short neighbors in that same coset. If $D=n-k$, $c=\dim C$ in bits and $h_0=D-c$, then

$$
 \Pr[\dim V_C=v]=\frac{{h_0\brack k-v}_2{c\brack v}_2\,2^{(h_0-k+v)v}}{{D\brack k}_2}.
$$

Choose the intersection with the kernel, its projected image, and a map from the image to the kernel quotient. In particular the probability of losing any rank is at most $(2^k-1)(2^{D-c}-1)/(2^D-1)=o(1)$. The identical argument gives a uniform $k$-space $V_B$ on the long side with high probability, independent of target. These events meet the positive-probability Wave 5C event that a constant fraction of the $2^{wn/64}$ long/short pairs co-occur. Each cell accounts for at most $2^{2k}$ such pairs. Pigeonholing its short-key coset therefore gives at least $2^{(w-k_*-C_0)n/64-O(1)}=2^{36.1596n/64-O(1)}$ live cells with union of size at most $2^{8.3193n/64+O(1)}$. In particular one can select $2^{11.21n/64}$ of them. This disproves the proposed all-cluster expansion even with hard maps and a constant-probability target event.

The following are complete finite cell histograms, for the documented seeded chart choices, the Wave 5C finite smoothing multipliers, and one target each. The last two columns describe the most populated short-key coset. These small widths also show the effect of coarse grid quantization directly.

| $n$ | $k,q$ | Live cells by short degree | Cells in largest coset | Its short-key union |
|---:|:---|:---|---:|---:|
| 14 | 1,5 | $2:6128$ | 766 | 2 |
| 15 | 1,5 | $1:4928,\ 2:7604$ | 1583 | 2 |
| 16 | 2,5 | $4:4096$ | 2048 | 4 |
| 18 | 2,6 | $4:31232$ | 7808 | 4 |
| 20 | 2,7 | $4:130432$ | 16304 | 4 |
| 22 | 2,7 | $1:29412,\ 2:162537,\ 3:291268,\ 4:238981$ | 90304 | 4 |

**A degree-sensitive bound for the published calls.** Let a call have padded outer size $L$, inner size $D$ and some requested partial entries. The explicit bound of Alman–Vassilevska Williams charges $L^2/D^{0.063}$ with $D\le L^{1/18}$. Their general Corollary 31 charges $L^2/D^\gamma$, up to logs, with $L\ge D^{\log_4 \Lambda_0+\gamma}$ in their parameters, where $\log_4\Lambda_0\ge5\log_4 10=1/\epsilon_*$, $\epsilon_*=\log4/(5\log10)$. This last inequality is their monotonicity calculation at $c\downarrow10$. The explicit bound satisfies the same weaker inequality. Corollary 32 can only reduce the saving. Hence all these **dimensional charges** are at least $L D^{1/\epsilon_*}$ in exponent accounting. Also charge one unit per prescribed partial returned. If a designated subset of requests has maximum degree $K$ on either outer side, the call can process at most $LKD$ designated (request, inner vertex) triples, and at most $D$ times its partial-output charge. Dividing by cost, its speedup over enumerating designated triples is at most

$$
 \min(D,KD^{1-1/\epsilon_*})\le K^{\epsilon_*}.                       \tag{6}
$$

This holds separately in every call, for noncontiguous and nonuniform tiles and inner subdivisions. Preprocessing shared across requests with the same inputs can be charged once to their union. A repeated request/inner triple needs counting only once. The theorem is an upper bound for general multiplication. Equation (6) bounds the particular published work expressions, not the operations that every input-sensitive multiplication algorithm must perform. [Alman–Vassilevska Williams v1, §4, Corollaries 26, 31–32](https://arxiv.org/html/2610.06783v1)

If the inner domain of request $(a,b)$ is pruned to $N_C(a)$, all distinct-key coarse wedges still have to be processed in partial calls. There are at least $2^{wn/64-O(1)}$, since as many different $(b,c)$ co-occur. Cell degree is at most $2^k$. Equation (6) gives **57.95604** per 64. This handles precisely the proposed union-of-active-short-sets optimization, even granting each request its own smaller set instead of the tile union. The same bound holds for $(a,c)$ queries that may choose either entire input neighborhood per request because $N_B(c)$ has at least $2^{(p-q)}$ members by the uniform seed marginals, whereas $N_B(a)$ has at most $2^k$. The sum of the smaller cardinalities already counts the coarse wedges. It also holds for mixing the two cell-centered orientations across cells if all their coarse wedges must still be discharged.

**A thin physical subrelation for the other endpoint choices.** We spell out which Wave 5C estimates enter. That construction chooses stride limbs with a raw bottom relation $P_{t_0}$ of size $\Omega(\lambda^{t_0})$, in actual bit units for this paragraph. Every low long word of key $b$ selects $d_b\le2^{t_0}$ distinct short keys on physical edges, one for each compatible raw bottom tag. The untouched bottom bits make $d_b$ depend only on $b$. Each short key is selected by at most $2^{n-q+t_0}$ long words. Each $b$ has exactly $2^{n-p}$ long words. The total selected word–key multiplicity is

$$
 J_0=2^{n-k-t_0}|P_{t_0}|=\Omega(2^{n-k+\gamma t_0}).
$$

These assertions use the two free stride bits in the gap and the suffix permutation of Wave 5C. For each fixed long word its cell has at least $\Omega(2^{4k-a})$ distinct short keys with probability $1-o(1)$ uniformly in the word. This is their variance estimate for sampling the right affine block and their bound on same-key duplicates. On either side a given key has a $1-o(1)$ fraction of its low words in live blocks with probability $1-o(1)$, by the same unrestricted opposite-word estimate and Markov. These are word-weighted statements. No independent-cell assumption enters. [Construction and simultaneous good events](../xsetseed_astra_w5_sparse/REPORT.md)

Choose **one** uniformly random representative word of each long key, independently across keys, and keep its $d_b$ selected cover edges in $R_0$. This relation has exactly $J_0/2^{n-p}$ edges and long degree at most $2^{t_0}$. The expected short degree is at most $2^{p-q+t_0}$. Conditional on any one selected edge, other long keys have independent selections. A different $b'$ lands in $b+V_B$ with probability $(2^k-1)/(2^{B_0 n/64}-1)$, independently of the selections, conditional on full projected rank. Hence the expected fraction of edges for which some other selected $b'$ in the same coset has the same $c$ is $O(2^{(k_*+t_0-C_0)n/64})=o(1)$, where the symbols in this exponent are normalized. Discard these collisions. In each cell's block, **$c$ now identifies at most one selected $b$**. Discarding the negligible deficient word/cell weights above costs $o(J_0)$ in expectation. Markov, intersection with the positive-probability coarse-wedge event and averaging fix chart maps and representative choices with simultaneous bounds on a constant fraction of targets. Full projected rank also makes distinct long words of the same key lie in different blocks. The same fact holds on the short side.

* For an $(a,b)$ request using $N_C(b)$, mark its retained $R_0(b)$ inner vertices. In any $L\times D\times L$ call the pair $(a,c)$ identifies at most one marked triple, so at most $LD$ are processed, already covered by the dimensional charge. If a constant fraction of the total $J_0$ weight chooses this endpoint, the cost exponent is at least **56.89197**. Otherwise a constant fraction chooses $N_C(a)$. Each such request has weight at most $2^{t_0}$ and, after the word-weighted pruning, at least $\Omega(2^{4k-a})$ short neighbors. Equation (6) gives exponent $56.891965+(4k_*-30)-t_0-k_*\epsilon_*=\mathbf{57.48652}$.
* For $(b,c)\in R_0$, either $N_A(b)$ or $N_A(c)$ contains $\Omega(2^{n-p})$ live cells on all but a vanishing fraction of the selected edges. The larger short-side supply is $\Omega(2^{n-q})$. Thus the process must account for $\Omega(J_0)$ designated triples even if it chooses an endpoint per request. Here the **designated request graph** has degree at most $2^{t_0}$ on the long side. Equation (6) yields $56.891965-t_0\epsilon_*=\mathbf{56.68958}$.

These bounds cover all six one-input scans accelerated by the paper's calls, endpoint choices per request within a rotation, and an after-the-fact choice of whole rotation. If both incidence lists may prove a slice dead for an individual request, its minimal inner domain is precisely $N(e_1)\cap N(e_2)$. The sum of these sizes over all requests of **any one rotation** is exactly the number of triangles. Its target expectation is at most $O^*(2^{55.68075n/64})$, by the conditional physical cover bound, before witness multiplicities are expanded. Assigning triangles to different rotations can only lower that ideal partial-output count. A double count of necessarily nonzero partials by itself **cannot** prove a wall at 56.5 for that model. Charging how the dead slices are certified, or exploiting them constructively, is essential. In particular the argument using $R_0(b)$ cannot charge an absent $a,c$ incidence against a request already disposed of by the other input. A uniform solver for that stronger model remains open.

## 4. Four features are impossible at width 17

Write $F_1=F_2=1,\ F_{i+2}=F_{i+1}+F_i$ for the Fibonacci numbers in this section. The alternating-stride raw graph has opposite parity components, each with $N=2^{r-1}$ words per side. After a column complement, the allowed suffix masks are $S=\{z:z\mathbin{\&}(z\gg1)=0\}$ with leading zeros allowed and degree $D=F_{r+1}$. Consider any exact real factorization $W=UV^\top\ge0$, positive on every edge, with at most four nonzeros per endpoint and arbitrarily many feature names. The following caps strengthen the geometric part of the earlier Walsh certificate. [Carry realization and prior dual](../xsetseed_astra_w10_frontier/REPORT.md)

Fix a row with name set $S_x$ and consider its zero columns sharing exactly three names. Restricted to $S_x$, each such column has a nonzero coefficient vector in $u_x^\perp$, of dimension at most three. Each column has at most one extra feature $g$. An absent extra may be given a private dummy label with zero coefficient. We use the Wave 10C subspace fact that in the full numerical matrix at these widths a two-dimensional linear subspace contains at most two distinct columns, and a three-dimensional one at most four. Briefly, normalization by the column sum makes all columns extreme, since their distinct supports have the same size. A three-dimensional subspace gives a polygon. Each two-bit symbol class in a nonconstant window is an exposed face (sum distinguishing nonnegative rows), so at most two vertices can share that symbol and they must be adjacent. In a polygon of five or more vertices there can be no fixed next to a varying bit. Diagonal endpoints differ in every window. Given a third column, there are two window starts at distance at least three where it differs respectively from the two endpoints. The starts of the two difference sets cover the path and the extreme starts are at distance at least five. Match the two endpoints on those windows and complement the third column elsewhere. This query kills both endpoints but accepts the third. Crossing diagonals would have equal column-support unions, a contradiction. The argument applies to $r\ge8$.

Use nested caps for any subset of the selected columns whose projected vectors lie on a line, in a plane, or in the full three-space. For any fixed extra name the multiplicity is at most $2,4,16$ in those three cases. For the first two bounds add the extra axis and apply the numerical subspace fact. For the last bound split by which of the four row names is omitted. Inside any one triple, orthogonality to $u_x$ imposes a plane, so at most four columns per triple. The case of a row with only three names is included. Deleting all extras therefore changes at most $e=8,16,64$ entries of a query row respectively. When all extras on the chosen subset are distinct it changes at most **four**. With a subset of size $z$, a nonempty prediction using only the projected coordinates has at least $b=z,z-R+1,z-L+1$ nonzeros at the three stages, where $R,L$ are forbidden sizes already obtained for a line and a plane. A nonzero functional on the pertinent subspace vanishes on a proper subspace. These caps hold for arbitrary lines and planes in the row hyperplane, including ones that cross several different triples.

Write $c(d)=|S\cap(S\oplus d)|$, and let $C_z$ be the sum of its $z$ largest values. If $k_w$ is a query's actual occupancy of the $z$ columns, then $\sum_w k_w=zD$, $\sum_w k_w^2\le zC_z$, by counting column differences from each chosen column. The number of edits to an empty or size-at-least-$b$ prediction is at least $k_w-(2k_w-b)_+\ge k_w-k_w^2/b$. Consequently the distinct-extra case is impossible if $(zD-4N)b>zC_z$.

**Distinguishing equal extras.** If two columns with difference $d\ne0$ have the same actual extra name, every query in the translated symmetric difference $D_d=S\mathbin\triangle(S\oplus d)$ distinguishes them. Its projected prediction must be nonempty, since an extra acting alone is present for both columns or absent for both. Thus every such query has at least $b-e$ true neighbors in the selected group. For any $z$ distinct columns their total incidences on this query set are at most the sum $C_z(d)$ of the $z$ largest values of 

$$
 v\longmapsto |D_d\cap(S\oplus v)|.
$$

Therefore $|D_d|(b-e)>C_z(d)$ excludes that duplicate. Since $C_z(d)\le2C_z$, only exceptional shifts need exact convolution. Reversing the suffix bits identifies pairs of shifts. Both correlation formulas are integer XOR convolutions by two Walsh transforms. Every inequality holds on arbitrary subsets, so excluding size $z$ excludes all larger sizes. In particular the last stage bounds **all** three-term zeros of the fixed row at once.

| $r$ | Forbidden line / plane / full subset sizes | Exact shifts checked after screening, at the three stages | Upper three-term leaks per row |
|---:|:---|:---|---:|
| 16 | 136 / 312 / 625 | 4 / 27 / 49 | 624 |
| 17 | 165 / 370 / 690 | 1 / 28 / 89 | 689 |
| 18 | 200 / 440 / 800 | 1 / 31 / 101 | 799 |
| 19 | 243 / 526 / 905 | 1 / 32 / 213 | 904 |

An all-four-name zero lies in the original row's three-dimensional numerical hyperplane on those names. There are at most four per row.

The factorization norm $\gamma_2(A)$ is the minimum, over $A=LR^\top$, of the product of the maximum Euclidean row norms of $L$ and $R$. For the dual, let $d_j$ be the number of positive minus negative shared products of absolute magnitude $j$ on a pair. The integer proxy $K=\sum_j d_j(d_j+1)/2$ has $\gamma_2(K)\le10$. Indeed it counts positive single terms and signed equal-magnitude pairs. Each endpoint writes at most $4+\binom42=10$ unit slots. Paired names and reciprocal magnitude-ratio tags detect equality and endpoint signs give the coefficient. Thus entries are at most ten. A positive sum has $K\ge1$. At a zero, paired magnitudes contribute zero. The possible leaks with three or four products are bounded by three and six respectively. For example the only three-term zero sign splits are $2+1$ and $1+2$, giving these bounds directly. For four terms a zero cannot have all one sign. Counting same-sign pairs plus the positive singletons gives at most six. This construction is independent of coefficient precision.

For integer frequency multiplier $z_\xi\in[-L_0,L_0]$, put $h=\mathrm{Walsh}(z)$, $A=\sum_S h$, $E=\sum_S(-h)_+$. Let $B(j)$ sum the $j$ largest off-edge $(-h)_+$, linearly interpolated. The normalized XOR dual has operator norm at most one, so its pairing per row is at most $\gamma_2(K)$ by Frobenius Cauchy–Schwarz. If there are at most $m$ three-term leaks on average, the numerator of the lower bound is $A-9E-3B(4)-3B(4+m)$. This charges the worst four positions twice and uses concavity for the mean. The particular dual has entries $h(x\oplus y)/(L_0N)$. Its normalized pairing is bounded by ten, so the upper comparator for the numerator is $10L_0N$. A floating-point search proposes multipliers. The checker rounds them to integers and verifies both their spectral cap and all sums using integers. Here $L_0=4096$.

| $r$ | Hypothesized mean leak cap $m$ | Verified numerator | $10L_0N$ | Consequence |
|---:|---:|---:|---:|:---|
| 14 | 5 | 340,978,110 | 335,544,320 | mean $>5$ |
| 15 | 35 | 766,308,298 | 671,088,640 | mean $>35$ |
| 16 | 170 | 1,554,359,218 | 1,342,177,280 | mean $>170$ |
| 17 | 689 | 2,745,804,912 | 2,684,354,560 | impossible |
| 18 | 799 | 7,142,879,610 | 5,368,709,120 | impossible |
| 19 | 904 | 18,476,377,292 | 10,737,418,240 | impossible |

Fixing additional high bits oppositely embeds width 17 at every greater width. Thus the unresolved exact four-sparse widths in the requested range are **9 through 16**. At width 16 the two sides of this method still leave $170<\text{mean}\le624$. For widths 9–13 the exact sign-dual indicator norms have numerators $1142,2746,6576,15976,38484$ on denominators $2^{r-1}$. All are below ten. Even allowing zero leaks, this proxy-versus-ten dual alone cannot exclude those widths.

## 5. Growing overlaps, coefficient-free noise bounds, and merged squares

Let $s$ be maximum endpoint support, $j$ maximum intersection, and $P$ total output density. A positive carry reporter contains every true edge. The next two exact-support lower bounds allow arbitrary real signs at the numerical output provided its nonzero pattern is the specified one. Write $\varphi=(1+\sqrt5)/2$.

**A quantitative extension to logarithmically growing $j$.** On any restriction of $N\times N$ endpoints, the nonzero indicator of a dot in at most $j\ge2$ coordinates satisfies

$$
 \gamma_2\le 2(1+C\log(2N))^{j/2} N^{(j-1)/(2j)}.
$$

For a nonzero column vector, the sampled rows on its zero hyperplane are determined by at most $j-1$ of them spanning their row-vector span. A zero column adds one trace. Thus $m$ sampled rows give at most $1+(m+1)^{j-1}$ traces. Sample $m=\lceil4\log(2N)/\eta\rceil$ independent rows so that columns with the same trace differ in at most $\eta N$ bits, by a union bound over all pairs. A representative-per-trace matrix has norm at most the square root of its number of distinct columns, by a one-hot factorization. The signed residual has column support at most $\eta N$, hence norm at most $\sqrt{\eta N}$. Take $\eta=N^{-1/j}$. Increasing the absolute constant covers small widths.

For named features on a rectangle sharing a subset $T$, form the alternating difference of partial-dot support indicators over all $U\subseteq T$. Summing over $1\le |T|\le j$ gives the full indicator by Boolean inversion on each actual intersection. For size $i$, each endpoint belongs to at most $\binom si$ such rectangles. Balance the row and column norms of each rectangle before concatenating. The unrestricted full indicator norm is thus at most the preceding display times $(j+1)(2s)^j$. All dependence on growing $j$ is explicit.

For $p=4^{j+1}$, put $g_p=(1+\sqrt p)/2$. Any $p\times p$ Boolean matrix embeds in $3p$ carry bits. Use one two-bit inequality letter with its compulsory opposite separator per row label $i$. Row $x$ writes 0 at $i=x$ and 1 elsewhere, column $y$ writes 0 at its forbidden entries and 2 elsewhere. The pair passes exactly the selected matrix. On $p=2^{2l}$ take the XOR mask $1_{u\cdot v=0}$ for two $l$-bit limbs. Its nonconstant signed Walsh spectrum follows from summing $(-1)^{u\cdot v+b\cdot u+c\cdot v}$ over $v$. Its indicator norm equals $g_p$, by the Walsh singular values. On $m=\lfloor r/(3p)\rfloor$ independent copies the norm is $g_p^m$ and $N=p^m$. Since $\log_2g_p-((j-1)/(2j))\log_2p\ge1/j$, the conclusion is

$$
 \log_2 s\ \ge\ m/j^2-O(\log(r+2)).                              \tag{7}
$$

In particular $j\le c\log_2 r$ with fixed $0<c<1/2$ forces $s\ge 2^{\Omega(r^{1-2c}/\log^2 r)}$ on exact carry. Each fixed cap gives an exponential lower bound. Equation (7) still permits loads at the reporting budget for growing $j$.

**Magnitude-free false positives on every fixed cap.** Write the *additional* global density as $f=P-F_{r+1}/2^r$. If $f\le2^{-(1-\log_2\varphi+\eta)r}$ for fixed $\eta>0$, every fixed intersection cap, including four and above, still requires $s=2^{\Omega_{j,\eta}(r)}$. To see this, retain $m$ of the preceding $3p$-bit gadgets. Pad the remaining $h=r-3pm-O(1)$ bits with a single common random admissible difference chosen uniformly from $\Theta(\varphi^h)$ masks. A fixed opposite separator handles the junction. Use a common uniform XOR translation on both physical endpoints. For any logical pair the resulting distribution has likelihood ratio at most $O(2^r/\varphi^h)$ against uniform independent physical words. Its difference is uniform on that many possibilities and its left endpoint is uniform independently. Every true logical edge is physically true. A logical nonedge can pass only through an added physical entry. A union bound over at most $p^{2m}$ pairs loses at most $O(2^{-\eta r+m(3p\log_2\varphi+2\log_2p)})$. Choose positive $m=\Theta_{p,\eta}(r)$ so this is below one and the padding fits. Some restriction is exact and the previous norm proof applies. This permits exponentially many added entries in absolute number for small $\eta$. It does **not** reach total density $2^{-0.2793514r+o(r)}$, which allows exponentially more errors than the physical true density.

**Noise at the full reporting density for nearly full local intersections.** This next restriction allows $j$ itself to grow and arbitrary real coefficients. Use the alternating-carry physical edge coupling with uniform marginals and $\mu(X\times Y)\le2^{1/4}(xy)^{5/8}$, with $x,y$ the marginal lengths. Let $m_j=\mu\{I=j\}$, $h=s-j$, $j\ge1$. Then

$$
 P\ \ge\ \frac{m_j^4}{2\,4^{4h}\,j^{5/2}\binom{s}{h}^{3}}.          \tag{8}
$$

Color all names red/blue at random. For each $j$-name set $T$ use rows containing it with all extras red and columns containing it with all extras blue. These rectangles are pairwise disjoint as sets of pairs, since each forces the actual intersection to equal $T$. Each pair with $I=j$ survives with probability at least $4^{-h}$. Inside each rectangle the numerical matrix has rank at most $j$. Order its rows by increasing number of nonzeros and greedily retain independent rows. Assign each row to the first basis prefix spanning it. Its nonzeros lie in the union of the prefix supports. That union has size at most $j$ times the original row's nonzero count. Group by assigned prefix to get at most $j$ pair-disjoint covering rectangles, with total area at most $j$ times the original positive area. Empty rows need none.

Over all $T$, these expanded rectangles remain pair-disjoint. Their total normalized area is at most $jP$. The left and right memberships are at most $\binom{s}{h}$ and $j\binom{s}{h}$. Thus their $\sum\sqrt{xy}\le\sqrt j\binom{s}{h}$ by Cauchy–Schwarz. Hölder bounds $\sum(xy)^{5/8}\le(\sum\sqrt{xy})^{3/4}(\sum xy)^{1/4}$. Taking expectations under the random coloring gives (8). For $s=\Theta(r)$ and any deficit $h=o(r)$, $P\le2^{-\delta r+o(r)}$ forces the coupling mass at that intersection size to be at most $2^{-\delta r/4+o(r)}$. Summing the $O(r)$ possible deficits preserves the exponential bound for any prescribed $o(r)$ range. For finite $s$, setting $j=s$ in (8) shows that $s^3P<1/2$ requires $m_s<s^{-1/8}$. For loads four, five and six this is at most 84.09%, 81.78% and 79.94% respectively. Thus the full-intersection part of the physical edge mass alone imposes a finite constraint even with non-paired cancellations. [Physical coupling](../xsetseed_astra_w5_biclique/REPORT.md)

**Finite-field and polynomial-bit lifts at the full noisy budget.** For a polynomial-bit integer factorization, a prime of size $\mathrm{poly}(r)$ chosen uniformly from a sufficiently long prime list preserves a given nonzero dot with probability at least $1/2$. A nonzero integer of bit length $L$ has at most $L$ prime divisors. Averaging the modular nonzero indicators gives a matrix $A$ in $[0,1]$, supported on the original outputs and at least $1/2$ on every true edge. For prime $p$ write its modular indicator as one minus the average additive character of the dot. Expand each character as a product of $1+(\exp(2\pi i a u_fv_f/p)-1)$ over shared names. A size-$i$ term tags the left residue vector and the right endpoint tries all $p^i$ residues, each coefficient of magnitude at most $2^i$. Concatenating and balancing gives $\gamma_2(A)\le\sum_{i=1}^j\binom si(2\sqrt{p_{\max}})^i$.

Average one opposite-parity component over common suffix translations to obtain an XOR kernel $f$ of mean at most $4P$ and Walsh $\ell_1$ norm at most $\gamma_2(A)$. Place the equal-bit positions of a true suffix at the $01$ transitions of independent fair bits. These transitions cannot be consecutive. For a character on $k$ positions its expectation in absolute value is at most $2^{-k/2}$ because the selected two-state transition matrix is a normalized two-by-two Hadamard up to signs, with norm $1/\sqrt2$, and an unselected step has norm one. For $\theta<1/2$, split the Fourier expansion of $\mathbb E f\ge1/2$ at degree $\theta(r-1)$. Each low coefficient is at most the mean, so
$$
 1/2\le 4P\,2^{(r-1)H_2(\theta)}+\gamma_2(A)2^{-\theta(r-1)/2}.
$$
At $\theta=0.0483$, $H_2(\theta)=0.2791311\ldots<0.2793514$. Thus at the reporting density one needs $j(\log_2s+O(\log r))\ge0.02415r-O(1)$, including algebraically merged integer lifts whenever their *final* coefficients have polynomial bit length. The arbitrary-real bounds (7) and (8) have different support and intersection hypotheses. [Modular expansion and noisy-mask dual](../xsetseed_astra_w8_circuit/REPORT.md)

**One algebraic merging test.** On the integer grid $1\le x,a\le q$, $1\le y\le2q^2$, $1\le b\le q^2$, take any number of squares of forms affine in point coordinates, with arbitrary coefficients depending on the line. To represent exact line-complement support, every summand must vanish at every incident point. Each grid line contains at least two distinct points, so each of its affine forms is proportional to that very line equation. Consequently any such sum equals $c_{a,b}(ax+b-y)^2$, $c_{a,b}>0$, column by column. Algebraic merging across these squares and positive row/column scalings preserve the six-local-coordinate lower bound for that numerical matrix. One elementary proof restricts any five-sparse factorization to a rectangle of relative side fractions at least $1/(2\cdot4^5 5!)$ where the shared names are fixed, hence rank at most five. This restriction follows by repeatedly retaining a name present on fractions $\ge1/(4k)$ of both sides at residual load $k$, or, when no such name exists, red–blue isolating disjoint residual supports of relative area at least $2^{-2k-1}$. On the grid a nonzero bivariate quadratic vanishes on at most fraction $2/q$. Subsets larger than that span all six quadratic monomials on both sides. Expansion of the square gives an invertible six-coordinate coefficient map, a contradiction for $q>491520$. This addresses this class of merged constructions. Arbitrary positive reweightings and nonnegative rank-five support cones are still open. [Grid and restriction details](../xsetseed_astra_w10_frontier/REPORT.md)

**Reduction of the rank-five cone question to ordinary vertex–facet incidence.** On a pointed five-dimensional cone, take a bounded section and call its four-dimensional polytope $P_4$. Tag rows by their minimal faces and columns by their exposed zero faces, omitting trivial empty or whole faces. Let $V$ be the ordinary vertex–facet incidence matrix of $P_4$. A nonempty proper row face $E$ has at most four affinely spanning vertices $v_1,\ldots,v_4$ with repetition. A nonempty proper column face $H$ is the intersection within $P_4$ of at most four facets $F_1,\ldots,F_4$ with repetition. Indeed choose a basis of the linear span of its active outward normals at a relative interior point of $H$. The selected equalities imply all the other active equalities there. Then $1_{E\subseteq H}=\prod_{i,j\le4} V_{v_i,F_j}$. Duplicating and restricting endpoints preserves norm bounds, and an entrywise product tensors the row and column factors. Thus all these face tags have norm at most $\max(1,\gamma_2(V))^{16}$. Conversely the vertex/facet tags themselves occur in a nonnegative homogeneous-coordinate dot via ordinary polytope slacks. Lower-dimensional sections and trivial tags cost a constant when the vertex/facet bound is constant. Consequently boundedness for four-polytope vertex–facet incidences is equivalent to boundedness for these rank-five cones, including the extra face tags. The reduction supplies no uniform bound or diverging example for $V$.

For the finite reporting test, the table gives the integer part of the allowed mean **additional** positives per full row at $s^3P\le1/2$, namely $\lfloor 2^{r-1}/s^3\rfloor-F_{r+1}$. Negative values already fail the density test. A strict improvement requires the strict real inequality. Same-parity positives consume the same budget.

| $r$ | True degree | $s=4$ | $s=5$ | $s=6$ |
|---:|---:|---:|---:|---:|
| 22 | 28,657 | 4,111 | −11,880 | −18,948 |
| 23 | 46,368 | 19,168 | −12,814 | −26,950 |
| 24 | 75,025 | 56,047 | −7,917 | −36,189 |
| 25 | 121,393 | 140,751 | 12,824 | −43,721 |
| 26 | 196,418 | 327,870 | 72,017 | −41,074 |
| 27 | 317,811 | 730,765 | 219,059 | −7,122 |
| 28 | 514,229 | 1,582,923 | 559,512 | 107,149 |

An unrestricted construction with $s^3P<1/2$ at these widths, a coefficient-free barrier for arbitrary fixed overlap at the larger noisy budget, and the constant-versus-growing rank-five support norm are unresolved. The universal all-multiplier, all-matrix expected solver remains at $113/128$.

## Reproduction

Run in this directory with Python 3 and NumPy. The programs import read-only arithmetic routines and finite multiplier certificates from the cited waves. Twenty full affine-graph comparisons include singular observation halves and fully shared charts returning all 4096 seeds or zero seeds. The two-band tests vary independent full-word completions, odd second multipliers, signed band values, odd denominators and arbitrary strides. The cell census enumerates all blocks for each listed finite chart. Four 64-bit planted affine slices of 65,536 pairs each retained 10, 99, 3,081 and 24 candidate pairs respectively and returned the same singleton seed as exhaustive slice evaluation. The finite Walsh and incidence inequalities are verified with integer arithmetic.

```bash
python -B quotient.py
python -B physical.py
python -B finite.py
```
