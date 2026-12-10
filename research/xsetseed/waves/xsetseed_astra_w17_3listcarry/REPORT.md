# Wave 17A · Adaptive three-bit carry hulls

A prescribed final difference has uniform-target reporting exponent **0.311573915535** per active bit. On the original saddle, the bound for an unrestricted odd final multiplier drops to **$H^{0.460957}$**. On the whole domain, a common stride interval of length **greater than $7.5n/64$** on which each lane is independently constant beats the universal bound. This raises the Wave 16 digit-height threshold from 7 to **22 bits per 64** at its linked output cut. The original Wave 4C middle-offset class costs **$2^{46n/64}$**.

| Refined saddle or whole-domain instance | Uniform-target time, polynomial factors suppressed |
|---|---:|
| Original saddle, arbitrary odd $K_2$, $K_1=1$ | $H^{0.460957}$ |
| Original saddle, arbitrary odd $K_2$, top $9.5n/64$ bits of $K_1$ arbitrary | $H^{0.549391}$ |
| Paired-chain saddle, every odd $K_1$, structured $K_2$ with $27.0949n/64$ arbitrary top bits | $H^{0.492913+o(1)}$ at unit low residue |
| Original or reflected saddle, arbitrary top half of $K_1$, $5n/64$ arbitrary top bits of $K_2$ | $H^{0.466625+o(1)}$ |
| Reflected saddle with $H^{0.691968+o(1)}$ projected differences, $5n/64$ arbitrary top bits of $K_2$ | $H^{0.524229+o(1)}$ |
| Whole domain, two small stride digits of height $18n/64$ at the linked cut | $2^{55.833334n/64}$ |
| Whole domain, two independently constant stride runs of common length $15n/64$ | $2^{55n/64}$ |

Write $N=2^n$, $A_s(z)=z\mathbin{\mathrm{xor}}(z\gg s)$ and $F(u)=K_2A_b(K_1A_a(u))$ in the word ring. Put $v=A_a(u),\ y=K_1v,\ w=A_b(y),\ x=K_2w$. The branches have inputs $u,u+G$. We report every seed with $M_Lx_L\oplus M_Hx_H=t$ for each target. Expectations charge all construction and average only over uniform $t$. Use $T=n/64$, $a=30T,b=27T$ in rate formulas. The actual rounded shifts and integer cuts change exponents by $O(1)$. All logarithms are base two. The saddle has $d=\rho n+O(1)$, $H=2^d$ and $\rho=(1-(2\cdot2^{113/128}-1)^{-1})/2$. [Campaign](../../MATH_AND_WAVES.md) · [Wave 16 carry hulls](../xsetseed_astra_w16_carryhulls/REPORT.md) · [Unequal phase masks](../xsetseed_astra_w16_cyclicbridge/REPORT.md)

## 1. A dimension-dependent cut beats one third

Let the left output have a free interval $[s,s+w)$ and at most $2^f$ distinct fixed exterior assignments. Suppose $2^s\mid D$ and $x_H=x_L+D$. Put $m=w-\min(w,\nu_2(D)-s)$, with $m=0$ at $D=0$. For an $r$-bit target put $E=w+m-r$. Define
\[
 \gamma=5/3-\log 3,\quad \mu=\log(9/4),\quad
 \alpha=\frac{\mu}{3(\mu+\gamma)}=0.311573915534947\ldots .
\]

**Theorem 1.** For each integer $0\le k\le m/3$ the mean reporting cost is
\[
 O^*\bigl(2^{f+k}+2^{(E+2f)/3-\gamma k}
                 +2^{E+f-m+\mu k}\bigr).                                      \tag{1}
\]
For $f=0$ and $w\le r$ this gives $O^*(2^{\alpha E_+})$. A full-word prescribed $D$ therefore costs $O^*(2^{\alpha(n-\nu_2(D))})$, with polynomial cost at $D=0$, for all odd multipliers, strides and observations.

*Proof.* Begin at the first active bit of the free interval. For each of $k$ consecutive three-bit digits guess its exit carry. With digit $g$, entry $i$, exit $o$, replace its exact pair graph by the binary affine hull of
\[
 \{(z,(z+g+i)\bmod8):0\le z<8,\ \lfloor(z+g+i)/8\rfloor=o\}.
\]
Skip empty hulls. Write $H_g[i,o]$ for their sizes. The eight matrices, given as ordered row pairs, are

| $g$ | First row | Second row |
|---:|---:|---:|
| 0 | 8, 0 | 16, 1 |
| 1 | 16, 1 | 8, 2 |
| 2 | 8, 2 | 16, 4 |
| 3 | 16, 4 | 4, 4 |
| 4 | 4, 4 | 4, 16 |
| 5 | 4, 16 | 2, 8 |
| 6 | 2, 8 | 1, 16 |
| 7 | 1, 16 | 0, 8 |

The table follows by taking one point as origin and binary-eliminating the at most seven differences. For a transcript let $R$ be the sum of its hull dimensions. Trace $l$ more active bits in two explicit raw lists, with $0\le l\le m-3k$. Guess their boundary carries, the entry to the remaining suffix, and the carry into a fixed upper exterior if present. Enumerate each digit's raw value and exact translated value with those boundary conditions. Attach the exterior to the first list. The raw directions below the active interval are shared by the two words. In the remaining suffix use shared raw directions and independent incoming right carry bits after its fixed entry. Include the actual three-bit hull directions in the common linear system. In the quotient by these directions, complementary syndrome keys join the two lists. Lift each match by Gaussian elimination, check the full translation and boundary carries, then invert $F$ and check the stride for physical output. The true transcript and exterior are unique.

Balancing the raw list lengths prices their construction at $O^*(2^{\max(f,(l+f)/2)})$. Relative to leaving all $3k$ bits and their carries free, the selected transcript has dimension change $R-6k$. Its expected number of affine lifts is at most $O(2^{E+R-6k+f-l})$. Every assignment has one syndrome, even for deficient column ranks. Set $E'=E+R-6k$ and clip $l=(2E'+f)/3$ to its allowed range, rounding to an integer. The leaf costs at most a constant times a polynomial times
\[
                2^f+2^{(E'+2f)/3}+2^{E'+f-(m-3k)}.
\]
At the two clipped endpoints the first and third terms respectively cover the imbalance. The cut varies with $R$.

Here is the exact product calculation used to sum the leaves. For $v=2^{1/3}$ or $2$, replace each positive table entry $2^j$ by $v^j$ and leave zero unchanged. The norm $v\max(x,y)+\min(x,y)$ on nonnegative row vectors grows by at most $v^4+v$ per digit. This finite inequality can be checked on $(1,0),(0,1),(1,1)$ in the displayed table. On each input ordering cone these are its extreme generators, the input norm is linear and the output norm is subadditive. For example the sorted update from digit 5 on $x\ge y$ is $(v^4x+v^3y,v^2x+vy)$ and attains equality by direct multiplication by the norm weights $(v,1)$. Digit 2 attains the reflected update. Alternating 5 and 2 from carry zero gives equality at every step. Thus both growth factors are sharp. The certificate checks all 48 inequalities in exact arithmetic, with $v^3=2$ in the cube-root case.

The number of transcripts is at most $2^k$. Their $2^{R/3}$ weights grow at most as $(3\sqrt[3]2)^k$ and their $2^R$ weights at most as $18^k$, up to absolute factors. Substitution gives (1). Internal prefix visits cost at most a polynomial times the number of leaves, since each nonempty digit state has a continuation. For $0<E\le m$ take $k=E/[3(\mu+\gamma)]+O(1)$. Then $k\le m/3$, $\mu>1$ and $E-m\le0$. All terms are at most $O(2^{\alpha E})$. At $E\le0$ use $k=0$. ∎ [Reporter](hulls.py) · [Exact norm and cut checks](certify.py)

**Sharpness for the hierarchical scheme.** On a whole word, $\alpha$ is the exact worst exponent if a common number $k$ of consecutive three-bit hulls is chosen before the target, every nonempty transcript builds its two explicit raw lists, and every target lift of its common affine remainder is visited. The digit cuts may vary between transcripts. Choose active digits $5,2,5,2,\ldots$, truncating the top digit as needed. Every row of each full digit is nonempty. In a dimension-$R$ transcript with $l$ raw-list bits and $v=m-3k-l$ remaining active bits, list construction costs $\Omega(2^{l/2})$. Across the true raw-digit boundaries its target-mean lift count is exactly $2^{R-3k+(v-1)_+}$ for the independent-carry suffix. Indeed the relaxed pair count is $2^R 2^{n-m}2^l2^v2^{(v-1)_+}$, and each pair has one syndrome. Counts here retain transcript multiplicity, as the interface does. Thus each leaf costs at least a constant times each of $1,2^{(m-6k+R)/3},2^{R-3k}$. Alternating 5 and 2 simultaneously attains both weighted norm bounds above for every $k$. Summing gives the matching lower bound $\Omega(2^k+2^{m/3-\gamma k}+2^{\mu k})$. Since $\mu>1$, the last two exponents cross at $k=m/[3(\mu+\gamma)]$, proving sharpness after optimizing $k$. The certificate also sums the actual reporter's lift counts over 5,952 active targets in 42 extremal sections. [Exact mean checks](certify.py)

**What splitting the pre-final word buys.** We also split $w_L\bmod2^l$ into three and four pieces with a one-bit overlap at each seam, joined the overlaps, summed the owned $K_2$-multiples and propagated the digit carries for $w_H=w_L+K_2^{-1}D$. All resulting low pairs are exact. More generally, suppose the two root streams of a raw merge tree collectively cover all $2^l$ active prefixes before a target-dependent rejection, each compatible root record pair naming at most one prefix. Even with repeated representations, overlapping ownership or separately streamed dissection buckets, their cumulative stream lengths $A,B$ satisfy $AB\ge2^l$. They cost at least $2^{l/2}$. If the remaining suffix uses independent internal carries and materializes its target lifts, its mean charge is at least $2^{m-l-1}$ whenever it is nonempty. Each of the $2^n$ actual raw words supplies all choices of those $m-l-1$ internal carries with its true boundary, and each assignment has one target. Minimizing the larger charge gives $2^{m/3-O(1)}$. The two-list algorithm attains it. This covers any arity under the two stated interface conditions. Equation (1) improves on that interface by specializing the affine directions and the later raw cut together. The optimal exponent over unrestricted dissection and representation algorithms is open. [Three- and four-piece implementations](verify.py) · [Full-list comparisons](hull.csv)

## 2. Original saddle with unrestricted final multiplier

Put $L=n-a-b$, $h_0=b+c$, $U=[0,c)\cup[L,h_0)$ as a mask and $d=20T+2c$ at the saddle. Here $c/T=0.047470982705\ldots$. Take $B=N-1-U$, any $z\subseteq B$, $G=B-2z$, and $u=z+v$ for $v\subseteq U$. For $K_1\equiv1\pmod {2^{n-e}}$, $0\le e\le n-b-h_0$, set
\[
 s=\max(L,e),\quad P_e=\min(e,c)+(e-L)_+,\quad A=h_0-s.
\]
If $K_2\equiv q\pmod{2^{n-L}}$ with $0<q\le2^h$, use $w=\min(n-s,A+h)$ and $m=w-A$. Allow $h=n$ for an arbitrary odd $K_2$.

**Corollary 2.** Multiply (1), with $f=c,r=n$, by $2^{P_e}$ and minimize over $k$. At $e=0$ this gives $H^{0.460957}$ for unrestricted $K_2$ and $H^{0.309063}$ for a half-word final multiplier. For unrestricted $K_2$ it beats $H^{0.555}$ up to **$e/T<9.6629344287\ldots$** with fixed slack, and beats $H^{0.6380}$ through $e=10T-c$. The Wave 16 negative-sign saddle has the same rates.

*Proof.* The other raw input is $(B-z)+v$, so the XOR is $B$ and the chosen top exit carry pins its top bit. At positions of $B$ the next carry pins the input bit. At its zeros the input bit is free. The free sites are below $a$, so this is a complete refined trace. With $P=A_bA_a$, $P(B)$ vanishes below $h_0$ because $P(N-1)$ has ones on $[L,n-a)\cup[n-b,n)$ and $A_b(U)=[L,h_0)$ as a word. The nominal pre-final variation is carried by $U$ and agrees on both branches. Pin the $P_e$ free sites below $e$. The top and bottom $e$ bits of both first-shift words are fixed. The multiplier correction then has a fixed effect in the top $e$ bits, and after the shift it stays at or above $h_0$. In $[L,s)$ the raw bits are pinned and no varying upper partner copies into those positions. The branches now lie in $C_i+\xi+2^s Z$ with the same two digits, $0\le\xi<2^c$, $0\le Z<2^A$, and $2^{h_0}\mid C_H-C_L$. Their output translation is $K_2(C_H-C_L)$. For each $\xi$ the upper left output varies on an interval of span at most $q(2^A-1)$ after dividing its variable part by $2^s$, hence meets at most two aligned $w$-bit boxes. Use these exteriors in (1), then check phase and cube membership.

For the negative sign and $c\ge1$, toggle the four sites $0,b,2b-a,2b$ in $U$, choose $z_0\oplus z_a=1$ and pin the new site $2b$ in two phases. The change of mask maps under $A_a$ to $1+2^b+2^{2b}$ and under $P$ to $2^{2b}$. Both first words are odd, so negation XORs the same $N-2$ into each. The remaining varying sites and their downward copies fit the previous enclosure, and the partner $2b-a$ is pinned. At $c=0$ use the original mask with the same parity. These changes cost a bounded factor and change dimension by at most two. The same proof works for $K_1\equiv-1\pmod{2^{n-e}}$.

For the unrestricted case in units of $T$, let $C=c/T$, $e'=e/T$, $s'=\max(7,e')$ and $\eta=1/[3(1+\gamma)]$. Then $E/T=37-C-s'$ and the minimizing cut is $k/T=\eta(37-2C-s')$. This is less than $m/(3T)$. Throughout $7\le s'\le10-C$, the third exponent in (1) is below the first since $(\mu-1)k/T<s'$. The total exponent per $T$ is $P_e/T+C+k/T$. At $e'\ge7$ solve its equality to $.555(20+2C)$ to get $e'=[.555(20+2C)+7-2C-\eta(37-2C)]/(1-\eta)$. At the upper endpoint the rate is $0.564971$ in $H$. The half-word value follows by $w=A+32T$ at $e=0$. ∎ [Saddle implementations](hulls.py) · [Physical cube scans](cube.csv)

## 3. A global displacement in every visible middle digit

For an output prefix of $p$ bits, zero-pad the determined low $p$ bits of $K_2^{-1}x$ and apply $A_b^{-1}=1+\mathrm{shr}_b+\mathrm{shr}_{2b}$. The exact known sites of $y$ are the complement of $\bigcup_{j=0}^2[p-jb,n-jb)\cap[0,n)$. At the cuts below the visible runs are $[0,(p-2b)_+)$, $[n-2b,p-b)$ and $[n-b,p)$, dropping empty intervals. Their total length is
\[
                     k_p=(p-2b)_++2(p-(n-b)).
\]
For independent uniform output words these product-group tags are independent uniform. Each branch's word maps bijectively to $y$.

**Packing lemma.** Suppose the true middle displacement is $K_1(S+j+2^r q)$ modulo $N$, with $|j|\le J$, $|q|\le Q$. All such pairs on the target fiber can be covered and checked in
\[
 O^*\left(2^p+2^{k_p}+(1+J)(1+Q)+2^{n-k_p}(1+J)(1+Q)\right).             \tag{2}
\]

*Proof.* A run $[s,s+w)$ gives a coordinate modulo $2^w$. Denote ordinary digit extraction by $\pi$ and nearest-grid extraction $\mathrm{round}(z/2^s)\bmod 2^w$ by $\phi$, using even ties. For $i\ge1$ let $P_i$ contain all $\phi(K_1(j+2^r q))+v$ with $|j|\le iJ$, $|q|\le iQ$ and coordinate errors $|v_s|\le3i-1$ at $s>0$, zero at $s=0$. Rounding is odd and commutes with reducing the input modulo $N$ because the coordinate period is even. Its additive error is at most one grid step. Hence $P_i=-P_i$, $P_i+P_j\subseteq P_{i+j}$. The true $\pi(y_H)-\pi(y_L)-\pi(K_1 S)$ belongs to $P_1$ since the two floors and one rounded residual cause at most two grid steps of error.

For fixed $i$, divide each parameter interval into $O_i(1)$ translates of the unit interval of that parameter. Translate by the rounded word of their joint displacement. The rounding error and remaining grid noise have only $O_i(1)$ possible vectors in at most three coordinates. This covers $P_i$ by $O_i(1)$ translates of $P_1$, including when a generator vanishes. Greedily choose an unowned tag and assign previously unowned tags in its $P_2$ translate. The $P_1$ translates of distinct centers are disjoint. Join centers at differences in $P_5$. Each has bounded degree by disjointness inside a $P_6$ translate and the covering bound. Recenter left tags by $\pi(K_1 S)$ before assigning owners. All genuine pairs are joined and proposals have centered differences in $P_9$. Materialize $P_2,P_5$ by enumerating the boundedly many errors per generator pair. The center loops cost $O^*(2^{k_p})$ since there are at most $2^{k_p}/|P_1|$ centers.

Attach the prefix syndrome modulo the span of *both* sets of output columns above $p$. Match complementary keys on neighbor centers, lift compatible keys by Gaussian elimination and test the physical seed and the promised class. Every compatible posting pair has a lift. Averaging over the target weights full word pairs by $2^{-n}$. The product-group volume of $P_9$ is $O((1+J)(1+Q))$, proving (2). ∎

**Corollary 3.** A prescribed $\delta=y_H-y_L\bmod2^r$ costs $O^*(2^P)$. In units of $T$ its exponent is
\[
 P/T=\begin{cases}
 64-(30+r/T)/4 &0\le r/T\le10,\\
 (172-r/T)/3 &10\le r/T\le34,\\
 46&r/T\ge34 .
 \end{cases}
\]
Every positive linear number of fixed middle-offset bits improves on the full-domain frontier for that class.

*Proof.* Each $A_a$ changes a word arithmetically by at most $2^{n-a}-1$. Thus $v_H-v_L$ has a representative within $W=2(2^{n-a}-1)$ of $G$. Choose an integer $S$ nearest $G$ with $S\equiv K_1^{-1}\delta\pmod {2^r}$. Put $J=0$, $Q=\lfloor(W+|S-G|)/2^r\rfloor$, so $1+Q=O(2^{(n-a-r)_+})$. At large $r$ the interval and residue determine at most one actual full difference. Balance $p$ with $n-k_p+(n-a-r)_+$ in (2). In particular $r=45.5T+O(1)$ uses $p=46T$, even though $r<p$. ∎

**Theorem 4.** Let $[h,r)\subset[0,n-a)$ be a run of length $R=r-h$ on which the stride is constant in each raw lane at positions $0,a$. The two constants may differ, the intervals may end at $n-a$, and every outside bit is unrestricted. If $R>7.5T$ with linear slack, put
\[
 g/T=\begin{cases}(30+R/T)/5 & R/T\le20,\\ (20+R/T)/4 & R/T\ge20.\end{cases}
\]
There is a whole-domain reporter for all odd multipliers and all full-rank observations in $O^*(2^{n-g})$ mean time.

*Proof.* Set $p=n-g$ and choose integer propagation allowance $z=g+O(1)$. On a zero run, addition is unchanged apart from a possible increment from its entering carry. On a ones run it is unchanged apart from a possible decrement. Outside an explicitly enumerable exception cylinder per lane the two raw inputs therefore agree on $[h+z,r)$ in that lane. The exceptional first $z$ raw sites are all ones for increment, all zero for decrement. Enumerate their union directly in $O^*(2^{n-z})$, giving duplicate seeds to the first cylinder. This union bound also works if the two physical intervals overlap.

On every other seed, $v_H,v_L$ agree on $[h+z,r)$. Their ordinary low-$r$ digit difference $j$ has $|j|<2^{h+z}$. Take $S=2^r\lfloor G/2^r\rfloor$ and $Q=\lceil W/2^r\rceil+2$ from the global displacement bound. Formula (2) applies with generator volume $O(2^{n-a-R+z})$. Exclude the exception cylinders in this join. The three exponents are $p,n-z,n+n-a-R+z-k_p$. Setting them equal gives the two cases. Throughout the stated range $0<z<R$ up to rounding, $p\ge n-b$ and construction fits $2^p$. ∎

For Wave 16's linked cut $r=p-b$, take both digits below $2^h$, or take any independent signs for their constant upper runs. The same optimization gives $p/T=(263+h/T)/5$ for $0\le h/T\le7$ and $(317+h/T)/6$ for $7\le h/T<22$. Thus $h=6T$ now gives **$53.8T$**, $h=18T$ gives **$55.833334T$**, and any $h<(22-\epsilon)T$ improves on $56.5T$. With a freely chosen run end $r=n-a=34T$, its start can reach $(26.5-\epsilon)T$. The digits below the run can both be dense and the upper bits beyond the run are free. These improvements use the extra high visible digit and the physical displacement in (2). The joined pairs may have different final differences. [Packed reporter](packed.py) · [Whole-domain and native checks](pack.csv)

## 4. Completely arbitrary first multiplier on paired chains

**Theorem 5.** Put $d=\rho n+O(1)$, $s=n-a+d$, $m=a-d$, $q=s-b$. For every odd $K_1$ and any odd $K_2$ whose centered residue modulo $2^{n-q}$ has magnitude at most $2^h$, there are explicit strides and entire refined $d$-cubes with mean reporting time $O^*(2^{m+h})$, provided $m+h\le b$. At $h=0$ this is $H^{0.492913+o(1)}$. It beats $H^{0.555}$ for $h/T<1.2476347562\ldots$ with linear slack. The top $q=(27.0949419654\ldots)T+O(1)$ bits of $K_2$ are arbitrary.

*Proof.* Use the $d$ length-two shift chains whose bottom sites form $I=[n-2a,n-2a+d)$ and whose upper sites are $I+a$. They fit below $a$ and $2a$ respectively for $d\le3a-n$, as holds here. Put $B=\neg(I\cup(I+a))$ and choose $z\subseteq B$. The stride $B-2z$ realizes the raw cube with these two whole free intervals. Pin the upper site of every chain to any chosen value, the standard middle-limb refinement. The remaining cube has exactly $d$ free bits. Since $A_a(B)$ is the all-ones mask on $[s,n)$, the two first-shift words agree below $s$ and have complementary top $m$ digits. The top left digit $t_0$ is pinned and can be prescribed through $z$. Set $2^m-1-2t_0\equiv(K_1K_2)^{-1}\pmod{2^m}$. The right side is odd so a solution exists. This gives $K_2(y_H-y_L)=2^s$.

The shift $A_b$ leaves the top $m$ bits intact because $s\ge n-b$. The only further discrepancy can lie in $[q,n-b)$, of width $m$, where the top digit is copied down. Consequently
\[
 x_H-x_L=2^s+2^q k j\pmod N,\qquad |j|<2^m,\quad
 k\equiv K_2\pmod{2^{n-q}},\quad |k|\le2^h.
\]
Below $q$ the outputs agree. Between $q$ and $v=q+m+h$ allow independent left and right digits. Above $v$ their difference is $2^{s-v}+\epsilon$ with $\epsilon\in\{-1,0,1\}$. Addition or subtraction of one splits into at most the digit length plus one disjoint affine pieces by its initial string of ones or zeros. Apply this on $[v,s)$, then apply the resulting increment $0,1$ or $2$ on $[s,n)$, retaining the shared first bit for an increment of two. Enumerate these polynomially many affine pieces by elimination against the target, invert the left word and check the physical cube, stride and label. Their total pair volume is at most $3\cdot2^{n+m+h}$ since each upper translation is deterministic for a given left word and middle right digit. This yields the claimed mean. The chosen upper translation and its true carries give a unique piece on these saddle parameters ($n-v\ge2$). ∎ [Chain construction and reporter](hulls.py) · [Complete refined cubes](cube.csv)

## 5. Sharp projected counts and a reporter that bypasses them

Take the low $d$-bit cube with base $z=S+2^aS$, where $S$ is supported on $[d,a)$, $2a\le n$ and $d<b<a$. Put $G=N-2^d-2z$. The $2^{a-d}$ choices give distinct strides on the canonical family, since $2a<n$ and doubling is injective on these bases. Alternating bits of $S$ give linearly many stride transitions. The raw XOR mask is $N-2^d$ and all free bits are below $a$, so these are entire refined cubes. Write $u=z+v$ with $0\le v<2^d$.

**Theorem 6.** Suppose $K_1\equiv q\pmod{2^{b+d+1}}$, $q$ positive odd and $q<2^{b-d}$. For every odd $K_2$, the number of projected final differences modulo $2^{d+1}$ is exactly
\[
                2^{\min(L,d)+\operatorname{wt}((q-1)\bmod2^{(d-L)_+})},
                \qquad L=n-a-b.                                                 \tag{3}
\]
At the saddle and $1\le k\le b-d$, the first height $q<2^k$ permitting more than $H^\theta$ projected differences is exactly $k=\lfloor\theta d\rfloor-L+2$ for $\theta=.555,.6380$, where this height is in range. The asymptotic transitions are **$4.15269279T$** and **$5.82057297T$**, up to integer rounding.

*Proof.* Here $A_a(z)=2^aS$ lies above bit $b+d$ when $a\ge b+1$. Both first-shift branches therefore agree modulo $2^{b+d+1}$ with their zero-base values $v$ and $2^d-1-v-2^{n-a}$. Put $V=q(2^d-1-v)$. Both $qv,V$ fit below bit $b$. Modulo $2^{d+1}$ the two pre-final words are $qv$ and $V\mathbin{\mathrm{xor}}C$, with $C=-q2^L$. Their difference is a constant plus $2(V\mathbin{\&}\neg C)$. The low $d$ bits of $V$ run bijectively. The low $L$ bits of $\neg C$ are ones, and the following bits are the bits of $q-1$. Odd $K_2$ preserves the count. At the saddle, $b-d<d-L$, so the additional exponent is simply $\operatorname{wt}(q-1)$. Its maximum for odd $q<2^k$ is $k-1$, achieved by $q=2^k-1$. This proves the exact strict thresholds. At $k=b-d$ the count is $H^{0.69196806\ldots+o(1)}$. ∎

**Theorem 7.** Let $p$ satisfy $A_a(z)\equiv0\pmod{2^p}$, and assume $q=K_1\bmod2^p$ has $q(2^d-1)<2^p$. Write $e=n-p$, $l=\lceil\log(1+q(2^d-1))\rceil$. If $K_2\equiv1\pmod{2^{n-t}}$, quotient the observation by the two sets of top $t$ columns, leaving $r\ge n-2t$ observed coordinates. For $K_2=1$ or $1+2^{n-1}$ the exact binary-linear multiplication permits $r=n$. On this whole cube use (1) on a word of length $w=l+e$, with $f=0$ and the compact translation specified below.

*Proof.* The two first-shift words have a constant sum $C_0$ because the low free digits are complementary and their exteriors fixed. Compute the sum at $v=0$. Thus $\bar y_H=y_L+D_0$ where $D_0=-1-K_1C_0$. Projecting away the top output columns removes all final multiplier corrections. Fold $A_b$ into both binary maps and fold the right complement into the target. The two exact binary-linear multipliers can likewise be folded directly. Uniformity on the $r$-dimensional quotient holds even if subsequent compact columns lose rank.

The left middle word has arbitrary top $e$ bits, zero gap $[l,p)$ and low $l$-bit word $qv$. In the reporter allow the entire low digit. For each carry $c$ from that digit, the right gap and its outgoing carry $c'$ are obtained by adding $c$ to the gap digit of $D_0$. Delete the gap on both branches and add its known right syndrome to the target. The resulting word translation is
\[
      D'=(D_0\bmod2^l)+2^l\big((D_0\gg p)+c'-c\big)\pmod{2^{l+e}}.
\]
The compact low addition supplies the subtracted carry $c$ again. Report through (1), require the actual low carry, reinsert the left gap, recover $v$ from $K_1^{-1}y_L-A_a(z)$ and check the original observation. The left word and carry are unique. ∎

On the projected obstruction in (3), $p=b+d+1$, $l\le b$ and $w\le n-d-1$. Thus, for $2t\le d+1$, Theorem 1 gives
\[
       O^*\left(2^{\alpha(n-2d-2+2t)_+}\right).
\]
At $t=0$ the exponent in $H$ is at most **0.369179**. At $t=5T$ it is **0.524229**. It stays below 0.555 for $t/T<5.9922886859\ldots$ with linear slack. Thus $K_1,K_2,G$ can all have linearly many signed digits while the full-target reporter bypasses $H^{0.691968+o(1)}$ distinct projected differences. For example, choose alternating free upper multiplier digits and alternating $S$, with $q=2^{b-d}-1$. The long internal alternating stretches retain linear signed weight. In an ordinary normalization of signed digits $-1,0,1$, the incoming carry is $0$ or $-1$. Throughout any stretch of zero signed digits it stays constant and emits constant ordinary bits. Thus $s$ nonzero signed digits permit at most $2s$ ordinary transitions.

For $q=1$, $p\ge d$, $D_0\equiv0\pmod{2^d}$, so $l=d$ and the compact active width is at most $e$. If $d+e\le n-2t$, the bound is $O^*(2^{\alpha(d+2e-n+2t)_+})$. An arbitrary top half of $K_1$ gives **$H^{0.311574}$** at $t=0$ and **$H^{0.466625}$** at $t=5T$. At $t=0$ one can leave **$e/T<39.8498757378\ldots$** arbitrary top bits with fixed slack and remain below $H^{0.555}$.
 
**The same upper-half bounds hold on the original positive-sign saddle in §2.** In that construction $A_a(B)$ contains every variable site of both first-shift words. Their sum $C_0$ is therefore fixed. For $K_1\equiv1\pmod{2^{n-e}}$ both low $p=n-e$ middle-word digits are affine functions of the $d$ raw index bits $v$, including when some variable sites are above $p$. Fold their exact joint syndrome into $d$ shared columns after the same final-column quotient. Guess the carry $c$ into $p$ in $y_L+D_0$, where $D_0=-1-K_1C_0$. Use a compact left word with the raw index in its low $d$ sites and the unknown upper $e$ bits of $y_L$ above. The compact right word shares that index and translates the top digit by $(D_0\gg p)+c$. This gives the same $w=d+e$, $m\le e$ strip. The known low affine origin is absorbed in the target. For a returned index check its physical upper digit, carry and full original syndrome, giving one emission. This proves the half-word and $39.8498757378T$ claims on the original cube as well. [Folded reporters](hulls.py) · [Complete cube scans](fold.csv) · [Projected difference counts](certificates.txt)

## Verification

**All 337 end-to-end seed answer lists matched** over **478,667,496** reference points. The comparisons included 47 empty lists and 316 reported seed occurrences. Each method was checked at every $n=12,\ldots,24$ and at native width. The reference evaluates both physical branches and compares full sorted seed lists, preserving multiplicity.

| Reporter | Lists | Reference points | Seed occurrences |
|---|---:|---:|---:|
| Adaptive prescribed difference | 42 | 113,233,920 | 28 |
| Three and four overlapping pre-final pieces | 28 | 67,624,960 | 28 |
| Original positive and negative saddle families | 70 | 87,038,848 | 56 |
| Paired-chain refinements | 28 | 2,099,104 | 28 |
| Folded reflected and original cubes, including dense top corrections | 112 | 74,459,080 | 98 |
| Coarse class and whole-domain stride joins | 57 | 134,211,584 | 78 |

The prescribed-difference, overlapping-piece and packed solvers use full reduced-width seed domains. Native comparisons use explicit output sections for these solvers and full physical cubes for the saddle reporters. Native packing covers dense multipliers on short source intervals and an additional height-19 run with $p=56,r=30$, an arbitrary high first-multiplier residue and a planted regular seed. Sparse packing assigns occupied native tags only. Its special unit-residue path tests the same $P_i$ exactly by intersecting dyadic decompositions of the periodic source interval and rounded coordinate intervals. Direct enumeration checked 11,664 such memberships. Independent structural checks included 280 mixed-rank, multiple-exterior translation sections over 163,424 words, 4,692 physical three-digit witnesses, 668 prefix-cut optimizations, 256 raw-root exponent minimizations, 400 physical identities through 4,096 bits and 9,437,184 native spread measurements. At $n=64,d=20$, (3) attained 8,192 projected differences.

Run in this directory with Python 3 and NumPy. The scripts import arithmetic and vectorized reference helpers from Wave 16B read-only. Actual runtimes on the small domains include packing neighborhoods that sometimes cover the entire tag group.

~~~sh
set -o pipefail
python -B verify.py hull | diff - hull.csv
python -B verify.py cube | diff - cube.csv
python -B verify.py fold | diff - fold.csv
python -B verify.py pack | diff - pack.csv
python -B certify.py | diff - certificates.txt
~~~

The $0.311573916$ result is an upper bound for prescribed differences. It is sharp for the common-depth three-bit hierarchy in §1. The raw root-stream interface has its separate one-third barrier. The all-stride, all-multiplier, all-matrix whole-domain exponent remains $113/128$. [End-to-end verifier](verify.py) · [Exact certificates](certify.py)
