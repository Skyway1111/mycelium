# Wave 11A — Integer-affine middle words on carry cubes

**The unrestricted exact-listing bound remains $O^*(2^{113n/128})$ in uniform-target expectation.** A refinement of the raw carry partition makes **both middle words individually integer-affine in every remaining seed bit**, for every stride and both arbitrary odd multipliers. The aggregate cost of building balanced lists on these refined cubes is $O^*(2^{55.577742n/64})$. A complete $O^*(H^{0.555})$ solver on each refined cube would give $O^*(2^{56.469126n/64})$. Matching the lists against the final observation remains open.

There is a complete partial-carry solver for growing multipliers congruent to independent signs on long low prefixes. For example, if both multipliers have arbitrary upper $n/8$ bits and equal $+1$ or $-1$ modulo $2^{7n/8}$, it lists all solutions in $O^*(2^{0.614649n})$ expected time for every stride and full-rank observation. There are also obstructions for independently materialized output prefixes, positional additive syndrome keys, and explicit polynomial expansion. The end-to-end checks matched **222 complete answer lists on 105 instances** at every width from 12 through 24.

Write $A_s(w)=w\oplus(w\gg s)$, $v=A_a(u)$, $y=K_1v$, $x=K_2A_b(y)=F(u)$, with arithmetic modulo $2^n$. The two branches start at $u,u+G$. The observed syndrome is $S(u)=M_Lx_L\oplus M_Hx_H$. The joint binary matrix has rank $n$. Only the target is averaged. We use $a=\lfloor(30n+32)/64\rfloor$ and $b=\lfloor(27n+32)/64\rfloor$. In asymptotic calculations $n=64m$ gives $a=30m,b=27m$. Rounding changes each of the finitely many interval lengths by $O(1)$. [Problem and prior bounds](../../MATH_AND_WAVES.md) · [Wave 10B carry partition](../xsetseed_astra_w10_algbreak/REPORT.md)

## 1. Which cubes must a hybrid accelerate?

Let $c_i$ be the incoming carry in $u+G$, including $c_0=0$ and the final $c_n$. Put $B_i=G_i\oplus c_i$, and let $J=\neg B$ in $n$ bits. At a zero of $B$, $u_i$ is free and $c_{i+1}=G_i$. At a one, $u_i=c_{i+1}$ is pinned. A trace is therefore a cube of dimension $d=|J|$ and size $H=2^d$. Here $|J|$ counts set bits.

With $q=2^\theta$, write $A_n(q)=\max_G\sum_Cq^d$. Then $A_0=1,A_1=2,A_{n+2}=A_{n+1}+qA_n$. The alternating stride with low digit one attains it. The formula extends to **all $0<q\le2$**, including the negative tilts needed for the small-cube tail. Indeed the carry weight pair becomes $(qx+y,y)$ or $(x,x+qy)$. If the best remaining value is $A\max(x,y)+B'\min(x,y)$, its new sorted coefficients are $A+B',qA$. The difference between the two choices for $x\ge y$ is $(A+B'-qA)(x-y)$. The inequalities $A\ge B'\ge(q-1)A$ persist from $(1,1)$ for $0<q\le2$, since $A+B'\ge qA$ and $qA-(q-1)(A+B')=A-(q-1)B'\ge0$. The maximizing update can reverse the heavier carry at every step.

For the alternating stride the exact count at dimension $d$, for $n\ge1$, is
$$
 {n-d\choose d}+{n-1-d\choose d}.
$$
Out-of-range binomials vanish. This follows by expanding the recurrence. Thus its dimension entropy and tilted pressure are
$$
 h(r)=(1-r)H_2\!\left(\frac r{1-r}\right),\quad 0\le r\le\tfrac12,\qquad
 P(\theta)=\log_2\frac{1+\sqrt{1+4\,2^\theta}}2 .
$$
The unique saddle of $h(r)+\theta r$ is $r_\theta=P'(\theta)=(1-1/\sqrt{1+4\,2^\theta})/2$. Stirling's formula gives exponential concentration outside any fixed neighborhood of this saddle under the tilted weights. At $\theta_* =\log_2[L(L-1)], L=2^{113/128}$, the saddle is **$0.313983468n$**.

| Per-cube exponent | Dominant $d/n$ | Aggregate exponent |
|---:|---:|---:|
| 0 | .276393202 | .694241914 |
| .5 | .306208163 | .839995063 |
| .6380702574 | .313983468 | .882812500 |
| 1 | .333333333 | 1 |

**Sharp direct-enumeration cutoff.** Scanning all cubes with $d\le\gamma n$ costs $2^{[h(\gamma)+\gamma]n+o(n)}$ in the worst stride for $0<\gamma\le1/3$. For the upper bound use $\sum_{d\le\gamma n}2^d\le (2/q)^{\gamma n} A_n(q)$, choosing $q=\gamma(1-\gamma)/(1-2\gamma)^2$. The alternating coefficient at $\lfloor\gamma n\rfloor$ matches. At $\gamma\ge1/3$ the exponent is one. The smaller solution of $h(\gamma)+\gamma=113/128$ is **.216515072182**, with tilt $-.922171086$. A hybrid charging $H$ below a cutoff and $H^\theta$ above it, $0\le\theta\le1$, has a strict uniform exponent improvement exactly when $\gamma<.216515072182\ldots$ and $\theta<\theta_*$. At an admissible cutoff the alternating saddle of every such large-cube term is included. With a flat large-cube charge $\max(1,2^{d-\sigma n})$, the second condition becomes $\sigma>15/128$. The upper bound uses $\sum H=2^n$ and $\#C=O(\varphi^n)$. The alternating $r=1/3$ saddle gives necessity.

![Dimension entropy with the direct cutoff and the three saddles](saddle.png)

At native width the production stride is $G=\texttt{0x9e3779b97f4a7c15}$, and the alternating stride is $\texttt{0x5555555555555555}$. The table uses the exact full histograms. The expectations in the last two columns count unary and two-free-input bits of $v_L$, weighted by $H^\theta$. [Exact dimension and bit-count totals at all widths](counts.csv)

| Stride | Number of cubes | $\theta$ | $\log_2\sum H^\theta$ | Modal $d$ | Mean $d$ | Mean unary | Mean two-input |
|---|---:|---:|---:|---:|---:|---:|---:|
| Production | 84,634,591,553 | .5 | 48.847180 | 28 | 27.9229 | 29.3580 | 6.4583 |
| Production | 84,634,591,553 | $\theta_*$ | 52.800364 | 30 | 29.3214 | 30.1096 | 7.0992 |
| Alternating | 27,777,890,035,288 | .5 | 53.872552 | 20 | 19.3689 | 23.5280 | 3.1180 |
| Alternating | 27,777,890,035,288 | $\theta_*$ | 56.581407 | 20 | 19.8677 | 23.9702 | 3.2806 |

## 2. Exact inverse of a low middle-offset class

The cube gives $u_H=u_L\oplus B$, $P=A_a(B)$, $v_H=v_L\oplus P$, and
$$
 D=v_H-v_L=P-2(v_L\mathbin{\&}P),\qquad \delta=y_H-y_L=K_1D .
$$
The image of $v_L$ is exactly $A_a(u_0)\oplus\operatorname{span}_{\mathbb F_2}\{A_a(2^j):j\in J\}$, of dimension $d$. The base $u_0$ is the seed with its free bits zero. At each set bit $P_i$, at most one in-range input of $v_{L,i}$ is free. Each seed coefficient of $D$ is a sum of at most two **signed** powers of two, at $j+1$ and $j-a+1$ when present. An ordinary unsigned residue, for example $-2\bmod 2^n$, can have many set bits.

For a prescribed $\delta=s\bmod 2^p$, $1\le p\le n$, compute $D'=K_1^{-1}s\bmod 2^p$. Require $P-D'$ even, and put
$$
 V=P\mathbin{\&}(2^{p-1}-1),\qquad W=((P-D')\bmod 2^p)/2.
$$
Require $W\mathbin{\&}\neg V=0$. At each one of $V_i$, set $v_{L,i}=W_i$. This checks a constant or pins a single raw bit, allowing for its complement. Repeated pins must agree. Given the modular inverse of $K_1$, this decodes the class with one word multiplication and $O(n)$ bit inspections. The full set of affected raw positions is
$$
 J_p=J\mathbin{\&}\big(V\mathbin{|}(V\ll a)\big).
$$
Each assignment on $J_p$ gives a different masked word and hence a different residue. There are exactly $2^{|J_p|}$ nonempty classes, each a coordinate subcube of size $2^{d-|J_p|}$. Dense $K_1$ only permutes the labels. The inversion costs polynomial time even on an empty class.

**Independent coarse lifts.** Take $n=64m$, $G=1+2^a(2^a-1)$, and use the single all-zero-carry trace. Its free bits are all except bit zero and the middle $a$-bit limb. Write $C=(u\bmod 2^a)+2^a(u\gg2a)$. Then $C$ runs over all even $(n-a)$-bit words. Direct substitution gives $D=P-2C$. For $p\ge n-a+1$ all $2^{n-a-1}$ classes are distinct, for every odd $K_1$. The Wave 4C plateau uses $p=b+\lfloor(n-b)/2\rfloor$ offset bits, which is sufficient here. Its unmodified one-class generator ranges over every long low output prefix of length $n-\lfloor(n-b)/2\rfloor$. At that stage $y_L$ is unrestricted and its output is a permutation. Repeating this generator on the distinct offsets of this one cube therefore costs at least $2^{(79.5/64)n-O(1)}$, even with free class discovery. The $O^*(2^{.82756912n})$ single-class guarantee has a different scope from a shared, cube-conditioned prefix generator. [Wave 4C generator](../xsetseed_astra_w4_klist/REPORT.md) · [Finite offset checks](certificates.py)

## 3. Making both middle words integer-affine

The shift graph has one path per residue modulo $a$, of length two or three in vertices. Let $e=|J\mathbin{\&}(J\gg a)|$. There are exactly $e$ bits of $v_L$ equal to an XOR of two free bits, $d+|J\gg a|-2e$ unary bits, and the rest are constant. Each free raw bit occurs in its own position and, when available, its lower copy. This proves the count. On the alternating tilted ensemble the two-input density tends to $(1-30/64)r_\theta^2$, or .049812 at $\theta=.5$ and .052374 at $\theta_*$. In the interior the free sites form the weighted no-adjacent-ones path with activity $q$. The first site is pinned and the terminal factor is one or two. Its two-state transfer has eigenvalues $(1\pm\sqrt{1+4q})/2$. Sites $a$ apart become independent in the bulk, with marginal $r_\theta$.

Pin the middle vertex of every path which has two adjacent free vertices. If $s$ paths need a pin, this gives $2^s$ children of dimension $d-s$. Every output bit of each $v$ is now constant or unary. Consequently $v_L,v_H,y_L,y_H$ are **simultaneously integer-affine** in all remaining raw bits, for arbitrary multipliers. This is a minimum positional refinement for that property. Any surviving free edge contributes the unique mixed coefficient $-2^{i+1}$ in $v_L$ at its lower position $i$. It is nonzero modulo the word. Every child must pin a vertex on each of the $s$ disjoint bad paths and hence has size at most $2^{d-s}$.

**Uniform cost certificate.** The contribution of an original trace to the refined moment is $q^d t^s$, $q=2^\theta,t=2^{1-\theta}$. Read all addition lanes by column modulo $a$, guessing the at most two inter-lane carries. For a column of $l=2,3$ lanes, let $c,g,k$ be its incoming carries, stride digits and outgoing carries. The free mask is $f=\neg(c\oplus g)$ in $l$ bits. The transfer entry is
$$
 T_g[c,k]=q^{|f|}t^{[f\mathbin{\&}(f\gg1)\ne0]}
       [(k\oplus g)\mathbin{\&}f=0].
$$
All $T_g$ are simultaneous row/column XOR permutations of $T_0$. There are $4m$ triple columns and $26m$ double columns. Guessing or summing the boundary states and dropping the finished third lane costs a constant. Enforcing the actual end carries instead gives the exact histogram.

Here are the rational operator-norm certificates. In each row $W_{ij}=(-1)^{|i\&j|}$, $H=W^\top\operatorname{diag}(s_i^2)W$, with the listed integer diagonal scales. XOR permutations preserve $H$. Round $q,t$ separately upward to multiples of $10^{-6}$ in $T_0$, obtaining a nonnegative entrywise majorant $T^+$. In each case $R^2H-(T^+)^\top H T^+$ is positive definite by rational elimination. Products of the nonnegative majorants dominate the true products entrywise, and their induced $H$-norms are at most $R$. This proves the claimed rates without floating-point spectral comparisons. [All four exact positivity checks and histogram transfer](refinement.py)

| $\theta$ | Lanes | Diagonal scales $s_i$ | $R$ |
|---:|---:|---|---:|
| .5 | 2 | 1000, 2570, 2570, 989 | 3.329 |
| .5 | 3 | 1000, 2032, 3899, 1524, 1989, 1432, 1607, 915 | 6.132 |
| .555 | 2 | 1000, 2765, 2764, 1048 | 3.394 |
| .555 | 3 | 1000, 2186, 4161, 1658, 2102, 1579, 1735, 1067 | 6.311 |

Thus $\sum H_{\rm child}^\theta=O(R_2^{26m}R_3^{4m})$, giving $55.577741421m$ and $56.469125181m$, respectively, in base-two work exponents. A balanced split into two lists costs at most $3\sqrt H$ per child. Each entry contains both modular middle-word contributions. At width 64 the alternating-stride lists total $2^{56.665721}$ entries, including the finite factors in the list lengths and transfer boundaries. [All refined dimension counts](refined.csv)

| Native stride | Refined cubes | $\log_2\sum\sqrt H$ | Both balanced lists, exact number of entries |
|---|---:|---:|---:|
| Production | 4,163,919,420,925 | 52.465429 | 12,813,692,409,611,833 |
| Alternating | 276,957,638,197,464 | 55.622614 | 114,309,316,658,795,173 |

**A cheaper single split.** If only one split is needed, entire paths can already be assigned to two sides on the original cube, balancing their free-bit counts to within three. Each path contributes to disjoint bit positions of both first-shift words, so both middle words separate as modular sums of unary list functions.

One can even dispense with full traces for this purpose. Assign an initial contiguous interval of residues modulo $a$ to one side and the remaining residues to the other, balancing their *raw* bit counts to within three. Each side then occupies at most three contiguous physical bands. Guess the carries at the at most five internal band boundaries. Each band independently adds its own stride substring and checks its outgoing carry. Both input words and their first-shift bits separate by side, giving **$O^*(2^{n/2})$ list construction and space** on the entire domain. The two-word keys must still pass $M_LK_2A_b(y_L)\oplus M_HK_2A_b(y_H)=t$. At $n=24$ the implementation builds 32,768 entries on the alternating stride and directly checks all 16,777,216 pairs. The refined cubes support *every* subsequent positional split without changing the per-bit affine maps. [End-to-end list construction](solver.cpp)

## 4. What a partial trace costs and when it preserves affinity

Choose arbitrary checkpoints $0=i_0<i_1<\cdots<i_s\le n$. In a block of length $l$, put $S=2^l$ and let $g$ be its stride digit in base $S$. The number of raw block values for each incoming/outgoing carry pair is
$$
 N(g)=\begin{pmatrix}S-g&g\\S-g-1&g+1\end{pmatrix}.
$$
The raw block symbol ranges over an interval, split at $S-g-c_{\rm in}$. Conditional on the checkpoint carries, these intervals form a Cartesian product. Thus for every stride the **exact** moment of block sizes is
$$
 2^{(n-i_s)\theta}(1,0)\left(\prod_{j=1}^s N(g_j)^{\circ\theta}\right)(1,1)^\top .
$$
The power is entrywise and an impossible transition contributes zero even at $\theta=0$. For a contiguous fraction $\alpha$ of individually traced bits with a bounded number of untraced runs, the worst exponent is $\alpha P(\theta)+(1-\alpha)\theta$. Each long block contributes at most a constant times $2^{l\theta}$. For the lower bound take central stride digits in long blocks (both transitions have size within a constant factor of $2^{l-1}$), and alternating digits on the traced runs. Fixed-dimensional boundary states change only constant factors. This covers tracing the high or low $n-a$ bits.

**Exact worst rate for a regular spacing.** For constant block length $l$ put $m_0=2^{l-1}$, $u=m_0^\theta,\ v=(m_0-1)^\theta,\ w=(m_0+1)^\theta$. The worst exponential rate per *bit* is
$$
 \frac1l\log_2\frac{u+v+\sqrt{(u-v)^2+4uw}}2 .
$$
For $0<\theta<1$, induct on the value with a fixed number of blocks left. If its coefficients on the heavier and lighter state are $A\ge B'>0$, the one-state score, in an appropriate orientation, is $f(s)=A(S-s)^\theta+B's^\theta$. Adjacent incoming carries use consecutive $s$'s. Put $R=(u-v)/(w-u)$. When $A/B'\le R$, concavity and $f(m_0)\ge f(m_0-1)\ge f(m_0+1)$ show the two best scores are $f(m_0),f(m_0-1)$. A central digit and orientation give the best score to the heavier state and the second best to the other. The new coefficients are $u(A+B'), wA+vB'$. Their ratio is at least one and at most $2u/(w+v)\le R$. The latter inequality reduces to $(2u-v-w)(u+v)\ge0$. This proves the recurrence from $(1,1)$, hence the stated eigenvalue. Alternating block digits $m_0,m_0-1$ attain it. The endpoints follow by continuity with impossible transitions held at zero. [Exhaustive maximizations over all strides for block lengths 1–4](census.py)

| Bits per block | $\theta=0$ | $\theta=.5$ | $\theta=\theta_*$ |
|---:|---:|---:|---:|
| 1 | .694241914 | .839995063 | .882812500 |
| 2 | .500000000 | .739054920 | .809350945 |
| 3 | .333333333 | .664860814 | .757076905 |
| 4 | .250000000 | .624656638 | .728238377 |
| 8 | .125000000 | .562499313 | .683310841 |

**Every single omitted carry can destroy integer affinity on a physical square.** For a missing internal $c_i$, $1\le i<n$, take $G=2^{i-1}$, $u=2^{i-1}z+2^jw$, with $j=i-a$ when $i\ge a$, and $j=i+a$ otherwise. All carries except $c_i=z$ are fixed. Bit $i$ of $u+G$ equals $z$. At position $s=\min(i,j)$, the first shift changes $w$ into $w\oplus z$. No other bit contains both variables, so the mixed difference of $D$ is $-2^{s+1}\ne0\bmod 2^n$. For a missing $c_n$, take $G=2^{n-1}$, free the top raw bit and its neighbor $s=n-1-a$, and pin the rest to zero. The lower shifted bit changes from $z\oplus w$ to its complement. The mixed coefficient is $2^{s+2}\ne0$. Odd $K_1$ preserves both obstructions. These examples hold for any checkpoint subset missing the indicated carry. On blocks of length at most $l$ with their boundary carries fixed, each summand $2^i(v_{H,i}-v_{L,i})$ depends on at most two raw blocks. Multilinear interpolation of these integer-valued summands represents the word $D$ on the domain with degree at most $2l$. [Every missing position checked through $n=64$](census.py)

## 5. A target-aware partial solver for growing multipliers

Choose $\epsilon_j\in\{1,-1\}$ and $h_j$ so that $K_j\equiv\epsilon_j\bmod 2^{n-h_j}$. Let $T_h$ be the binary subspace of the top $h$ bits, $L=A_b A_a$, and define the syndrome error space
$$
 E=A_b(T_{h_1})+T_{h_2},\qquad E_M=M_LE+M_HE,\qquad e=\dim E_M .
$$
All sums of subspaces are binary. Always $e\le\min(n,2h_1+2h_2)$. Trace the first $\ell$ additions, recording $c_0,\ldots,c_\ell$. Each cell is a true raw cube, with the upper raw bits free. Form $B_0=G\oplus(c_0,\ldots,c_\ell,0,\ldots)$ truncated to the word. Enlarge $E_M$ by $M_H L(2^i)$ for every unknown $c_i,\ \ell<i<n$. Denote the enlarged dimension by $e_\ell$, and project syndromes modulo that space by $Q_\ell$.

For an input $x$, $-x$ is $x$ XOR a fixed suffix of ones strictly above its least set bit, with zero suffix possible. Thus at most $n$ masks describe each negative sign, including zero input. The true product differs from that signed word only in $T_{h_j}$. A first-multiplier mask goes through $A_b$, and a second-multiplier mask goes straight to observation. Enumerate and deduplicate the projected combined syndrome corrections $s$ from these four branch/stage choices, at most $n^4$. Positive signs need just the zero mask. On a prefix cell solve by binary Gaussian elimination
$$
 Q_\ell\!\left(M_LL(u)\oplus M_HL(u\oplus B_0)\oplus t\right)=s
$$
in the free raw bits, then verify each seed against the original two multiplications on both branches. A true seed has its actual prefix trace and mask choices. For a fixed seed the left side has one value, so two distinct retained corrections cannot emit the same seed.

If $D_\ell$ is the number of prefix traces and $s_\ell$ the number of distinct projected corrections, the setup costs $O^*(D_\ell s_\ell)$. The exact target-mean number of raw checks is $s_\ell 2^{e_\ell}$. Each seed belongs to one cell, and each correction matches a uniform target with probability $2^{e_\ell-n}$. An inconsistent system terminates before any free completions are generated. Working storage is polynomial when solutions stream. On an individual full carry cube the bound is $O^*(1+2^{d+e-n})$.

Put $p_0=\log_2\varphi$ and $\eta=e/n$. Since $D_\ell=O(\varphi^\ell)$ and $e_\ell\le e+\max(0,n-\ell-1)$, balancing the two terms or taking $\ell=n$ gives
$$
 \boxed{\quad O^*\!\left(2^{n\max\{\eta,\ p_0(1+\eta)/(1+p_0)\}}\right).\quad}
$$
This is a strict improvement whenever $\limsup e/n<113/128$, in particular whenever $\limsup 2(h_1+h_2)/n<113/128$. The implementation chooses the cut using the actual trace count and the actual error rank for its matrix. On the dense production constants at $n=24$, $e_0=24$ in the audited instance and the chosen search checks every seed. On the two positive-sign structured cases at that width it checked 16,454 and 2,048 seeds. [Solver and instance definitions](solver.cpp) · [Every cut, rank, leaf count and answer count](solver.csv)

## 6. A lower bound for cube-conditioned inverse-prefix lists

Consider any method paying, on each raw carry cube, either $H$ for a direct scan or one record per **distinct attainable low $p$-bit output prefix** of one branch, for $p\ge b$, before target-dependent pair pruning. Allow it the cheaper branch on every cube and free projection, deduplication, and membership tests. On the alternating stride, $K_1=-1\bmod 2^n$, and **every odd $K_2$** this interface costs
$$
 \Omega\!\left(2^{59n/64}/\operatorname{poly}(n)\right).
$$
This includes lists of all attainable low $n-k$ output words for the usual $k\le n/2$ charts. The fixing of $n-d$ independent coordinates at the $v_L$ layer is fully respected by the bound.

To prove it, use $n=64m$. On each of the at most $n+1$ valuation classes of $v$, the second-shift word is $L(u)=A_b A_a(u)$ XOR a fixed mask. At least one class has image size at least the union size of the low $b$ bits of the linear $L$ on the cube divided by $n+1$. Low-prefix multiplication by $K_2$ is bijective. This argument works on either branch, since on the trace the high input cube is the low input cube translated by $B$ over $\mathbb F_2$.

Let $\pi(i)$ be the least set position of $L(2^i)$. Across the four intervals with endpoints $0,b,a,a+b,n$, it is respectively $i,i-b,i-a,i-a-b$. All lie below $b$. If $r(C)$ distinct $\pi$'s are occupied by free input bits, the low output contains $r(C)$ independent columns with distinct least positions. The incidence on either branch is at least $2^{r(C)}/(n+1)$.

Take a uniform raw seed and put $D_{\rm loss}=d-r(C)$. An interior alternating-stride site is free with probability $1/3+O(2^{-i})$ because the incoming carry is a threshold on the uniform lower $i$ bits. Conditioning on bits below $i-k$ changes that probability by at most $2^{-k}$, since a carry can propagate across the intervening $k$ digits only on one raw pattern. The sites in each pivot group are spaced by at least $3m$. At pivot positions $[0,3m),[3m,7m),[7m,27m)$ there are respectively four, three and two possible sites. For a group of $j$ sites the expected loss is $j/3-1+(2/3)^j$, up to errors summing to $O(1)$ over all groups. Applying the conditioning bound successively gives this estimate even at the first positions. Therefore
$$
 \mathbb E D_{\rm loss}
 =m\!\sum_{(c,j)\in\{(3,4),(4,3),(20,2)\}}\!c\,[j/3-1+(2/3)^j]+O(1)
 =5m+O(1).
$$
Finally $\sum_C2^{r(C)}=2^n\mathbb E_u[2^{-D_{\rm loss}}]\ge2^{59m-O(1)}$ by Jensen. The same pointwise lower bound applies when a hybrid chooses to scan that cube. This result prices unconditional per-cube materialization. A shared inverse traversal or an index that skips individual prefixes using the target has a different cost. At $n=24$ the exact sum of the cheaper branch incidences was 11,822,231 across 121,393 traces. [Exact prefix counts, both branches on every cube, $n=12,\ldots,24$](prefixes.csv)

## 7. What survives in the final observation

For a split $z=(i,j)$ of the free coordinates, an output row has unary XOR keys exactly when it annihilates the span of
$$
 S(i,j)\oplus S(i,0)\oplus S(0,j)\oplus S(0,0).
$$
Necessity follows by cancellation. In the quotient the two boundary values themselves give the keys. If the quotient has dimension $q$, the exact mean number of target-matched pairs is $H/2^q$. Constructing that quotient by a truth table already costs $O^*(H)$.

Writing the unique vector ANF $S(z)=\bigoplus_T c_T\prod_{i\in T}z_i$, the same span is generated by coefficients crossing the cut. For each $j>0$, form the edge span of coefficients containing $\{0,j\}$. If all these edge spans have rank $n$, every nontrivial positional cut crosses a full-rank edge. This forbids even one additive row combination on that cut, including adaptive choices of cut and row and grouping the parts of a multi-list split. The edge span also equals the span of all four-point derivatives in directions $0,j$. The derivative's ANF has exactly those coefficients, and evaluations and coefficients span the same space by Möbius inversion. Thus $n$ independent evaluated derivatives certify the exact rank on a cube too large for a full transform.

The native tests use the production multipliers $K_1=\texttt{0xbf58476d1ce4e5b9}$, $K_2=\texttt{0x94d049bb133111eb}$ and two reproducible dense invertible matrix halves. Traces are reproducibly unranked within the indicated dimension. Each row below describes two entire cubes. A scalar term is one nonzero monomial coefficient in one syndrome coordinate, including a constant when present. Every one of the $2^d$ **vector** coefficients was nonzero in each cube. Minimum row degree is minimized over **all nonzero linear combinations** of the 64 observed rows, by ranking the coefficients above each degree. [Complete transforms, cube masks, and balanced target joins](cells.csv)

| Stride | $d$ | Two-free-input bits, each cube | Active coarse bits, each cube | Scalar terms, each cube | Min/max row degree | Min star rank |
|---|---:|---|---|---|---|---:|
| Production | 12 | 1 / 1 | 10 / 10 | 131,321 / 131,086 | 10 / 12 | 64 |
| Production | 16 | 4 / 4 | 8 / 9 | 2,096,372 / 2,097,474 | 14 / 16 | 64 |
| Production | 20 | 3 / 5 | 14 / 11 | 33,549,615 / 33,557,310 | 18 / 20 | 64 |
| Alternating | 12 | 2 / 0 | 8 / 12 | 130,633 / 130,899 | 10 / 12 | 64 |
| Alternating | 16 | 1 / 1 | 14 / 15 | 2,099,767 / 2,097,405 | 14 / 16 | 64 |
| Alternating | 20 | 3 / 0 | 14 / 20 | 33,555,739 / 33,557,091 | 18 / 20 | 64 |

In the last cube both middle words are already individually integer-affine and **all 20 seed bits are exposed by the coarse offset**. Its largest additive target-row quotient is zero on every cut. More generally, if a sum of unary keys models its syndrome up to an arbitrary binary error space, all mixed derivatives must lie in that error space. Its dimension must therefore be 64 on every cut. The $47+17$ comparison used a different input family. Wave 10B found rank 64 on eight native 12-free-bit cubes there, and Wave 9C found minimum syndrome degree 13 on a 16,202-seed physical fiber. Here the rank statement is on true raw traces and the ANF domain is exactly the Boolean cube. [Wave 10B physical-cube audit](../xsetseed_astra_w10_algbreak/REPORT.md) · [Wave 9C degree audit](../xsetseed_astra_w9_global/REPORT.md)

Ten further native cells cover the production modal dimensions $28,30,33$ and the alternating dimensions $20,21$, with two cells at each dimension. In **16,660 four-point derivatives**, every requisite star edge reached rank 64. The 12 full transforms and 10 derivative-only certificates together cover **9,937,493,994 cube/bipartition combinations**. Full ANF sparsity is available for the 12 complete transforms. At smaller widths some cuts do have rows. At $n=12,d=4$ the tested balanced cuts gave 3 and 4 additive rows on the production and alternating strides. [Native derivative certificates](stars.csv) · [All small-width quotients](cells.csv)

### Growing physical examples

**Disjointness.** Let $n=64m$, $a=30m$, $r=4m-3\ge1$, $L=2^a$, $B_0=2^{r+1}$, $K_1=L^2-L+1$, $K_2=1+2^{n-1}$. Set $v_0=(B_0+1)L+B_0 L^2$, $u_0=A_a^{-1}(v_0)$. Free the $r$ raw bits starting at $a+1$ and the $r$ starting at $2a+1$, so $u=u_0+2XL+2YL^2$ for independent $r$-bit words $X,Y$. This prescribed cube is a physical trace. For any requested free mask, set $B$ equal to its complement, start $c_0=0$, set $G_i=B_i\oplus c_i$, and choose $c_{i+1}=c_i$ when free and $c_{i+1}=u_{0,i}$ when pinned. Here $G$ is odd.

The three first-shift limbs of the low branch are $2X,\ B_0+1+2(X\oplus Y),\ B_0+2Y$. In multiplication by $L^2-L+1$ the coefficient of $L$ lies between zero and $L-1$, by the guard $B_0$. The coefficient of $L^2$ is
$$
 2X-(B_0+1+2(X\oplus Y))+B_0+2Y=4(X\mathbin{\&}Y)-1 .
$$
Thus bit $2a+r+2<n$ of $y_L$ indicates $X\mathbin{\&}Y=0$. Multiplication by $K_2$ and $A_b$ are invertible binary-linear maps, so a nonzero left observation row reads that bit. A right row can read bit zero of $y_H$, which is constant on the cube. Extend both rows separately to invertible halves. Up to that known constant, the row is exactly disjointness. The middle difference is genuinely variable, $\delta=\delta_0-4K_1 X$, since the differing low masked bits are $2X$.

Across $X\mid Y$ the acceptance matrix is the $r$-fold tensor of $\left(\begin{smallmatrix}1&1\\1&0\end{smallmatrix}\right)$, with rank $2^r$ over every field. Its Boolean polynomial $\prod_j(1+X_jY_j)$ has degree $2r=d$. Physical matrices of orders 2, 32 and 512 were formed in full at $n=64,128,192$. Their binary ranks were 2, 32 and 512. At $n=256,320,512$ the code checks 2,500 pairs per width and the proof supplies the rank. The reduction concerns a particular row and partition. An arbitrary sparse-list OV reduction or a lower bound for a uniform-target enumerator would require an additional argument. [Physical constructions and checks](certificates.py)

**A chain-respecting split with injective affine difference.** Take $h=r+1,\ 2r+1\le a$, raw $u=X+2^hY$ with $r$ bits on either side, and the all-zero-carry trace for $G=\neg J$. Each variable has its own shift chain. Set $K_1=1-2^h\bmod 2^n,\ K_2=1+2^{n-1}$. Then $v_L=u$, $\delta=\delta_0-2K_1u$ is injective on the cube, and $y_L=X+2^h(Y-X)-2^{2h}Y$. Its bit $h+r$ is $[Y<X]$. Bit $r$ of $y_H$ is constant since it is a pinned guard and $K_1=1\bmod 2^h$. Both halves can again be invertible. The complementary acceptance matrix is unit triangular of order $2^r$, hence full rank over every field. This works at $d=2r=(.314+o(1))n$ and across a split respecting all shift chains. An ordered comparison has a fast sorting implementation, illustrating the precise scope of the rank obstruction.

**Dense ANF at the saddle.** For any $d<b$, take raw $u=2z$ for a $d$-bit word $z$, all other raw bits pinned zero, $G=\neg J,\ K_1=1+2^{n-1},\ K_2=-1$. Since $d<b<a$ asymptotically, $v_L=y_L=A_b(y_L)=2z$. Bit $d+1$ of $-2z$ equals $[z\ne0]$, with exactly $2^d-1$ nonempty monomials in its Boolean ANF. The right least bit is constant and can be included to make both matrix halves invertible. This rules out sublinear-in-$H$ worst-case *explicit ANF expansion* even when $d$ is chosen at the critical saddle. The predicate itself has a short circuit.

### Circuit and SAT measurements

We reused the Wave 9C hash-consed XOR/AND circuit builder on each true cube, with the pinned coordinates substituted before building either branch. We counted only gates in the output cone, encoded each XOR by four clauses and each AND by three, fixed the two constant nodes, and added the target units. CaDiCaL 1.9.5 blocked each found seed to check complete listing. These are exact sizes of this circuit construction. [Circuit and SAT driver](cells.py) · [Per-instance counts and conflict budgets](sat.csv)

| Native first cell | Free variables | AND gates | XOR gates | Initial CNF clauses | Completed at 5,000 conflicts, planted / uniform |
|---|---:|---:|---:|---:|---|
| Production | 16 | 6,227 | 13,767 | 73,815 | 0 / 0 |
| Production | 20 | 6,437 | 13,608 | 73,809 | 0 / 0 |
| Alternating | 16 | 6,284 | 13,700 | 73,718 | 0 / 0 |
| Alternating | 20 | 6,439 | 13,819 | 74,659 | 0 / 0 |

All 52 small-width SAT queries completed and agreed with the truth-table oracle. All eight native queries reached the cap, with zero models reported before the cap, including four one-hit planted queries. The native runs give censored conflict counts. Even granting a quadratic encoding in just the $d$ seed variables, the published quadratic exponents .8765 for randomized LPTWY and .6943 for Dinur give alternating aggregate exponents .959229 and .900555. Both exceed .8828125. A direct degree-$D>2$ Dinur substitution gives $1-1/(2D)$ per variable. A gate-by-gate quadratic encoding adds variables. These numerical comparisons concern the published guarantees, and exact enumeration needs a completeness guarantee of its own. [LPTWY](https://doi.org/10.1137/1.9781611974782.143) · [Dinur, including the comparison with LPTWY](https://arxiv.org/abs/2005.04800)

## 8. End-to-end verification

An independent direct traversal of the raw seed space supplied the sorted answer list for each instance. It visited **268,406,784 seeds on 105 instances**, with **8,326 answers** in total. Every width had eight cases, plus a 4,096-answer zero-stride case at $n=12$. All four solvers ran on both production-multiplier controls and on a third control with fresh odd multipliers and a nonzero even stride of varying valuation at each width. The affine relaxation also ran on five signed/structured cases per width, covering dense independent halves, two singular halves with full joint rank, a zero half, identical halves, and both planted and uniform targets. The exact coarse-fiber method, refined lists and boundary-band lists deliberately verify their unrestricted pair products. Their measured search cost includes those pairs.

| $n$ | Alternating raw cubes | Refined cubes | Both refined lists, entries | Boundary-band lists, entries | Answers across distinct instances |
|---:|---:|---:|---:|---:|---:|
| 12 | 377 | 549 | 2,959 | 384 | 4,134 |
| 13 | 610 | 952 | 5,501 | 768 | 21 |
| 14 | 987 | 1,536 | 9,787 | 1,152 | 51 |
| 15 | 1,597 | 2,657 | 18,145 | 1,536 | 61 |
| 16 | 2,584 | 4,334 | 32,591 | 1,536 | 34 |
| 17 | 4,181 | 7,506 | 60,493 | 3,072 | 19 |
| 18 | 6,765 | 12,670 | 110,587 | 5,120 | 841 |
| 19 | 10,946 | 21,077 | 201,001 | 6,144 | 58 |
| 20 | 17,711 | 35,578 | 367,519 | 8,192 | 393 |
| 21 | 28,657 | 59,360 | 670,213 | 12,288 | 490 |
| 22 | 46,368 | 100,199 | 1,224,803 | 20,480 | 137 |
| 23 | 75,025 | 166,937 | 2,229,041 | 24,576 | 25 |
| 24 | 121,393 | 281,789 | 4,072,983 | 32,768 | 2,062 |

The finite checks also exercised the signed-affine difference within every control seed, verified every coarse precision on each selected small cell, checked precisions 1, 10, 27, 45, 63 and 64 on native full-transform cells, and compared the exact histogram transfer against directly generated refined cells. The native work includes **4,472,832** seed evaluations in the 12 complete ANF cubes, plus the separate derivative certificates. The 64-bit total cube distributions use transfer recurrences. [All 222 solver outputs](solver.csv) · [All ANF instances](cells.csv)

Run from this directory with a C++20 compiler, Python 3 and NumPy 2.x. SAT additionally uses python-sat 1.9.dev26 with the cadical195 backend. Matplotlib is only needed to regenerate the figure. The circuit/ANF primitives are read from the adjacent Wave 9C code.

~~~sh
set -eo pipefail
python -B census.py check
python -B census.py counts | diff - counts.csv
python -B census.py blocks
python -B refinement.py check
python -B refinement.py | diff - refined.csv
python -B certificates.py gadgets
python -B certificates.py stars | diff - stars.csv
TMPDIR="$PWD" g++ -std=c++20 -O3 -Wall -Wextra -pedantic solver.cpp -o .solver
./.solver 12
./.solver | diff - solver.csv
./.solver prefix | diff - prefixes.csv
python -B cells.py anf 12
python -B cells.py anf | diff - cells.csv
python -B cells.py sat 12
python -B cells.py sat | diff - sat.csv
MPLCONFIGDIR="$PWD/.plotcache" XDG_CACHE_HOME="$PWD/.plotcache" python -B census.py plot
~~~

The remaining constructive problem on the refined family is exact target-aware reporting for two lists of individually affine middle-word contributions. The native full-rank certificate already applies to a 20-bit cell with that stronger structure. The prefix-incidence lower bound and the physical rank examples specify which information an improved reporter would have to use beyond independent prefixes or positional additive target rows.
