# Wave 14C. Periodic strides, signed carry and projected products

The magnitude-free signed-overlap threshold increases from **1.616844 to 1.7844922366**. Two extra binary linear measurements in the alternating-matrix kernel test give the improvement. For projected polygon products, **every hereditary prism restriction of minimum degree $d$ requires at least $(d/2)^{d/2}$ selected vertices**, with equality on the balanced examples. For stride reporting, precomputed cyclic cells extend the previous sub-$113/128$ solver to **all $o(n)$ joint runs**, and to a positive density of runs, including fixed periodic patterns of sufficiently long mean run length. Short alternating runs give exponential anti-concentration. The finite signed certificates below narrow width 15 and require doubled positive pairs there.

## 1. Reporting through a positive density of stride transitions

All words are modulo $2^n$. Put $A_j(x)=x\mathbin\oplus(x\gg j)$, $F=K_2 A_b K_1 A_a$, with the two shifts rounded to $30n/64,27n/64$. The multipliers are arbitrary odd units. A full-rank binary matrix specifies the fiber $M'_L x+M'_H x'=t$. Only $t$ is uniform. Write $I=K_1^{-1}$, $s=n-2a$, $p=a+q$, $\ell=n-k-2b$, $m=2^{n-k}$, $W=2(2^{n-a}-1)$. Use the cuts below, where $\ell\ge0$, $s\le q\le\min(a,n-k-b)$, $q\ge n-2b$, $p\le n-k$, and $k\le b$.

Partition $[s,q)$ into maximal intervals on which the **pair** of bits $(G_i,G_{a+i})$ is constant. Let the lengths be $L_1,\ldots,L_d$, their starts $h_i$, and $J=\prod_i(1+L_i)$. Define $\lambda>3$ by $\lambda^4=3\lambda^3+2\lambda+4$ and $\gamma=\log_2(\lambda/2)$.

**Theorem 1.** Every seed solving the observation equation can be listed, including on singular observation halves and with shared chart coordinates. An upper bound on uniform-target expected time, to polynomial factors, is
$$
 J2^{2q}+6^{d+2}J2^{n-k}+2^p(\lambda/2)^s+
 O(1)J\,38^d\,2^n\min(1,DW/m)\,2^{s+2k-q}.
$$
Here $D=O(2^{2k})$ for every first multiplier, and $D=O(D_0)$ on the joint hard denominator with $D_0=2^{15n/64-o(n)}$. Exponential space suffices. Write $k=k_0n/64+O(1)$, $q=q_0n/64+O(1)$. The following cuts give upper exponents per 64 bits.

| Joint run count or mean length | $k_0$ | $q_0$ | Exponent per 64, rounded up |
|---|---:|---:|---:|
| $d=o(n)$ | 8.159629… | 22.957776… | $55.840371+o(1)$ |
| $d\le(q-s)/286+O(1)$ | 8.238865… | 23.615839… | $56.498434+o(1)$ |
| $d\le(q-s)/300+O(1)$ | 8.235702… | 23.588087… | $56.470683+o(1)$ |
| $d\le(q-s)/512+O(1)$ | 8.207808… | 23.347477… | $56.230072+o(1)$ |
| $d\le(q-s)/1024+O(1)$ | 8.186164… | 23.166828… | $56.049423+o(1)$ |

For the hard denominator, $d=o(n)$ preserves **$55.680741+o(1)$** at the original balanced cut. Periodic pairs with mean joint run length at least 286 qualify regardless of phase at the ends. For example, both strings can consist of alternating runs of 512 zeros and 512 ones with aligned transitions. Stride bits outside the inspected segments are free. The little-oh in the exponent allows subexponential preprocessing and rounding factors.

**Physical chart and cover.** The output fiber has dimension $n$. Its subspaces fixing the opposite low $n-k$ bits have dimension at least $k$ by rank-nullity. Choose $k$ directions on either side, split off their $j$-dimensional intersection and complete to a basis. There are $2^{n-2k+j}$ blocks, $2^{k-j}$ private anchors on either side in each, and $2^j$ shared completions. A low output determines $K_2^{-1}x\bmod m$. Zeroing the missing top bits and undoing $A_b$ gives a canonical middle word $Y$. All top-bit completions in the middle prefixes form the binary space spanned by $A_b^{-1}(2^i),\,n-k\le i<n$. Its low windows are $[\ell,\ell+k)$ and its translate by $b$. The long $p$-bit quotient and the short $q$-bit quotient both lose $k$ dimensions. The short quotient deletes just the first window.

In a valid pair the difference of cleared middle words, multiplied by $I$ and translated by $-G$, belongs modulo $m$ to the sum of intervals with rays $1,I2^\ell,I2^{\ell+b}$ and radii $W,2^k,2^k$. The two applications of $A_a$ perturb the ordinary input difference by at most $W$. Use the fixed three-dimensional lattice grid of Wave 13C for these coarse incidences. Its neighboring-cell differences, including restored window digits, lie in a constant enlargement of this box. This follows by scaling the kernel lattice by the inverse radii and using a fixed-dimensional reduced basis and its reciprocal for the torus bins. A genuine box difference crosses a bounded number of bins, and rounding reciprocal coordinates back in the primal basis gives the enlarged box. The enlarged digit rays give at most $D$ arcs of length $O(W)$. The ordinary bound counts digit pairs. The hard-denominator bound uses their common rational centers with aggregate displacement $o(W)$. [Wave 13C, Theorem 1](../xsetseed_astra_w13_activeedge/REPORT.md) · [Hard denominator and smoothing](../xsetseed_astra_w12_twosided/REPORT.md)

Build the physical cover $R$ from the raw $p$-bit prefix $v=A_a(u)$ on the long side. Enumerate the two-limb bottom relation through bit $s$, including boundary carries. Its total number of bottom pairs is $O(\lambda^s)$ by the exact carry recurrence. On $[s,q)$, the two raw input bits are $v_{a+i}$ and $v_i\oplus v_{a+i}$. The two entering carries determine both successors. Multiply the prefix pair by $K_1$, quotient it and insert it into $R$. The complete cover costs $O^*(2^p(\lambda/2)^s)$, contains every true seed, and may contain spurious boundary-carry choices. [Wave 4B, §§2–4](../xsetseed_astra_w4_ylang/REPORT.md)

On each joint run record $j_i$, one plus the longer initial run of raw bits opposite their respective stride bits, clipped to $L_i$. Each short raw successor differs arithmetically from $v\bmod 2^q$ by an element of
$$
 [-2^s,2^s]+\sum_i 2^{h_i}[-2^{j_i},2^{j_i}].
$$
In each limb a carry equal to its constant stride bit gives unchanged digits. A different carry stops affecting digits after the first matching raw bit. The raw strings in the two limbs on distinct runs are independent fair strings under uniform $v$. Thus $\Pr(\mathbf j)\le 4^d 2^{-\sum j_i}$. A uniform long key has $2^k$ lifts, so its probability of bearing this profile is at most $2^k 4^d2^{-\sum j_i}$. Store each occurring profile once per long key. For canonical long/short representatives with the first window cleared, the secondary residue $I(Y_C^*-Y_B^*)$ lies in the symmetric progression $P$ with the displayed rays and radii and one additional ray $I2^\ell$ of radius $2^k$, modulo $Q=2^q$.

**Precomputed cells.** For $h=d+2$ rays, write $uP$ for the progression with all radii multiplied by the positive integer $u$. Greedily select centers whose translates of $P$ are disjoint. In a maximal packing, $2P$ around the centers covers the group. Assign every residue one such center. Store center pairs at difference in $5P$. A real hit reaches a stored pair. A reported pair differs by an element of $9P$. Each center has at most $|6P|/|P|\le6^h$ neighbors, by packing its neighbors' disjoint translates of $P$ inside its translate of $6P$. Each digit interval of $6P$ can be covered by six translates of its original interval.

Enumerating $2P,5P$ successively modulo $Q$ costs $O^*(Q^2)$ per profile. Reduce every one-dimensional interval to at most $Q$ distinct residues by cycling through its ray. Assign owners and neighbors by exhaustive passes in the same bound. For each occupied coarse cell, index the short anchors by their owner for every profile present on its long list. Query just the long anchors bearing that profile. Hash survivors against $R$ and deduplicate before expansion. These operations give the first three terms of the theorem.

**Candidate accounting.** Uniform $t$ weights every full output pair by $2^{-n}$. In this counting experiment the two middle words are independent uniform words since their separate transformations are permutations. Conditional on the entire long word and the low $q$ short bits, the true coarse difference modulo $m$ is uniform on a residue class modulo $Q$. As $W\ge Q$, the conditional coarse-hit fraction is $O(\min(1,DW/m))$. At a fixed long key bearing $\mathbf j$, restore the short window to the hit in $9P$. This increases the digit radius of the existing $I2^\ell$ ray by only a constant factor. Its number of possible short residues is at most $O(1)19^d2^{s+k+\sum j_i}$, because $18\cdot2^{j_i}+1\le19\cdot2^{j_i}$. Divide by $Q$ and charge occurrence to the $2^k$ possible long lifts. On a run of length $L$, the exact tail is $\Pr(j\ge h)=1-(1-2^{1-h})^2$ for $1\le h\le L$, since the two limbs are independent. Thus $\mathbb E\,2^j=2L-1+2^{1-L}\le2(1+L)$. Summing the occurrence-weighted box sizes and multiplying the expectations over disjoint runs supplies the factor $38^dJ$. The fourth term follows. A key wedge has at least one physical completion. Expanded completions and all candidates across blocks are charged to their respective full pairs, with at most one charge per profile per pair. Invert the left output and test the original equation on each final completion.

Finally $\log_2 J\le d\log_2(1+(q-s)/d)$ by concavity. For $d=o(n)$ all new penalties are $2^{o(n)}$; the new preprocessing exponent $2q_0$ is smaller than the input exponent. For mean length $L$ let $A=\log_2(6(1+L))/L$, $B=\log_2(38(1+L))/L$, $z=5A+B$. The unary, cover, and candidate exponents are at most $64-k_0+(q_0-4)A,\ 30+q_0+4\gamma,\ 38+5k_0-q_0+(q_0-4)B$. Equate them at $q_0=(178-24\gamma-4z)/(7-z)$, $k_0=34-q_0-4\gamma+(q_0-4)A$. The preprocessing term is smaller in all rows. Taking $A=B=0$ yields $k_0=(60-4\gamma)/7$ for $d=o(n)$.

### Alternating and rational discrepancy

**Theorem 2.** On a block of $B$ bits let $U,V$ be independent uniform raw limbs. For effective block strides $g,h$, including the incoming carries, put $\Delta=((U+g)\oplus(V+h))-(U\oplus V)\pmod{2^B}$. It is constant exactly when **both** $g,h$ are divisible by $2^{B-1}$.

Indeed $U=V$ makes $z\oplus(z+h-g)$ constant. Substitution at $z=0$ identifies the constant with $h-g$. An addition by $H$ equals XOR by $H$ on all inputs only for $H=0,2^{B-1}$, by testing its least set bit as input. Thus $h-g$ is a top-bit translation. Cancel it and set $V=0$ to obtain $(U+g)\oplus g=U$, forcing the same condition on $g$. The converse follows directly.

If one limb is nonconstant periodic of period $T$, every aligned block of $B=T+1$ bits has both bit values amongst its lower $B-1$ stride bits. Neither possible incoming carry can turn that limb stride into a top-bit translation. Consequently every prescribed difference on a segment of length $L$ has probability at most $(1-2^{-2B})^{\lfloor L/B\rfloor}$. Condition successively on past input digits. Those digits determine both incoming carries and the borrow for the arithmetic difference. The next block asks for a single residue against fresh independent limbs. The bound also holds if the target differences are shifted by previously observed lower digits.

For two alternating limbs, of either relative phase, **$123/2048$** replaces the block factor at $B=8$, by exhaustively counting the $2^{16}$ local input pairs for each phase and carry choice. Thus even a set of $H$ prescribed centers for the upper difference digits has probability at most $H(123/2048)^{\lfloor L/8\rfloor}$. Short circular arcs of prescribed low-digit width require at most two such upper-digit prefixes apiece when that width is below the inspected block. This refutes concentration in subexponentially many fixed short arcs for the alternating example, which has odd denominator three up to its sign and phase. Odd multiplication preserves point masses. This argument concerns fixed centers and differences, and leaves open indexes centered separately for each long quotient key. [Exact counts and end-to-end checks](stride.py)

The Wave 4B producer certificate has a four-cycle on states $8,12,7,23,8$ with successive two-limb digits $11,01,00,10$ in low-to-high order. Following the cycle prepends these digits to a fixed-length suffix. The vector for that suffix is bounded above and below by constant multiples of the all-nonempty-state initial vector, since every nonempty carry state extends. The Wave 4B positive recurrence therefore gives growth $\Theta(\lambda^L)$ on this periodic cycle. Its eight-bit discrepancy atom, maximized over all four phases and incoming carries, is only **$23/1024$**. Extremal growth of the set of *paired words* and concentration of their *arithmetic difference* are different statistics.

**Exact collision entropy.** For $L$ inspected positions the collision probability of the entire arithmetic discrepancy is $2^{-H_2 L+o(L)}$, with the following rates for fixed entering carries. In this paragraph $H_2$ denotes Rényi collision entropy per bit.

| Two-limb pattern | Period $P$ | Period growth root $\rho$ | $H_2=4-\log_2(\rho)/P$ |
|---|---:|---:|---:|
|Alternating, either relative phase|2|68.5807615…|$(0.95013399,\ 0.95013400)$|
|Wave 4B extremal cycle|4|4455.3049854…|$(0.96967288,\ 0.96967289)$|

Form eight states $(c,d,b)$ of left carry, right carry and subtraction borrow. With fair bits $u,v$ and stride digits $g,h$, set $l=u+g+c,\ m=v+h+d,\ z=((l\oplus m)\bmod2)-(u\oplus v)-b$. Count the transition to $(\lfloor l/2\rfloor,\lfloor m/2\rfloor,1_{z<0})$ in $T_{g,h,z\bmod2}$. For two independent samples, the equal-digit transfer is $\sum_i T_{g,h,i}\otimes T_{g,h,i}$. Let $B$ be its matrix product over one period and $e$ the common-start pair-state. After $k$ periods the exact collision probability is $e^\top B^k{\bf1}/16^{Pk}$.

For $P=2,4$ respectively, $\rho$ is the unique root in $(68,69)$ or $(4455,4456)$ of the polynomial whose coefficients in **increasing** order are
$$
 (262144,-549888,327552,-59236,4185,-118,1),
$$
$$
 (-281474976710656,459050399563776,-240767863881728,43368386330624,
 -2764999213312,77308621600,-938669009,3823171,-5267,1).
$$
For each rotation the checker verifies $B\,p(B){\bf1}=0$. Translating its argument by the left endpoint gives one negative constant and positive higher coefficients, and $p$ is positive at the right endpoint. With $v=B^{40}{\bf1}$, exact min/max ratios of $(Bv)_i/v_i$ on positive coordinates bound subsequent growth by induction; zero coordinates remain zero. All diagonal starting coordinates have $v_i>0$. On the reachable states the exponential growth of an all-terminal path count is the spectral radius: a path into a maximizing irreducible component and its positive Perron vector give the lower bound, and matrix powers give the upper bound up to a polynomial. A left Perron vector applied to the polynomial identity makes that spectral radius a root in the certified interval. Additional partial periods change the exponent by $o(1)$, since a full-word collision implies each shorter-prefix collision. Cauchy–Schwarz now shows that **any set carrying constant probability needs $2^{H_2L-o(L)}$ distinct differences**, including after any odd modular rescaling. [Integer transfers, root isolation and direct histograms](collision.py)

### Right-list-dependent bit order and mixed packing

Use the original split $k_*=(64-8\gamma)/7,\ q_*=34-k_*-4\gamma$ in bits per 64. Write $h=64-k_*$, $u=10-k_*$, $D_*=4k_*-30$, and $w=q_*-k_*-u$. The $u n/64+O(1)$ bottom short coordinates are untouched.

**Theorem 3.** On the Wave 5C full-prefix smoothing mixer, its lower exponent **$56.891965\ldots=h+\gamma u$** for materialized common nodes persists even when the order is chosen after inspecting the entire right list, target and both charts. Up to $v n/64$ other positions may be selected before the bottom positions are completed, on each path independently, whenever
$$
 v+wH_2(v/w)<D_*-u,\qquad 0\le v\le w/2 .
$$
The positive endpoint is $0.1871975\ldots$ bits per 64. The interior stride bits can be assigned arbitrarily, including densely, subject to the two free-gap forcing bits of the original extension construction. This statement uses the full-prefix smoothing family. The joint hard denominator has a different smoothing estimate.

For each long word and extendible bottom tag, fix one complete short key in its cover. There are $\Theta(2^{(h+\gamma u)n/64})$ such marks on an extremal bottom stride. For any subset of $t\le vn/64$ other queried positions, fix their values to those of the chosen complete key. Full-prefix smoothing supplies at least a constant times $2^{n-k-\ell-t}2^{3k-a}$ eligible right words. A uniform surjective right block map and uniform target give a block hit count of mean $\Omega(2^{4k-a-\ell-t})$ and variance at most its mean. Indeed distinct words collide in its kernel with probability at most $2^{-(n-2k)}$. The number of possible subsets is at most $2^{(wH_2(v/w)+o(1))n/64}$. Union-bound the miss probabilities for this one marked key. Under the stated inequality all its possible stopping patterns survive with probability $1-o(1)$. A repeated long key in the same block costs another $O(2^{2k-p})=o(1)$ fraction of marks. Every surviving mark reaches a distinct node when the last bottom bit is read, for every allowed tree on the realized lists. Expectation and averaging fix charts with the claimed lower exponent. This proof makes no independence assumption on the chosen tree. Orders fixed independently of the right list retain the larger $1.59629\ldots$ allowance of Wave 13C. [Physical marks and smoothing](../xsetseed_astra_w5_sparse/REPORT.md) · [Block-map sampling](../xsetseed_astra_w12_twosided/REPORT.md)

**Complete postponement, finite optimum.** For nonempty lists $U,V$, let $C(J)=|\pi_J(U)\cap\pi_J(V)|$. A fixed permutation costs the sum of $C(J)$ along its chain of exposed masks, including root and leaves. Subset dynamic programming minimizes this sum. For path-adaptive order let $H(J,x)=0$ on an empty side and otherwise set
$$
 H(J,x)=1+\min_{i\ {\rm eligible}}\big[H(J+i,x0_i)+H(J+i,x1_i)\big].
$$
A nonempty leaf costs one. Conditioning on the first choice proves optimality by induction. For complete postponement only nonbottom positions are eligible while any remain. The algorithm can inspect both lists for free. All entries below use the exact all-seed quotient relation and the published physical block/grid construction. Mixed packing charges whole lists, with capacity on an edge equal to the smaller of its two opposite list lengths. Its LP witness and the dual triangle cover agree exactly after integer rescaling.

| Width, stride | Bottom first | Best fixed | Best adaptive | Bottom last fixed | Bottom last adaptive | Triangles | Mixed LP |
|---|---:|---:|---:|---:|---:|---:|---:|
|10, alternating 341|2,095|1,884|1,884|1,927|1,927|731|810|
|10, 21|2,028|1,814|1,814|1,857|1,857|664|757|
|14, alternating 5,461|40,147|29,232|29,145|33,283|33,243|3,482|3,997|
|14, 15,381|38,714|26,810|26,766|30,724|30,705|3,050|3,559|
|15, alternating 21,845|74,697|64,457|62,296|73,965|72,550|14,078|23,462|
|15, 31,765|63,812|55,549|53,921|68,228|67,007|11,573|**41,475/2**|
|16, alternating 21,845|154,602|125,533|120,421|125,533|120,421|25,120|38,484|
|16, 31,765|126,138|100,058|96,518|100,058|96,518|17,377|29,016|

The width-16 cut has zero untouched bottom positions. The two width-15 instances have the same hard-line inverse and dense second multiplier. Complete postponement improves the first instance's adaptive charge over bottom-first and increases it on the second. The half-integral optimum gives a physical example where the mixed packing genuinely needs fractional weights. For every interior stride, the joint hard-denominator **random-block-map** experiment already has target/map-mean mixed packing at most $2^{(55.680741+o(1))n/64}$, by charging one whole right list per compatible witness in Wave 12C, Theorem 2b. Neither that quantifier nor the finite optima determine the worst fixed chart's dense-stride exponent. [Independent order and LP checks](dispatch.py)

## 2. Two extra measurements in the alternating carry gadget

In one opposite-parity component of width $r$, the two endpoints are binary strings of length $r-1$. In the physical convention a match on any pair of consecutive bits rejects. Complementing one endpoint gives the XOR mask $S=\{x:x\mathbin{\&}(x\gg1)=0\}$. Real named vectors have local load $s_L$ if each has at most $s_L$ nonzero entries. Overlap $j$ bounds the number of shared names on every pair. Here the realized dot vanishes exactly on rejected pairs and its nonzero values can have either sign.

Put $O=\prod_{i\ge0}(1-2^{-1}4^{-i})$, $E_k=\prod_{i=1}^k(1-4^{-i})$, and $T(y)=\prod_{i\ge0}(1-y4^{-i})^{-1}$. Define $x_*\in(1,2)$ by
$$
                  \tfrac34(3-x_*)O^2T(x_*/2)=1,\qquad
                  c_*=\frac1{\log_2 x_*}.
$$
**Theorem 4.** $1.7844922<c_*<1.7844923$. For every fixed $1<c<c_*$ and integer $j\ge2$,
$$
       \log_2 s_L\ \ge\ \Omega_c\!\left(\frac{r}{j\,2^{j/c}}\right)-O_c(\log(2r)).
$$
In particular every $\alpha<c_*$ gives stretched-exponential load for $j\le\alpha\log_2 r$. The physical width of the single compressed gadget is $O_c(2^{j/c})$.

**Embedding.** Choose even $t$ and let each endpoint consist of an alternating binary $t\times t$ matrix $B$ (zero diagonal) and two arbitrary row measurements $A\in\mathbb F_2^{2\times t}$. The XOR mask on differences is
$$
 f(B,A)=1_{\ker B\cap\ker A=0}.
$$
Test $v\ne0$ by comparing the two endpoint letters $(Bv,Av)$, which lie in an alphabet of size $2^{t+1}$, since $v^\top Bv=0$. For each possible symbol, write two-bit word 0 on equality with that symbol and otherwise word 1 on the left and word 2 on the right. Insert an opposite separator bit before each test. Both words match exactly when the two letters equal the same symbol. This costs $3(2^t-1)2^{t+1}$ physical bits, up to the parity boundary, and works after linear restriction and translation of the logical endpoint labels.

**Exact spectrum.** Use the normalized Walsh transform. A frequency is $(T_0,W)$, where $T_0\in\bigwedge^2 V$ is a bivector, $V=\mathbb F_2^t$, and the two rows of measurement frequency $W$ span $D\subset V$ of dimension $d\in\{0,1,2\}$. Let the projection of $T_0$ to $\bigwedge^2(V/D)$ have rank $2k$, and put $h_d=d(2t-d-1)/2$. Write $H_{m,k}(a)$ for the normalized Fourier coefficient of the indicator of nullity $a$ of an $m$-dimensional alternating form at rank-$2k$ bivector. Then the common coefficient in class $(d,k)$ is
$$
 \begin{array}{c|c}
 d& a_{d,k}\\\hline
 0&H_{t,k}(0)+3H_{t,k}(2)/8\\
 1&-2^{-h_1}H_{t-1,k}(1)/8\\
 2& 2^{-h_2}H_{t-2,k}(0)/8 .
 \end{array}                                                    \tag{1}
$$
Given $B$, injectivity requires its radical to have dimension zero or two. In dimension two the restriction of $A$ to it must be one of the six invertible binary $2\times2$ matrices. Their normalized indicator coefficients at ranks $0,1,2$ are $3/8,-1/8,1/8$, obtained by summing six signs. Averaging over the free measurement coordinates kills the character unless $D\subseteq\ker B$. This event costs $2^{-h_d}$ and leaves a uniform alternating form on $V/D$. The zero-dimensional radical case contributes just to $d=0$. This proves (1).

Write ${n\brack e}_2=\prod_{i=0}^{e-1}(2^n-2^i)/(2^e-2^i)$. The class population is
$$
 {2\brack d}_2\prod_{i=0}^{d-1}(2^t-2^i)\,2^{h_d}\,
 {t-d\brack 2k}_2\,2^{\binom{2k}2}\prod_{i=1}^k(1-2^{1-2i}).
                                                               \tag{2}
$$
Choose the image of the two-row matrix as a map into $\mathbb F_2^2$ and a surjection onto it. Each quotient bivector has $2^{h_d}$ lifts. Choose its support and a nonsingular alternating bivector there. Elimination of a nonzero first row splits off a nonsingular plane, giving the last nonsingularity product by induction.

For $k>0$ the required nullity coefficients satisfy
$$
 H_{m,k}(a)=2^{1-m}\big(H_{m-1,k-1}(a-1)-H_{m-2,k-1}(a)\big).
$$
Write a rank-$2k$ bivector in paired basis vectors. A zero first row of the random form contributes the first term. A nonzero row functional splits off a nonsingular plane. Averaging the remaining extensions vanishes unless the functional kills the $2k-2$ vectors in the remaining pairs. Among the eligible nonzero functionals the sum of the sign on the first pair is $-1$. The remaining form on dimension $m-2$ is uniform. For $k=0$ the same split has positive weights $2^{1-m}$ and $1-2^{1-m}$ with nullities $a-1,a$. The empty form starts at nullity zero.

**Limit.** For fixed $k,a$ and parity $p=m\bmod2$, normalize $H_{m,k}(a)$ by multiplying by $2^{mk-k^2}$. The limits $U_{k,p}(a)$ exist by the recurrence. At $k=0$,
$$
 U_{0,p}(a)=\frac{O\,2^{-\binom a2}}{\prod_{h=1}^{a}(1-2^{-h})}
 \quad(a\equiv p\bmod2),
$$
and it vanishes at other parities. Count a prescribed radical via ${m\brack a}_2$ times the number of nonsingular forms on its quotient, and divide by the number of all forms. The recurrence on the limits is $U_{k,p}(a)=2^{1-k}U_{k-1,1-p}(a-1)-U_{k-1,p}(a)$. Expansion uses the elementary symmetric functions of $1,1/2,\ldots,2^{1-k}$. The first two are $2(1-2^{-k})$ and $(4/3)(1-2^{-k})(1-2^{1-k})$. Consequently, after factoring out $2^{-h_d}2^{-(t-d)k+k^2}$ in (1), its limiting coefficient divided by $(-1)^kO$ is respectively
$$
                 \tfrac12+4^{-k},\qquad -2^{-k}/4,\qquad 1/8.
$$

Put $\beta=(j-1)/(2j)$, $\tau=1/(1-\beta)=2j/(j+1)$, and choose $t=j/(2c)+O(1)$ even. For fixed $d,k$, $ |a_{d,k}|^{-2/(j+1)}\to x^{d+k}$ with $x=2^{1/c}$. The population of the rank-$2k$ quotient times the square of its normalization $2^{-(t-d)k+k^2}$ tends to $2^{-k}/E_k$ by (2). The measurement count and the lift factor, multiplied by $2^{-2h_d}$, tend to $1,6,8$ at $d=0,1,2$. Therefore the sum of the classwise limits of $(\mathrm{population})|a_{d,k}|^\tau$ is
$$
 O^2\sum_{k\ge0}\frac{(x/2)^k}{E_k}
 \left[(1/2+4^{-k})^2+\tfrac{3x}{8}4^{-k}+\tfrac{x^2}8\right]
 =\tfrac34(3-x)O^2T(x/2).                                  \tag{3}
$$
Indeed $\sum y^k/E_k=T(y)$ follows by multiplying the series by $1-y$ to get the same series at $y/4$. Applying this identity twice gives the simplification. The positive-coefficient form of (3) increases strictly on $[1,2)$, starts at $3O/2<1$, and diverges at 2. This proves uniqueness. When $c<c_*$, a finite truncation already exceeds one by a fixed margin, so termwise convergence suffices. The checker brackets the product by cutting after 32 factors and bounding the tail by one minus the sum of the discarded terms. Rational bisection and the positive series for $2\operatorname{arctanh}((z-1)/(z+1))=\log z$ certify the stated interval.

**Compression and sparse-dot comparison.** For a real matrix $X$, $\gamma_2(X)$ is the infimum of the product of largest row norms in a factorization $X=UV^\top$. An XOR matrix has norm $\sum|\widehat f|$, by splitting the Walsh diagonal factorization and the reverse normalized-nuclear-norm inequality. Tensor a constant number $m_0=m_0(c)$ of the finite-rank truncations conceptually, using the full physical masks. A type class selected from these ranks has population $K$ and common coefficient $a$. The sum of $K|a|^\tau$ over types grows exponentially in $m_0$, while the number of types is polynomial in $m_0$. Thus some class has $K^{1-\beta}|a|>8$. Hash frequencies linearly into $P=2^{\lceil\log_2 K\rceil}$ buckets. The sum of squared class occupancies has mean at most $2K$, so some hash occupies at least $K/2$ buckets. Restrict endpoint variables by its transpose and translate one endpoint by a uniform ambient shift. In each occupied bucket use the signed shift phase of one selected frequency as dual multiplier. All other frequencies in that bucket average to zero by orthogonality. Some restriction therefore has norm $g\ge K|a|/2>2P^\beta$. This gadget has width $O_c(2^{j/c})$. For any finite exceptional small $j$, increase $t$ at fixed $j$; already the $d=0,k=1$ class grows as $K^{1-\beta}|a|=\Theta(2^{t/j})$.

For completeness, the bound for a sparse dot on $L$ logical endpoints per side is $2(j+1)(2s_L)^j(1+C\log(2L))^{j/2}L^\beta$ on the norm of its nonzero indicator. For $i\le j$ fixed coordinates, the zero rows of a nonzero column on $v$ sampled rows are determined by at most $i-1$ independent rows in its kernel. Allowing the zero column gives at most $1+(v+1)^{i-1}$ traces. Sample $v=\lceil4\log(2L)/\delta\rceil$ rows to distinguish all column pairs at Hamming distance above $\delta L$ with positive probability. Replacing a column by its trace representative costs at most the square root of the number of traces in norm. The residual costs at most $\sqrt{\delta L}$ by column sparsity. Choose $\delta=L^{-1/j}$. With varying names apply Boolean inclusion-exclusion on the actual common set: its contribution indexed by a subset of size $i$ is a signed sum of at most $2^i$ such fixed-coordinate indicators, extended by zero outside the endpoints carrying that subset. Each endpoint carries at most $\binom{s_L}{i}$ subsets. Concatenating balanced factorizations proves the displayed bound. This also handles duplicate logical labels. [Earlier sparse-dot proof](../xsetseed_astra_w12_twosided/REPORT.md)

Concatenate $l=\lfloor r/O_c(2^{j/c})\rfloor$ gadgets with separators. Their XOR norms multiply; the endpoints number $L=P^l$ on each side, and $\log(2L)=O_c(r+1)$ since the logarithm of a component's frequency count is $O_c(t^2)$. Comparing $2^l L^\beta$ with the preceding upper bound gives Theorem 4. Equations (1) and (2) are checked at every frequency in dimensions 2 and 4, including rank-deficient measurements. [Integer transforms and rational threshold](overlap.py)

## 3. Finite four-sparse carry

Here the numerical dot is nonnegative and positive exactly on the true entries. Its real factors can have either sign. Let $N=2^{r-1}$, $S=\{z:z\mathbin{\&}(z\gg1)=0\}$, and $D=|S|=F_{r+1}$. Work in one opposite-parity component, and choose a realization minimizing the total number of nonzero factor entries. Deleting an invisible nonempty subcombination of any one endpoint's entries would contradict minimality. A leak is a zero with exactly three nonzero shared products.

**Theorem 5.** At widths 9–13 a row has at most **126** leaks, at width 14 at most **130**, and at width 15 at most **135**. Width 14 requires more than **9** leaks per row on average. Width 15 requires more than **92** and, even allowing 135, requires doubled-positive-pair zeros $(t,t,-2t)$, $t>0$, as quantified below. The same bounds hold after transposition.

**A local trace bound.** Suppose a group of distinct columns has a query hitting all but at most $b$ of them, and every query hitting five or more misses at most $b$. The two cases needed here are $b=3,9$. The group has at most **19** or **47** columns, respectively.

Translate the first query to zero, and call its hit set $H$, so $H\subset S$. In a two-bit window of $H$ the three possible symbols are $00,01,10$. To reject all columns of off-diagonal symbol $t$, set the query there to the bitwise complement of $t$. The symbol $00$ has one local discrepancy bit equal to one and needs at most one exterior guard, on that side. The other off-diagonal symbol has local discrepancy $00$. Every nontarget column therefore survives at least one of the two choices of that guard: choose it to make its discrepancy zero, leaving the rest of the query zero. At an end no exterior guard on that side is needed. If at least nine columns are outside this symbol class, one query preserves five, so the class has size at most $b$. Thus each off-diagonal class has size at most $b$ or at least $|H|-8$.

If $b=3, |H|\ge17$, or $b=9, |H|\ge39$, some symbol occurs at least nine times. Indeed if neither off-diagonal class exceeds $b$, the $00$ class suffices; otherwise the large class suffices. Fix such a dominant symbol at every disjoint two-bit window, omitting the final bit if necessary. For each rival symbol forbid it by a patch. When it differs in one bit from the dominant symbol, there is a single side needing a guard to protect at least five dominant columns. When it differs in both bits, no guard is needed. The at most two rivals can be assigned **different guard sides**: with dominant $00$ their sides are opposite, and with off-diagonal dominant at most one rival needs a guard. Every patch rejects at most $b$ members of $H$.

Color the disjoint windows alternately and group patches by color and assigned guard side. Within each of the four groups their modified bits are separated by at least one unmodified bit. Consequently any subset of its patches rejects exactly the union of its individual rejection sets on $H$, since a violated adjacent pair can see only one patch. If that union first exceeds $b$, it has size at most $2b$. At least five members still survive in the cases under consideration, a contradiction. All four unions remove at most $4b$ words and at most two words agree with every dominant symbol. For $b=3$ this contradicts $|H|\ge17$, and for $b=9$ it contradicts $|H|\ge39$. Adding the at most $b$ initial misses proves the bounds.

**Low-dimensional groups.** Fix a row's at most four base names. Its three-term zero columns project into its orthogonal space of dimension at most three, with at most one extra name each. Give a missing extra a private zero dummy. We use the numerical-column fact that dimensions $1,2,3,4$ contain at most $1,2,4,16$ columns, respectively, at these widths. Here is the supporting argument. Normalize the nonnegative columns by coordinate sum. Their distinct equally large supports make each a vertex in the hull of any chosen group. A proper two-bit symbol class is an exposed face: use queries matching that symbol and opposite a given outsider elsewhere, and sum such queries over outsiders. In dimension three the normalized hull is a polygon. If it has at least five vertices, each symbol of a varying window occurs at most twice, and when twice at adjacent vertices. A fixed bit next to a varying bit permits at most four vertices, so all bits vary. Diagonal endpoints $y,z$ differ in every window. For any third vertex $v$, the starts where $v$ differs from $y$ or from $z$ cover all starts, and each set is nonempty. Some two starts from opposite sets are separated by at least three: otherwise the extreme starts are in the same set and no opposite start can lie within two of both. Match $y,z$ at those starts and oppose $v$ elsewhere. This query kills the two diagonal endpoints and accepts $v$, contradicting a crossing pair of diagonals by positivity of their convex combinations. Dimension four follows by partitioning at a varying window into at most four proper faces. [Column geometry and minimality](../xsetseed_astra_w13_activeedge/REPORT.md)

For an $h$-dimensional projected group with distinct extras, any nonempty base prediction uses a base name, so at most three extra names can edit it. An empty base prediction gives at most four hits. On a line all nonempty predictions are everywhere nonzero, and minimality supplies a visible query. The $b=3$ lemma bounds a line by 19.

A projected plane with distinct extras contains at most **63** columns. If the actual query functionals span only one restriction direction, visibility reduces to $b=3$. If each nonempty prediction vanishes on at most six columns, apply $b=9$ to get 47. In the remaining case choose a nonzero actual functional $f$ vanishing on at least seven columns and an independent functional $g$. The sign of $g$ can be chosen so that at least four of the columns with $f=0$ have $g>0$. Remove the at most three columns with $f<0$; each needed its own extra to correct a negative prediction. Set aside **all** $f=0$ columns as one line of at most 19. On $f>0$ order points by $g/f$, each ratio having at most 19 columns. Temporarily retain the four or more $f=0,g>0$ columns as points at positive infinity (equivalently normalize by $f+\varepsilon g$ for sufficiently small $\varepsilon>0$). At the lower end discard all finite points with at most three columns strictly below them, at most $3+19=22$. At each remaining finite point, a nonzero functional vanishing there has at least four negative predictions on one side: for the upper side use the points at infinity, and for the lower side use the discarded or preceding points. Such a query cannot occur. Every nonempty prediction on the remaining finite points is everywhere nonzero there. Visibility and $b=3$ bound the remainder by 19. The total is at most $3+19+22+19=63$.

**Repeated extras and a whole three-space.** In a selected group of $z$ columns let $z_0$ be the first excluded size in a proper subspace, and $b'=z-z_0+1$. For any nonempty prediction at least $b'$ columns are predicted nonzero. For $h=1,2,3$ a nonempty prediction loses at most $e_h=3,6,12$ predicted hits even with repeated extras. At each of at most three extra names its erased numerical columns belong to the image of the kernel of the nontrivial query on the projected $h$-space plus that extra axis. This has dimension at most $h$, giving the bounds $1,2,4$ per name.

If a repeated-extra pair has column difference $d\ne0$, translate its labels to $0,d$. All queries in $D_d=S\triangle(S\oplus d)$ distinguish this pair and therefore must have nonempty base prediction. For any nonnegative integer weight $u$ supported on $D_d$, the top $z$ entries of $u*1_S$ must sum to at least $(b'-e_h)\sum u$, with XOR convolution. Indeed the selected columns must account for those hits. The checker refutes this inequality for every nonzero shift, screening first by twice the top-$z$ sum of $c=1_S*1_S$ at uniform weights, since $1_{D_d}\le1_S+1_{S\oplus d}$. For larger groups select a subset of the excluded size retaining the duplicate. Thus the line and plane caps hold for repeated extras too.

For distinct extras write $k_w=|Y\cap(w\oplus S)|$. Each query hits at most four or at least $b'-3$, giving
$$
 \sum_w k_w^2\ge(b'+1)zD-4(b'-3)N .
$$
On the other hand $\alpha(v)=|Y\cap(Y\oplus v)|/z$ is in $[0,1]$, sums to $z$, and has nonnegative Walsh transform. For any nonnegative integer $u$, with unnormalized transform $H$,
$$
 128\sum_w k_w^2=128z\langle\alpha,c\rangle
       \le z\,\mathrm{TopSum}_z(128c+Hu).
$$
The following strict integer comparisons complete the induction. The first excluded sizes are 20 on a line, 64 on a plane, and the tabulated $z$ in the full space.

| Width | $z$ | Upper numerator | Lower comparator |
|---|---:|---:|---:|
|9|127|31,362,777|50,119,808|
|10|127|52,413,027|78,050,176|
|11|127|86,370,414|120,174,592|
|12|127|143,882,999|182,233,984|
|13|127|231,658,287|270,427,008|
|14|131|426,262,865|433,135,360|
|15|136|677,118,704|684,242,944|

**Walsh lower bound.** For each absolute product magnitude $v$ let $d_v$ count positive minus negative terms. Put $K=\sum_v d_v(d_v+1)/2$. It is a nonnegative integer, at least one on true positives. Expanding shows one unit tag for each positive product and one signed tag for each equal-magnitude pair. The latter compares the ratio of two absolute left coefficients with the reciprocal right ratio. Each endpoint writes at most $4+\binom42=10$ unit tags, giving $\gamma_2(K)\le10$.

With three or fewer shared terms a positive entry has $K\le4$ unless three positive terms are all equal. For a fixed triple of names these exceptional columns project onto one line with at most one extra. The line proof above applies to any such projected group, requiring only visibility, so there are at most $4\cdot19$ exceptions per row. Four-shared columns number at most 16. Their $K$ is at most seven except when all four positive terms are equal, which selects at most one numerical column on a line with no extra. Thus relative to the true-entry floor one, the maximum surpluses can be charged as three everywhere, two on $4\cdot19+16$ places, one on 16, and three on one. A paired zero has $K=0$; a three-term zero has $K\le2$ except for $(t,t,-2t)$, where $K=3$. At most four four-shared zeros occur in the row hyperplane; their $K\le6$.

Take an integer Walsh multiplier $|z_\xi|\le L$, $h=Hz$. The matrix $h(x\oplus y)/(NL)$ has operator norm at most one. Let $T_U(v)$ sum the top $v$ negative parts of $h$ in $U$, interpolated between integers, and set $T_+=T_S,\ T_-=T_{S^c}$. If the mean numbers of all three-term leaks and of doubled-positive leaks are bounded by $m,m_2$, the lower numerator for its pairing is
$$
 \sum_S h-3T_+(D)-2T_+(92)-T_+(16)-3T_+(1)
 -2T_-(m+4)-T_-(m_2+4)-3T_-(4).
$$
Sorting per row and concavity in the count justify mean caps on the last terms. The upper comparator is $10NL$ by the normalized nuclear-norm inequality. Numeric search proposes the multipliers; rounding precedes every comparison in the checker. [Integer group and Walsh certificates](finite.py)

| Width | $m$ | $m_2$ | Integer lower numerator | $10NL$, $L=65536$ |
|---|---:|---:|---:|---:|
|14|9|9|5,372,514,616|5,368,709,120|
|15|92|92|10,740,829,517|10,737,418,240|
|15|135|6|10,743,783,346|10,737,418,240|

Thus width 15 needs **more than six** doubled-positive-pair zeros per row in the mean. These numerical bounds leave a genuine feasibility interval.

### The first open width already requires cancellation

**Theorem 6.** For the exact carry support the fractional local rectangle-cover number is **$15/4$** at width 8 and **$75/16$** at width 9. In particular four features with nonnegative factors cannot realize width 9 or any higher width. Even for arbitrary signed factors and nonnegative output, a width-9 four-feature realization has at least **$11N/201$** distinct zero pairs with a canceling positive product on each component.

A fractional local cover gives true rectangles nonnegative weights, covers each true pair with weight at least one, and pays the largest sum of incident rectangle weights at an endpoint. For the lower bound choose nonnegative $w_z$ on $S$, with $\sigma=\sum_S w_z$, and certify on every true rectangle
$$
                 2\sum_{x\in X,y\in Y}w_{x\oplus y}\le |X|+|Y|.
$$
Summing over a cover charges each endpoint at most its load and lower bounds the total by $2N\sigma$.

Translate a nonempty rectangle to contain left word 0. Its right side then lies in $S$. Intersect the row neighborhoods successively with $S$, retaining the distinct intersections. For each nonempty closed right side take every compatible left word. These maximal rectangles contain every true rectangle, and translations and transposition preserve the inequality. The program finds 322 anchored nonempty closures at width 8 and 738 at width 9, collapsing to 94 and 186 orbits.

Checking only whole maximal rectangles would miss potential denser subrectangles. For each maximal $X\times Y$, scale $w$ to integers with denominator $l$, put $q_{xy}=2lw_{x\oplus y}$, and build a network. Give arcs from the source to $x$ capacity $\sum_yq_{xy}$, from $x$ to $y$ capacity $q_{xy}$, and from every $x,y$ to the sink capacity $l$. A cut selecting $X',Y'$ on its source side has capacity
$$
              \sum q_{xy}-\sum_{X'\times Y'}q_{xy}+l(|X'|+|Y'|).
$$
The exact integer max-flow equals $\sum q_{xy}$ on every orbit for the claimed witnesses. For the matching upper bounds the LP dual gives rational prices on rectangles. For price $p_R$ take every diagonal translate of $R$ and its transpose with that weight. A difference $z$ receives $2p_R|\{(x,y)\in R:x\oplus y=z\}|$, and each endpoint pays $p_R(|X|+|Y|)$. The code checks all covering inequalities and exact equality of these prices' cost with $\sigma$.

Nonnegative factors give true rectangles directly. With signed factors, split each name into two rectangles according to the common endpoint sign. Every positive entry is covered, local load remains four, and a false membership contains a positive term canceled in the dot. In any such rectangle with $z$ false pairs, delete all rows containing a false pair. Each deleted row loses at most $2\sigma$ of numerator and releases one unit of the right-hand side. Hence the inequality holds on this possibly false rectangle after adding $(2\sigma-1)z$ to its right-hand side, counting only true entries on the left. Summing forces at least $(2\sigma-8)N/(2\sigma-1)=11N/67$ false memberships with multiplicity. A zero has at most three positive terms, giving the claimed distinct count. Higher widths contain width 9 by fixing higher XOR differences at zero. [Exact local LP and integer flow certificates](rectangles.py)

For the narrower construction using a nonnegative sum of XOR-affine-subspace comparisons, width 9 needs exactly **seven** comparisons, and width 8 needs five. On each adjacent bit pair a contained affine subspace projects to an affine subset omitting $11$, so it excludes at least one other pair value. Conversely, forbidding $11$ and one other value gives a two-point affine line. Intersect a choice of these lines across the path; the resulting spaces include every inclusion-maximal contained affine subspace. Width 9 has 105 maximal choices on its 55 accepted differences. Exact set cover branches on a remaining difference and all spaces containing it, exhausting 10,303 memoized states. [Finite affine covers](affine_faces.py)

## 4. An exact hereditary ceiling for projected products

**Theorem 7.** Let $V$ be any subset of product vertices of an even polygon product projected to a convex four-polytope, with vertices, edges and factor polygons strictly preserved. Choose any subset of its prism facets. If the chosen incidence graph has minimum degree $d\ge2$, then
$$
                       |V|\ \ge\ (d/2)^{d/2}.
$$
The bound allows unequal factor sizes and an arbitrarily large ambient product. It applies to any vertex–facet restriction of minimum degree $d>8$ in this class. Consequently, with at most $N\ge2$ selected vertices, its hereditary degeneracy is at most $\max(8,2\log N/W_0(\log N))$, where $W_0(z)e^{W_0(z)}=z$. Balanced products attain equality in the displayed bound for unbounded even numbers of factors. In particular their leading constant $2$ in $\log N/\log\log N$ is sharp even under selection from larger products.

**Proof.** A prism with polygon direction $i$ comprises two complete $i$-fibers. Each $i$-fiber belongs to at most two such prisms, since its preserved polygon is a two-face of a convex four-polytope. For $v\in V$ let $b_i(v)$ count chosen vertices in its $i$-fiber. A chosen prism meets the two fibers in $a,b$ chosen vertices. Its contribution to the sum of $\log b_i(v)$ over incidences is
$$
               a\log a+b\log b\ \ge\ (a+b)\log((a+b)/2),
$$
with $0\log0=0$. If $e$ is the number of incidences, summing gives at least $e\log(d/2)$. On the other hand it gives at most $2\sum_{v\in V}\sum_i\log b_i(v)$. For uniform $X\in V$, the latter divided by $2|V|$ is $\sum_i H(X_i\mid X_{-i})$, which is at most $\sum_i H(X_i\mid X_{<i})=\log |V|$, by conditioning and the entropy chain rule. Combine with $e\ge d|V|$.

A facet is the image of a face exposed by its pulled-back supporting functional. A preimage of dimension at least four would contain a 4-dimensional product face whose graph is simple, four-regular and bipartite. It has $2v$ edges and cannot be planar. Strict edge and vertex preservation would put this graph inside the graph of a three-dimensional facet. Hence the preimage is a three-face, and the projection is injective on its affine hull. The only types are cubes and polygonal prisms. A selected cube has degree at most eight. This proves the hereditary assertion including all facets. With $m$ copies of an even $m$-gon the prism restriction has degree $2m$ on both sides and $m^m$ vertices; each factor polygon is incident to two prisms. Equality follows. The known four-polytope degree–norm comparison then makes $\Theta(\sqrt{\log N/\log\log N})$ the sharp order of the largest hereditary $\gamma_2$ within this projected-product class. [Ziegler, Theorem 1.1](https://arxiv.org/abs/math/0407042) · [Prism counts](../xsetseed_astra_w13_activeedge/REPORT.md) · [Incidence degree–norm theorem](../xsetseed_astra_w12_twosided/REPORT.md)

**Rational supporting inequalities.** The verification includes a four-quadrilateral equality case and a mixed quadrilateral–hexagon–octagon product. It uses the rational block inequalities of the previous wave with $\epsilon=10^{-4}$, $M=10^{18}$, evaluating each block's normals at its own polygon size. Explicitly write $X_k\in\mathbb R^2$ for block $k$ starting at zero and put $X_{-1}=X_{-2}=0$. For row $i=0,\ldots,m_k-1$ set $t=m_k-2-2i$, $h=1$ on even rows and $h=\epsilon$ on odd rows. Its inequality is
$$
 v_iX_k+w_iX_{k-1}+u_iX_{k-2}\le M^kh,\qquad
 v_i=h(1-\epsilon t^2,\epsilon t),
$$
with $v_{m_k-1}=(-\epsilon,0)$ overriding the last normal. The even rows use $(w_i,u_i)=((0,1),(-31/4,1/2))$ and the odd rows use $((-3,-2/3),(9,-2/3))$. At every preceding vertex the checker solves each adjacent tight pair and checks all remaining slacks strictly positive. Each moving adjacent-pair vertex is affine in the preceding point, so the same feasibility and strict slacks hold over the entire preceding hull. At a fixed base the cyclic normals enclose precisely the indicated polygon, and a lift over a nonvertex remains a convex combination by affinity. Induction gives the complete product vertices.

For a candidate prism take its $2r-3$ active rows, restricting their normals to the first $2r-4$ eliminated coordinates. Signed maximal minors all of the same strict sign give a positive linear combination eliminating these coordinates. The resulting integer inequality is evaluated at every projected vertex. The code requires its equality set to be exactly the two specified fibers and its homogeneous rank to be four. Its face has the affine image of the corresponding product three-face, injectively since its projected dimension is three. Each polygon direction occurs twice at every vertex. This verifies 256 distinct supporting facets on 256 vertices (65,536 slacks) in the equality case and 104 on 192 vertices (19,968 slacks) in the mixed case. The minimum degrees of the two complete prism restrictions are eight and six, respectively. [Exact supporting inequalities and entropy checks](products.py)

## Reproduction and frontier

Run from this directory with Python 3 and NumPy. The two LP programs also use SciPy. Imports of previous wave modules are read-only. Use the bytecode flag to keep those directories untouched.

~~~sh
export OPENBLAS_NUM_THREADS=1
python -B stride.py
python -B collision.py
python -B dispatch.py
python -B overlap.py
python -B finite.py
python -B rectangles.py
python -B affine_faces.py
python -B products.py
~~~

The cyclic-cell checks cover **349,440** residue pairs. Nine complete affine-fiber comparisons check **258,048** forward seeds, **57,187** triangles, **43,186** active requests and **18** solutions. The block-atom classification covers **1,344** stride/carry cases at widths 2–4, in addition to the alternating and extremal periodic counts. Eight physical mixed LPs on **76,075** triangles include a nonintegral optimum and eight optimal bit-order comparisons. The alternating-plus-measurements checker verifies **16,416** individual Fourier coefficients and their multiplicities, all **1,024** physical endpoint pairs at dimension two, and a finite spectral sum above **1.01566** at $t=128,j=432$. The seven finite carry widths have **3,889** nontrivial repeated-extra shift tests and three exact Walsh contradictions. The geometric examples check **85,504** projected slacks and **202** full or restricted graphs.

The universal all-multiplier, all-stride, all-matrix uniform-target solver remains $O^*(2^{113n/128})$. The new periodic solver covers positive transition densities under the stated run budget. A solver below that bound for the alternating or $\lambda$-periodic interiors, the unrestricted worst-chart dense-stride packing exponent and the complete-postponement asymptotic are open. Exact **signed** four-sparse nonnegative-output feasibility at widths 9–15 and superlogarithmic overlap remain open. The projected-product entropy bound settles that construction's ceiling; the larger class of all convex four-polytopes still has a gap between hereditary degeneracy of order $\log N/\log\log N$ and the general $O(N^{1/3})$ upper bound.
