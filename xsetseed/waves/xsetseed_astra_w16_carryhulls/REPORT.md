# Wave 16B · Output differences and carry transcripts

A prescribed output difference costs **$O^*(2^{(n-\nu_2(D))/3})$** in uniform-target mean time. On the Wave 14B saddle, batching the low residues gives **$H^{0.498426}$** for every odd final multiplier and **$H^{0.334121}$** for a half-word final multiplier. The dense-multiplier bound stays below $H^{0.555}$ with more than $8.63n/64$ free upper bits of $K_1$ on both positive- and negative-sign constructions. An exponential family of strides realizes the same bounds on entire physical carry cubes.

On the whole seed domain, two low stride digits of height $6n/64$ suffice for **$O^*(2^{56.25n/64})$**, with arbitrary remaining stride bits, both multipliers arbitrary and every full-rank observation. This includes odd strides with dense transitions and all half-word final multipliers. For one Wave 4C coarse middle-offset class at its original asymptotic plateau precision, the exponent drops from $0.82756912n$ to **$46.25n/64=0.72265625n$**.

At native width the degree-four and affine transcript promises permit **every assignment of syndrome values to all $2^{20}$ vertices**, independently on each of the two production-width cubes. Cold exact discovery from value queries requires all $2^{20}$ evaluations on every absent target. A separate arithmetic construction gives exact exponential ordered branching width and communication rank for group OR on the original saddle, including dense half-word multipliers.

Let $N=2^n$, $a=\lfloor(30n+32)/64\rfloor$, $b=\lfloor(27n+32)/64\rfloor$, $A_s(z)=z\oplus(z\gg s)$, $v=A_a(u)$, $y=K_1v$, $w=A_b(y)$ and $x=K_2w=F(u)$ in the word ring. Subscripts $L,H$ use $u,u+G$. The target is $t=M_Lx_L\oplus M_Hx_H$. All algorithms return every seed for each target. Only time estimates average over a uniform target. $O^*$ hides polynomial factors. Numerical exponents per 64 bits use $n=64T$. The algorithms use integer cuts at every width. [Campaign](../../MATH_AND_WAVES.md) · [Wave 15B](../xsetseed_astra_w15_condcube/REPORT.md) · [Wave 11A](../xsetseed_astra_w11_carrycube/REPORT.md) · [Wave 15A](../xsetseed_astra_w15_crossjoin/REPORT.md) · [Wave 4C](../xsetseed_astra_w4_klist/REPORT.md)

## 1. A shared elimination for two exact digits

**Theorem 1.** Suppose $x_H=x_L+D\pmod N$. The free part of the left word is a contiguous $w$-bit interval $[s,s+w)$. A supplied list of $2^f$ distinct exterior assignments is allowed. Suppose $2^{s+j}\mid D$, $0\le j\le w$, and put $m=w-j$. For $r$ observed bits, $0\le l\le m$, the exact reporter takes
\[
 O^*\!\left(2^{\max(f,(l+f)/2)}+2^{w+m-r+f-l}\right).                 \tag{1}
\]
The first term bounds working space. With one exterior and $r=n$ this gives $O^*(2^{(w+m-n)_+/3})$. On the full word it gives $O^*(2^{(n-\nu_2(D))/3})$, taking $\nu_2(0)=n$. All $K_1,K_2,G,M$ are allowed.

*Proof.* Starting at $s+j$, split the first $l$ active bits into consecutive digits of lengths $l_1,l_2$. Guess the intermediate carry, the carry into the remaining suffix, and, if needed, the carry from the box into its exterior. The first digit has incoming carry zero. For either digit enumerate its raw value $z$, compute the second digit by adding the prescribed digit of $D$ and incoming carry, and require the guessed outgoing carry. Store the exact contribution to the binary observation. Attach the exterior list to the first digit. Its low right word equals its low left word. Its known high right word is the high left word plus the high digit of $D$ and the guessed carry. The raw bits below the active interval remain shared binary variables.

On each remaining active bit use $x_{H,i}=x_{L,i}\oplus D_i\oplus c_i$. The suffix entry carry is fixed and its other incoming carries are free. The raw directions on all unlisted bits are $(e_i,e_i)$ and the carry directions are $(0,e_i)$. Their syndrome columns span one space $V$ for **all records**. Reduce both list contributions modulo $V$ and match complementary remainders for $t$. Binary elimination supplies a particular lift and a kernel basis. Enumerate all lifts of matching pairs, check the exact suffix and exterior carry, and test the physical seed by $u=F^{-1}(x_L)$ and $F(u+G)=x_H$. The test of the physical seed may be omitted to report the entire translation graph. The exact carries and the disjoint exterior assignments give unique emission.

Choose $l_1$ nearest to $(l-f)/2$, clipped to $[0,l]$. The list sizes are $O(2^{\max(f,(l+f)/2)})$. There are at most $O(2^{w+m+f-l})$ relaxed assignments across all matched and unmatched list pairs before imposing $t$. This counts the raw words, exterior records and the untraced carry bits. Every assignment has one syndrome, so its chance of being lifted is $2^{-r}$. Each compatible pair has at least one lift. Sorting and Gaussian elimination give (1) at any ranks of the two halves. With $f=0$ take $l=2(w+m-n)_+/3+O(1)$, which is feasible since $w\le n$. ∎

**Exact scope of the exponent.** In the two-explicit-raw-list model above, allowing arbitrary digit lengths, the optimum for a whole word is exactly $1/3$ in the leading exponent. The lists must visit $\Omega(2^{l/2})$ raw records. When a suffix remains, it has $m-l-1$ independent internal carries. Taking all $2^n$ raw words and their true digit boundary carries already gives $2^{n+m-l-1}$ relaxed assignments. Counting their target intersections costs $\Omega(2^{m-l-1})$ in expectation. The fully traced endpoint pays the list term. This proves sharpness for this model. General representations and other algorithms can have different costs. The Wave 15B polynomial-space guarantee also remains available.

**Theorem 1b (sharp price of exact dyadic splitting).** Fix a digit size $B\ge2$ and $Q=2^B$. Require each leaf within a digit to be an aligned raw subcube with constant outgoing carry and affine output. The exact worst number of leaves over $l/B$ digits is $\Theta(\mu_B^{l/B})$, where
\[
 \mu_B=\frac{Q/2+1+\sqrt{Q^2/4+1}}2.
\]
For serial elimination that visits every leaf and lifts its relaxed suffix, the best fixed-$B$ exponent is **$0.409765517$**, attained at $B=2$ and also by individual bit-carry traces. Zero padding does not remove the leaf cost.

*Proof.* For effective digit $d=g+c_{\rm in}$, $0<d<Q$, let $P=2^{1+\nu_2(d)}$. On a proper aligned input subcube of width $2^j$, output bit $j$ contains the carry from its variable low part. That carry's number of ones is $d\bmod 2^j$. A nonconstant affine Boolean bit is balanced, so the output can be affine only at widths $2^j\le P$. At these widths the low addition toggles at most its top bit. All higher output bits depend on a single affine carry bit, proving sufficiency. The two intervals for the outgoing carries have lengths $Q-d,d$. Partitioning from either endpoint, optimal pieces of width $P$ and possibly one of width $P/2$ give row
\[
       (\lceil(Q-d)/P\rceil,\lceil d/P\rceil).
\]
When $d=0,Q$, the entire digit is one piece. In particular, for odd $d$, a longer $B$-bit digit generally needs more than $B$ affine pieces. The three-bit translate by one maps $0,1,2,3$ to $1,2,3,4$, whose XOR is nonzero.

For incoming weights $x\ge y$, at most one input carry has odd effective digit. An odd row has largest entry at most $Q/2$ and total $Q/2+1$. An even row has largest entry at most $Q/4$ and total at most $Q/4+1$. Digit $g=1$ attains both the largest-coordinate and total bounds simultaneously, giving the sorted state $((Q/2)x+(Q/4)y,x+y)$. This maximizes any continuation of the form $A\max+B'\min$, $A\ge B'\ge0$. Reflection handles reversed weights, and the updated continuation weights $((Q/2)A+B',(Q/4)A+B')$ preserve their order. Induction from $(1,1)$ gives the exact worst growth from carry zero, attained by repeating digit 1. The leading eigenvalue is $\mu_B$.

The serial method balances $2^{\gamma_B l}$ against $2^{m-l}$, $\gamma_B=\log_2(\mu_B)/B$. At $B=2$, $\mu_B=\varphi^2$, $\varphi=(1+\sqrt5)/2$, giving $\gamma_B/(1+\gamma_B)=0.4097655169\ldots$. At $B=3$, $\mu_B=(5+\sqrt{17})/2$ gives a larger rate. For $B\ge4$, $\gamma_B\ge1-1/B\ge3/4$. For $B=1$, the two carry-trace updates are $(x+y,y)$ and $(x,x+y)$, up to reflection of the input orientation. Their worst sorted update is $(x+y,x)$, again giving $\log_2\varphi$ per bit. These one-bit leaves allow a free bit when both carry outcomes coincide. ∎ [Exact reporter](solvers.py) · [Exhaustive digit and strip checks](certificates.csv)

## 2. Whole physical carry cubes and families of differences

**Theorem 2.** Put $L=n-a-b$, $h_0=b+c$, $U=[0,c)\cup[L,h_0)$ and also write $U$ for the corresponding bit mask. Assume $0\le c<L$, $h_0\le a$, $L\le b$ and $h_0\le n-a$. Put $B=N-1-U$. For **every** word $z$ supported on $B$, take
\[
   G=B-2z\pmod N,\qquad u=z+v,\quad v\ \text{supported on }U .
\]
Use $K_1\equiv1\pmod{2^{n-e}}$, $0\le e\le n-b-h_0$, with $s=\max(L,e)<h_0$. Assume $K_2\equiv q\pmod{2^{n-L}}$ with $q$ positive odd, $q\le2^h$. Set
\[
 p_e=\min(e,c)+(e-L)_+,\quad A=h_0-s,\quad
 w=\min(n-s,A+h),\quad m=(w-A)_+,\quad E=w+m-n.
\]
The cube's time exponent is at most
\[
 p_e+\min_{0\le l\le m}\max\{c,(l+c)/2,E+c-l\}+O(1).                \tag{2}
\]
The cube is an entire raw and refined carry trace. The construction gives exactly $2^{n-|U|-1}$ different strides when the top bit belongs to $B$.

*Proof.* $u+G=(B-z)+v$, so the two raw words XOR to $B$. Given $G$, their incoming carries are $G_i\oplus B_i$. At a set bit of $B$ the raw bit is pinned by its outgoing carry, and at the other bits it is free. The top pin fixes the final carry as well. The free positions all lie below $a$, so the integer-affine refinement adds no pins. Only the choice of the top bit of $z$ is lost when doubling modulo $N$.

Let $P=A_bA_a$. On $U$, $P(v)=A_b(v)$ freely permutes the supported words. Also $P(B)$ vanishes below $h_0$. Indeed $P(N-1)$ is $[L,n-a)\cup[n-b,n)$, and $A_b(U)$ equals $[L,h_0)$ as a word. Thus at $K_1=1$ the two pre-final words differ by the fixed XOR $P(B)$, disjoint from the varying positions. For general $K_1$, fix the raw free bits below $e$ at cost $2^{p_e}$. The low $e$ bits of both first-shift words and their top $e$ bits are then known. The upper multiplier correction changes only those top $e$ bits by a fixed XOR on each branch. After $A_b$ all changes remain at or above $h_0$. The positions $[L,s)$ of the pre-final words are pinned too, since only the free high partners $[b,b+c)$ copy down, into $[0,c)$.

Within a phase, write the left and right pre-final words $B_i+\xi+2^s Z$, with **the same** $\xi,Z$, $0\le\xi<2^c$, $0\le Z<2^A$. The fixed $B_i$ clear both variable intervals, and $2^{h_0}\mid B_H-B_L$. Filling the whole rectangle can add spurious points after pinning the phase. Exact inverse and phase tests remove them. Now $D=K_2(B_H-B_L)$ is fixed. For each $\xi$, the reduced upper left output lies in a translate of $q[0,2^A-1]$. It meets at most two aligned $w$-bit boxes, with wrap allowed, or one entire reduced word. The low $s$ bits are fixed. Batch all $O(2^c)$ exterior labels into (1) using $j=\min(w,A)$. This proves (2), including the discovery cost of every phase and box. ∎

For the Wave 14B saddle, $d=20T+2c$, $H=2^d$, $d=\rho n+O(1)$, where $\rho=(1-1/(2\cdot2^{113/128}-1))/2$ and $c/T=0.047470982705\ldots$. The rates below are rounded up.

| Final multiplier on the saddle | $e=0$ | $c\le e\le L$ |
|---|---:|---:|
| $q<2^{15T}$ | $H^{0.002363}$ | $H^{0.004725}$ |
| $q<2^{32T}$ | $H^{0.334121}$ | $H^{0.336484}$ |
| Every odd $K_2$ | **$H^{0.498426}$** | **$H^{0.500788}$** |

For an unrestricted $K_2$, (2) on this saddle is $10T+c/3+\min(e,c)+2(e-L)_+/3+O(1)$. It beats $H^{0.555}$ for $e/T<8.6340972\ldots$ with linear slack, and $H^{0.6380}$ throughout $e\le10T-c$. Thus the strict half-exponent applies at $e=0$. The same formula gives the precise smaller range in $e$ that retains it.

**A negative first multiplier at the same saddle exponent.** For $n=64T$ and $c\ge1$, change the free mask to
\[
 U'=U\mathbin{\rm xor}\{0,b,2b-a,2b\}
\]
where braces denote bit positions. The first three positions are removed and $2b$ is added. Use $B'=\neg U'$ and $G=B'-2z$ as before, choosing the pinned base with $z_0\oplus z_a=1$. For **every $K_1\equiv-1\pmod{2^{n-e}}$** in the range of Theorem 2, the same bound (2) holds up to a constant factor. The dimension is $d-2$, so the leading exponents in $H$ are unchanged. At $c=0$ use the original mask and the same base parity.

Indeed $A_a(U\oplus U')=1+2^b+2^{2b}$ and $P(U\oplus U')=2^{2b}$. The nominal pre-final XOR mask still vanishes below $h_0$. Both first-shift words are now odd because their XOR has low bit zero and their left parity is fixed to one. For odd $v$, $-v=v\oplus(N-2)$, so negation contributes the same fixed pre-final XOR to both branches. Pin the one new high variable before using the phases in Theorem 2. The remaining free raw positions lie below $a$ and the potentially shifted partner $2b-a$ of the high bit is pinned in the original trace, so no refinement pin is required. The top-$e$ correction to $-v$ again depends only on the known low $e$ bits and changes fixed top bits. All remaining pre-final variations fit exactly the same enclosing bands as before. The $c=0$ case already has both nominal parity bits equal. This gives a second growing first-multiplier family on entire physical cubes.

**An exact difference count on arbitrary traces.** On a raw trace with XOR mask $B$ and free positions $J$, take $K_1=1$. Put $C=P(B)$ and let $k$ be the binary rank of
\[
    \{P(2^i)\mathbin{\&}C\mathbin{\&}(2^{n-1}-1):i\in J\}.
\]
Exactly $2^k$ arithmetic final differences occur, for every odd $K_2$. They are constructible in $O^*(2^k)$ by enumerating an affine image basis. Indeed $w_H-w_L=C-2(w_L\mathbin{\&} C)$, the low $n-1$ bits determine this difference injectively, and $K_2$ is a unit. Every such nonzero difference has valuation $\nu_2(C)$. Hence the full-word reporter costs $O^*(2^{k+(n-\nu_2(C))/3})$ on that trace, before any box savings. The same proof applies on a supplied phase where the two pre-final words are affine in the free bits with the same linear part.

More generally, for either sign $\epsilon$ and $K_1\equiv\epsilon\pmod{2^{n-e}}$, compute the binary rank $\sigma$ of the top and bottom $e$ bits of $v_L$ on any given raw cube. Enumerate the $2^\sigma$ attainable end-bit assignments. For $\epsilon=-1$ also split by the valuations of $v_L,v_H$ (at most $(n+1)^2$ feasible or infeasible choices per assignment). These are affine restrictions, including the zero-word case. The two first-shift words have fixed XOR, so the assignment determines the ends of both. With $\nu_2(v)=j<n$ one has $-v=v\oplus(2^n-2^{j+1})$. The additive top correction to $\epsilon v$ is thus a fixed XOR on each branch on each phase. After $A_b$ the variable affine parts agree. Consequently the exact rank count and its per-phase time above apply for arbitrary stride, including the cost $O^*(2^\sigma)$ to construct the phases. Summing the per-phase bounds gives a computable test against either requested cube threshold.

**An exponential obstruction to listing individual differences.** Take the entire zero-carry cube $0\le u<2^d$, $G=N-2^d$, $d<b<a$, and $d+1+b\le n$. Let $q$ be any odd positive integer $<2^{b-d}$, and allow arbitrary $K_1\equiv q\pmod{2^{b+d+1}}$. For every odd $K_2$, the **exact** number of different $D\bmod2^{d+1}$ on this cube is
\[
 2^{\min(L,d)+\operatorname{wt}((q-1)\bmod 2^{(d-L)_+})}.          \tag{3}
\]
Here $v_L=u$, $v_H=-2^{n-a}+2^d-1-u$. Both positive small products $qu,q(2^d-1-u)$ fit below bit $b$. With $V=q(2^d-1-u)$, the low pre-final difference is therefore $(V\oplus C)+V-q(2^d-1)$ modulo $2^{d+1}$, with $C=-q2^L$. Its varying part is $2(V\mathbin{\&}\neg C)$. The low $d$ bits of $V$ run bijectively, and $\neg(-q)=q-1$. Odd multiplication preserves the count. At $d=\rho n+O(1)$ and $q=2^{b-d}-1$, (3) is **$H^{0.69196806\ldots+o(1)}$**. Visiting the distinct differences alone exceeds both requested cube thresholds. At native $d=20$, the construction gives $2^{13}$ low residues. With the actual production multipliers the two native saddle cubes have **1,048,542** and **1,048,576** distinct full differences, respectively. [Counts](spread.csv) · [Production cubes](native.csv)

## 3. A coarse middle-offset class and a whole-domain stride solver

**Theorem 3.** Fix $\delta=y_H-y_L\pmod{2^r}$. At an output prefix cut $p$, put
\[
 U_p=\bigcup_{j=0}^2[p-jb,n-jb)\cap[0,n),\qquad
 k=|[0,r)\setminus U_p|.
\]
Then one class costs $O^*(2^p+2^{n-k})$ for arbitrary $K_1,K_2,G,M$.

*Proof.* Let $J=K_2^{-1}$. A low $p$-bit output word determines the low $p$ bits of $Jx$. Zero-pad these and invert $A_b$ to get $Y^0$. Since $A_b^{-1}=1+\mathrm{shr}_b+\mathrm{shr}_{2b}$ over $\mathbb F_2$, the true $y$ equals $Y^0$ on every known position. For each maximal known run $[i,j)$ below $r$, its right digit is the left digit plus the corresponding digit of $\delta$ and a carry, modulo $2^{j-i}$. At the bottom the carry is zero. Guess the bounded number of other entering carries.

Build left and right lists of all $2^p$ prefixes. The hash key consists of the prescribed run digits and the syndrome reduced modulo the space of **both** sets of high output columns. Each left prefix and carry choice needs one complementary right lookup. Lift all returned keys by the same binary elimination as in Theorem 1. Require the actual offset and seed relation. Deduplicate equal query tags. In the uniform count on full output pairs, the two middle words are independent uniform. The known $k$ bits on each are independent fair bits, and a guessed carry pattern passes with probability $2^{-k}$. Each full pair has one syndrome. Thus $O(2^{n-k})$ lifts are charged including false carries, at every rank of the high columns. ∎

At $n=64T$ and $37T\le p\le54T$, the known runs are $[10T,p-27T)$ and $[37T,p)$, clipped to $[0,r)$. With $r\ge46T$, $p=46T$ gives **$46T$**. At Wave 4C's $r=45.5T+O(1)$, take $p=46.25T+O(1)$ for **$46.25T$**. A single class already beats $56.5T$ for **every $r>(15+\epsilon)T$**. At a cut just below $56.5T$ the bottom $p-54T$ bits and $[10T,p-27T)$ are known. They supply more than $7.5T$ checked bits at $r>(15+\epsilon)T$ for a sufficiently small cut displacement. This class algorithm leaves the upper offset bits free. [Full-domain checks](verification.csv)

**Theorem 4.** Let $0\le h/T<7$ with fixed slack and choose, up to bounded rounding,
\[
 p=(219T+h)/4,\qquad r=p-b,\qquad L_0=(37T+3h)/4 .
\]
Suppose **each** of the two $r$-bit digits of $G$ at positions $0,a$ is below $2^h$. All other stride bits and both odd multipliers are arbitrary. Every full-rank observation has a whole-domain reporter of uniform-target mean time **$O^*(2^{p+O(1)})$**. In particular $h=3T$ gives $55.5T$ and $h=6T$ gives **$56.25T$**, at every height of $K_2$. Odd strides can alternate throughout the low $6T$ bits of both digits. Such strides also permit a linear number of transitions in Wave 14C's inspected segment.

*Proof.* Put $s_0=n-2b$ and $e_0=p-2b$. These cuts satisfy $0<e_0<s_0<r\le\min(a,n-a)$ and $h<L_0<r$. In each raw $r$-bit lane the addition changes only the bottom $L_0$ bits unless its low $L_0$-bit addition carries. For the upper lane include a possible incoming one. Explicitly enumerate the bad raw seeds by fixing that low digit to its top $G_{\rm lane}+c_{\max}$ values and varying all other bits, assigning doubly bad seeds to the lower lane. This costs $O^*(2^{n+h-L_0})$. On all remaining seeds the two $A_a$ words agree on $[L_0,r)$, giving
\[
 y_H-y_L\equiv K_1 j\pmod{2^r},\qquad |j|\le 2^{L_0}.
\]

By Theorem 3 the two middle digits $y\bmod2^{e_0}$ and $\lfloor y/2^{s_0}\rfloor\bmod2^{r-s_0}$ are known from each low output prefix. Work in their product group $A$. Its size is $2^k$ with $k=e_0+r-s_0=2p-n-b$. For integer $t\ge1$ use the symmetric neighborhood
\[
 D_t=\{(K_1j\bmod2^{e_0},v): |j|\le t2^{L_0},      \|2^{s_0}v-K_1j\|_{2^r}\le 2t2^{s_0}\}.
\]
Every genuine pair has tag difference in $D_1$, including word wrap and the carry into the upper digit. Also $D_i+D_j\subseteq D_{i+j}$ and $|D_t|=O_t(2^{L_0})$. For fixed $t$, $D_t$ is covered by $O_t(1)$ translates of $D_1$. Cover the integer $j$-interval by $O(t)$ translates of the $D_1$ interval. For each translation use its exact low coordinate and round its upper coordinate to the nearest grid point. Subdivide the upper noise interval into $O(t)$ grid shifts leaving error at most $2\cdot2^{s_0}$ after rounding. This proves the cover.

Greedily take the first unassigned tag as a center and give it every unassigned tag in its $D_2$ translate. Center translates of $D_1$ are disjoint. Attach pairs of centers at differences in $D_5$. Each center has $O(1)$ neighbors by disjointness inside a translate of $D_6$ and the covering inequality. A true pair's centers are attached, and every reported tag difference is in $D_9$. Construct the three needed constant dilates explicitly by enumerating $j$ and its boundedly many upper digits. Assign owners and find center edges in $O^*(2^k+2^{L_0})$, since there are at most $2^k/|D_1|$ centers. This is the coarsened cyclic packing argument on a *product* of two observed digits.

Join the prefix lists on center adjacency and the high-column syndrome quotient. Checking only the good raw seeds on this side of the algorithm ensures disjoint output. Independent full words have independent uniform tags, so the expected lift count is $O(2^{n+L_0-k})$. The three time exponents are $p,n+h-L_0,n+L_0-k$, equal at the stated cuts. Table construction fits the same bound. Rounding either shift changes the digit lengths by $O(1)$. ∎

## 4. Transcript discovery and ordered group OR

**Theorem 5 (exact query price).** Give a solver the complete domains $C$ of disjoint transcripts and the allowed feature vectors $P_C(u)$ on each. Each syndrome coordinate may be any independent linear combination of its fiber's features. A query reveals the full syndrome of one vertex. On every absent target, deciding exactly which fibers contain the target requires and suffices to make
\[
                      Q=\sum_C\operatorname{rank} P_C
\]
queries, even adaptively. On any input and uniform $n$-bit target the mean is at least $Q-2^{-n}\sum_C|C|\operatorname{rank}P_C$. Conversely, $Q$ basis values suffice for full interpolation. This counts value queries with fiber geometry and subsequent linear algebra free.

*Proof.* On a negative fiber, if queried rows fail to span, choose an unqueried evaluation outside their span. A linear functional vanishes on the queried rows and takes one there. Its multiple by the needed $n$-bit change makes that point hit the target while preserving every answer. Fibers have independent coefficients. Querying a row basis suffices. A target misses a fixed fiber with probability at least $1-|C|/2^n$, proving the mean bound. ∎

On **every** native four-list fiber the columns of all monomials of degree at most four have full *point* rank. On **every** seven-list fiber affine monomials have full point rank. This strengthens the earlier successful interpolation of the particular physical syndrome. Both measured syndromes are injective. The following are exact cold-query prices with the stated promises.

| Stride | Lists | Realized fibers | $Q$ | $\sum |C|\operatorname{rank}P_C$ |
|---|---:|---:|---:|---:|
| Production | 4 | 32,744 | 1,048,576 | 534,388,524 |
| Alternating | 4 | 20,187 | 1,048,576 | 672,311,256 |
| Production | 7 | 1,042,620 | 1,048,576 | 1,060,904 |
| Alternating | 7 | 1,044,813 | 1,048,576 | 1,056,248 |

A full target-to-transcript dictionary costs $O^*(H)$ preprocessing and $O^*(1+\#\text{hits})$ per query. For fixed list count $p_0$ the total number of syntactically possible transcripts is bounded independently of $n$ by $p_0^{2(p_0-1)}((p_0-1)!)^2$, from the two middle and two final carry vectors. Thus counting transcript names alone cannot prove an asymptotic exponential bound for fixed $p_0$. The growing Wave 15B all-list fiber contains a coordinate subcube of dimension $D=d-(p_0-1)$ and forces extension degree at least $D-4$. If the oracle permits any degree up to a common valid upper bound, its query rank on that fiber is at least $\sum_{i=0}^{D-4}\binom Di=2^D-\sum_{i=0}^3\binom Di$, using independence of monomials on the subcube. These arguments price the interpolation interface. An arithmetic solver may exploit the actual mixer. [Exact ranks](transcript.csv) · [Packed binary elimination](ranks.cpp) · [Growing fiber, Theorem 9](../xsetseed_astra_w15_condcube/REPORT.md)

**Theorem 6 (exact width at a positional cut).** Put $B_0=2^k$. On a raw minor $u=2^s(x+B_0y)$ supported below $a,b$, take $K_1=1$, $0\le x,y<B_0$, and observe bit $s+2k-1$ of the left output. Write $\ell=K_2\bmod B_0$. Reading $x$ before $y$ requires exactly
\[
 W=\left|\{\lfloor K_2x/B_0\rfloor\bmod B_0:0\le x<B_0\}\right|
\]
deterministic states at the cut. For **every** odd $1\le\ell<B_0$ with $K_2\equiv -B_0+\ell\pmod{B_0^2}$ this equals **$B_0-\ell+1$**. The matrix rank over every field is **$\min(W,B_0/2+1)$** in this family. For odd $\ell$ near $B_0/3$ the exact deterministic communication cost is $k$ bits. The same width and rank hold when arbitrary extra raw bits above the observed bit are free within groups, provided they stay below the shifts.

*Proof.* After permuting suffix columns by $y\mapsto\ell y\bmod B_0$, every row is a cyclic shift of the indicator of a consecutive half-circle, with shift $\lfloor K_2x/B_0\rfloor$. These shifts are distinct because the indicator has no shorter period. Distinct continuation functions give the exact state count. Under the displayed congruence the shift is $-x+\lfloor\ell x/B_0\rfloor$. It decreases in steps zero or one from zero to $-B_0+\ell$, giving $W$ consecutive shifts.

In the cyclic polynomial module the rank of all rows is $B_0-\deg\gcd(1+z+\cdots+z^{B_0/2-1},z^{B_0}-1)=B_0/2+1$ over every field, since the first polynomial divides the second. Consecutive shifts are independent through that dimension, by the least degree of their annihilator. A factorization through a field-valued state space needs at least this rank and a two-party linear factorization of precisely this rank exists. Each monochromatic one-rectangle has rank one, giving deterministic communication at least $\lceil\log_2(B_0/2+1)\rceil=k$ in the stated range, attained by sending $x$. This is an exact ordered or deterministic statement. ∎


For every displayed $\ell$ the exact deterministic two-party cost is $\lceil\log_2 W\rceil$, since the rank lower bound and the row-index upper bound have the same ceiling. For $\ell$ near $B_0/3$, even randomized **one-way** communication with worst-input error $\epsilon<1/2$ needs $(1-H_2(\epsilon))(k-2)$ bits, where $H_2$ is binary entropy. Choose rows of shift $-v$, $0\le v<B_0/4$, and suffix residues $B_0/2+w$ in the same range of $w$. The predicate is $[w\ge v]$. Given a prefix of the uniform $(k-2)$-bit $v$, the recipient can test its next bit with the threshold just below the midpoint of its prefix interval. Conditioned on the public coins and the message, the entropy of that bit given its prefix is at most $H_2(\epsilon)$ by the binary error bound. Summing the chain rule gives the stated message lower bound and hence exponential randomized ordered width.
**Full-target group OR on the original saddle.** Take $s=L=7T$, $k=4T$, let a group free the next $T$ raw bits above the two $k$-bit IDs, and fix all remaining raw bits to zero. All these bits belong to the true saddle. Use any odd half-word $K_2<2^{32T}$ with the low $2k$ bits of Theorem 6, including freely dense bits above them. On the minor $x_H=x_L+D$, $2^{h_0}\mid D$ and $x_L<2^K$ for $K=s+2k+T+32T=48T$. The two low $s$-bit words vanish and the bits below $h_0$ agree. The high right word above $K$ has at most two values, indexed by one carry. The enclosing binary affine space of pairs has dimension at most
\[
                  (K-s)+(K-h_0)_++1\le 62T+1\le n .
\]
Choose $n-1$ independent constant rows from its annihilator and add the nonconstant left bit in Theorem 6. Their full rank is $n$. Fix all constant target coordinates and set the last bit to one. Every group has $2^T$ physical vertices with identical answer on this predicate. The **full** group-OR matrix has the exact stated width and rank on the two ID blocks. In particular it needs $2^{4T}-\ell+1$ ordered states at that cut. The affine enclosure supplies the rows by elimination without computing the truth table.

**Dense and dilated multipliers with two invertible observation halves.** Let $G=P^{-1}(2^{n-1})$, $P=A_bA_a$, and use the zero-carry trace. Its free positions include $[10T,27T)$ because $G$ is supported at the in-range positions $n-1-ia-jb$ for $i,j=0,1,2$. The refined trace through zero still contains this interval since the refinement pins middle-limb positions. On the trace, $w_H=w_L\oplus2^{n-1}$ and hence $x_H=x_L\oplus2^{n-1}$ for **every odd $K_2$**. With $M_H=I$, $M_L=I+e_0e_j^\top$, $j=s+2k-1>0$, both halves are invertible and the full target $2^{n-1}\oplus1$ tests bit $j$. Set $s=10T$, $k\le8T$ and allow the remaining upper positions below $27T$ to be free inside groups. Theorem 6 applies with arbitrary high bits of $K_2$. For Wave 7A's dilated tap word, its two low tap coefficients are one, so at $k=T$ its residue is $1+2^T\pmod{2^{2T}}$. The shifts are exactly $x$. Its full-target ordered width is **$2^T$**, with field rank **$2^{T-1}+1$**. [Dilated tap definition](../xsetseed_astra_w7_affine/REPORT.md) · [Physical checks](width.csv)

**Pricing the output and the bit order.** For the nominal saddle, Theorem 2 discovers all nonempty full-target groups or transcripts in $O^*(H^{0.498426})$ at $e=0$ by evaluating the group or transcript ID only on reported seeds and collecting the distinct IDs. This is an implicit group table. Writing all entries costs at least the number of group pairs. In the half-word lower-bound minor the ordered width alone is about $H^{4/(64\rho)}$, below $H^{0.555}$. An exponential width lower bound alone therefore does not imply that time threshold.

There is also an exact positive factored example beyond $15^{-1}$. For $K_2\equiv B_0+1\pmod{B_0^2}$ the projected predicate above is the top bit of $x+y\pmod{B_0}$, including on the full-target two-invertible-halves construction. The multiplier bits above the low $2k$ are free. Interleave $x_i,y_i$ starting at the low end. A coordinate-subcube group specifies the allowed input pairs at each site. Updating the two possible carry states gives its exact OR decision in $O(k)$, and suffix reachability streams all accepted assignments with polynomial delay. A deterministic read-once program has two states at a pair boundary and at most four after its first input bit. The separate-ID order on the same predicate needs $B_0$ states. On the full top-stride trace the shear observation has just two labels, so testing those first and scanning only for them costs $O^*(1+2H/2^n)$ in uniform-target mean time.

On the native production and alternating $d=20$ cubes, the highest bit of $x_L\oplus\operatorname{bitreverse}(x_H)$ has **1,024 distinct continuation rows and binary rank 1,023** on each $10+10$ positional split. Deterministic communication is exactly 10 bits. The *full* syndrome on those two cubes is injective. At any fixed full target its group-pair truth table has at most one entry, whereas the projected predicate measured here has high rank. A blanket multiplier-only lower bound for all observations, targets and coordinate orders would contradict these examples. [Native data](native.csv)

## Verification and remaining openings

Run from this directory with Python 3.10+, NumPy 2 and a C++20 compiler. The transcript script reads the Wave 15B carry reconstruction and Wave 13B physical cube selector. All generated files stay in this directory.

~~~sh
env TMPDIR="$PWD" c++ -std=c++20 -O3 -Wall -Wextra ranks.cpp -o .ranks
python -B audit.py | diff - verification.csv
python -B structure.py transcript | diff - transcript.csv
python -B structure.py native | diff - native.csv
python -B structure.py spread | diff - spread.csv
python -B structure.py width | diff - width.csv
python -B certify.py | diff - certificates.csv
~~~

**All 141 end-to-end answer lists agreed** over **321,246,552** reference points, including 27 empty lists and 128 reported seeds.

| Solver | Lists | Reference points | Relaxed affine lifts |
|---|---:|---:|---:|
| Prescribed final difference | 42 | 100,847,616 | 99,363 |
| Physical positive and negative saddle families | 70 | 153,101,656 | 17,808 |
| Coarse middle-offset class | 14 | 33,615,872 | 2,076,512 |
| Whole-domain packed stride solver | 15 | 33,681,408 | 33,550,338 |

The reference scans cover **every width 12–24** and native carry cubes or explicit output slices. The native prescribed-difference reference inverts the opposite branch. Native packed-stride tests plant both a regular and an exceptional seed at the full native digit cuts. The low-width examples frequently saturate the packed filter. The counts measure correctness and finite work, while the exponents follow from the proofs. The stride runs also made 4,942,593 direct exception checks. [End-to-end verifier](audit.py) · [Run counts](verification.csv)

A further 336 mixed-rank strip sections checked 1,624,736 raw words. Two zero-difference sections returned all 36,864 words. Exhaustive digit tests checked 522 carry/affinity minima and 14,508 fixed-block sequences, alongside 5,461 two-bit sequences. The structural checks reconstructed 2,144,076 transcripts on 4,198,208 vertex visits, tested 193,248 packing links, 67,860 dilated full-target vertices, 7,380 interleaved group-OR masks, 2,592 full-target saddle group vertices, and 264 signed affine phases on 20,288 points. At widths through 8,192, direct arithmetic also checked 1,344 positive/negative saddle points and 600 raw stride points. [Structural verifier](structure.py) · [Local and growing checks](certify.py) · [Exact counts](certificates.csv)

The exact-list results give exponent $1/3$ for a prescribed difference, $0.498426$ in saddle size for an arbitrary final multiplier, and $0.72265625n$ for the original coarse class. The packed stride family reaches $56.25n/64$ at stride-digit height $6n/64$. The universal whole-domain bound for unrestricted $K_1,K_2,G,M$ remains $O^*(2^{113n/128})$. The $1/3$ optimality proof covers explicit raw lists with the stated affine suffix. A faster general representation, an all-stride mirror theorem at height $h\ge7.5n/64$, and a subthreshold cold arithmetic reporter on the two native production cubes remain open.
