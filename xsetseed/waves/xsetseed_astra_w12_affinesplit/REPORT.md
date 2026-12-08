# Wave 12A — Forward carry joins and structured final multipliers

The first multiplier can be arbitrary in all the algorithms below. If the final multiplier agrees with either sign on the low half of the word and has arbitrary upper bits, the all-seeds bound is **$O^*(2^{167n/192})$** for every stride and every full-rank observation. Agreement on the low three quarters gives **$O^*(2^{49n/64})$**. The $167/192$ bound also holds when the low half of $K_2$ equals any fixed odd rational, such as $3/5$. Its upper half remains arbitrary.

For unrestricted multipliers, the two forward lists admit a complete **$O^*(H^{3/4})$** join when the observation isolates both low output words of length $\lfloor(\log_2 H)/8\rfloor$. It gives **$O^*(2^{3n/4})$** on the entire seed space for that observation family. A version with two invertible, dense observation halves gives **$O^*(2^{7n/8})$**. A separate physical refined cube supplies an $H^{3/4}$ obstruction for one class of filters that use additive keys and a fixed set of syndrome corrections. The obstruction concerns a specified split and interface. The unrestricted uniform-target record remains $113/128$.

Write $N=2^n$, $a=\lfloor(30n+32)/64\rfloor$, $b=\lfloor(27n+32)/64\rfloor$, $A_j(v)=v\oplus(v\gg j)$, and $F(u)=K_2 A_b(K_1 A_a(u))$. The middle word is $y=K_1 A_a(u)$. The observation is $M_L F(u)\oplus M_H F(u+G)=t$, with $M=[M_L\mid M_H]$ of rank $n$. Only $t$ is uniform. Each algorithm lists every solution of each target. Word intervals are half-open, indexed from the least significant bit. Unless a modulus is displayed, integer word arithmetic is modulo $N$. $O^*$ hides polynomial factors in $n$. The quoted rates allow bounded rounding of the cuts. [Campaign frontier](../../MATH_AND_WAVES.md) · [Wave 11A partition and thresholds](../xsetseed_astra_w11_carrycube/REPORT.md)

## 1. Forward reporting on two lists

Suppose the lists contain labels $(A_L,A_H)$ and $(B_L,B_H)$, with associated seed pieces, and the two middle words are $A_i+B_i$. Let $H$ be the product of list lengths and $d=\log_2 H$. For $1\le p\le\min(b,n-b)$, put
$$
 r(p)=n-\operatorname{rank}\big[M_L[:,p:n]\mid M_H[:,p:n]\big].
$$
This counts exactly the independent combinations of observation rows supported on the low $p$ bits of both outputs. Row elimination computes these combinations in polynomial time.

**Theorem 1.** For balanced lists, expected time is
$$
 O^*\left(\sqrt{H}+2^{2p-r}+\min(\sqrt{H},2^{4p})\,2^{4p-r}+H2^{-r}\right),\qquad r=r(p).
$$
At $p=\lfloor d/8\rfloor\ge1$, this is $O^*(H/2^r)$ time and $O^*(\sqrt{H})$ space. In particular the exponent in $H$ is $3/4$ for $r=2p$ and $7/8$ for $r=p$, up to rounding. These bounds permit arbitrary odd $K_2$.

*Proof.* Project syndromes modulo the span of the high columns. The resulting $r$ linear equations on the two low $p$-bit **output** digits have exactly $2^{2p-r}$ solutions. Enumerate the affine solution space and multiply both digits by $K_2^{-1}\bmod 2^p$. This gives all allowed pairs $(w_L,w_H)$ of low post-shift digits.

A list label has four relevant $p$-bit digits, at positions 0 and $b$ in each branch. Bucket each list on this tuple. For each occupied first-list type, each allowed $w$-pair, each guess $v_L,v_H$ for the low digits of the two sums, and two guessed carries into bit $b$, determine one complementary second-list type. In branch $i$, its digits are
$$
 B_{i,0}=v_i-A_{i,0},\qquad B_{i,b}=(v_i\oplus w_i)-A_{i,b}-c_i\pmod{2^p}.
$$
Look up that type and visit its Cartesian product with the first bucket. Check the actual carries using the two low $b$-bit remainders and verify the original seed equation. A true pair has exactly one tuple with its actual carries. These uniqueness checks also handle duplicate label values belonging to different seeds.

There are at most four carry guesses per pair. For each fixed pair and each guess its projected syndrome has one value, matched with probability $2^{-r}$. In the displayed implementation the exact mean number of visits before the carry check is $4H/2^r$, including repeated visits with different guesses. Building the lists and buckets, enumerating the allowed $w$-pairs, and issuing the type lookups give the other three terms. Ordered dictionaries suffice. At the stated cut $2^{4p}\le\sqrt{H}$. ∎

**Application to physical seeds.** On a refined carry cube, every remaining raw variable contributes a pair of signed integer coefficients to the middle words. Splitting these variables gives the required two lists. On the full domain, partition the residues modulo $a$ into a prefix and its complement so that the two raw bit counts differ by at most three. Each added residue contributes at most three bits. Each side occupies at most three physical bands. Guess the at most five incoming carries at internal band boundaries of $u+G$. On each side generate raw assignments, add the stride separately on its bands, and check the outgoing boundary carries. The shift by $a$ preserves ownership, so first-shift words on the two sides have disjoint supports. After multiplication by $K_1$ their contributions add modulo $N$. Every seed occurs in one transcript. Theorem 1 therefore gives time $O^*(2^{n-r(\lfloor n/8\rfloor)})$, strictly below the frontier when $r/n>15/128$ by a fixed margin. The space is $O^*(2^{n/2})$.

Both halves can be invertible with $r=p$. Map the upper $n-p$ coordinate spaces of both branches to the same syndrome subspace and use independent isomorphisms on the quotient and independent high-coordinate maps. A shared invertible row mixing makes the displayed matrices dense. Conversely, $M=[I_n\mid\mathrm{bitreverse}]$ has $r(p)=\max(0,2p-n)$ at **every** $p$, since the support must belong to the intersection of the low coordinates and their reversals. Row elimination alone cannot supply a positive $r$ before $p>n/2$ on this example. Even at $r=2p$, the guaranteed $H^{3/4}$ does not meet the .555 refined or .6380 raw threshold.

## 2. A reporting lemma for the complete observation graph

Let $I=K_1^{-1}$, $J_2=K_2^{-1}$, and $Y(x)=A_b^{-1}(J_2 x)$. Every physical pair satisfies
$$
 |I(Y(x_H)-Y(x_L))-G|_{\mathrm{circ},N}\le W=2(2^{n-a}-1)
$$
because $A_a(u)$ changes only the bottom $n-a$ bits of $u$.

Choose a $k$-dimensional binary subspace $X$ of output-word changes. Its coset is a branch's input label. Choose a set $E$ of $e$ middle-word bit positions in a bounded number of intervals. For every coset $\gamma$, construct a list of words with $E$ cleared which includes $Y(x)\mathbin{\&}\neg E$ for every $x\in\gamma$. Let $D_x$ bound the number of distinct listed words per coset and $D_y$ the number of cosets listing any one cleared word. Assume a list takes $O^*(D_x)$ time to generate.

**Lemma 2.** Complete listing takes expected time and working space
$$
 O^*\left(2^{n-k}D_x+2^{n-a+e}(2^{k-e}D_y)^2\right),
 \qquad O^*(2^k D_x).
$$

*Proof.* Row elimination gives an affine graph of dimension $n$. Projecting either branch modulo $X$ has a kernel of dimension at least $k$. Take $k$ directions in each kernel, split out their common intersection of dimension $c$, and complete to a basis. There are $2^{n-2k+c}$ blocks with two lists of size $2^{k-c}$ and $2^c$ shared completions per matched pair. Each branch's coset is determined by just one list index. This proves the setup term even for singular halves.

For intervals $[s_j,s_j+l_j)$ constituting $E$, put $d_j=2^{l_j}-1$. For a true pair of cleared words $C_L,C_H$, the residue $v=I(C_H-C_L)-G$ lies in the image of the symmetric box with half-widths $(W,d_1,\ldots,d_m)$ under
$$
 \phi(z)=z_0+\sum_{j=1}^m(I2^{s_j})z_j\pmod N.
$$
The difference of two digits in one common interval needs one signed box coordinate. The following fixed-dimensional index is the Wave 3 lattice argument, included here because the middle intervals can be wholly interior. [Original lattice join and exact LLL implementation](../xsetseed_astra_w3_lll/REPORT.md)

Let $S$ be the diagonal matrix of box half-widths, $D=m+1$, and $L$ the integer lattice with rows $(1,I2^{s_1},\ldots,I2^{s_m})$ and $N e_j$ for $j>0$. Apply exact $\delta=3/4$ LLL to $L S/N$, obtaining row matrix $B$. Let $q_i$ be the first coordinate of each unscaled row. A true residue satisfies $\|q_i v/N\|_{\mathbb R/\mathbb Z}\le R_i=\|B_i\|_1$. Build a toroidal grid on these coordinates of $I C_L$ and $I C_H-G$, using dyadic bin widths between $R_i$ and $2R_i$, with saturated axes collapsed. Probe the current bin and its neighbors on each axis. Only occupied tuples need storage. A reported pair satisfies all circular inequalities with radius $4R_i$.

For completeness, any residue satisfying radii $C R_i$ is in the integer image of the box enlarged by a constant depending only on $D,C$. Put $y=S^{-1}(v,0,\ldots,0)^T$, choose $z\in\mathbb Z^D$ by rounding $By$, and set $x=S(y-B^{-1}z)$. The unscaled basis of $L/N$ sends $SB^{-1}z$ to integers, so $SB^{-1}z\in\ker\phi\subset\mathbb Z^D$. Indeed the last $D-1$ generating rows force these coordinates integral and the first forces the first coordinate integral with the required congruence. Thus $x$ is integral and represents $v$. Cofactor expansion and Hadamard bound each coordinate of $B^{-1}(By-z)$ by $CD\sqrt D\prod_i\|B_i\|_2/|\det B|$. The size-reduced Gram–Schmidt coefficients have magnitude at most $1/2$. Successive squared orthogonal lengths decrease by at most a factor two. Consequently $\|B_i\|_2\le 2^{(i-1)/2}\|B_i^*\|_2$ for one-based indices and the product ratio is at most $2^{D(D-1)/4}$. The enlarged box has $O(2^{n-a+e})$ integer points. All constants here are independent of word width.

For **any** completions of a reported anchor pair the full middle difference satisfies the same inequalities with $C=5$. Independent uniform middle words have uniform $I(y_H-y_L)-G$. Every cleared pair has $2^{2e}$ completions, so there are $O(2^{2(n-e)}2^{e-a})$ reported cleared pairs in the whole word universe. Each such pair can be attached to at most $D_y^2 2^{2k}$ output pairs. Summing over all targets counts each output pair once because its syndrome determines its target. Division by $2^n$ proves the second term, including shared completions and false anchor combinations. At verification require each listed word to equal its actual cleared middle word, then invert one branch and check the other. Each solution is emitted once. ∎

## 3. Arbitrary first multiplier and a final multiplier with arbitrary high bits

Suppose $K_2\equiv\epsilon\pmod{2^{n-h}}$, $\epsilon\in\{-1,1\}$. The same congruence holds for $J_2$. Write $J_2=\epsilon+2^{n-h}q$. Multiplication by $-1$ sends $x$ to $x\oplus\mu$, where $\mu$ has ones strictly above the least set bit of $x$. Zero can take the zero mask. There are at most $n+1$ masks. For each possible mask (only zero for the positive sign) use
$$
 P_\mu(x)=(x\oplus\mu)+2^{n-h}qx.
$$
This is a permutation when $h<n$. Bit $i$ equals $x_i$ XOR a function of lower bits and constants. At the actual mask $P_\mu(x)=J_2x$.

If all inputs in a coset produce one cleared word under each $A_b^{-1} P_\mu$, Lemma 2 has $D_x\le n+1$, $D_y\le(n+1)2^{e-k}$. For each fixed mask the $2^k$ inputs of distinct cosets are disjoint and their images under a permutation fit in the $2^e$ completions of that word. The time bound becomes $O^*(2^{n-k}+2^{n-a+e})$.

**Theorem 3a.** Let
$$
 S_h=\{j:h\le j<n-h,\ j<b\ \text{or}\ j-b\ge h\},
 \qquad k=\min(\lfloor a/2\rfloor,|S_h|).
$$
The running time is $O^*(2^{n-k})$. In particular $h\le (n-a/2)/3+O(1)$, including $h=\lfloor n/4\rfloor$, gives $O^*(2^{49n/64})$.

*Proof.* Take $k$ positions $J\subset S_h$ from its at most two intervals, retaining at most two intervals. Let $V_J$ denote binary words supported on $J$. Use $X=A_b(V_J)$ in the output graph. Its varying output positions all lie in $[h,n-h)$. Thus the low $h$ bits controlling $2^{n-h}qx$ and the top $h$ bits to which it is added are constant. For fixed $\mu$, $P_\mu(x')\oplus P_\mu(x)=x'\oplus x$ within a coset. Applying the inverse shift makes $J$ the entire uncertainty set, so $e=k$. For $h\le(n-b)/2$ in the stated range the two intervals have total length $b-h+n-b-2h=n-3h$. ∎

**Theorem 3b.** For $b-a/2\le h\le b+a/4$, choose
$$
 \delta=\frac{a-2(b-h)}6,\qquad l=b-h+\delta,\qquad
 k=l+\delta=\frac{a+b-h}{3}.
$$
There is a complete solver in $O^*(2^{n-k})$ expected time and $O^*(2^k)$ space. In particular $h=n/2$ gives $k=25n/192$ and time $O^*(2^{167n/192})$, or $(55+\tfrac23)n/64$. Taking the better of 3a and 3b beats $113/128$ for every family with $\limsup h/n<69/128$.

*Proof.* Use output directions supported on the two disjoint bands $[b-l,b)$ and $[n-\delta,n)$. The least changed position is at least $b-l=h-\delta$. Therefore $2^{n-h}qx$ remains fixed modulo $2^{n-\delta}$. This correction starts at $n-h\ge b$ throughout the stated range, and the original $x$ outside the two bands is fixed. Modulo $2^{n-\delta}$, adding the correction to $x\oplus\mu$ leaves changes only in the low band, which lies entirely below the correction. Thus $P_\mu$ varies only in those same two bands. The low band is below $b$ and has no downward copy under $A_b^{-1}$. The top band has at most three copies including itself, since $3b\ge n$. Take their union with the low band, so $e\le l+3\delta$. The chart has $k=l+\delta$ independent directions. The equality $2l+4\delta=a$ gives $n-a+e\le n-k$. Integer cuts can take $\lceil\delta\rceil$ and $\lfloor l\rfloor$, changing exponents by $O(1)$. At the upper endpoint $k=a/4$. The gain in the interior is linear whenever $h/n$ stays a fixed distance below that endpoint. ∎

## 4. Short rational residues of the final multiplier

Choose an output band $[s,s+k)$, and assume
$$
 QJ_2\equiv p\pmod{2^{n-s}},\qquad Q>0,\quad p\ne0,\quad P=|p|,
$$
with $p,Q$ odd. Equivalently $pK_2\equiv Q$ at the same precision. The upper $s$ bits of this multiplier are unrestricted. Choose $1\le\ell\le n-s$ with either $s=0$ or $s+\ell\le b$.

**Theorem 4.** Put $L=Q+P2^{k-\ell}$. The expected time and space are
$$
 O^*(2^{n-k}L+2^{n-a+\ell}L^2),\qquad O^*(2^k L).
$$
When the cuts are admissible, $\ell=k+\log_2(P/Q)+O(1)$, $k=(a-\log_2 P)/2+O(1)$ give
$$
 O^*\big(2^{n-a/2}\sqrt{P}\,Q\big).
$$
Thus $\limsup(\log_2 P+2\log_2 Q)/n<15/64$ suffices at $s=0$. Fixed or polynomial $P,Q$ give the $49/64$ rate while allowing $s=b-a/2-O(\log n)$ arbitrary upper bits. For example the final multiplier can equal $3/5$ modulo this long power of two. For $n=64m$, $P=2^{4m}+1$, $Q=2^{2m}+1$ and $s=12m-O(1)$ give $O^*(2^{53n/64})$ with arbitrary upper $s$ bits. Families with $\log_2 P,\log_2 Q=o(n)$ have exponent $49/64+o(1)$ at $s=0$.

*Proof.* Within an output coset, write $x=\rho+2^s X$ with fixed $\rho$ and $X$ in an aligned interval of length $2^k$. The low $s$ bits of $w=J_2x$ are fixed. Its upper word $W'$ obeys
$$
 QW'\equiv pX+QC_\rho\pmod{N'},\qquad
 C_\rho=\lfloor(J_2\rho\bmod N)/2^s\rfloor,\quad N'=2^{n-s}.
$$
For each $j=0,\ldots,Q-1$, cover the real interval $(pX+QC_\rho+jN')/Q$ by all intersected aligned blocks of width $2^\ell$, reducing their labels modulo $N'$. Signed $p$, wrap, and integer endpoints are included. These $O(Q+P2^{k-\ell})$ blocks cover all actual upper words. Conversely, for fixed lower bits and a particular upper block, solving the same strip relation for $X$ yields at most $O(P+Q2^{\ell-k})$ input cosets. This bound also covers the possible fractional endpoint past the last integer in a half-open block, since the reversed strip uses the full block width. The low $s$ bits of $w$ determine $\rho$ uniquely.

The unknown bits of $w$ occupy $[s,s+\ell)$. For $s=0$, an inverse right shift preserves the subspace of words supported on the low $\ell$ bits. For $s+\ell\le b$, it acts identically on the band. Thus it induces a bijection on labels after clearing that band, and $e=\ell$, $D_x=O(L)$, $2^{k-\ell}D_y=O(L)$. Lemma 2 gives the result. The input certificate $p,Q$ can be supplied with a family. If bounds $P_0,Q_0$ are specified, trying odd denominators through $Q_0$ and taking the least signed residue finds a certificate within $O^*(Q_0)$, already covered by the bound for those limits. ∎

**Theorem 4b — rational lower bits and an arbitrary upper band.** Vary both $[s,s+k_0)$ and the top $\delta$ output bits, with the bands disjoint. Require only $QJ_2\equiv p\bmod 2^{n-s-\delta}$. Let $E$ be the union of all downward copies, including the original, of $[s,s+\ell)$ and $[n-\delta,n)$ under shifts by multiples of $b$, clipped to the word. The uncertain bands before the inverse shift must also be disjoint. Put $e=|E|$ and $L=Q+P2^{k_0-\ell}$. The expected bound is
$$
 O^*(2^{n-k_0-\delta}L+2^{n-a+e}L^2),\qquad
 \text{space }O^*(2^{k_0+\delta}L).
$$

*Proof.* Apply the strip argument of Theorem 4 to the word modulo $2^{n-\delta}$. Varying the top $\delta$ bits of $x$ leaves this word unchanged. There are $O(L)$ labels for $w$ outside its two uncertain bands, and each such label occurs in $O(P+Q2^{\ell-k_0})$ input cosets. The two-band subspace of dimension $\ell+\delta$ maps under $A_b^{-1}$ into the coordinate subspace $E$. The induced linear map from the quotient by the first subspace to the quotient by $E$ is surjective and has fibers of size $2^{e-\ell-\delta}$. These are the possible mergers of $w$ labels after clearing the middle word. Consequently $D_x=O(L)$ and
$$
 2^{k_0+\delta-e}D_y
 \ \le\ O\!\left(2^{k_0+\delta-e}2^{e-\ell-\delta}(P+Q2^{\ell-k_0})\right)
 =O(L).
$$
Lemma 2 finishes the proof. In particular, putting a nuisance top word in the chart buys $\delta$ input directions while charging its right-shift copies just once across both branches. ∎

Here are explicit cuts when the low $n-h$ bits have the rational description. Write $u_P=\log_2 P$, $u_Q=\log_2 Q$. Set
$$
 \delta=\frac{a+u_P-2u_Q-2(b-h)}6,\qquad
 k_0=b-h+\delta-u_P+u_Q,\qquad
 \ell=k_0+u_P-u_Q,\qquad s=b-\ell .
$$
When the cuts are admissible, the saving in the exponent relative to $2^n$ is
$$
 \sigma=\frac{a+b-h-2\log_2(PQ)}3.
$$
Indeed $s+\delta=h$, $e\le\ell+3\delta$, $L=O(Q)$ and $2k_0+4\delta=a-u_P$. Thus both terms in 4b have exponent at most $n-\sigma+O(1)$. Taking $k_0,\ell$ down and $\delta$ up to integral cuts preserves the congruence precision and changes the bound by a constant factor. For fixed nonzero odd $p,Q$, all interior cuts $b-a/2<h<b+a/4$ at linear distance from the endpoints are admissible. At $h=n/2$ the exponent is **$167/192$** for every fixed or polynomial-size $P,Q$ (polynomial *values*, or $O(\log n)$ bits). For polynomial values of $P,Q$, any $\limsup h/n<69/128$ gives a strict gain by choosing an interior cut, weakening the congruence precision if necessary. Even allowing exponential $P,Q$ gives a strict improvement whenever the cuts are admissible and $h+2\log_2(PQ)<b+a/4$ by a linear margin.

**An exact saturation example.** Take $J_2=2^{\lceil n/2\rceil}-1$, whose inverse at even width is $K_2=-1-2^{n/2}\bmod N$. For any $[s,s+k)$ and $[s,s+\ell)$ with $s+\max(k,\ell)\le b$, one fixed input coset has **exactly $2^k$** distinct cleared middle words, for every choice of its fixed bits. Indeed $W'$ runs through a translated modular progression of length $2^k$ with step $2^{\lceil n/2\rceil}-1$ on the circle of length $2^{n-s}$. Since $s+k\le\lfloor n/2\rfloor$, both this gap and its terminal wrap gap exceed $2^\ell-1$. Two progression points cannot share an aligned block. The inverse shift induces a bijection of cleared labels as above. With invertible observation halves all $2^{n-k}$ cosets occur on either branch for each target. Universal independent materialization of these incidences costs $2^n$ entries per branch, even if all repeated occurrences of a coset are shared. At even width this same multiplier is covered by Theorem 3b with $h=n/2$. Its mixed top and lower bands avoid the incidence cost. [Finite band census](wall.csv)

## 5. Disjointness and parity on a physical refined cube

**Ordinary cyclic convolution, for every target and multiplier.** On the group $\mathcal G=(\mathbb Z/N)^2$ let $f$ be the indicator that a pair of middle words passes the full observation. It has exactly $N$ ones because each branch permutes words and $M$ has rank $n$. The matrix $C_{A,B}=f(A+B)$ has rank at least $N$ over **every field**. A basis of rows must cover all $N^2$ columns, and each row covers exactly $N$. The bound is sharp for every $K_2,t$ at $M=[I_n\mid0]$, where the first coordinate sum must equal a prescribed word and the second coordinate is free.

After inverting the column index, the complex characters diagonalize $C$. Every normalized ordinary Fourier coefficient has magnitude at most $1/N$, while Parseval gives total squared energy $1/N$. Any expansion retaining $m$ characters thus has relative squared error at least $1-m/N$. Even a constant relative-error explicit ambient expansion costs $\Omega(2^n)$ characters. This prices the full convolution kernel. Restricting it to a given pair of lists, or evaluating it implicitly, can change the cost. [Exact small group ranks and cyclotomic support counts](spectrum.csv)

On arbitrary unary lists there is a carry obstruction for **every** odd $K_2$, including the production word. For $r=p-1$, $p\le\min(b,n-b)$, take $A_L=X+2^bX$, $B_L=2^bY$, $A_H=0$, $B_H=Y$ for $r$-bit strings. The $p$ rows equating the low output digits are independent rows of the full-rank matrix $[I_n\mid I_n]$. Odd multiplication is bijective modulo $2^p$, so these rows accept exactly when $X\oplus(X+Y)=Y\bmod 2^p$. Since $X+Y-(X\oplus Y)=2(X\mathbin{\&}Y)$ and $r=p-1$, this is disjointness. This construction concerns the selected rows of an abstract list instance. Theorem 5 enforces the predicate in the entire observation on physical seeds.

**Theorem 5.** For all sufficiently large $n$, put $r=\lfloor(b-6)/6\rfloor$, $h=2r+2$, and $e=\lfloor n/8\rfloor$. There is a physical carry cube with $d=2r$ free bits and no adjacent free shift vertices. For **every** choice of the upper $e$ bits of each multiplier with
$$
 K_1\equiv-(1+2^h),\qquad K_2\equiv-1\pmod{2^{n-e}},
$$
there are full-rank $n$-row observations whose entire target predicates on the split $X\mid Y$ are respectively $[X\mathbin{\&}Y=0]$ and $[\langle X,Y\rangle=0\bmod 2]$. Both multipliers already have linearly many ones below the arbitrary upper band.

*Proof.* Encode an $r$-bit string by $D(X)=\sum_{i<r} x_i2^{1+2i}$. Take
$$
 u_0=1+2^b,\qquad u=u_0+D(X)+2^hD(Y)
$$
and let $J$ be its free mask. All free positions and the two fixed one bits lie below $a$. This is an exact addition trace. Start $c_0=0$, choose $G_i=(\neg J)_i\oplus c_i$, and put $c_{i+1}=c_i$ at a free site and $c_{i+1}=u_{0,i}$ at a pinned site. The binary addition rule then leaves exactly the requested sites free and gives $u+G=u\oplus\neg J$ in $n$ bits. There is no free pair at distance $a$. The low first-shift word is $u$. The high one is the same expression with both variable strings complemented and the constant top-$a$-ones word added. Indeed $A_a(\neg J)=T_a\oplus J$, with $T_a$ supported in the top $a$ bits.

First calculate the positive product $(1+2^h)v$. Its variable limbs are $D(X)$, $2^h(D(X)+D(Y))$ and $2^{2h}D(Y)$, with complemented strings in the high branch. Each middle base-four digit contains $x_i\oplus y_i$ and the carry $x_i y_i$ in bit $j_i=h+2+2i$. The constant low word $1+2^h$ occupies guard bits. The limbs fit below $3h\le b$, without a carry into bit $b$. Bit $b$ of the positive product is one on both branches, supplied by the fixed bit of $u_0$, since $n-a>b$. The product is odd. Negating it therefore XORs the fixed mask $N-2$, and bit $b$ becomes zero. Changing the top $e$ multiplier bits affects only the top $e$ product bits. Thus $A_b(y)$ is odd too and its negation again XORs $N-2$.

Relative to the signed base multipliers, all final perturbations are supported in $T_e\cup(T_e\gg b)$ on each branch. For the base multipliers the two-word vector is affine in the $3r$ Boolean functions $x_i,y_i,x_i y_i$. Complemented digits satisfy the same claim. The base high bits, including those of the product with $T_a$, are fixed because the entire variable part lies below $b$. On the low branch $j_i+b<n-e$ and $j_i+b>b$, so bit $j_i$ of the final word is exactly $x_i y_i$ XOR a known constant even for the perturbed multipliers.

Let $V$ contain the $3r$ vector coefficients for the base multipliers and the unit vectors of the perturbation support in the two branches, taking their binary span. Every physical output pair lies in one translate of $V$, and $\dim V\le3r+4e<n$. The coefficient vectors are computable from the origin and the $3r$ single-coordinate and paired-coordinate evaluations. Read the $r$ indicated bits on the left, or their single parity, and fill to $n$ rows from $V^\perp$. The indicated rows are independent modulo $V^\perp$, as is seen by setting $X=Y$ to individual unit vectors. Taking the target at $X=Y=0$ proves both assertions. All constructions, including the stride and the full observation, take polynomial time. ∎

**Both observation halves invertible.** At the signed base values $K_1=-(1+2^h),K_2=-1$, both full predicates can also be obtained with $M=[I_n\mid B]$ and $B$ invertible. In each branch its $3r$ output coefficient vectors $L_{x_i},L_{y_i},L_{p_i}$ or $H_{x_i},H_{y_i},H_{p_i}$ for $p_i=x_i y_i$ are independent. The low, upper and middle limbs recover respectively $x_i,y_i,p_i$ after undoing the fixed sign masks and invertible shift. Complementing the inputs in the high branch acts invertibly on these features, since $\bar x_i\bar y_i=1+x_i+y_i+p_i$ over $\mathbb F_2$. Choose independent $e_i$ in a complement of the left feature span, possible since $n\ge4r$. Send $H_{x_i},H_{y_i}$ to $L_{x_i},L_{y_i}$, and send $H_{p_i}$ to $L_{p_i}+e_i$ for disjointness or to $L_{p_i}+e_1$ for parity. The images remain independent by projection onto the left feature span. Extend the assignment to an invertible $B$. After removal of the constant, the complete syndrome is $\sum_i e_i p_i$ or $e_1\sum_i p_i$ as claimed. A common row mixing preserves these properties.

**A larger hard cube above the direct-scan cutoff.** At $n=64m$ take $h=15m$, $e=2m$ and the digit sites $0\le i<\lfloor(h-1)/2\rfloor$ except $i=6m-1$. The same conclusions hold with $r=\lfloor(h-1)/2\rfloor-1$ and $d=2r=(15/64)n-O(1)$. This exceeds the prior $.216515\,n$ direct-enumeration cutoff asymptotically.

Use the same raw word and stride, with $D$ restricted to the retained sites. The two raw limbs lie below $2h=a$. In the positive product the fixed bit $b$ occupies precisely the deleted middle carry site, since $b-h=12m$. Its copy at $b+h$ occupies an even guard position in the upper digit limb. Thus the low branch has the same $3r$ Boolean features, and its positive product is odd with bit $b$ set. For the high branch first omit the constant $T_a$ from its first-shift input. This fictional branch obeys the same guard calculation with complemented digits. Restoring $T_a$ changes its middle word only in the top $a$ bits, since $T_a$ is divisible by $2^{n-a}$. Here $b<n-a$, so the parity conditions for both negations survive. In the final output this extra high-branch error lies in the binary subspace $A_b(T_a^{\rm space})$ of dimension $a$, where $T_a^{\rm space}$ consists of all top-$a$ words. The image-span bound becomes $3r+a+4e\le60.5m< n$.

The carry sites now satisfy $j_i+b<n-e$ and $j_i+2b\ge n$. Read the XOR of low-branch output bits $j_i$ and $j_i+b$. Both lie below the final multiplier's uncertain band. Undoing the single relevant inverse-shift copy recovers the desired middle bit up to its known sign correction. The previous row-extension proof applies verbatim. These cubes have a specified hard partition. Their incidence in the tilted carry distribution is a separate question. [Both physical constructions](gadgets.csv)

**Boolean rectangles, field rank, and communication.** Write $L=2^r=\sqrt H$. The disjointness acceptance matrix is the $r$-fold tensor power of $\left(\begin{smallmatrix}1&1\\1&0\end{smallmatrix}\right)$ and has rank $L$ over every field. Its exact 1-rectangle cover number is also $L$. A rectangle can contain at most one pair $(x,\neg x)$, since for two distinct strings at least one cross pair intersects. One rectangle per row attains the bound. One-way deterministic communication is exactly $r$ bits with the second participant producing the answer, because the rows are distinct. Its binary multilinear polynomial $\prod_i(1+x_i y_i)$ has degree $2r$. Its real sign rank is at most $r+1$ by the score $1/2-\sum_i x_i y_i$.

**Incidences in an exact rectangle or hash-bucket index.** Charge one record for each endpoint in each pure accepting rectangle, with arbitrary overlaps. On the layer $|X|=|Y|=k=2r/5$ the optimal exponent of this charge is
$$
 (\sqrt5)^{r+o(r)}=H^{(\log_2 5)/4+o(1)}=H^{0.58048202\ldots+o(1)} .
$$
Use even $r$ divisible by ten for the calculation. Rounding gives the same rate. A pure rectangle has disjoint unions of active coordinates on its two sides. If one uses $t$ coordinates, the layer side sizes are at most $\binom tk,\binom{r-t}k$. Their product is maximized at $t=r/2$ by the decreasing ratio $\binom{t+1}k/\binom tk$. Consequently each endpoint record covers at most $\tfrac12\binom{r/2}k$ edges in the amortized count $|A||B|/(|A|+|B|)$. There are $E_k=\binom r{2k}\binom{2k}k$ disjoint pairs in the layer. At least $2E_k/\binom{r/2}k$ records are necessary. This holds in expectation times the recall probability for randomized collision buckets with zero false positives and constant recall on every disjoint pair.

The layer bound is sharp up to a polynomial. A uniformly chosen balanced coordinate partition gives a pure rectangle of two sides of size $B_k=\binom{r/2}k$. Symmetry makes its coverage probability $B_k^2/E_k$ for each disjoint pair. Taking $O(rE_k/B_k^2)$ independent rectangles gives positive probability of full coverage by the union bound, at cost $O(rE_k/B_k)$. If $v=2k/r$, Stirling gives the base-two exponent per $r$ as $v+\tfrac12 H_2(v)$, maximized at $v=4/5$ with value $\tfrac12\log_2 5$. Thus even the preprocessing incidences on this layer exceed the refined .555 budget. The bound lies below .6380. False-positive hash schemes and the target-average cost of the physical full cube remain open. [Exact finite layer counts](covers.csv)

**Real sign rank and Fourier approximation.** The signed parity matrix $S_{xy}=(-1)^{x\cdot y}$ has $SS^\top=L I$. Its real rank is $L$. The parity acceptance matrix $(S+\mathbf1\mathbf1^\top)/2$ also has full rank in every odd characteristic because $S^{-1}\mathbf1=e_0$ and $\det(I_L+e_0\mathbf1^\top)=2$. In characteristic two its rows span the constant and the $r$ coordinate functions, giving rank $r+1$. The signed matrix has strict sign rank at least $\sqrt L=H^{1/4}$, and its $2r$-variable Walsh spectrum contains **all $H$ coefficients**, each of normalized magnitude $2^{-r}$. Indeed summing first over $y$ gives the coefficient at $(s,t)$ as $2^{-r}(-1)^{s\cdot t}$. Orthogonality forces any $m$-coefficient Walsh approximation to have squared normalized error at least $1-m/H$. Restriction to $Y=\mathbf1$ gives parity on $r$ bits, so a real polynomial with uniform sign-function error less than one has degree at least $r$. A polynomial of smaller degree is orthogonal to that parity.

In a strict rank-$d$ realization write the signs as $\mathrm{sgn}(u_i^\top v_j)$. By a small perturbation put the row vectors in general position and normalize them. For $d<L$ minimize $\prod_i u_i^\top A u_i$ over positive definite $A$ of determinant one. For each $j$-dimensional subspace at least $L-d+j$ of the rows have projection norm at least a uniform $c>0$, by general position and compactness of the Grassmannian. Applying this to the leading eigenspaces shows the product is at least $c^{2L}\lambda_1^{L-d+1}\lambda_2\cdots\lambda_d=c^{2L}\lambda_1^{L-d}$, with eigenvalues in descending order. A minimizer exists. Differentiating the log product along $A^{1/2}\exp(tD)A^{1/2}$ for symmetric traceless $D$ gives $\sum_i \hat u_i\hat u_i^\top=(L/d)I$ for the normalized transformed rows. Apply the inverse transform to the columns and normalize them. Their signs are preserved. For the matrices $U,V'$ of unit row and column vectors respectively,
$$
 L^2/d=\sum_{ij}(\hat u_i^\top\hat v_j)^2
 \le\sum_{ij}|\hat u_i^\top\hat v_j|
 =\mathrm{tr}(U^\top S V')\le\|U\|_F\|V'\|_F\|S\|_{\rm op}=L^{3/2}.
$$
Hence $d\ge\sqrt L$, including the immediate case $d\ge L$. [Forster's spectral sign-rank theorem](https://doi.org/10.1109/CCC.2001.933877)

**Cost of guessing syndrome corrections.** On the disjointness construction the vector of the $r$ informative rows, after subtracting its constant, is $X\mathbin{\&}Y$. Its four-point difference based at zero is the same product, which takes all $2^r$ values. More generally take any rank-$s$ projection $R$ of these rows and allow arbitrary unary keys $\alpha(X),\beta(Y)\in\mathbb F_2^s$. If $D$ contains every residual $R(X\mathbin{\&}Y)\oplus\alpha(X)\oplus\beta(Y)$, compare $X=0$ and $X=\mathbf1$ at the same $Y$. Their residual difference ranges over the whole $\mathbb F_2^s$. Hence $1+\binom{|D|}{2}\ge2^s$. A binary correction *subspace* must be the whole space. For a target-independent palette and a uniform informative syndrome, explicitly reporting all pairs accepted by its union of unary keys costs in expectation
$$
 H|D|/2^s\ \ge\ H2^{-s/2}\ \ge\ H^{3/4}.
$$
This bound already grants free palette lookups. The conditioning on the informative syndrome matters. A uniform *full* target can disagree with a constant filler row and allow immediate rejection. A different split that groups $x_i,y_i$ together also changes the communication problem.

A projected target key that must survive *every* disjoint decomposition $S=T\sqcup U$, including empty pieces, must already be affine in the raw free bits. Writing the proposed key as $P(S)=a(T)\oplus b(U)$ and substituting an empty piece on each side gives $P(T\sqcup U)=P(T)\oplus P(U)\oplus P(\varnothing)$. Induction makes it affine in the individual bits. Every nonzero projection of the product rows has a nonzero mixed derivative. This exchange argument leaves room for selected representations whose admissibility depends on both pieces. [Earlier fixed-weight exchange analysis](../xsetseed_astra_w9_global/REPORT.md)

**Worst-target listing.** Without an additive output-size term the sharp worst-case cost on a cube is $\Theta^*(H)$. At $G=0$, $M=[I_n\mid I_n]$, $t=0$, every seed in any refined cube is a solution for any odd multipliers. Direct evaluation supplies the upper bound. The target-average and output-sensitive questions have different quantifiers.

**Sparse-list fine-grained consequence.** Given two lists of $m$ binary vectors of dimension $c\log_2 m$, choose $n=O(c\log m)$ with $r$ at least that dimension and pad with zeros. Use the disjointness observation. Form each list entry by evaluating the two middle words with the opposite string zero, subtracting the common base on one side. The refined cube makes these genuine unary modular summands. A worst-target sparse-list reporter taking $O^*(m^{2-\eta}+Z)$ for a fixed $\eta>0$ would decide bichromatic Orthogonal Vectors in strongly subquadratic time at every fixed $c$. For a decision upper bound, stop on a hit or when the guaranteed empty-instance time expires. A timeout certifies a nonempty instance. This conclusion holds even with the two invertible halves just constructed. It is OV-conditional for arbitrary **supplied sublists**. The proposed $H^{.555}$ and $H^{.6380}$ would correspond to $m^{1.11}$ and $m^{1.2760}$ on lists of size $m$. The physical full cube contains all $2^r$ strings on each side, and its row-preserving ordered structure is available to a solver. The reduction supplies no conditional lower bound on the target-average cost of enumerating that full cube. [OV conjecture and logarithmic dimensions](https://arxiv.org/abs/1709.05294)

## 6. Verification and remaining openings

All **189** sorted answer lists matched exhaustive search, including **4,377** answers and **20** empty lists. The oracles visited **408,411,456** points. There were 159 full-domain runs across every width from 12 through 24, 13 additional reduced-width physical cubes, and 17 native slices. The native oracles exhausted 5,771,264 points. For a raw domain the oracle evaluates both branches directly at every seed. For a native observation-graph slice it inverts the high branch and subtracts the stride, while the join verifies from the low branch. The matrix families include separately invertible halves, two singular halves of full joint rank, identical halves, a zero half, and structured low observations. The targets include 56 unplanted cases and a 4,096-answer zero-stride control. [All inputs are generated here](checks.py) · [All outputs and operation counts](solver.csv)

| Implemented join | Comparisons to exhaustive lists | Oracle points | Returned answers |
|---|---:|---:|---:|
| Theorem 1, full-domain band split or native raw slice | 44 | 101,445,632 | 55 |
| Theorem 1, individual refined cubes | 14 | 286,016 | 14 |
| Theorem 3a, unchanged high and low multiplier bits | 30 | 68,677,632 | 52 |
| Theorem 3b, signed low and top bands | 28 | 67,624,960 | 44 |
| Theorem 4, rational single band | 45 | 102,752,256 | 4,165 |
| Theorem 4b, rational low and top bands | 28 | 67,624,960 | 47 |

The C++ joins issue bucket or grid lookups and verify returned pairs. Another 927,808 component checks exhaust selected chart cosets for containment of the true middle word or directly recompute both middle sums on cross-list pairs. In addition, 88,268 physical gadget pairs were checked through width 512, with complete matrices and Walsh transforms at the smaller dimensions. On 74,156 of those pairs the signed base version independently checks both full predicates with invertible observation halves. The wider native gadget has binary disjointness rank 64. The guarded width-128 gadget has rank 256. The cyclic-rank audit checks all 84 targets across nine small group/matrix combinations. The dyadic saturation audit covers 22,478 word evaluations in 604 bands, and the arbitrary-$K_2$ low-row gadget has 64,512 pair checks. [Join implementation](audit.cpp) · [Physical ranks and pair counts](gadgets.csv) · [Cyclic Fourier support](spectrum.csv) · [Band audits](wall.csv)

The finite-width costs vary substantially. At $n=24$ the six-local-row forward join made 1,049,452 pair checks against 16,777,216 seeds. The mixed rational join with two singular halves made 702,038,016 checks at that width because multiple candidate labels reach the same leaf. On the native shared-direction slice at the full $k=15$ quarter-word-tail cut, Theorem 3a used 64 list records and 32,768 checks for 1,048,576 graph points. The native production-multiplier forward test at $p=8,r=16$ made 10,485,760 type probes and one pair check on a 4,096-seed slice. The measurements count logical operations. Native hardware speed remains unmeasured.

Reproduce from this directory with a C++20 compiler and standard-library Python 3. The driver reads the earlier exact rational LLL routine and the C++ code includes the earlier binary chart splitter. The audit retains sorted answers for comparison. Supplied-target mode streams the solutions and skips the brute-force reference. Pass the matrix family as `input` and the target argument as `t=VALUE`. Send one pair of left and right row masks per line on standard input, followed by the grid phases for an inverse join. The `supplied` driver gives an executable example for each of the six modes and checks all six streamed lists with an independent Python oracle. These six comparisons are additional to the table. All 33 cases at widths 12 and 64 also passed a build with undefined-behavior traps enabled. Use the cuts and the phase certificate for the corresponding theorem.

~~~sh
set -eo pipefail
TMPDIR="$PWD" g++ -std=c++20 -O3 -march=native audit.cpp -o .audit
python -B checks.py solve 12
python -B checks.py supplied
python -B checks.py solve | diff - solver.csv
python -B checks.py gadget | diff - gadgets.csv
python -B checks.py spectral | diff - spectrum.csv
python -B checks.py wall | diff - wall.csv
python -B checks.py cover | diff - covers.csv
~~~

For arbitrary dense multipliers and arbitrary full-rank observations, the remaining question is whether a complete reporter can use the *physical* full lists and a uniform full target in $O^*(H^{.555})$ per refined cube or $O^*(H^{.6380})$ per raw cube. The direct reporter depends on the exact low-row rank, which can vanish. The sparse-list reduction permits adversarially selected sublists and target. The palette bound conditions on the informative rows. An unrestricted reporter would need to exploit information beyond these interfaces.
