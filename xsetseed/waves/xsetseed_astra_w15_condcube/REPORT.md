# Wave 15B · Coupled difference strips, group OR and conditioned carry cubes

On the physical Wave 14B saddle family, a coupled reporter lists every seed in **$O^*(H^{0.548663})$ for every odd final multiplier** and every full-rank observation. A freely chosen dense half-word final multiplier gives **$O^*(H^{0.368006})$**. Allowing all the upper $c=\Theta(n)$ bits of the first multiplier to vary gives exponents **$0.551025$** and **$0.370368$**, respectively. These are single-cube bounds. The stride and the low first-multiplier bits in this construction are specified.

On the two production-width saddle cubes, conditioning the actual four-list boundary carries reduces the minimum degree of an exact extension of the syndrome to **at most four on every fiber**. Sums of triple-list tables represent every syndrome coordinate on every fiber. Seven-list fibers all admit affine extensions. In contrast, a single fixed transcript on a growing saddle cube contains $\mathrm{IP}_{15}$ across the first and last positional lists. Another growing four- or seven-list fiber requires degree $d-O(1)$ for each nonzero linear combination of four observed bits.

A separate **whole-domain** range join takes $O^*(2^{54n/64})$ when ten interior rows per 64 bits isolate the indicated windows and the final multiplier has an eight-bit-per-64 residue at precision $17n/64$. Here $K_1,G$ are arbitrary. Theorem 7 gives the rank-dependent bound for a supplied matrix, including purely mixed rows.

The uniform-target whole-domain bound for unrestricted odd $K_1,K_2$, stride and full-rank observation remains **$O^*(2^{113n/128})$**. In particular, the results below give no whole-domain improvement for every $K_1,G$ at short-multiplier height $h\ge 7.5n/64$. [Campaign](../../MATH_AND_WAVES.md) · [Refined carry cubes](../xsetseed_astra_w11_carrycube/REPORT.md) · [Shifted bands and dense cubes](../xsetseed_astra_w13_fullcube/REPORT.md) · [Adaptive flags](../xsetseed_astra_w14_adaptiveflag/REPORT.md) · [Modular saddle and unconditioned dissection](../xsetseed_astra_w14_dissection/REPORT.md)

Write $N=2^n$, $a=\lfloor(30n+32)/64\rfloor$, $b=\lfloor(27n+32)/64\rfloor$, $A_j(z)=z\oplus(z\gg j)$ and $F(u)=K_2A_b(K_1A_a(u))\bmod N$. The branch inputs are $u,u+G$, the middle words are $y_i=K_1A_a(u_i)$, the pre-final words are $w_i=A_b(y_i)$ and the outputs are $x_i=K_2w_i$. The target is $S(u)=M_Lx_L\oplus M_Hx_H$. $O^*$ suppresses polynomial factors. Algorithms are exact for each target. Expectations use a uniform target in the stated row space. A cube has $d$ free bits and $H=2^d$ vertices. Bit intervals are half open.

## 1. A coupled chart for the last multiplication

Wave 14A uses adaptive interval cells for phases of the inverse graph. On the physical family below the pre-final shift gives an exact arithmetic translate in each phase, which lets a carry enter the observation as a shared variable.

**Theorem 1 (two-bit carry hulls).** Fix the arithmetic difference $D=x_H-x_L\bmod N$. Let $x_L$ vary on one aligned box with known exterior and $w$ consecutive free bits $[s,s+w)$. Assume $2^{s+j}\mid D$, $0\le j\le w$, and put $m=w-j$. For $r$ observed rows and every even $0\le\lambda\le m$, all compatible $x_L$ can be streamed in uniform-target mean time
\[
 O^*\!\left(2^{\lambda/2}
       +2^{\,w+m-r-\lambda+\beta\lambda}\right),\qquad
 \beta=\tfrac12\log_2(2+2\sqrt2)-1.
 \tag{1}
\]
Working space is polynomial. Additional exact tests per returned word may include inversion to a seed, cube membership and the full observation. At $r=n$, optimizing gives $O^*(2^{\alpha(w+m-n)_+})$, where
\[
 \alpha=(3-2\beta)^{-1}=0.366508900892\ldots .
\]
For example, on the whole output word a **prescribed** $D\ne0$ costs $O^*(2^{\alpha(n-\nu_2(D))})$, for arbitrary $K_1,K_2,G,M$. With $D=0$ the mean cost is polynomial.

*Proof.* The first $j$ free bits have identical left and right values. Starting above them, guess the outgoing carry of each of $\lambda/2$ two-bit digits. For fixed incoming carry $i$ and constant digit $g$ the output digit is $z+g+i\bmod4$. This is binary affine in the two raw bits of $z$. Its low bit is the raw low bit XOR a constant, and the high bit has the additional linear term $((g+i)\bmod2)z_0$. The domains for the two outgoing carries are the intervals of lengths $4-g-i$ and $g+i$ at opposite ends of $[0,4)$. Replace each by its affine hull. Lengths $0,1,2,3,4$ become $0,1,2,4,4$. The length-two intervals are aligned.

On the remaining $m-\lambda$ bits give each outgoing carry an independent Boolean variable. The incoming carry determines the current XOR, so this relaxed word pair is affine. Above the box, the fixed upper digit has two possible translates indexed by the last carry, again an affine function of one bit. Solve the observed binary system by elimination. Check $x_H=x_L+D\bmod N$ and the guessed last traced carry. A wrong carry before the word ends flips the first subsequent output bit for that carry. The last carry check also handles overflow beyond the word. Every genuine pair has one true trace. Equivalently, all the guessed boundaries may be checked explicitly at a leaf.

The transition matrices counting padded choices of the two input bits, with incoming carry indexing rows, are
\[
 \begin{pmatrix}4&0\\4&1\end{pmatrix},\
 \begin{pmatrix}4&1\\2&2\end{pmatrix},\
 \begin{pmatrix}2&2\\1&4\end{pmatrix},\
 \begin{pmatrix}1&4\\0&4\end{pmatrix}.
\]
Their exact worst growth per two-bit digit is $2+2\sqrt2$. For a row state with sorted entries $x\ge y$, let the optimal remaining value be $A\max+B\min$, $A\ge B\ge0$. The fourth update gives sorted entries $(4x+4y,x)$. Its weighted score dominates the first update $(4x+4y,y)$, the second $(4x+2y,x+2y)$, and the third $(2x+4y,2x+y)$. Digit reflection handles reversed inputs. The new weights are $(4A+B,4A)$. Starting at $(1,1)$, the maximal totals from carry zero are $1,5,24,116,560,\ldots$, with recurrence $v_{k+2}=4v_{k+1}+4v_k$. This proves the growth constant and its attainability.

There are at most $2^{\lambda/2}$ systems. Relative to $2^\lambda$ raw choices their total padded mass costs $O(2^{\beta\lambda})$. Include the other $w-\lambda$ raw bits and the $m-\lambda$ relaxed carry variables. Each assignment hits one of $2^r$ targets, even when the relaxed matrix has a kernel. This gives (1) including unsuccessful candidate checks. At $r=n$ the balancing even cut is within $O(1)$ of $(w+m-n)_+/(3/2-\beta)$ and lies in range up to rounding. ∎

**Theorem 2 (every final multiplier on a physical saddle).** Write $n=64t$, $L=n-a-b=7t$, $\rho=(1-1/(2\cdot2^{113/128}-1))/2$, and $c=(\rho n-20t)/2+O(1)$ rounded to an integer. Put $h_0=b+c$, $A=h_0-L$, $U=[0,c)\cup[L,h_0)$ and identify masks with their integers. The stride is $G=(N-1)\mathbin{\rm xor}U$, the raw cube consists of all words supported on $U$, and $d=A+c=20t+2c$. Let $K_1\equiv1\bmod 2^{n-e}$ for $0\le e\le c$. Suppose $K_2\equiv q\bmod 2^{n-L}$, $q$ positive odd, $q\le 2^h$. The upper $L$ bits of $K_2$ are arbitrary. Define
\[
 w=\min(n-L,A+h),\qquad m=(w-A)_+ .
\]
For every full-rank $M$ the full-cube time is
\[
                     O^*\!\left(2^{e+c+\alpha(w+m-n)_+}\right). \tag{2}
\]
The same formula applies to the wide $0\le c\le a-b$ construction when $n-e-b\ge h_0$. The exact finite cuts use the actual rounded shifts.

| Final multiplier promise on the saddle | Exponent per $t$ at $e=0$ | Exponent in $H$, $e=0$ | Exponent in $H$, $e=c$ |
|---|---:|---:|---:|
| $q<2^{15t}$ | $0.047471$ | $0.002363$ | $0.004725$ |
| $q<2^{32t}$ | $7.395048$ | $0.368006$ | $0.370368$ |
| Every odd $K_2$ | $11.025340$ | $0.548663$ | $0.551025$ |

![Saddle-cube time exponent as final-multiplier height grows](saddle.png)

*Proof.* The raw addition has zero carries and every free position is below $a$. This is a whole refined trace. At $K_1=1$, the middle words are $u$ and $T_a+U-u$, with $T_a$ the top-$a$ ones word. Write $P=A_bA_a$. The pre-final words are $v=A_b(u)$ and $v+C$, $C=P(G)$ divisible by $2^{h_0}$. Indeed $P(N-1)$ equals $[L,h_0)$ below $h_0$, and $A_b(U)=[L,h_0)$ there since its two low copies cancel. $A_b$ permutes the words supported on $U$. In particular $v=\xi+2^L z$, $0\le\xi<2^c$, $0\le z<2^A$.

Fix the low $e$ raw bits. Both first-shift words have fixed low $e$ bits and fixed top $e$ bits. Changing the high $e$ bits of $K_1$ only changes their products on the top $e$ bits by fixed translations. After $A_b$ these changes lie above $h_0-1$ and are constant in the phase. Thus the two pre-final words are $v+B_L,v+B_H$ with $2^{h_0}\mid B_i$. One evaluation of each branch at the phase base supplies both offsets. The physical outputs obey the **exact** difference $D=K_2(B_H-B_L)\bmod N$. For fixed $\xi$ the left output is a fixed translation of $2^L qz$. Its reduced digit lies in at most two aligned $w$-bit blocks, or in the entire reduced word. Both the addend and the difference are retained through the matrix join. Apply (1) with $s=L$, $j=\min(w,A)$. On each returned word recover $u$ using the odd inverses and inverse XOR shifts, check the cube, phase, $\xi$ and the original observation. Use distinct left blocks after wrap. These tests give each seed a unique emission. Summing the $2^{e+c}$ choices proves (2).

Numerically $c/t=0.047470982705\ldots$. In the half-word case $w+m-n=20t+c$. For an unrestricted multiplier the entire reduced word gives $w+m-n=30t-c$. Substitution yields the table, rounded upwards. A fixed-rank projection can be used in (1) before the final full test. The arbitrary first-multiplier case of Theorem 1 requires a supplied arithmetic difference or another way of covering the true differences. Theorem 2 obtains that cover from the specified trace. [Solver and direct oracles](strip.py)

### What overlapping independent bands lose

**Theorem 3.** Set $D_0=n-\delta$, $s=D_0-2b\ge0$. In both raw output and pre-final word vary the top $\delta$ bits and two digits at $s,s+b$, of widths $k$ in the output and $\ell$ in the pre-final word. Assume the bands are disjoint, $\delta\le\ell$, and $s+\ell\le b$. If the lattice
\[
 \{(u,v)\in\mathbb Z^2:v\equiv K_2u\bmod 2^b\}
\]
has no vector with $0<|u|<2^\ell$, $|v|<2^k$, every incident pair of exterior labels contains exactly $2^\delta$ words. There are exactly **$2^{n-\delta}$** links in either direction. The same count holds for the exterior of the middle word after inverse shifting.

*Proof.* Differences of words in one pre-final coset, below the top orbit, are $2^s(u_0+2^bu_1)$ with $|u_i|<2^\ell$. A common output label gives $2^s(v_0+2^bv_1)$ with $|v_i|<2^k$. Reduce their multiplication relation first modulo $2^b$ after dividing by $2^s$. The lattice condition forces $u_0=v_0=0$. Divide by $2^b$ and repeat. Only the top digit remains, and odd multiplication permutes it. The pre-final mask is closed under right shifts by $b$, so $A_b$ induces a bijection of its exterior labels. This proves the exact count.

Every $2^{h-1}\le K_2<2^h$ satisfies the condition if $k\le h-1$ and $h+\ell\le b$, by integer spacing before wrap. If the low $b$ bits are uniform odd and $k<b$, the failure probability is at most $(2^\ell-1)2^{k+1-b}$. For positive $u$ with $\nu_2(u)=i<k$, the residue is uniform on the valuation-$i$ layer and exactly a $2^{k+1-b}$ fraction has centered magnitude $<2^k$. A larger valuation $i<b$ cannot pass. Union over positive differences. Thus the same result applies with **any prescribed high bits** above a free dense low half. It also applies to a uniformly chosen half-word-length short multiplier when $n/2>b+1$.

For example take $\delta=7.5t$ and $k=\ell=9t$ at even $t$. Explicitly building these shifted-band links costs $2^{56.5t}$ per branch for **every** short multiplier of height $9t+1\le h\le18t$, and with probability at least $1-2^{1-9t}$ at $h=32t$. Invertible observation halves expose all cosets on each target. This prices independent incidence construction even with the overlapping shifts and exact local rational strip. The coupled difference in (1) uses information absent from this index. [Exhaustive incidence counts](mirror.csv) · [Verifier](mirror.py)

## 2. Group OR depends on which input varies

Partition each party's assignments into groups of size $s_0=2^f$. There are $B=H/m_0$ group pairs, $m_0=s_0^2$ vertices per pair. An entry of the group table asks whether the given group pair contains the target. The following statements specify the inputs and preprocessing being priced.

**Theorem 4 (injective cube).** If $S$ is injective, the OR of the $m_0$ point indicators in a group is their **ordinary sum over every field**, even on a planted block. At most one summand can be one. As a function of promised indicator inputs this has degree one when both outcomes occur. With a fixed attained target the group-by-group communication matrix has one nonzero entry, hence rank one over every field. With binary group identifiers of total length $D=\log_2 B\ge1$, its exact multilinear degree is $D$. Its minimum pointwise two-sided error over $\mathbb F_2$ at degree $j$ is
\[
 \frac{2^{D-j}-1}{2^D+2^{D-j}-2},\qquad 0\le j\le D .
\]
For perfect recall it is $(2^{D-j}-1)/(2^D-1)$. Here the representation may know the planted group. Over any fixed prime field the probabilistic degree is $\Theta_p(\min(D,1+\log(1/\epsilon)))$ for $\epsilon\le1/3$. Over the reals the binary-ID problem is exactly the probabilistic degree of $\mathrm{OR}_D$ by complementation and bit flips.

*Proof.* The predicate on the IDs is equality to one word. Its exact multilinear polynomial is a product of $D$ literals. A nonzero degree-$j$ multilinear polynomial has support at least $2^{D-j}$ over every field. Induct on a variable of a highest-degree monomial. Wherever its derivative is nonzero, at least one of the two slices is nonzero. A random approximant that succeeds at the marked point with probability $\ge1-\epsilon$ thus makes at least $(1-\epsilon)(2^{D-j}-1)$ false entries in expectation. Compare with $(2^D-1)\epsilon$. A uniform codimension-$j$ binary flat through the point attains the one-sided bound by symmetry. Mixing its indicator with zero attains the two-sided bound. In characteristic $p$, multiplying independent factors $1-L^{p-1}$ for random linear forms through the point gives error $p^{-k}$ with $k$ factors. The same support lower bound supplies the fixed-prime order. Empty targets have a zero matrix. ∎

There is an exact finite error formula for binary IDs over arbitrary $\mathbb F_p$ and $\mathbb R$, including when the binary-flat construction is unavailable. Put the planted point at zero. For each subset $C$ of the $2^D$ input IDs, retain it iff the degree-$j$ monomial matrix restricted to $C$ has unchanged rank on adjoining the true label column. Write $v_{C,k}=|C\cap\{|x|=k\}|/\binom Dk$. Then
\[
 \epsilon^*_{D,j}
 =1-\min_{\nu\ge0,\ \sum_{k=0}^D\nu_k=1}\ \max_{C\ {\rm retained}}\sum_{k=0}^D\nu_k v_{C,k}.
\]
The rank test is precisely interpolation on $C$. Every deterministic polynomial's full success set passes the test, and every retained $C$ has a polynomial succeeding at least on $C$. Random coordinate permutations make every layer uniform. Finite minimax between success sets and input layers gives the formula. Over the reals all rank tests are rational. This formula is exponential in the number of IDs before eliminating dominated profiles. At $D=3,j=1$ the exact errors are $3/10$ in characteristic two and $5/16$ over $\mathbb F_3,\mathbb F_5,\mathbb R$. [Exact rational minimax solver](singleton.py) · [Finite optima](singleton.csv)

If **one row is a group pair and one column a full target**, the exact rank is instead $B$ over every field. Each row is nonzero, and the row supports are disjoint. This all-target matrix admits pointwise probabilistic rank at most $\lceil1/\epsilon\rceil$: hash each group independently into that many colors, test equality to the color of the target's true group, and give unattained targets zero columns. Its table as a function of an arbitrary injection can have
\[
       \frac{(2^n)!}{(2^n-H)!(m_0!)^B}
\]
different values by choosing disjoint labeled group images. A universally decodable exact index for this black-box model needs the logarithm of that count in bits. More directly, an always-correct value-oracle algorithm must inspect all $H$ points on an empty target with no preprocessing. One uninspected value could be replaced by the missing target while preserving injectivity. Empty targets have uniform probability $1-H/2^n$. The succinct physical mixer supplies additional information. These rank and degree identities alone cannot price finding the planted group or evaluating its labels.

**Theorem 5 (projected group discovery).** Fix any injective physical cube and any partition into equal-size blocks. Choose an independent uniform rank-$r$ projection $\pi:\mathbb F_2^n\to\mathbb F_2^r$ and a uniform projected target. For every block,
\[
 \frac{m_0}{2^r(1+(m_0-1)\gamma)}
 \ \le\ \Pr[\text{block live}]\ \le\ \min(1,m_0/2^r),
 \qquad \gamma=\frac{2^{n-r}-1}{2^n-1}. \tag{3}
\]
An interface that writes all $B$ decisions and scans each live block, even with a free exact OR index, has sharp mean charge
\[
 \Theta\!\left(H/m_0+H\min(1,m_0/2^r)\right).
\]
Optimizing the group size gives $\Theta(\max(1,H/2^{r/2}))$ up to constant rounding for balanced parties. To reach $H^\theta$ it needs $r\ge2(1-\theta)d-O(1)$, or **$0.890d$** at $\theta=.555$ and **$0.724d$** at $\theta=.638$. For a prescribed projection the exact scan mean is $m_0\sum_B|\pi S(B)|/2^r$.

*Proof.* If $X$ counts matches in one block then $\mathbb E X=m_0/2^r$. Each distinct pair collides under the projection with probability $\gamma$ by kernel symmetry. Hence $\mathbb E X^2=m_0(1+(m_0-1)\gamma)/2^r$. Cauchy–Schwarz and the first moment give (3). Since $\gamma\le2^{-r}$, its endpoints differ by at most a factor two. Sum the costs and balance $m_0$ with $2^{r/2}$, capped by $H$. The fixed-projection formula counts the actual nonempty target labels. The argument permits many preimages and uses no independence of collisions within a block. ∎

On the injective native production cube, groups freeing four bits per party have 4,096 blocks of 256 vertices. The fixed low-eight projection requires exactly 663,434 mean scanned vertices with the perfect index. The low-sixteen projection requires $1{,}046{,}530/256$, in addition to writing the 4,096 decisions. [Exact postings for both native cubes](groups.csv)

**Theorem 6 (group OR on the modular saddle).** On a literal $\mathrm{IP}_{15}$ minor of length $k+f$, let groups free the same $f$ interaction coordinates in both parties. For a fixed residue target $v$, the exact group OR on the remaining $k$ bits per party is
\[
 g(|X\mathbin{\&}Y|),\qquad
 g(l)=[\,v-l\bmod15\in\{0,\ldots,f\}\bmod15\,].
\]
It is constant one for $f\ge14$. For $f<14$, its pointwise probabilistic degree over **every prime field and $\mathbb R$** is $\Theta(\min\{k,\sqrt{k\log(1/\epsilon)}\})$ for $0<\epsilon\le1/3$ as $k$ grows. Its bounded-error communication is $\Theta(k)$ for $f<14$. Its exact rank in any field and exact degree in the raw group IDs are respectively
\[
 \sum_{\substack{0\le j\le k\\a_j\ne0}}\binom kj,\qquad
 2\max\{j\le k:a_j\ne0\},\qquad
 a_j=\sum_{l=0}^j(-1)^{j-l}\binom jl\,g(l).
\]
The zero function on a small empty restriction has rank zero and a constant representation.

*Proof.* The freed intersection attains every weight from zero to $f$. For the rank, expand in monomials of $z_i=X_iY_i$. Boolean Möbius inversion gives $a_j$ on every size-$j$ subset. The evaluation matrix is the subset zeta matrix times the coefficient diagonal times its transpose. Zeta is unit triangular over $\mathbb Z$, proving both formulas in every characteristic.

For a nonfull cyclic interval its 15 translates distinguish all residues. Otherwise a nonzero translation would stabilize it, although the interval has a unique transition from zero to one around the cycle. One can therefore test residue zero by the conjunction of the 15 translated windows or their complements, selecting the truth pattern at zero. Use 14 spare interaction sites to implement any shift by fixed intersections. Conversely a window is the sum of the disjoint residue indicators. Composing the approximants a constant number of times, with error $\epsilon/15$, transfers the exact-residue probabilistic-degree upper and lower orders. Constant-error amplification by a fixed-degree multilinear majority costs a constant factor even for erroneous non-Boolean values, since fixing a correct majority makes the extension constant. The base order for exact residue follows from the symmetric-function probabilistic polynomial on the $k$ ANDs and the MOD-3/MOD-5 lower bound obtained by pinning one party and repeating variables. For characteristic zero, solve each successful entry pattern over the rationals and reduce all finitely many representatives modulo one large prime. The uniform positive-characteristic lower bound applies. [Exact-residue theorem and proof](../xsetseed_astra_w14_dissection/REPORT.md) · [Symmetric-function lower bound, Lemma 9](https://arxiv.org/abs/1910.02465)

For the communication lower bound, a protocol for any nonfull window gives an exact-residue protocol with bounded error by the same constant number of padded calls and amplification. Exact-residue protocols in turn test each possible residue on $k-O(1)$ sites. Amplify to sufficiently small constant error, then fix coins for each residue to bound average error on the uniform input pair. Weight their Boolean matrices by the corresponding cubic roots of unity and add. The resulting matrix has rank at most $15\cdot2^{O(C)}$ for a $C$-bit protocol and squared Frobenius error below $4^{k-O(1)}/2$ on the remaining sites, using $|\sum e_j|^2\le15\sum|e_j|^2$. On $l$ sites the true character matrix is $\bigl(\begin{smallmatrix}1&1\\1&\exp(2\pi i/3)\end{smallmatrix}\bigr)^{\otimes l}$, with squared operator norm $3^l$ and squared Frobenius norm $4^l$. A rank-$R$ approximation captures at most $R3^l$ squared energy. Hence $C=\Omega(k)$, and sending one party's bits suffices. Section 4 embeds this minor in one carry transcript. ∎

**Factored all-block reporter.** On the whole nominal modular family of Theorem 2 at $K_2=15^{-1}\bmod N$, $S$ has an explicit label for each residue $v\bmod15$. Indeed $x_L=(v+jN)/15$, $j=-vN^{-1}\bmod15$. Above bit $h_0-1$ its digit is $\lfloor j2^{n-h_0}/15\rfloor$, independent of $v$ in the fiber. The right translate has the same low $h_0$ bits. Take $M_H=I$ and $M_Lx=x\oplus(x\gg(n-4))$. Its bottom nibble reveals $j$ when $h_0\le n-4$, so the labels are distinct. On raw inputs each pair $(u_i,u_{b+i})=(x,y)$ contributes $2^i(x\oplus y)+2^{b+i}y$ to $v$ and every singleton contributes one bit weight.

For **any coordinate subcube groups**, fix the group IDs and sum the allowed local residue sets in $\mathbb Z/15$. Each update ORs rotations of one 15-bit mask. This is a width-15 Boolean branching program after the local input choices are fixed. A full or projected target selects a subset of the 15 labels. Suffix reachability emits all compatible assignments, with at most polynomial work per group and emitted seed, since every live prefix has an emitted descendant. For $r$ retained rows the total expected work is $O^*(H/m_0+H/2^r)$, or $O^*(1+H/2^r)$ treating the cube as one group. This reaches $H^\theta$ at $r\ge(1-\theta)d$, including projections with many actual preimages. It exhibits a direct arithmetic alternative to the explicit-monomial charge and the live-block scan in (3). [Factored implementation and all-target support comparisons](groups.py) · [Projection counts](groups.csv)

## 3. Interior rows with arbitrary first multiplier and stride

**Theorem 7 (short final residue on an interior window).** Take an output bit window $[s,s+p)$ in each branch, $c_0=s+p\le\min(a,n-b)$. Let $r=n-\operatorname{rank}(M_{\rm exterior})$, using all columns outside both windows. Suppose $K_2\equiv q\bmod 2^{c_0}$ with $q>0$ odd, and set $J=\min(q,2^s)$. Assign all raw positions with residue modulo $a$ below $c_0$ to list A, the rest to B. If A owns $v$ raw bits, the complete **whole-domain** uniform-target bound for every $K_1,G,M$ is
\[
 O^*\!\left(2^v+2^{n-v}+2^{2p-r}
                 +2^{v+2p-r}J^2+2^{n-r}\right).             \tag{4}
\]
On a supplied positional slice of dimension $d$, count only free bits in $v$ and replace $n-v,n-r$ by $d-v,d-r$ in the two list and candidate terms. More generally on an integer-affine refined cube one may use any split making both B coefficients divisible by $2^{c_0}$, with the constant assigned to A. An exact sufficient per-cube $H^\theta$ certificate, up to logarithmic terms, is
\[
 v,\ d-v,\ v+2p-r+2\log_2J,\ d-r\ \le\ \theta d .
\]

*Proof.* Guess the carries of $u+G$ at the bounded number of ownership boundaries. Each list computes the owned digits of each branch, respecting the guessed outgoing carries. Shifting by $a$ preserves ownership of every surviving bit. Consequently $y_i=A_i+B_i\bmod N$, and $2^{c_0}\mid B_i$ on both branches. Each raw point has one compatible boundary transcript. The same decomposition follows directly from the refined integer coefficients when their valuations suffice.

Quotient by the exterior column span. Elimination lists exactly $2^{2p-r}$ allowed pairs of interior output digits. For a prescribed digit $z$, the admissible low-$c_0$ words $W$ before multiplication satisfy
\[
 z2^s+j2^{c_0}\le qW<(z+1)2^s+j2^{c_0},\qquad 0\le j<q .
\]
These are at most $q$ integer intervals. Alternatively invert the $2^s$ permitted low output words separately. The cheaper description gives $O^*(J)$ disjoint aligned dyadic pieces. For a fixed A record put $A_0=A_i\bmod2^{c_0}$ and $A_b'=(A_i\gg b)\bmod2^{c_0}$. If $\kappa$ is the carry into bit $b$ of $A_i+B_i$, the exact index digit must obey
\[
        (B_i\gg b)\bmod2^{c_0}=(W\mathbin{\rm xor} A_0)-A_b'-\kappa
                       \pmod{2^{c_0}} .
\]
XOR with a fixed word maps an aligned dyadic block to an aligned dyadic block. Translation gives at most two ordinary intervals after wrap. Build a static orthogonal range index on the two B digits. A segment tree on the first sorted digit and sorted second-digit arrays at its nodes answer a rectangle in polylogarithmic time plus its outputs. The $J^2$ factor pays only for issuing rectangle queries. For fixed true list records and a pair of guessed carries, their digits specify one projected syndrome. The dyadic pieces within each digit preimage are disjoint. On averaging the target, at most $4\cdot2^{n-r}$ candidate occurrences return, **including false boundary guesses into $b$**. Check the actual two carries, then the original equations. This proves (4) and its slice version. [One-sided divisibility](../xsetseed_astra_w13_densetile/REPORT.md) · [Range solver](interior.py)

**Example.** At $n=64t$, take $s=12t$, $p=5t$, $q<2^{8t}$ at precision $17t$, leaving the upper $47t$ multiplier bits arbitrary. With $r=10t$ one has $v=38t$. The lookup and candidate exponents both equal **$54t$ as upper bounds**. A full-rank matrix realizing this takes one singleton on each window bit of each branch, then reverse-pairs the coordinates $[0,7t)\cup[17t,64t)$ across the two branches. Both half-ranks are $59t$. The low-prefix row rank at $15t$ is just $6t$, since none of the reverse pairs are supported on the two low prefixes. Arbitrary invertible row mixing preserves these ranks. Formula (4) gives a matrix-dependent interior extension beyond the $7.5t$ short-height threshold. It makes no optimality assertion against other interior-row solvers. [Whole-domain runs](interior.csv) · [Purely mixed window rows](mixed.csv)

## 4. Exact dissection inside a boundary transcript

For $p=4,7$ use $p$ consecutive raw lists at $\lfloor id/p\rfloor$ and word limbs at $\lfloor in/p\rfloor$. The four transcript components are the internal carries of the two middle sums and two final sums. The first middle list includes the constant. Every other list uses its unsigned modular difference from the base. The final summands are $K_2(w\mathbin{\&}\mathrm{limb}_i)\bmod N$. The carry entering bit $t$ is $\lfloor\sum_j(v_j\bmod2^t)/2^t\rfloor$.

For a fiber $C$, build a binary matrix $P$ with rows indexed by its actual points. For list-table arity $k$, a column indicates one value of one $k$-list subtuple. For degree $k$, columns evaluate the raw monomials of degree at most $k$. Let $Y$ have the actual syndrome bits as columns. The exact obstruction rank is
\[
                     \operatorname{rank}[P\mid Y]-\operatorname{rank}P .
\]
Indeed a projected row is exactly representable iff its column combination is zero in the quotient by $\operatorname{col}P$. The minimum degree of an extension of the whole syndrome is the first degree with obstruction zero. This definition assigns no value outside $C$.

**Complete native measurement.** The arithmetic uses the production multipliers, the production or alternating stride, and $M=[I\mid\mathrm{bitreverse}]$. On the corresponding unconditioned cubes the syndrome has vector degree 20 and every nonzero projection requires a joint term across every positional partition into 2–13 lists.

| Stride and lists | Fibers by exact extension degree $0,1,2,3,4$ | Fibers with positive unary obstruction | Positive pair obstruction | Positive proper-subtuple obstruction |
|---|---|---:|---:|---:|
| Production, 4 | 7,632 / 16,534 / 7,520 / 987 / 71 | 4,823 | 12 | **0** |
| Alternating, 4 | 3,497 / 10,085 / 5,358 / 1,136 / 111 | 4,139 | 33 | **0** |
| Production, 7 | 1,036,854 / 5,766 / 0 / 0 / 0 | **0** | 0 | 0 |
| Alternating, 7 | 1,041,121 / 3,692 / 0 / 0 / 0 | **0** | 0 | 0 |

In the four-list production case the twelve pair-table defects are $1$ (six fibers), $7,15,33,63$, and $64$ (two fibers). The alternating case has 16 fibers of pair defect 64. In those fibers **no** nonzero projected syndrome is a sum of pair tables. The production and alternating four-list fibers with full affine syndrome span contain **773,688** and **848,774** vertices respectively. A dissection that scans a fiber whenever its affine syndrome hull contains the target scans at least those populations on **every** target, even after arbitrary row projection. Both counts exceed $H^{.638}$ by two orders of magnitude. Seven-list affine hulls are small, but visiting each realized transcript requires over a million visits on each cube. These are finite costs for the specified interfaces. Constructing all the interpolation tables here used all $H$ vertices. [Native and reduced histograms](conditioned.csv) · [Carry reconstruction](condition.py) · [Restricted interpolation](fiber.cpp)

### A modular predicate survives on one transcript

**Theorem 8.** There is a sequence of physical cubes of dimension $d=\rho n+O(1)$ with $K_1=1$, dense $K_2=15^{-1}\bmod N$, and two invertible observation halves such that one fixed four-list transcript, and also one fixed seven-list transcript, contain the **same** literal $\mathrm{IP}_{15}$ minor on $R=\Theta(n)$ bits per party. The encodings use only the first and last positional lists of either partition. All final limb-boundary carries on both branches are zero. Thus even supplied boundary carries allow $\Omega(R)$ randomized communication and $\Omega(\min(R,\sqrt{R\log(1/\epsilon)}))$ probabilistic degree for a full physical target.

*Proof.* Use Theorem 2 with $t$ a multiple of 28 and $c$ the nearest multiple of four to its saddle value. All limb boundaries and the endpoints of the runs of $C=P(G)$ are multiples of four. The latter follows from $P(N-1)=[n-a-b,n-a)\cup[n-b,n)$ and $A_b(U)=[L,h_0)$. In particular each limb of $C$ is divisible by 15. The low paired sites $[0,c)$ lie in the first raw list and first word limb. Their partners $[b,b+c)$ lie in the last raw list and entirely within one word limb of both partitions, since $b+c<3n/7$ and $16t<b<b+c<32t$ for large $t$.

Reserve the bottom nibble and its upper partner, setting both to all ones. Use multiples of four $4,8,\ldots<c$ in disjoint triples $(i,k,l)$. Choose
\[
 R=15\left\lfloor\frac{|\{i:4\le i<c,\ 4\mid i\}|}{45}\right\rfloor .
\]
On a triple encode the lower bits as $(X,1-X,0)$ and the upper bits as $(Y,0,1-Y)$, with remaining raw bits zero. Only local literals and their complements are used. The three low bits of $w=A_b(u)$ contribute $2-2XY\bmod15$. The upper three contribute $2^b\bmod15$. Summing, $w\equiv-2\sum XY\bmod15$. Its upper active word limb is a multiple of 15 because $15\mid R$. The reserved two nibbles also contribute zero modulo 15. The right pre-final word is $w+C$, with disjoint supports. For the observation of Theorem 6 the target $S(0)$ therefore tests exactly $\mathrm{IP}_{15}$.

For clarity, if all but one of the input limbs of a word $z$ are multiples of 15, its final boundary carries are zero. A divisible limb contributes its ordinary quotient by 15, supported within the same limb. At a boundary $k$ above the exceptional limb, let $j\in[0,14]$ satisfy $15x=z_{\rm exc}+jN$. The residue of the exceptional contribution below $k$ is $(z_{\rm exc}+l2^k)/15$ for $0\le l\le14$. Adding the other low limbs divided by 15 gives at most $(14\cdot2^k+(z\bmod2^k))/15<2^k$. At boundaries below the exceptional limb its contribution vanishes. This proves the assertion on both branches.

The left middle sum has disjoint nonnegative raw parts. The right middle word is $T_a+U-u$. Every nonfirst list subtracts its own raw word from zero modulo $N$. At boundary $k$ the resulting carry is exactly the number of nonfirst lists whose raw word is nonzero below $k$, since $U$ contains all raw bits and there is no borrow in subtracting them from $T_a+U$. Only the last list can count here. Its upper reserved nibble makes that status constant at each boundary. This proves both transcript claims. Theorem 6 at $f=0$ gives the lower bounds. The modular dynamic program still reports on this family in polynomial uniform-full-target mean time. ∎

The same conditioned lower bound permits arbitrary top $e$ bits of $K_2$ for $e$ the largest multiple of four at most $c/4$. Use active sites beginning at $\max(4,e)$ and keep the paired reserved nibbles. Both have identical bits, so their low XOR vanishes. Both pre-final words, and each of their limb summands, are divisible by $2^e$. Thus changing those multiplier bits preserves each individual summand and its carries. The revised triple count still gives $R=\Theta(n)$.

**Theorem 9 (within-limb degree and all-list obstruction).** For $p=4$ or $7$ there is an entire growing refined cube of dimension $d=7t$ with the same dense $K_2$, on which one transcript has the following property. **Every nonzero linear combination of the four low syndrome bits has extension degree at least $d-(p-1)-4$ on that fiber**, and none is an XOR of arbitrary tables on proper subsets of the $p$ lists. The resulting obstruction rank on those four columns is exactly four.

*Proof.* At $n=64t$, take $t$ a multiple of 112, $U=[19t,26t)$, $G=(N-1)\mathbin{\rm xor}U$, and $K_1=1$. This whole free interval is below $a,b$ and interior to one word limb in both partitions. Here $w_L=u$, $w_H=u+C$, $C=P(N-1)\mathbin{\rm xor}U$, with zeros on $U$. Its runs have nibble-aligned endpoints, and all other limbs are divisible by 15. Pin one raw bit to one in each nonfirst list. By the preceding carry calculation the resulting $(d-p+1)$-dimensional subcube lies in one transcript.

Both branch outputs have bottom nibble zero before the shear, since their input words are divisible by $2^{7t}$. The observed bottom nibble therefore equals the top nibble of $x_L=(u+jN)/15$, namely $j=-uN^{-1}\bmod15$. This uses $u<N/16$. Any nonzero binary row on that nibble gives a nonconstant function of $u\bmod15$, since $0,1,\ldots,14$ affinely span four bits.

Reserve four consecutive unpinned raw bits in one list and differentiate in **every** other unpinned bit. On a cyclic residue function the $i$th difference acts by $1+T^{2^i}$, where $T$ translates residues by one over $\mathbb F_2$. Its kernel consists of constants because $2^i$ is a unit modulo 15. It is invertible on the zero-sum subspace, which complements the constants since 15 is odd. The product of all these operators preserves a nonzero zero-sum component. The four reserved bits attain all residues, so the derivative is nonzero at some base. Its order is $d-(p-1)-4$ and it differentiates at least once in every list. Every proper-subtuple sum vanishes under this derivative. This proves both claims on the subcube and hence on its whole containing fiber. The trivial degree upper bound is $d$, making the degree bound sharp to an additive constant. ∎ [Physical counterexamples and integer rank checks](hard.py)

In this all-list example the upper $19t$ bits of $K_1$ and upper $7t$ bits of $K_2$ may both be prescribed arbitrarily. Both first-shift words are divisible by $2^{19t}$ at the base, single-list points and full points. Both pre-final words are divisible by $2^{7t}$, as are their separate limb terms. The nominal products and all boundary carries therefore persist.

## Verification and remaining openings

**All 214 main solver answer lists matched their exact references**, recovering 1,929 seeds across the runs. There were 99 empty lists. Ten additional checks used the public seed-stream entry points, including a 4,096-answer zero-stride target. The group reporter independently matched **19,592** full or projected block answer lists.

| Audit | Comparisons or domains | Verified work |
|---|---:|---|
| Coupled strip and fixed-difference solvers | 180 answer lists, 94 empty | 36,837,056 reference points, 1,072,770 relaxed assignments, 1,880 emitted seeds |
| Interior solver, isolated window rows | 22 answer lists | Every width 12–24 scanned over the whole seed domain, plus a native $2^{20}$-seed slice. 34,598,912 reference points and 37 emitted seeds |
| Interior solver, row-mixed invertible halves | 12 answer lists | 128,000 reference points including a native slice and 12 emitted seeds |
| Factored group OR | 9,796 blocks in 50 layouts | All 15 residue labels and all four two-row labels checked on 4,203,040 raw points. The two streamed target lists per block returned 280,234 full and 840,633 projected seeds |
| Shifted-band mirror incidences | 64 instance/slice rows | 36,757,504 representatives checked below the common top orbit, plus 3,072 explicit native top completions |
| Conditioned interpolation | 2,144,076 fibers, 4,198,208 vertex visits | Independent exhaustive monomial and table-column elimination matched all 3,712 reduced-width fibers. Four complete $2^{20}$ native traversals |
| Growing witnesses and group ranks | Three saddle minors and two all-list restrictions | At $n=286{,}720,573{,}440$ the nominal physical minors have 15 and 30 interaction bits. Allowing arbitrary upper final-multiplier bits at the larger width retains 15. At $n=7{,}168$, four- and seven-list degree certificates are 777 and 774 on a 784-bit cube. Integral Möbius diagonals checked on 139,776 group-matrix entries |

The fixed-difference oracle scanned all raw seeds at each $12\le n\le24$ for arbitrary first multipliers and strides. Its native slice used the inverse from the right output and a forward check from the left. The native arithmetic cube oracles instead mixed raw seeds independently on both sides. The conditioned verifier rebuilt each word by limb addition and independently checked boundary carries by sums of low prefixes. The interpolation code adds independent monomials in graded lexicographic order. A rejected monomial's multiples reduce to earlier monomials, so generating children of surviving prefixes suffices. The reduced-width reference generates all monomials directly. The smallest widths can have empty positional lists under the stated floor cuts. The group projection second moment was also checked over 212,102 map/target pairs. [Strip runs](strips.csv) · [Growing checks](hard.csv) · [Independent checks](verification.csv)

Reproduce from this directory with Python 3.10+, NumPy 2 and a C++20 compiler. The scripts import the existing cube sampler and bit operations from prior waves, read-only. Matplotlib is needed only to regenerate the figure.

~~~sh
set -eo pipefail
python -B condition.py build
python -B strip.py | diff - strips.csv
python -B interior.py | diff - interior.csv
python -B interior.py --mixed | diff - mixed.csv
python -B mirror.py | diff - mirror.csv
python -B groups.py | diff - groups.csv
python -B condition.py audit | diff - conditioned.csv
python -B hard.py | diff - hard.csv
python -B singleton.py | diff - singleton.csv
python -B verify.py | diff - verification.csv
python -B rates.py
~~~

For a supplied observation, call **strip.py solve saddle** or **strip.py solve wide** followed by $n,K_1,K_2,G,\text{target}$ as separate arguments. Supply one pair of left/right row masks per line on standard input, least-significant row first. The solver validates the cube promise and prints one seed per line. **strip.py solve fixed** takes the same arguments and **--difference D**, and searches the whole output word for that prescribed difference. For the whole-domain interior join, call **interior.py solve** followed by $n,K_1,K_2,G,\text{target},s,p$, using the same row input. Optional **--base** and **--free** select a raw slice. Each mode supports row projections. [Streaming solver](strip.py) · [Support reporter](groups.py)

**What remains open.** Theorem 2 crosses both carry-cube thresholds on one growing family with arbitrary dense $K_2$. Theorem 7 exploits actual interior row support for arbitrary $K_1,G$. A complete all-matrix whole-domain gain for a free dense low half of $K_2$, or a uniform $H^{.555}$ reporter on every refined cube, remains open. The exact native extensions do not supply a cheap index for finding their transcripts. The growing examples retain high within-limb degree or communication after conditioning, while their uniform full targets are easy. Pricing general target-dependent factorizations, adaptive projections and arithmetic discovery together remains the obstacle to extending these bounds.
