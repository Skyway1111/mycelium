# Wave 14B — Modular predicates on carry cubes and a thicker final-multiplier chart

A two-band inverse chart lists every solution in uniform-target expected time **$O^*(2^{n-a/2+g})$** when $|K_2^{-1}(2^b-H_0)|_{2^{2b}}\le 2^g$ and $H_0$ is odd of polynomial magnitude. It beats $113/128$ for $g<7.5n/64$ by a linear margin, extending the previous $5.625n/64$ threshold. The other multiplier, stride and full-rank observation are arbitrary.

A physical refined cube at **$d=\rho n+O(1)$**, $\rho\simeq0.313983468$, embeds $\mathrm{IP}_{15}$ with two invertible observation halves, even with arbitrary linearly many upper multiplier bits. A base version has exact probabilistic-degree order over **every prime field and the reals**, an exact field-rank formula, and an explicit singular spectrum. Its uniform-target reporter takes polynomial expected time. A separate theorem gives an **$H^{0.7729078047\ldots-o(1)}$** floor for a specified explicit-monomial, group-pair batching method on a single attainable target. It also applies to a full target-independent common expansion.

Throughout, $N=2^n$, $a=\lfloor(30n+32)/64\rfloor$, $b=\lfloor(27n+32)/64\rfloor$, $A_s(z)=z\oplus(z\gg s)$, $I=K_1^{-1}$, and $J=K_2^{-1}$. The two branches start at $u_L=u$ and $u_H=u+G$. They form $y_i=K_1 A_a(u_i)$, $w_i=A_b(y_i)$, $x_i=K_2w_i$ modulo $N$. The task is to list every $u$ with $S=M_Lx_L\oplus M_Hx_H=t$ for a rank-$n$ joint matrix. Only $t$ is averaged in solver bounds. A refined cube has $H=2^d$ raw assignments and integer-affine middle words. Write $n=64m$ in asymptotic band calculations. Integer endpoint rounding costs $O(1)$ bits. [Campaign](../../MATH_AND_WAVES.md) · [Previous final-multiplier charts and cube audits](../xsetseed_astra_w13_fullcube/REPORT.md)

## 1. Using both halves of the generator relation

**Theorem 1.** Let $R=J(2^b-H_0)\bmod 2^{2b}$ be centered, $g=\lceil\log_2|R|\rceil$, and $1\le |H_0|\le\mathrm{poly}(n)$ odd. For $0\le g\le a/4$, there is a complete solver of expected time $O^*(2^{n-a/2+g})$ and space $O^*(2^{a/2-g})$. For example, $g=7n/64$ gives **$2^{56n/64}$**. Comparing with the universal algorithm gives the better bound on either side of the threshold. The certificate may be supplied, or all odd $H_0$ through a prescribed polynomial bound can be tried.

Put $Q=H_0^2$. Using the full precision gives
$$
 QJ=-R(H_0+2^b)\pmod {2^{2b}},
$$
by multiplying the defining relation by $2^b+H_0$. Choose a top band of width $\delta=1$ or $2$, put $s=n-2b-\delta$, and vary this top band and two equal bands of width $\ell=(a-2g)/4+O(1)$ starting at $s,s+b$. Their total dimension is $k=\delta+2\ell=a/2-g+O(1)$. At precision $D=n-\delta$, the numerator moves the bottom band into itself and its upper copy. It moves the upper band into itself. The next copy starts at $D$. The required multiplier precision is exactly $D-s=2b$.

Enlarge each of the two lower bands upwards by $g+O(\log n)$ bits. Include the top band. The resulting support $W_0$ is closed under right shifts by $b$ because the upper copy falls into the lower one, the top copies start at $s+b,s$, and the lower copy disappears. Indeed $s+\ell+g=10m+(30m+2g)/4+O(1)<27m$ throughout the stated range, with linear slack for logarithmic padding. Thus its middle-word uncertainty is
$$
 e=\delta+2(\ell+g)+O(\log n)=k+2g+O(\log n).
$$

**Cover and incidence bounds.** Fix an output coset, with its varied positions zero at $x_0$. A term at position $j<D$ has form $2^j c v/Q$ modulo $2^D$, $0\le v<2^\ell$. Modulo $2^{D-j}$ its digit lies in one of the intervals $(c[0,2^\ell-1]+i2^{D-j})/Q$, $0\le i<Q$. Cover each with intersecting aligned blocks of width $2^{\ell+\lceil\log_2|c|\rceil}$, clipping at the modulus. There are $O(Q+1)$ block labels per term and three active terms. Add their translations to $Jx_0$ and allow the top band freely. In a gap outside $W_0$, the digit equals a fixed digit plus an incoming carry from a bounded number of summands. Trying these carries costs a constant per gap. Each choice gives a binary coset of the space $V_{W_0}$ supported on $W_0$. Inverse shifting and clearing $W_0$ leaves one anchor. This constructs $\mathrm{poly}(n)$ anchors per output coset.

For the reverse incidence bound, fix a listed anchor $C$. Its pre-shift plane $U=A_b(C\oplus V_{W_0})$ is a single $V_{W_0}$-coset, by closure and invertibility. If an output coset lists $C$, all its actual $Jx$ belong to $U$ plus one of polynomially many translated arithmetic boxes with the same band starts and widths enlarged by $O(1)$ bits. To see this, subtract its chosen aligned block offsets from any actual choice. The possible offset differences belong to a fixed polynomial list independent of $x_0$. Inside each band the difference of the boundedly many digits is $O(2^{\text{width}})$. A difference of guessed gap carries contributes a bounded multiple of one unit at the upper end of the preceding band, and gap wrap contributes such a unit at the next band's start. Adding any one of these boxes to $U$ gives $O(2^e)$ words by multiplying the enlarged component lengths. Distinct input cosets have disjoint $2^k$-element images under $J$. Hence at most $O^*(2^{e-k})$ output cosets list any fixed $C$.

**Finding the candidate pairs.** On the affine graph $M(x_L,x_H)=t$, the kernel of either branch outside the varied bits has dimension at least $k$. Take $k$ directions from each kernel. If their intersection has size $2^j$, split off these $j$ common directions and complete a basis. There are $2^{n-2k+j}$ tiles with $2^{k-j}$ private records per side and $2^j$ shared completions. Each branch's output coset depends on its private record alone. Building the anchor lists costs $O^*(2^{n-k})$.

Every actual seed obeys $|I(y_H-y_L)-G|_N\le W=2(2^{n-a}-1)$ because $A_a$ changes only the low $n-a$ bits. With the bands cleared, $I(C_H-C_L)-G$ lies in the modular image of a symmetric box of radii $W,2^{\ell_1}-1,\ldots$, with coefficients $1,I2^{s_1},\ldots$ for the disjoint middle bands. The box has $O(2^{n-a+e})$ points. A fixed-dimensional lattice index finds matches in time linear in records and reported pairs up to polynomial factors. Explicitly, scale those coordinates by their inverse radii and reduce the lattice of integral vectors whose coefficient sum vanishes modulo $N$. Embed a residue $v$ as $(v/W,0,\ldots)$ on its quotient torus. For a reduced lattice basis $b_i$ and dual $b_i^*$, a scaled box difference has its $i$th basis coefficient within $O(\|b_i^*\|)$ of an integer. Bin these coordinates at comparable dyadic widths, capped at one, and probe neighboring bins. Conversely a hit lifts to a representative of bounded scaled norm since $\sum_i\|b_i\|\|b_i^*\|=O(1)$ in fixed dimension. This follows from the cofactor bound and the bounded orthogonality defect of LLL. Thus all hits obey a constant enlargement of the box, including after filling the cleared digits.

Among independent uniform middle words the scaled full difference is uniform, so the passing fraction is $O(2^{e-a})$. Each anchor pair has $2^{2e}$ middle completions. There are $O(2^{2(n-e)}2^{e-a})$ passing anchor pairs in the ambient space. Each can be charged to at most $O^*((2^{e-k}2^k)^2)$ full output pairs, counting incidences before the true-anchor check. Each full pair belongs to exactly one target. Dividing by $2^n$ gives $O^*(2^{n-a+e})$ expected candidate checks. Recompute both true anchors, invert the left branch and check the right to emit each solution once. The build and check exponents balance at $n-a/2+g$. This proof includes singular halves and shared directions. [Exact graph-index implementation](../xsetseed_astra_w13_fullcube/atlas.cpp) · [New chart selection and supplied-matrix interface](chart.py)

**Sharpness for the aligned envelope.** Take $H_0=1$, $J=R_0(1+2^b)\bmod 2^{2b}$ with arbitrary odd $2^{g-1}\le R_0<2^g$. In the unclipped two-limb geometry, consider covers by polynomially many aligned contiguous digit boxes before inverse shifting. On the zero coset, varying just the lower digit of width $\ell_0$ makes the low marginal contain $2^{\ell_0}$ points spaced $R_0$ apart. Varying just the upper digit of width $\ell_1$ does the same in the upper marginal. One block of width $2^w$ contains at most $1+2^w/R_0$ such points. For linearly wide input digits each output width must therefore be at least $\ell_i+g-O(\log n)$. With a bounded top band, $e\ge k+2g-O(\log n)$. The support charge $\min(k,a-e)$ saves at most $a/2-g+O(\log n)$, attained above. This prices an aligned rectangular envelope. The relation still correlates the interior digits of each box. Wave 12C could instead insert the analogous first-multiplier relation directly into the arithmetic difference after inverse shifting. [First-multiplier two-dimensional reduction](../xsetseed_astra_w12_twosided/REPORT.md)

## 2. A modular target predicate on a physical saddle cube

**Theorem 2.** Write $L=n-a-b$, choose $0\le c\le a-b$, and let $h=b+c$, with $c\le L$. The raw free mask is the union
$$
 U=[0,c)\ \cup\ [L,h),\qquad d=b-L+2c .
$$
Here intervals denote sets of bit positions. Use $G=\overline U$ in $n$ bits, raw seeds supported on $U$, and nominal multipliers $K_1=1$, $K_2=15^{-1}\bmod N$. Use $M_Lx=x\oplus(x\gg(n-4))$, $M_Hx=x$. Both halves are invertible. On the **whole** cube the full target $t=S(0)$ accepts exactly
$$
             A_b(u)\equiv0\pmod {15},
$$
where the word is interpreted as an ordinary nonnegative integer. More generally the full syndrome has at most 15 possible values and its distinct residue classes have distinct labels. At $n=64m$, $d=20m+2c$. For $B=2^{113/128}$ write $\rho=(1-1/(2B-1))/2$. Taking $c$ nearest $(\rho n-20m)/2$ gives the saddle to $O(1)$, while $c=3m$ gives $d=26m$.

*Proof.* The addition has zero carries, its free positions are exactly $U$, and $u+G=u\oplus G$. All free bits lie below $a$ and no two are $a$ apart. Thus this is an entire physical refined trace with no additional pins. Write $P=A_bA_a$. Below $h$, $P(N-1)$ has precisely the ones in $[L,h)$ since $A_a(N-1)$ has the top $a$ bits set. Also $P(U)=[L,h)$ since the upper $c$ sites at $b+i$ cancel the sites $i<c$ after shifting. Hence $C=P(G)$ is divisible by $2^h$. The left pre-final word is $w=A_b(u)<2^h$ and the right one is $w+C$.

Write $15x_*=w+jN$, $0\le j<15$. Then $j=-wN^{-1}\bmod15$. The bits of $x_*$ above $h-1$ are exactly $\lfloor j2^{n-h}/15\rfloor$ because adding $w/2^h<1$ to the integer numerator cannot cross the next multiple of 15. The right output is $x_*+15^{-1}C$, whose offset is divisible by $2^h$. Thus the branch XOR depends only on $j$, and its low $h$ bits vanish. The shear writes the top nibble of the left word into the bottom four syndrome bits. Its value is exactly $j$ for $n-h\ge4$ since aligned nibble boundaries are integers on the scale $2^h$. This proves the labeling and the target predicate. The shear squares to the identity for $n\ge8$.

**Arbitrary upper multiplier bits.** Choose $e\le c$ with $n-e-b\ge h$, and let the top $e$ bits of **both** nominal multipliers vary arbitrarily. On a phase fixing the raw pairs $(u_i,u_{b+i})$ for $0\le i<e$, there are constants $B_L,B_H$ divisible by $2^h$ such that
$$
             x_L=15^{-1}w+B_L,\qquad x_H=15^{-1}w+B_H .
$$
Indeed the first-shift words are $u$ and $T_a+(U\mathbin{\mathrm{xor}}u)$ where $T_a$ is the top-$a$ ones word. Their low $e$ bits are fixed in the phase and their high portions are constant. Modifying $K_1$ adds fixed top-$e$ contributions on either branch. After $A_b$ these affect only positions at or above $n-e-b\ge h$, whose digits are fixed within the phase. Changing $K_2$ also adds a fixed high contribution because the low $e$ bits of $w$ are fixed. Subtract the nominal $15^{-1}w$ to get the two offsets. The 15 labels in a phase remain distinct since after an integer translation the 15 equally spaced points $jN/15$ still occupy distinct top-nibble bins. Rounding down at scale $2^h$ preserves membership in these aligned bins. In the all-zero phase $B_L=0$, so $t=S(0)$ still tests exactly $15\mid w$ there.

**An $\mathrm{IP}_{15}$ restriction.** For $e=\lfloor c/4\rfloor$, take paired sites $i=e,e+4,\ldots<c$, subject to eight singleton guard sites per pair. Assign $u_i=X_j$, $u_{i+b}=Y_j$. Their residue contribution to $w$ is
$$
        vX_j+v(1+2^b)Y_j-2vX_jY_j,\qquad v=2^e\bmod15 .
$$
Use two four-bit blocks at multiples of four in $[L,b)$, one per party, with the patterns $(-v\bmod15)X_j$ and $(-v(1+2^b)\bmod15)Y_j$. They cancel the two unary terms. Pin all other bits zero. Explicitly one can use
$$
 r=\min\!\left(\left\lceil(c-e)/4\right\rceil,\
       \left\lfloor(b-4\lceil L/4\rceil)/8\right\rfloor\right)
$$
pairs, with a zero lower bound if the intervals round away. Then $w\equiv-2v\sum_jX_jY_j\bmod15$. Since $-2v$ is a unit, the full physical target predicate on this submatrix is exactly $\mathrm{IP}_{15}$. The encoding only pins and repeats individual bits within each party, so it preserves probabilistic and sign-degree lower bounds. Unused raw sites can be divided equally to make the original split balanced in the saddle and wide families. Both $r$ and the number $e$ of freely prescribed top bits are $\Theta(n)$ there. At native width, the saddle rounds to $c=0$. The wide native cube has a one-pair minor after an upper-bit perturbation. The checks at larger widths include accepted intersections of sizes 15 and 30. [Physical construction and direct mixer](modular.py) · [Minor checks](minor.csv)

**Exact reporter.** Each pair $(u_i,u_{b+i})=(x,y)$ contributes $2^i(x\oplus y)+2^{b+i}y$ to the ordinary word $w$, and each singleton contributes a unary bit. The groups have disjoint output bit supports. Build suffix sets of reachable residues modulo 15, then descend only through a group assignment admitting the needed suffix. Every visited live prefix has an emitted descendant. Use base and phase evaluations to recover $B_L,B_H$, compute the 15 labels, and run the descent only for a compatible residue. Disjoint phases emit every seed once. Time is $O^*(4^e+Z_t)$ and working space is polynomial with streamed output. The bits $[4,h)$ of the syndrome always vanish, so a uniform full target reaches phase enumeration with probability $2^{4-h}$. Since $\mathbb E Z_t=H/2^n$, expected time is $O^*(1+2^{2e+4-h}+H/2^n)$, polynomial on both families. This supplies all-target reporting despite the hard fixed-target minor.

## 3. Degree, communication and singular values

**Theorem 3.** On the nominal whole cube of Theorem 2, for $t=S(0)$, the pointwise probabilistic degree over each prime field and over $\mathbb R$ is
$$
 \Theta\!\left(\min\{d,\sqrt{d\log(1/\epsilon)}\}\right),
 \qquad 0<\epsilon\le1/3 .
$$
The same order holds on the embedded $\mathrm{IP}_{15}$, replacing $d$ by $r$. Thus the lower bound survives the arbitrary upper bits in Theorem 2. Strict real sign degree and real uniform approximate degree at any fixed additive error below $1/2$ are $\Theta(d)$ on the nominal cube and $\Theta(r)$ on the minor.

*Proof.* Modulo 15 every bit weight is one of $1,2,4,8$. Use at most eight copies of each output bit of $w$ and test the resulting ordinary Boolean weight modulo 15. Each such bit is unary or the XOR of two raw bits, of degree at most two over every field. The symmetric-function probabilistic polynomial of Alman and Williams on $O(d)$ bits gives the upper bound after substitution. Exact interpolation caps the degree at $d$. On the minor substitute the Boolean ANDs $X_iY_i$ instead.

For the nominal lower bound, pin all but singleton sites in one residue class modulo four. This leaves $\Theta(d)$ equal unit weights. For the minor pin one party to ones. In either case choose $q=3$ if the field characteristic differs from three and $q=5$ otherwise. Repeating each variable $15/q$ times leaves the weight-zero function modulo $q$ on linearly many inputs. The Smolensky lower bound for every residue, in Srinivasan–Tripathi–Venkitesh, Lemma 9 and Remark 10, gives $\Omega(\sqrt{d\log(1/(q\epsilon))})$ for $2^{-\Theta(d)}<\epsilon<1/(3q)$ with the usual restriction at the lower endpoint. At smaller errors use monotonicity at $2^{-\Theta(d)}$. Constant-error amplification up to $1/3$ costs a constant degree factor because a multilinear majority extension is constant on a subcube with a correct majority fixed, even if the remaining values are non-Boolean. This gives constants uniform over prime fields. For characteristic zero, every error pattern achievable by a real polynomial preserves its correct entries in a rational polynomial of the same degree by solving their consistent rational linear system. There are finitely many such patterns. Reduce representative rational solutions modulo one prime avoiding all denominators and $15$. The resulting distribution preserves successes. This transfers the uniform lower bound to the reals without a coprimality assumption on characteristic zero. [Symmetric polynomial bounds, Lemmas 9–11](https://arxiv.org/pdf/1910.02465) · [Alman–Williams batching](https://doi.org/10.1109/FOCS.2015.18)

For arbitrary upper bits and any full target, the phase construction gives the upper bound $2e+O(\sqrt{d\log(1/\epsilon)})$, capped at $d$. Multiply each phase's residue approximant by the exact selector for its $2e$ raw bits and sum. On a fixed input exactly one selector survives, so no error amplification is required. For $t=S(0)$ the lower bound from the zero phase still uses linearly many singleton sites. Thus the same order is exact on the *whole perturbed cube* whenever $e=O(\sqrt{d\log(1/\epsilon)})$. Its strict real sign and fixed-error approximate degrees are $\Theta(d)$ even for the linearly large $e$ above. At fixed error the nominal whole-cube distribution also has probabilistic communication rank at most $2^{O(\sqrt d\log d)}$ over each field by separating every monomial. Entrywise deterministic approximation and pointwise probabilistic equality have different ranks.

For sign degree symmetrize a strict real sign-representing polynomial on the equal-weight restriction. Its average on layer $k$ is an ordinary polynomial in $k$ of no larger degree, since a multilinear monomial of size $j$ averages to $\binom kj/\binom{m}j$ for a restriction on $m$ variables. It must change sign $\Omega(m)$ times, with $m=\Theta(d)$ on the nominal cube. Centering an additive approximation about $1/2$ yields the same lower bound. The trivial exact upper bound suffices.

**Theorem 4.** Split the nominal cube so the two members of each of the $c$ interacting pairs belong to opposite parties. Give each party at least four consecutive singleton bits. On the whole $t=S(0)$ predicate let $v=3$ in characteristic three, $v=5$ in characteristic five, and $v=1$ in all other characteristics including zero. The exact field rank of the physical communication matrix is
$$
             \sum_{j=0}^{c}\binom cj(15-\min(j,v)).
$$
In particular it is $14\cdot2^c+1$ in characteristic two and over the reals. One-way deterministic communication with the receiving party answering is exactly $c+4$ bits. Bounded-error randomized communication is $\Theta(c+1)$. The constant-error real entrywise approximate rank is $2^{\Theta(c)}$ as $c$ grows.

*Proof.* Four consecutive singleton bits realize every residue. Absorb each party's unary contributions into its own residue label. Removing duplicate rows and columns gives the square table of order $15\cdot2^c$
$$
 B_{(x,s),(y,t')}=[t'=s+\textstyle\sum_i k_i x_i y_i\bmod15],\qquad k_i=-2^{i+1}\bmod15 .
$$
These weights are units. Rows with different $s$ differ at $y=0$, and rows with the same $s$ and different $x$ differ at a suitable unit $y$. Thus the row-type count gives the exact one-way cost.

Represent translation of the 15 labels by $T$ in the regular algebra $\mathbb F[T]/(T^{15}-1)$, reversing the orientation of the labels if needed. The block for $x,y$ is $\prod_i(1+(T^{k_i}-1)x_iy_i)$. The Boolean subset zeta matrix is unit triangular. Zeta inversion on both sides makes the blocks diagonal, one per $A\subseteq[c]$, with multiplier $\prod_{i\in A}(T^{k_i}-1)$. Multiplication by $u(T)$ modulo $f(T)$ has kernel dimension $\deg\gcd(u,f)$ by cancelling the gcd. Each unit weight shares only the root $1$ with $T^{15}-1$. If the characteristic is 3 or 5, the factors have simple root $1$ and $T^{15}-1$ has multiplicity $v$ there. In the other characteristics the latter is squarefree. The block ranks give the formula.

There is also an exact approximation calculation for the table of distinct physical row and column types. Fourier transform the two residue labels unitarily. For each $j=0,\ldots,14$, the diagonal character block is the tensor product of matrices with rows $(1,1),(1,\omega^{jk_i})$, $\omega=e^{2\pi i/15}$. Its squared singular values are **all products**
$$
       \prod_{i<c}\bigl(2\pm |1+\omega^{jk_i}|\bigr)
$$
with independent signs. Sort this union in descending order. The optimal rank for relative squared Frobenius error $\eta$ is the smallest prefix carrying at least $1-\eta$ of their sum. For the full table with duplicates, use the singular values of $D_L^{1/2}BD_R^{1/2}$, with the diagonal multiplicities obtained by counting the unary residues. Repeating rows and columns factors through normalized incidence matrices with orthonormal columns. The compact and duplicated conventions therefore have exact, specified measures.

For additive entrywise error $\epsilon<1/15$, restrict to $s=0$ and combine the 15 $t'$ columns for each $y$ with coefficients $\omega^{5t'}$. The resulting matrix of no greater rank approximates $\omega^{5\sum_i k_ix_iy_i}$ entrywise within $15\epsilon$. Its exact target has Frobenius norm $2^c$ and operator norm $(\sqrt3)^c$ because every character weight is a primitive cubic root. Each rank-one singular component accounts for at most $3^c$ squared energy. Hence the approximant requires rank at least $(1-225\epsilon^2)(4/3)^c$. Any fixed entrywise error below $1/2$ can be reduced below $1/30$ by an entrywise polynomial of constant degree depending only on the error, chosen to approximate a continuous function equal to zero and one on the two disjoint closed error intervals. A degree-$j$ entrywise polynomial in a rank-$R$ matrix has rank at most $(R+1)^{O(j)}$ by expanding its rank-one factors. The exact rank supplies the matching exponential-order upper bound.

For randomized communication amplify error to $1/1000$. Fix coins with at most this mean error over uniform $(x,y,t')$ at $s=0$. A deterministic $C$-bit protocol supplies a Boolean matrix of rank at most $2^C$ via its leaf rectangles. If $e_{xy}$ label entries are wrong, the extracted character error has square at most $15e_{xy}$. Its total squared error is at most $.225\cdot4^c$. The same energy bound proves $\Omega(c)$ communication, also for public coins. Sending a row type supplies the upper bound.

**Exact rank with arbitrary upper bits and any full target.** Use $x_0,y_0$ for the first $e$ interacting variables on each side. Let $m_{x_0y_0}$ be the required residue of $w$ on that phase, as determined by the 15 labels of Theorem 2. Construct a $2^e$-square matrix $D(T)$ over the regular algebra. Its entry is zero for an incompatible phase and otherwise is
$$
                    T^{\,\sum_{i<e}k_i x_i y_i-m_{x_0y_0}}\quad
                    \text{with exponent modulo }15 .
$$
Regard such a matrix as an ordinary field matrix by replacing each monomial with its 15-label permutation. The exact field rank on the entire perturbed cube is
$$
 \sum_{j=0}^{c-e}\binom{c-e}{j}\,
    \operatorname{rank}_{\mathbb F}\!\left((T-1)^{\min(v,j)}D(T)\right).
$$
Only $v+1$ small regular-representation ranks are needed. Indeed the full matrix factors over the regular algebra as $D(T)$ tensored with the $c-e$ two-by-two factors on the remaining interacting bits. Zeta inversion on these bits produces the previous scalar multipliers. By the Chinese remainder theorem each product with $j$ factors differs from $(T-1)^{\min(v,j)}$ by a unit in the algebra. On all primary components away from $1$ both are units, while at $1$ their truncated valuations agree. Duplicate physical labels have no effect on field rank. For the real spectrum of the type table, include for character $k$ the squared singular values of $D(\omega^k)$ times all products from the remaining $c-e$ binary factors. The same multiplicity weighting recovers the exact physical Frobenius problem. On the all-zero input phase for $t=S(0)$, the nominal lower bounds with $c-e$ interacting bits survive. Sending $x$ and its unary residue always suffices.

On the literal $\mathrm{IP}_{15}$ minor the exact coefficients are $a_j=\sum_{15\mid l,\ 0\le l\le j}(-1)^{j-l}\binom jl$ by Boolean inversion. Its field rank is $\sum_{a_j\ne0}\binom rj$, and its raw degree is $2\max\{j\le r:a_j\ne0\}$. These are properties of its physical word predicate. The prior Wave 9 construction placed the same minor on an inverse-chart circular-distance test. Here it occurs on a forward raw-seed carry cube and tests the entire target. [Earlier minor and strict sign-rank proof](../xsetseed_astra_w9_adaptive/REPORT.md) · [Physical field-rank and singular-value checks](communication.csv)

## 4. What an explicit probabilistic-polynomial batch must pay

A dense full observation often makes the target fiber on one cube empty or a singleton. On any fixed cube the two branch outputs both distinguish every seed. With $M=[I\mid B]$ for uniform invertible $B$, each distinct pair collides with probability $1/(2^n-1)$. Thus when $2d<n-\Omega(n)$, an injective syndrome map exists even with both halves invertible, for any chosen mixer and physical cube. The two measured production cubes are injective. For an attained target on such a cube the communication matrix is a single unit entry, of rank one over every field.

**Proposition 5.** On an injective cube of dimension $d\ge1$, the minimum pointwise two-sided error for a degree-$j$ probabilistic polynomial over $\mathbb F_2$ on an attained target is exactly
$$
       \frac{2^{d-j}-1}{2^d+2^{d-j}-2},\qquad 0\le j\le d.
$$
With perfect recall the exact minimum is $(2^{d-j}-1)/(2^d-1)$. Empty fibers have degree zero. The polynomials in this statement may know the unique preimage.

A nonzero multilinear degree-$j$ polynomial has at least $s=2^{d-j}$ nonzeros. Differentiating in a variable of a highest monomial shows that each nonzero value of the derivative requires a nonzero on at least one of the two slices. Induct from constants. This support bound works in every field. If success at the marked point is at least $1-\epsilon$, the mean number of false entries is at least $(1-\epsilon)(s-1)$ and at most $(2^d-1)\epsilon$. For perfect recall drop the first factor. Over $\mathbb F_2$ a uniform codimension-$j$ flat through the point has a degree-$j$ indicator and includes each other point with probability $(s-1)/(2^d-1)$. Mix this distribution with the zero polynomial with probability equal to the displayed two-sided error. The two inequalities become equalities. For each fixed prime $p$ the degree order on a singleton is $\Theta_p(\min(d,1+\log(1/\epsilon)))$ at $\epsilon\le1/3$ and $d\ge1$. For the upper bound zero-test independent uniform linear forms through the point by $1-L^{p-1}$ and multiply them.

**Theorem 6.** Consider the target $S(0)$ of an injective physical cube and expand an approximating polynomial in the ordinary multilinear monomials of the raw $0/1$ coordinates, in any field. If its pointwise error is $\epsilon$, the expected number of nonzero degree-$j$ monomials is at least
$$
                    \binom dj(1-2^j\epsilon)_+ .
$$
Indeed on the $j$-face with support $A$ the true function is the point at its origin. With probability at least $1-2^j\epsilon$ every one of those entries is correct. Then the Möbius coefficient of $A$ is $(-1)^j\ne0$. Sum over $A$. Multilinearization cannot increase the number of formally listed monomials. For $\epsilon=2^{-\lambda d+O(1)}$ the resulting total lower exponent is $h_2(\min(\lambda,1/2))d-o(d)$. Choose $j$ just below $\min(\log_2(1/\epsilon),d/2)$. Over $\mathbb F_2$ it is sharp at exponential scale for this singleton because $O(1)+\lambda d$ random linear zero tests suffice, with at most $\sum_{i\le\lambda d+O(1)}\binom di$ monomials, or use exact interpolation.

For a specific batching interface, partition each side of a balanced cube into groups of size $s$, form one result for each of the $H/s^2$ group pairs, and explicitly expand one common raw-bit pair polynomial. Choose its pointwise error at most $1/(3s^2)$ to protect all entries of a group pair by a union bound. With $u=2\log_2(s)/d$ the time exponent in $H$ is at least
$$
          \max\{1-u,\ h_2(\min(u,1/2))\}-o(1).
$$
Its minimum is **$0.772907804781\ldots$**, the solution $\theta\in(1/2,1)$ of $h_2(1-\theta)=\theta$. At requested group-output exponents $.555$ and $.638$, the monomial lower exponents alone are respectively $.9912540072$ and $.9443308260$. Pricing just these two operations suffices, even with $\omega=2$. The same bound applies to a target-independent common explicit expansion supporting every target and charged once per cube, since specialization to $S(0)$ cannot introduce a raw monomial.

The single-target bound weights an attainable target, which a uniform full target draws with probability $2^{-n}$. A target-dependent orientation can even make a known point indicator one monomial. A compressed or factored polynomial, a group-specific representation, a detector for the group OR, a smaller projection with many preimages, or an algorithm with a different completeness argument has different charges. In particular the degree lower bound in Section 3 alone yields no uniform-target FMM lower bound. [Numerical root and exact small-degree checks](algebra.py)

## 5. Four- and seven-list dissection on the production cubes

**A fixed number of limb boundaries costs a constant exponent.** Split the $d$ positional variables into $p$ consecutive lists at $\lfloor id/p\rfloor$ and the word into $q$ limbs at $t_i=\lfloor in/q\rfloor$. Use least nonnegative representatives. For the middle sum, put the constant in list one and evaluate the other integer-affine unary sums relative to their zero values. For the final sum use the $q$ addends $K_2(w\mathbin{\&}\mathrm{limb}_j)\bmod N$. For either addition with addends $v_j$, the exact carry entering bit $t$ is
$$
             C_t=\left\lfloor\frac{\sum_j(v_j\bmod2^t)}{2^t}\right\rfloor .
$$
A middle carry has at most $p$ values. At final boundary $i$, only the first $i$ product limbs contribute, so its carry has at most $i$ values. The joint transcript of both branches' middle and final boundary carries has at most **$[p^{q-1}(q-1)!]^2$** possibilities. This upper bound is independent of $n$ for fixed $p,q$. Enumerating these boundary guesses by itself cannot give an asymptotic exponential lower bound. The remaining within-limb sums and products still have to match the projected target.

The measurements below use $p=q$, production $K_1,K_2$, $M=[I\mid\mathrm{bitreverse}]$, and the two documented $n=64,d=20$ refined traces. The code reconstructs both full middle and final additions on **every** vertex. A carry-chain measurement resets a nonzero incoming carry to zero and counts how many consecutive limb entries still have a carry difference. For true digit $v_i$ of radix $B_i$ and incoming deficit $\Delta_i$, the next deficit is exactly $\max(0,\lceil(\Delta_i-v_i)/B_i\rceil)$. Stop at the word boundary. Thus chain tails are empirical probabilities under the actual cube, obtained by dividing their exact counts by the number of nonzero starting carries.

| Stride | Lists | Joint transcripts | Largest fiber | Distinct $y_L,x_L,y_H,x_H$ transcripts |
|---|---:|---:|---:|---|
| Production | 4 | 32,744 | 3,327 | 48, 6, 48, 6 |
| Alternating | 4 | 20,187 | 2,842 | 32, 6, 32, 6 |
| Production | 7 | 1,042,620 | 5 | 1,838, 635, 2,232, 629 |
| Alternating | 7 | 1,044,813 | 4 | 2,452, 636, 3,480, 638 |

On production, resetting a left-middle carry affected a second limb in just $39/2{,}779{,}484$ four-list starts, or $18{,}842/5{,}173{,}320$ seven-list starts. Only 33 seven-list starts reached a third limb. Nevertheless these experiments have tens of thousands to over a million joint transcripts. The exact multilinear $\mathbb F_2$ degree of individual carry-bit planes reaches **20**. The data give every digit's degree and every chain tail for both branches, stages and strides. At this native size explicitly visiting every realized transcript already exceeds $H^{.555}\simeq2{,}195$ and $H^{.638}\simeq6{,}937$. [Full profiles and raw counts](carries.csv) · [Physical reconstruction](profiles.py)

**Exact cost with a supplied projected transcript index.** Let $m_\tau$ be the population of a transcript and $b_\tau=|\pi S(C_\tau)|$ for a rank-$r$ projection $\pi$. If a perfect lookup returns precisely those transcripts containing the projected target, the exact mean number of live transcripts is $\sum_\tau b_\tau/2^r$. Scanning each live fiber costs exactly $\sum_\tau m_\tau b_\tau/2^r$ mean vertices. Each fiber must be visited once in this interface and each is necessary for one of its attainable labels. The posting lists attain both counts. They exclude index construction. For example the production four-list, low-16-bit projection has respectively $1{,}044{,}663/65{,}536$ live transcripts and $528{,}574{,}811/65{,}536$ scanned vertices. The corresponding seven-list figures are $1{,}048{,}575/65{,}536$ and $1{,}060{,}902/65{,}536$. The exact second moment $\sum_\tau m_\tau^2$ in the data also gives the joint-transcript collision probability after dividing by $H^2$.

Another concrete choice retains the unary XOR word obtained by replacing middle-list addition with XOR and final multiplication with its carryless shifted-XOR product. For these fixed keys the unique minimum complete target-independent projected correction palette is the range of $\pi(S\oplus S_{\mathrm{unary}})$. An explicit union of all shifted keys admits exactly $H|\mathrm{palette}|/2^r$ mean candidate occurrences under the uniform projection. No independence approximation is needed, since each pair fixes its own unary value. On all four native list/stride choices, every one of the $2^{16}$ low corrections occurs and **all $H$ full corrections are distinct**. Construction and recovery cost are additional. [Exact projected counts and palettes](projected.csv)

**An obstruction allowing arbitrary proper subtuple tables.** For a partition into $q$ positional lists, a scalar function is an XOR of arbitrary tables on proper subsets of the lists if and only if all ANF coefficients meeting every list vanish. Necessity follows by expanding each table. For sufficiency assign every remaining monomial to a table omitting a list it misses. For vector syndromes, the codimension of the span of the all-list coefficients is exactly the maximum number of linearly independent projected rows with such a representation.

On **each** native cube, for **each** of the $\binom{20}{13}=77{,}520$ prescribed 13-sets $A$, the coefficients whose supports contain $A$ span all 64 target dimensions. Consequently every nonzero syndrome projection involves all the lists on **every partition into $2$ through $13$ nonempty positional lists**. Each choice of one representative per list extends to a 13-set. Even an arbitrary table on every triple of four lists, or every sextuple of seven, cannot supply a nonzero exact additive projected row. For size 14, coefficient-subfamily ranks range from 60 to 64 on both cubes, so the numerical all-subsets certificate ends exactly at 13. These ranks use the unconditioned cube. Conditioning on a carry transcript changes its domain. [All subset-rank histograms](ranks.csv) · [Rank verifier](interactions.cpp)

Carry propagation alone cannot specify a full-target dissection cost. For example the same pair of physical words, constants and all carry transcripts in Theorem 2 admit a matrix with at most 15 syndrome values and, by the injectivity argument of Section 4, another two-invertible-half matrix with $H$ distinct values. Both use the identical dense periodic final multiplier. A choice of projection, a way of constructing its postings and a policy for handling the unresolved within-limb arithmetic are additional algorithmic inputs.

## 6. A sharp forward and inverse obstruction for the mirror promise

**Theorem 7.** Let $q=K_2$ be **any odd integer** in $[2^{h-1},2^h)$, in particular any dense short multiplier of full half-word length $h=\lfloor n/2\rfloor$. An inverse chart varies $k$ consecutive output bits starting at $s$, then clears $\ell$ consecutive middle bits starting at $s$. Suppose
$$
           1\le k\le h-1,\quad s+\ell\le n-h,\qquad
           s=0\ \text{or}\ s+\ell\le b .
$$
Each output coset has **exactly $2^k$ distinct middle labels**. Reciprocally, every middle coset meets **exactly $2^\ell$ output labels**. Independently materializing these incidences in either direction costs precisely $2^n$ distinct links per branch when all cosets occur. Invertible observation halves ensure that all occur for every target. The theorem allows arbitrary dense $K_1$ and every stride.

*Proof.* The inverse shift preserves the cleared limb's binary subspace because a low prefix is invariant, and below $b$ the shift acts identically on a supported vector. It bijects the $w$-cosets and $y$-cosets. Two distinct $w$'s of one coset differ by $2^s j$ with $1\le |j|<2^\ell$. On the reduced circle of size $2^{n-s}$, their output separation before wrap is at least $q\ge2^k$ and at most $q(2^\ell-1)\le2^{n-s}-2^k$. They cannot share an aligned $k$-bit output label. This proves at most one point per pair of cosets. Odd multiplication is bijective, and the two coset sizes then give both exact degrees. This applies simultaneously to the whole indicated interval of odd multipliers. [Finite bidirectional incidence checks](mirror.csv)

The forward magnitude observation is valid and quantifiable. At zero, a low $\ell$-bit variation of $w$ produces the progression $q[0,2^\ell-1]$ before wrap. Its smallest containing low-prefix block has width $\lceil\log_2(1+q(2^\ell-1))\rceil$ bits. In any cover by polynomially many aligned low-prefix blocks some block must have width at least $h+\ell-O(\log n)$, by the same spacing argument. For $h=n/2+O(1)$ and linearly wide $\ell$ this exceeds $n/2$. With $M=[I\mid\mathrm{bitreverse}]$, independently relaxing one such prefix in each branch fills every syndrome, since its two images cover the bottom and the top halves. This calculation identifies the lost correlation in a forward box guard. It concerns independent coordinate relaxations.

A second obstruction applies to promises used only through low-precision certificates. Fixing any upper $p$ bits of $K_2$ leaves every odd residue of $K_2$, hence also of $J$, available at any precision $P\le n-p$. Likewise, if $P\le\min(g,2b)$, letting the signed generator residual range through the odd numbers of magnitude at most $2^g$ realizes every odd residue of $J\bmod 2^P$, since $2^b-H_0$ is odd. Therefore a universal all-matrix guarantee certified solely by those low residues and valid for every completion would give the same guarantee for unrestricted multipliers. Theorem 1 actually uses precision $2b$.

For smaller magnitudes there are already positive all-matrix bounds. The Wave 12A one-band rational strip gives $O^*(2^{n-a/2+h})$ for a positive short $K_2<2^h$ in its improving range $h<a/4$, and $O^*(2^{n-a/2+h/2})$ for short $J$ in its improving range $h<a/2$. At an unrestricted dense low half neither covers the promise. A coupled primal or non-coordinate chart still has access to the progression correlations that the independent boxes discard. [Rational strip and reverse-incidence calculation](../xsetseed_astra_w12_affinesplit/REPORT.md)

## 7. Reproduction and remaining questions

**All 917 solver answer lists matched exact brute force, with 2,105,770 emitted seeds and 79 empty lists.** The generator solver covers every width 12 through 24, plus native graph slices. Both carry-cube reporters were checked at each of those widths and on native raw slices.

| Check | Comparisons | Oracle domain or additional certificate |
|---|---:|---|
| Generator graph solver | 42 target lists | 34,611,200 oracle points, 23 whole domains, 73,824 additional true-anchor containments |
| Supplied matrices and streamed seeds | 8 target lists | Four full 4,096-seed passes, including a 4,096-hit target and the wide-certificate fallback |
| Modular cube and perturbed-phase reporters | 867 target lists on 28 cubes or slices | 2,101,600 raw seeds, every attained label checked |
| Modular minor | 823 physical pair evaluations | Five accepted checks at weights at least 15, including a saddle at $n=131{,}072$ |
| Communication table | 349,200 physical entries | Five finite-field ranks and the entire real singular spectrum on nominal and perturbed tables at four widths |
| Mirror incidences | 781,824 cosets | 4,721,664 exact word evaluations in the two directions |
| Native interactions | 155,040 prescribed 13-sets, plus all 14-sets | Complete $2^{20}$-vertex ANFs on each of two traces |

The native generator example with $H_0=1,R=117$ actually uses $(k,e)=(8,22)$, giving both exponent charges 56 at width 64. The two other native audits use $H_0=-1,3$, with planted hits. The graph implementation verifies from the left, while its native slice oracle inverts from the right and subtracts $G$. Whole-domain oracles instead mix both words at every seed. The two native residue-reporter oracles each exhaust $2^{20}$ raw points. They cover the whole saddle cube and a slice of the 26-bit wide cube retaining every paired site. The generator implementation performed 6,081,036,724 candidate checks, including repeated anchor incidences before exact verification. These counts describe the verification runs. [Generator lists](chart.csv) · [Supplied-input lists](streams.csv) · [Residue-reporter lists](modular.csv)

Run in this directory with Python 3, NumPy 2 and a C++20 compiler. Builds put their temporaries and binaries in the wave directory. The verification backend covers word widths 12–64. For supplied certificates with denominator or coefficients outside its signed-32-bit interface it streams answers with the universal top-band chart. The mathematical generator bound uses polynomial-valued $H_0$ and arbitrary-precision coefficients.

~~~sh
set -eo pipefail
python -B chart.py build
python -B profiles.py build
python -B chart.py audit | diff - chart.csv
python -B chart.py streams | diff - streams.csv
python -B modular.py lists | diff - modular.csv
python -B modular.py minor | diff - minor.csv
OPENBLAS_NUM_THREADS=1 python -B algebra.py rank | diff - communication.csv
python -B algebra.py mirror | diff - mirror.csv
python -B algebra.py batch
python -B profiles.py carries | diff - carries.csv
python -B profiles.py queries | diff - projected.csv
python -B profiles.py rank | diff - ranks.csv
~~~

For a supplied observation, run `python -B chart.py solve n K1 K2 G H0 target` and put one pair of left and right row masks per line on standard input, least-significant syndrome row first. The program prints one raw seed per line.

**Open.** No unrestricted $H^{.555}$ refined-cube or $H^{.6380}$ raw-cube uniform-target reporter follows from these results. The exact all-instance rate for unrestricted representations, group-OR probabilistic polynomials, and dissection after conditioning inside limbs remains open. Every fixed prime and the reals are covered by the degree theorem for the modular family. Worst-case probabilistic degree over all physical refined formulas remains open. The structured high-half promise with a free dense low half, and the full $g=24n/64$ final-generator promise, still lack an all-matrix improvement. The established universal uniform-target exponent remains **$113/128$**.
