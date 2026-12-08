# Wave 15A · Cyclic joins, a retained generator and mixed observations

Fix the multipliers, stride and observation matrix, and let $t$ be uniform. Write $I=K_1^{-1}$, $J=K_2^{-1}$, $N=2^k$ and $m_0=n/64$. The table gives base-two time exponents. The frontier for unrestricted inputs is $56.5m_0$.

| Hypothesis | Expected time, base-two exponent |
|---|---:|
| Either final multiplier direction has signed weight $s=o(\log n)$, arbitrary tap positions | $49m_0+o(n)$ |
| $\limsup s/\log_2 n<c_*=1/\log_2(128/5)=0.21376328\ldots$ | Strictly below $56.5m_0$ |
| $\lVert J(2^b-H)\rVert_{2^{2b}}\le2^g$, odd polynomial-value $H$, **every** allowed residual and upper suffix | $55m_0$ at $g=12m_0$, $394m_0/7=56.285714\ldots m_0$ at $g=14m_0$. Strict gain up to $g<(14.3-\epsilon)m_0$. |
| Two invertible halves, only mixed interior rows, all high nullities zero through $b$, family in §4 | $56m_0$ for every multiplier and stride |
| Physical tile, $k=10m_0$, $\lVert I(2^b-H)\rVert_{2^{2b}}\le 2^{24m_0}$, polynomial $H$ | $10m_0$ per tile, including discovering both the cells and all deterministic interval hits |
| Same tile, independent signed bands $I=r+2^bc\bmod 2^{2b}$, $\max(\lvert r\rvert,\lvert c\rvert)\le2^D$ | $\max(10m_0,3m_0+D)$. Sub-$N^{5/4}$ through $D<(9.5-\epsilon)m_0$. |

A second result gives an asymmetric projected join with partially compiled unordered high tables and an exact short-prefix compatibility test. The shared arithmetic packing table for the $24m_0$ first-inverse result takes $O^*(2^{20m_0})$ bits and construction time. The bounds on multipliers allow every full-rank observation and stride. The tile bounds apply to transverse physical tiles of a fixed observation and average over target and tile.

## 1. Arithmetic, graph counting and a packed modular index

Put $P=2^n$, $a=\lfloor(30n+32)/64\rfloor,\ b=\lfloor(27n+32)/64\rfloor,\ h=n-2b$, $I=K_1^{-1}, J=K_2^{-1}$, $Y(x)=A_b^{-1}(Jx)$, $V(x)=IY(x)$. The forward word is $F(u)=K_2 A_b(K_1 A_a(u))$, with $A_j(u)=u\oplus(u\gg j)$. In the affine fiber $M_Lx\oplus M_Hy=t$, every solution obeys
$$
 \|V(y)-V(x)-G\|_P\le W=2(2^{n-a}-1).
$$
Each application of $A_a$ changes the ordinary word by at most $2^{n-a}-1$. Check any surviving pair by $u=A_a^{-1}V(x)$ and $F(u+G)=y$. In mean-work proofs each ambient raw pair has weight $1/P$, including on singular halves. All decision and output checks are exact for each target. $O^*$ hides polynomial factors. Scaled cuts use bounded rounding.

**Packing lemma.** Work modulo a dyadic modulus $m$. Suppose a genuine anchor difference belongs to $[-A,A]+\sum_{i=1}^j c_i[-r_i,r_i]$, with integer radii. Take a dyadic unit $v\mid m$ comparable to $A+1$, capped at $m$. Write $q=m/v$, $C=\lceil A/v\rceil+2$, and
$$
 D_t=\{d\in\mathbb Z/q:\ \|vd-\textstyle\sum_i c_i z_i\|_m\le tCv,\quad |z_i|\le tr_i\}.
$$
When the noise already covers the circle, one cell suffices. Otherwise round each input phase down in units of $v$. A true difference reaches $D_1$. Select the first still-unowned coarse residue as a center and assign the unowned residues in its translate of $D_2$. Store center pairs at differences in $D_5$. Disjointness of the selected $D_1$-translates follows from $D_u+D_v\subset D_{u+v}$. The assignment covers the group. True pairs reach stored center pairs, and reported rounded differences lie in $D_9$.

For fixed $t$, $D_t$ is covered by $O(t+1)t^j$ translates of $D_1$. Cover each integer interval $[-tr_i,tr_i]$ by $t$ translates of $[-r_i,r_i]$. Subdivide the noise interval into $O(t+1)$ intervals of radius at most $Cv/2$. Round the sum of a box translation and a noise-interval center to the nearest coarse multiple. Its error is at most $v/2$, within the remaining noise allowance. Thus there are $O(6^j)$ neighbors per center, by packing $D_1$-translates into $D_6$. Enumerating digit tuples for $D_2,D_5$ costs $O^*(\prod_i(10r_i+1))$ for constant $C$. Marking owners and finding neighbors costs $O^*(q\,6^j)$, since there are at most $q/|D_1|$ centers. Storage for the addresses and adjacency lists is $O^*(q\,6^j)$. A reported unrounded difference lies in a fixed enlargement of each radius. In particular it occupies at most $O(v)\prod_i(18r_i+1)$ residues up to an absolute constant. The same argument allows bounded extra radius factors from restoring missing digits. This is the cyclic packing of Wave 14C on a **coarsened** circle, with construction cost charged.

**Chart counting.** Let a coordinate mask $S$ of size $k$ describe the varying bits of either raw word. In the $n$-dimensional observation kernel each subspace fixing the exterior of one branch has dimension at least $k$. Choose $k$ directions on either side, remove their common $c$-space, and complete a basis. There are $2^{n-2k+c}$ blocks, each with $2^{k-c}$ private records per side. A branch's exterior word depends on one private record only. Expand $2^c$ shared completions after a join. This costs $O^*(2^{n-k})$ unary records. Every physical pair has exactly one expansion for its labels.

In particular, suppose the exteriors of the raw and middle words outside the same mask $S$ have a computable covering relation of maximum degree $2^f$ **in both directions**, constructed in $O^*(2^f)$ per exterior. Clear $S$ in each candidate middle word. Its missing bands of lengths $l_i$ contribute digit rays $I2^{s_i}$ of radii $2^{l_i}-1$ to the anchor difference. Build the packing at $v=2^{n-a}$. If $j$ is the number of bands, the total time is
$$
 O^*\big(2^{a+O(j)}+2^{k+O(j)}+
       2^{n-k+f+O(j)}+2^{n-a+k+2f+O(j)}\big).                 \tag{1}
$$
For the last term, fill both cleared middle words arbitrarily. Every reported anchor pair still lies in a constant enlargement after filling. A uniform pair of middle words has uniform scaled difference because $I$ is odd, so its passing fraction is at most $2^{k-a+O(j)}$. Each cleared pair represents $2^{2k}$ middle pairs and is attached to at most $(2^k2^f)^2$ full raw pairs. Divide by $P$. Check the actual anchors before emission. This prices every guessed incidence and every shared completion.

## 2. Logarithmically many signed taps

**Theorem 1.** Suppose $K_2$ or $J$ has a representation by $s$ signed powers of two modulo $P$. If $s=o(\log n)$, (1) gives $2^{n-a/2+o(n)}$. If $\limsup s/\log_2 n=c>0$, then for every fixed $2^{-1/c}<\eta<5/128$ it gives
$$
 2^{\,n-a/2+3\eta n+o(n)}.                                      \tag{2}
$$
In particular every $c<c_*$ qualifies. The guarantee covers arbitrary positions, both multiplier directions and growing negative representatives.

*Constructing the mask.* Combine or cancel duplicate positions, or recover a minimum-weight expansion of each supplied odd unit by binary dynamic programming. For bit $e$ and incoming carry $c\in\{0,1\}$ choose $d\in\{-1,0,1\}$ of the parity of $e+c$ and advance with $(e+c-d)/2$. The terminal carry is free modulo $P$. The zero-position coefficient is odd.

Choose $p=\lfloor n/\log^2 n\rfloor$ and $T=\lfloor p/\log^3 n\rfloor$. Among $0,\ldots,T$ there are two indices whose difference $z\ge1$ satisfies
$$
 \|ze/p\|_{\mathbb R/\mathbb Z}\le\eta\quad(e>0\text{ a tap}),\qquad
 \|zb/p\|_{\mathbb R/\mathbb Z}\le1/\log n .
$$
Indeed, a randomly translated torus box of side lengths $\eta$ in the tap coordinates and $1/\log n$ in the shift coordinate contains on average $(T+1)\eta^{s-1}/\log n>1$ indexed points. Repeated points also work. For $s=o(\log n)$ choose $\eta=o(1)$ sufficiently slowly that this inequality holds. Scan all $z\le T$ deterministically. For $0<\rho<1$ let $S=\{0\le i<n:\{zi/p\}<\rho\}$. Its interval count is $j=O(1+nz/p)=O(1+n/\log^3 n)$. The reduced period $p'=p/\gcd(p,z)$ is between $p/z$ and $p$. On any fixed phase arc of length $\theta$, any interval of word positions of length $m\le n$ therefore has $\theta m+O(n/p'+p')=\theta m+o(n)$ selected positions. This applies also to a union of two boundary arcs.

*Computing the exterior relation.* A source bit of $S$ whose positive tap sends it outside $S$ must lie within $\eta$ of an endpoint, **regardless of how many taps cross there**. Guess all those source bits, at most $2\eta n+o(n)$. For sparse coefficient $D$ write either $Dx=w$ or $x=Dw$. On each exterior run guess the incoming signed addition carry, with at most $2s+O(1)$ choices. Scan upwards outside $S$. The missing operand bit solves a parity equation whose coefficient at position zero is odd, in either direction. Divide the resulting even residual by two to advance the carry. The signed carry stays bounded by the sum of absolute digit coefficients plus two, by induction. Neighbors in earlier holes are precisely the guessed source bits whenever they enter an exterior equation. Requiring these exterior equations and run-boundary guesses defines the same bipartite relation when enumerated in reverse. This establishes the reverse degree bound even for false guesses. Deduplicate equal exterior words.

For $w=A_b(Y)$ guess the $S$-bits of $Y$ that shift down into its exterior. There are $o(n)$, by the bound on $zb/p$. Compute $w$ outside $S$ directly, or solve for $Y$ outside $S$ from high to low. Compose the two covering relations. Thus $k=\rho n+o(n)$ and $f\le2\eta n+o(n)$ because the carry contribution is $O(j\log(s+2))=o(n)$. Choose $\rho n=(a-2\eta n)/2$ in (1). Its two listing terms give (2), and the shared table build is smaller. For $s=o(\log n)$, both the boundary loss and the distance from $k=a/2$ are $o(n)$.

*Sharp growth order for this mask certificate.* For any fixed $\eta<1/2$, some nonadjacent tap sets of size $s=\omega(\log n)$, $s\le n/2-O(1)$, defeat **all** the above slowly advancing characters, even if $p$ is chosen after seeing the taps. Sample $s-1$ distinct positive even positions without replacement and include zero. For any $p\le n/\log^2 n,\ 1\le z\le p/\log^3 n$, the reduced period on even positions is at least $\log^3 n/2$. The fraction of eligible even positions at distance at most $\eta$ is $2\eta+o(1)$ uniformly, by the same period count. The probability that all selected positions qualify is at most $(2\eta+o(1))^{s-1}$. Union bound over fewer than $n^2$ pairs. This establishes the order $\Theta(\log n)$ for this simultaneous-approximation certificate. The coefficient $c_*$ is sufficient. Determining the optimal coefficient and the largest weight for unrestricted solvers remains open.

*A dense-residual consequence.* A low-precision relation $Ax+2^{2b}U x=Bw\bmod P$ can be handled by the same exterior algorithm. For example take $H=1$ and residual $R=(2^d-1)/3$ for even $d=24m_0+O(1)$, with an arbitrary high suffix of $J$. Then $A=-(2^d-1)(1+2^b)$, $B=3$, and $2^{2b}U=BJ-A$ modulo $P$. Both sides have bounded signed weight. Guess boundary source bits for both, and the bits of $x$ in $S\cap[0,h)$. The high term is then known in the forward direction. In the reverse direction those low bits and the already solved exterior give it before it is needed, since $2b>h$. The bit equation for the signed difference again has an odd coefficient on the missing bit. The extra guess costs $\rho h+o(n)$. Balancing (1) with $f=\rho h+o(n)$ gives $\rho=a/(2n+h)$ and exponent $n-a(n-h)/(2n+h)+o(n)=(1202/23)m_0+o(n)$. The alternating residual has linearly growing ordinary and signed weight. Adding or subtracting one power of two flips one run and its terminating bit, changing the number of binary transitions by at most two. A linear number of transitions requires a linear number of signed taps.


## 3. The thick final inverse past the rectangular limit

**Theorem 2.** Let $H$ be an odd signed polynomial-value integer and $R$ the centered representative of $J(2^b-H)\bmod 2^{2b}$, $|R|\le2^g$. Let $0\le\delta\le h$, $s_0=h-\delta$, $L=\ell+g\le b$, $\delta\le L$, with $0\le s_0<b$. Vary $\ell$ raw bits at each of $s_0,s_0+b$ and the top $\delta$ bits. Put $j=(s_0+L-b)_+$. For arbitrary $I,G,M$ the expected time is
$$
 O^*\!\left(2^{n-2\ell-\delta}
       +2^{\,n-a+2\ell+g+2\delta+j}\right).                    \tag{3}
$$
A fixed-dimensional index can use polynomial preprocessing and individual block lists. The explicit cyclic index above uses $O^*(2^{a-\delta}+2^{2\ell+g+\delta+j})$ shared preprocessing and space in addition to the block lists, below the time exponent at the displayed cuts.

*Limb arithmetic.* Put $B=2^b,\ Q=H^2,\ m=2^{n-\delta}$. Multiplying the defining congruence by $2^b+H$ gives $QJ=-R(H+2^b)\bmod B^2$. In a raw coset let $x_0$ have all varied bits zero, with varied lower digits $u,v\in[0,2^\ell)$. Write $w=Jx$. Above its first $s_0$ bits, it has two $b$-bit limbs $w_0,w_1$, followed by a top digit $w_2<2^\delta$. Stars denote the corresponding limbs of $Jx_0$. With ordinary signed differences, exactly
$$
 Q(w_0-w_0^*)=-RH u+B c,\qquad
 Q(w_1-w_1^*)=-R(u+Hv)-c\pmod B,\qquad |c|\le Q+|H|.         \tag{4}
$$
This last inequality uses $2^L\le B$. It includes negative residuals and both directions of ordinary limb wrap.

Let $D=2^L$. For each limb its true high-block displacement
$\beta_i^*=\lfloor w_i/D\rfloor-\lfloor w_i^*/D\rfloor\bmod (B/D)$
belongs to a fixed polynomial list $\mathcal B$. Indeed (4) puts $\Delta w_i$ in intervals $tB/Q+[-C D,C D]$, with $|t|,C=\mathrm{poly}(n)$, since $|\Delta w_i|<B$. Taking integer parts after division by $D$ and allowing one incoming unit constructs the list. Guess $\beta_0,\beta_1$ independently.

Build a synthetic $w$ using the true first $s_0$ bits, the guessed high blocks in $w_0,w_1$, zero bottom $L$ bits in both limbs and zero $w_2$. Apply $A_b^{-1}=1+\mathrm{shr}_b+\mathrm{shr}_{2b}$ over $\mathbb F_2$. Below $s_0+b$, clear the intervals $[s_0,s_0+L)$ and $[0,j)$. Above them, **replace the entire upper limb by $w_1^*$**, and work modulo $m$. Call the resulting anchor $C_\beta$. If the guesses are true, the lower part of $Y-C_\beta$ consists solely of two nonnegative digits of widths $L,j$. This follows by shifting the two cleared bands down explicitly. The extra top digit contributes only to the lower window since $\delta\le L$. In the upper limb $Y_1=w_1\oplus w_2$, so $|Y_1-w_1|<2^\delta$ (zero for $\delta=0$). This is the one place where applying a rectangular envelope to both limbs would lose a factor $2^g$.

From (4), the scaled phase difference of a true pair is found by joining on $QI C_\beta\bmod m$, translating by $QG$. Its noise radius is $QW$. Its digit rays, with radii enlarged for two branches as needed, are
$$
 (QI2^{s_0},\,2^L-1),\quad (QI,\,2^j-1),\quad
 (I2^{s_0+b}R,\,2(1+|H|)(2^\ell-1)),\quad
 (I2^{s_0+b},\,2(Q+|H|+Q(2^\delta-1))).
$$
Omit zero radii. The upper progression uses one scalar $u+Hv$. Its length is independent of the height of $R$. The packed index reports a fixed enlargement of this box.

*Accounting for incorrect guessed blocks.* This step is also needed when the halves of $M$ are singular. For every raw word completing a reported coset, change **only** each high-block digit of its actual $Jx$ by $\beta_i-\beta_i^*$, cyclically, leaving the low parts alone. At fixed offsets this map is a permutation of full words, independently on each branch. Its lower inverse-shift bits outside the two cleared windows now agree with the guessed anchor. In its upper limb (4) gains only $QD(\beta_1-\beta_1^*)\bmod B$, a fixed translation after the offsets are fixed. Thus after restoring the missing digits, every reported incidence obeys a constant enlargement of the same box on a pair of these permuted words, with a polynomial choice of translations. Uniform independent words stay uniform under these separate permutations, inverse shifting and odd multiplication by $QI$ modulo $m$. Union over the polynomially many actual and guessed labels. The passing fraction is at most
$$
 O^*\big((W+1)\,2^{L+j+\ell+\delta}/m\big).
$$
Expanding shared completions therefore costs the second term of (3). Constructing the lists costs the first. On a qualifying pair require the true guessed blocks before emitting the seed. No distribution of carry signs or of $R$ was assumed.

*Cuts.* In units of $m_0$, write $g_0=g/m_0$. For $0\le g_0\le38/3$, take $\delta=0,\ \ell=(30-g_0)m_0/4$, giving $j=0$. The saving is $(30-g_0)m_0/2$. For $38/3\le g_0\le143/10$, take
$$
 \ell=(81-4g_0)m_0/7,\qquad
 \delta=(-38+3g_0)m_0/7 .
$$
Now $s_0+L=b$, so both competing terms balance with saving $(124-5g_0)m_0/7$. Bounded integral rounding can introduce a bounded spill. All these cuts satisfy the stated limb hypotheses. To optimize (3), fix $\delta$. Increasing $\ell$ increases setup saving and decreases the candidate saving. At their intersection, increasing $\delta$ changes the saving by $+1/5$ on the spill side and by $-1/2$ on the no-spill side. The optimum is the zero-top boundary or their intersection. An exhaustive search through a prescribed polynomial range finds $H$ if needed. The $14.3$ endpoint concerns (3).

## 4. Asymmetric high deletion and mixed interior rank

Delete the top $w_L,w_H\le b$ raw digits, let $y=\max(w_L,w_H)$, $v=\min(y,h)$, $m=2^{n-y}$, $R_H=\operatorname{rank} M_{\rm high}$, and $z=w_L+w_H-R_H$. Let $K'$ be the direction space of the projected fiber. Write $\alpha_i$ for the dimension of observation row combinations supported exclusively on branch $i$ below its cut, $D_i=2^{n-w_i-\alpha_i}$. To include the optional short physical test choose $0\le d\le(h-y)_+$, taking $d=0$ when $y>h$. Let
$$
 \rho_i=\dim \operatorname{pr}_{[0,\min(n-w_i,2b+d))}(K'_i),
$$
where $K'_i$ is the private subspace with the **opposite** projected coordinate zero. These are ordinary binary elimination ranks. Define $T_d$ as all low $d$-bit pairs
$$
 (u\oplus v,\ (u+G)\oplus(v+(G\gg a)+c))\bmod 2^d,
 \quad 0\le u,v<2^d,\quad c\in\{0,1\}.
$$
The notation in the second coordinate means truncate both sums before XOR. For $d=0$ there is one pair. This cover contains the low $d$ bits of $A_a(s),A_a(s+G)$ on every raw seed, by guessing the carry into bit $a$. Store its distinct edges and adjacency lists in $O^*(2^{2d})$.

**Theorem 3.** Classify the high bit positions into single/shared and two/three surviving inverse-shift copies. For the four respective types let
$$
 (b_j,q_j)=(4,2),(8,2),(10,7/2),(36,15/4)
$$
in the order single-two, single-three, shared-two, shared-three. Of $m_j$ positions of type $j$ compile any $t_j$. Set $B_*=\prod b_j^{t_j}$, $Q_*=\prod q_j^{m_j-t_j}$, $\pi_d=|T_d|/2^{2d}$, and $U_i=\min(2^{\rho_i},2^d,|T_d|/2^d)$. In either orientation $i,j$, listing takes
$$
 O^*\left(2^{2d}+B_*+D_i+D_j U_i
 +2^{n-z}\pi_d \min\{1,(W+1)2^{y+v}/m\}\,Q_*
 +(2W+1)2^{R_H}\right).                                       \tag{5}
$$
The global packing table, if used instead of fixed-dimensional lattice bins, adds $O^*(2^{(a-y)_+}+2^{y+v})$ construction time and space. In particular (5) includes asymmetric high cuts, partial unordered compilation, the private projection ranks of the mixed relation and the short physical guard in the same join.

*Proof.* Quotient $K'$ by its left- and right-only subspaces. The resulting affine components are complete products whose projections on either side are disjoint. A repeated coordinate would make the difference private. Their total unary record counts are $D_i,D_j$ by row-space duality, and there are $2^{n-z}$ projected pairs.

For a projected word form $Y_i^0=A_b^{-1}(Jx_i\bmod 2^{n-w_i})$. Modulo $m$, clear in **both branches** the union of the larger cut's two lower windows, at starts $\max(0,n-y-ib)$, $i=1,2$, of widths $y,v$. Discard a zero-width window. These windows nest the smaller cut's live positions. Join the two cleared anchors multiplied by $I$ with noise $W$ and rays $I$ times their starting powers of two, of digit radii $2^y-1,2^v-1$. Restoring either true word changes each digit only within the same range. This gives the coarse fraction in (5). For $d>0$ the exact raw tag $V(x)\bmod 2^d$ depends only on the low $2b+d$ raw bits, and every cleared bit has position at least $d$.

In one component at most $\min(2^{\rho_i},2^d)$ tags occur on side $i$. Build the coarse index under those tags. For a record on side $j$, intersect its $T_d$-neighborhood with the component's tag set by scanning the shorter list and testing membership on the other. Probe the resulting tagged coarse cells. Uniform target followed by a uniform side-$j$ record gives a uniform projected word (all projections are affine translates of a fixed space with the same size). Thus the mean neighborhood length is $|T_d|/2^d$. This proves the unary term. Conditional on the two tags, true middle phases are uniform on the appropriate classes modulo $2^d$. Each fixed restored digit choice gives at most $O(1+W/2^d)$ noise values on its class. Since $W\ge 2^d$, conditioning gives the same coarse upper bound. Equivalently fill the cleared bits, which preserves tags, and enlarge the two radii by a constant. Unconditionally the tags are independent uniform on the projected-base average.

Only after a coarse hit, use the exact high table. A varied bit $p$ of $Jx$ has weight $I(2^p\pm2^{p-b}\pm2^{p-2b})$, dropping clipped copies. Signs are the corresponding bits of the zero-padded inverse shift. Complement left selections, adjusting the offset. For one branch there are two or four types and two selections each. For two branches sort the types. With $d_0=2$ or 4 types, equal pairs have three choices with both middle orientations retained, different pairs four, giving $3d_0+4\binom{d_0}2$. Tabulate the modular sums of compiled positions per unordered profile and issue one range query per omitted selection vector. Coincident sums keep their labels. Across the uniform projected-base experiment the low bits of each padded $Y_i^0$ are uniform by triangular bijectivity of the padded inverse shift at that precision. All live sign bits of both branches are distinct and are in the cleared windows. They are independent of each other, of the coarse address and of the tags. Hence omitted shared positions have mean selection counts $4-1/2$ or $4-1/4$ **also after coarse/tag filtering**. This justifies multiplying by $Q_*$. The estimate on actual high-table returns is $(2W+1)2^{R_H}$ because each raw interval pair is tried for at most $2^{R_H}$ compatible base targets, and on the ambient product there are $P(2W+1)$ interval pairs (with the trivial cap $P^2$). Test the high syndrome and seed on each orientation. This also proves the compressed table is a complete reporter.

*An exact limitation.* For any fixed predicate or work function $f$ of a projected raw pair independent of the target, its sum over bases has target mean **exactly** $2^{n-z}\mathbb E_{\rm uniform\,base} f$. Every projected pair occurs for exactly $2^{R_H}$ targets. The unary counts above are also exact. Thus attributing an additional factor for mixed rows to the basic high-only test double-counts the syndrome restriction. When both halves are invertible, $\rho_i=w_j-z(n-2b-d,w_j)$ for $d>0$, with the cuts ordered by the two branches. This follows by restricting kernel vectors to opposite top $w_j$, then killing the own low $2b+d$ positions. In particular zero high nullity at all these cuts gives full private rank. The following forward half of the matrix certificate handles a purely mixed example even in that case.

**Mixed prefix rows inside the projected join.** The low-prefix method can also operate *inside* (5). This variant filters queries by the actual mixed-row syndrome before searching a coarse bucket. Suppose $y\le h$. Choose $p_L,p_H\le\min(h-y,a-b,n-a-b)$, $p=\max(p_L,p_H)$, and $d\le h-y$. Use the augmented unary tag
$$
 \tau_i=(x_i\bmod 2^{p_i},\ V(x_i)\bmod 2^d),\qquad e_i=p_i+d.
$$
Let $\mathcal A$ be the following explicitly enumerable relation on the two tags. On the two raw limbs of length $q=b+p\le a$ at positions 0 and $a$, enumerate the pair of first-shift output prefixes of $u,u+G$, allowing either carry into $a$. From each prefix $v$, the low $q$ bits of $K_1v$ determine $x_i\bmod 2^{p_i}$ by applying $A_b$ then $K_2$. Retain distinct augmented tag pairs. Let $r$ be the mixed-prefix row rank defined in Theorem 4 below, and $r_j$ its subdimension supported on side $j$ alone. Put $\rho_i'$ equal to the rank of the private side-$i$ projection onto the low $\max(p_i,2b+d)$ bits if $d>0$, or the low $p_i$ bits if $d=0$.

In (5) one can replace $\pi_d$ and $U_i$ respectively by
$$
 \frac{|\mathcal A|}{2^{e_L+e_H}},\qquad
 1+\min\left(2^{\rho_i'},\,2^{e_i},\,
            \frac{|\mathcal A|}{2^{e_j+r-r_j}}\right).          \tag{5a}
$$
The table build $2^{2d}$ is replaced by $O^*(50^{q/3})$, at most $2^{56.43857m_0+O(1)}$ even at $q=a$. Smaller actual tables can be used. The factor $2^{-(r-r_j)}$ charges row information exactly once, in query fanout.

To see the construction cost, read the two raw bits at each position and track the four possible carry pairs. For a chosen output pair of bits, update their reachable subset deterministically. Enumerate the resulting trie of distinct output pairs and discard empty states. Every live prefix extends, so the number of nodes is at most $O(q)$ times the number of complete output pairs. On three positions, even allowing all entering carries, the maximum over the two stride digits of the number of different paired output words is 50. This finite integer maximum follows by taking, for each $g,h\in[0,8)$, the cardinality of
$$
 \{(u\oplus v,\,((u+g+c)\bmod8)\oplus((v+h+c')\bmod8)):
              u,v<8,\ c,c'\in\{0,1\}\}.
$$
Direct enumeration is 16,384 elementary quadruples over all stride choices. Cutting into triples and allowing fresh carries between them proves the claimed build exponent.

Index $\mathcal A$ by the side-$j$ tag **and** the syndrome under the $r$ prefix rows and store its distinct side-$i$ neighbors. A seen right word already fixes $\alpha_j$ target rows. Their intersection with the prefix rows has dimension precisely $r_j$. Each compatible neighbor therefore has the required target syndrome with conditional probability $2^{-(r-r_j)}$. Each side tag is uniform because the independent middle-word bits at offset $b$ make the low output prefix uniform even after the bottom raw tag is given. This proves the exact mean dictionary degree and the unary upper bound in (5a). Its queries can be intersected with the component tag set by scanning the smaller list.

Conditional on both middle prefixes through $\max(b+p,d)\le n-a$, the remaining high phase difference is uniform on its residue class. The same arc counting as in (5) applies. Also, the original raw-output prefix depends only on middle bits in $[0,p_i)$ and $[b,b+p_i)$. Since $p_i\le h-y$, these intervals miss both cleared sign windows, as does the low raw tag. The conditional high-table query factors are preserved. This proves (5a), including its candidate term. It combines mixed prefix rows, a forward arithmetic compatibility cover, asymmetric high deletions and partial high compilation in one projected join. Larger interior prefixes can use the different ownership in (6).

**Theorem 4.** For $p_L,p_H\le\min(a,b,n-b)$, put $p=\max(p_L,p_H)$, $P_\Sigma=p_L+p_H$,
$$
 r=n-\operatorname{rank}[M_L[:,p_L:n]\mid M_H[:,p_H:n]].
$$
Choose $0\le d\le p$. Give list A every seed bit with residue modulo $a$ in $[d,p)$, and list B the others. Let $m_A$ be the number given to A and $Z_d=\min(2^{P_\Sigma},|T_d|)$. Listing takes
$$
 O^*\!\left(2^{m_A}+2^{n-m_A}+2^{P_\Sigma-r}
       +2^{m_A+P_\Sigma-r}Z_d+2^{n-r}\right).                 \tag{6}
$$
Here $|T_d|\le 2^{2d}$ is enough for the separation. The minimum over (5), (6), their orientations, the earlier forward ownership interval $[0,c)$, and the universal cut is a computable sufficient matrix invariant for strict improvement when its exponent is below $113n/128-\Omega(n)$. Formula (5) uses only ranks, cuts and the small stride table. Replacing the table by its trivial bounds and taking $d=0$ in (5) gives a certificate depending only on $M$ for every stride. A necessary invariant for arbitrary algorithms is open.

*Proof.* Guess the constant number of carries entering successive ownership bands in $u+G$, enforcing the outgoing values. The shift by $a$ preserves ownership, so the branch middle words are additive sums $A_i+B_i$ after multiplication by $K_1$. Below $p$, the B contribution before that multiplication is supported on $[0,d)$. Both branches' values come from two $d$-bit raw seed slices at positions 0 and $a$ and the carry into $a$. Consequently at the two requested precisions the B bottom-digit pair has at most $Z_d$ possibilities. Read the **distinct actual pairs** directly from the B buckets in (6). Bucket B also by its two width-$p_i$ digits starting at $b$.

Enumerate the $2^{P_\Sigma-r}$ allowed prefix pairs by row elimination, then undo $K_2$ at each precision to get $w_i$. For each A label and B bottom pair $\beta_i$, try the two carries $e_i$ into bit $b$. The complementary B upper digit is
$$
 ((A_i+\beta_i)\bmod 2^{p_i}\ \oplus\ w_i)
              -(A_i\gg b)-e_i \pmod{2^{p_i}} .
$$
Look up the B bucket, check the actual carries and the original equation. Each true seed has its unique compatible transcript and carry pair. Each fixed label pair and carry guess gives one projected syndrome, met with probability $2^{-r}$. This proves all terms of (6).

*Purely mixed interior family.* For $n=64m_0$ take $[S\mid S\Pi]$ with any invertible row mixing $S$. Reverse the $8m_0$ positions $[8m_0,16m_0)$ within themselves, and reverse the remaining $56m_0$ positions in their own ordered list. Invertibility of both halves forces every nonzero row combination to use both branches. Through top cuts $w_L,w_H\le27m_0$, the two suffixes occupy opposite ends of the $56m_0$-list, with total length at most $54m_0$, so $z=0$. The same exterior reverse list contributes no low rows through $p_L,p_H\le27m_0$. At $p_L=p_H=16m_0$ the interior block gives $r=8m_0$. Use $d=4m_0$ in (6). Then $m_A=24m_0$, $Z_d\le 2^{8m_0}$, and the lookup and output exponents both equal $56m_0$.

For the previous prefix-owned forward bound to beat $56.5m_0$ requires $r>7.5m_0$. Since the interior list is reversed, this forces $p_L+p_H>31.5m_0$, even for asymmetric cuts. Its B build requires $m(c)=2c+\min(c,4m_0)>7.5m_0$, hence $\min(c,4m_0)\ge2.5m_0$. Its lookup exponent is at least $2(p_L+p_H)+\min(c,4m_0)-r>57.5m_0$. The high-column table alone has $2^n$ projected bases, and the symmetric projected-lattice bound with zero nullities and zero one-branch ranks balances at the universal rate. The new ownership removes the third raw limb from the charged A labels. This separation holds after arbitrary dense row mixing.


## 5. Fine cells for all multipliers and a shared table on physical tiles

On a transverse tile let $N=2^k,\ 1\le k\le h,\ k\le b$. Each label fixes the low $n-k$ output bits of its own branch. The opposite label can change only its high $k$ bits. The two full phases to be compared are $V(x)$ and $V(y)-G$. We count discovery, proposals, and exact checks, including every same-cell pair.

**Theorem 5.** For every $I,J,G$, a tile-wide partition into at most $B_0\ge2$ cells can be constructed in $O^*(N)$ time. All same-cell edges can be visited in expected
$$
 O^*\!\left(N+N^2\min\{1,(1+N/(B_0-1))2^{k-b}\}\right).        \tag{7}
$$
Any independent complete reporter for the deterministic interval can be combined with (7) by adding its cost. At $k=10m_0,\ B_0=2^{\lfloor a/4\rfloor}$, (7) is $O^*(N)$ for **every pair of odd multipliers**.

*Proof.* Set $s_0=h-k$, $m_f=2^{s_0+b}$, and $D=2^{s_0+k}=2^h$. Color a phase $z$ using $K_1 z\bmod m_f$. The upper copied window begins at $s_0+b$ and vanishes here. The lower window consists of $k$ bits starting at $s_0$. A unary label therefore determines one aligned length-$D$ bin containing **every** possible transformed left phase. Subtraction of the known $K_1G$ on the right gives at most two possible bins. Compute these from the low output and its zero-padded pre-shift completion.

Sort the occupied left bin IDs. Give each successive $\lceil\#\mathrm{occupied}/(B_0-1)\rceil$ IDs a common color, and give their complement a separate color. Index right labels under the colors of their candidate bins and traverse compatible lists. For fixed left raw word, the projected left support of its tile is its coset of the fixed tile-direction projection. Thus the occupied bins and its color are fixed. A right label posted to that color has its **actual** bin either in the color or adjacent to a bin in the color. The actual transformed right phase is uniform conditional on the ambient left word. The conditional fraction is at most $3\lceil N/(B_0-1)\rceil D/m_f$, capped at one. This proves (7) even on tiles with coincident left bins. The independent interval reporter checks the original full-word interval on its own proposals.

**Generator-related first inverse.** Put $m=2^{n-k}$, and let $R_1=I(2^b-H)\bmod 2^{2b}$ be centered. Clear both $k$-bit windows from the padded middle-word unary anchor $C$. The true phase modulo $m$ is $I(C+2^{s_0}(z_0+2^bz_1))$, with both digits in $[0,N)$. Hence a deterministic interval hit passes the packed coarse test on $IC$ with
$$
 A=W+2^{s_0}(N-1)|R_1|,\qquad
 \text{one ray } I2^{s_0}\text{ of radius }D_1=(1+|H|)(N-1).
$$
Indeed $z_0+H z_1$ supplies that ray and $2^{s_0}R_1z_1$ adds to the noise when differences are taken. The two branches' digit differences have magnitude at most $N-1$. After restoring actual digits, all returned pairs still pass a fixed enlargement. The target-and-tile mean is $O^*(N+N^2\min(1,(A+1)(D_1+1)/m))$, plus (7). At $k=h=10m_0,\ |R_1|\le2^{24m_0}$, $A=O(2^{34m_0}),D_1=O^*(2^{10m_0})$ and $m=2^{54m_0}$. This proves the $O^*(N)$ selective reporter including both kinds of edges. The one-time packing uses $v=2^{n-a}$, with constant $C$ at these parameters. Its $O^*(2^{20m_0})$ addresses and construction work are shared by all targets and tiles. Eligibility, owners and neighbors depend on arithmetic across a progression of word values. With $2^{n-2k}$ tiles the build and target work together give $O^*(2^{54m_0})$. For an overlapping observation kernel the same coarse test and the block proof in §1 recover the whole-graph listing bound.

**Two independent bands.** At $k=h=10m_0$ write $I=r+2^b c\bmod 2^{2b}$ with signed $r,c$. The two digit errors modulo $m=2^{2b}$ are
$$
 r\,\Delta z_0+2^b(c\,\Delta z_0+r\,\Delta z_1).
$$
A sorted circular join at radius $W+(N-1)(|r|+2^b(|r|+|c|))$ therefore reports all interval proposals. Restore the digits as above and add (7). This gives the stated $\max(10m_0,3m_0+D)$ for $D=\log_2\max(1,|r|,|c|)$. The two bands vary independently, with arbitrary higher bits of $I$, arbitrary dense $J$, and arbitrary stride.

There is a matching obstruction to enlarging the independent heights by a **single unscaled connected unary interval** in this modulus. Let $c\ge 2|r|>0,\ cN=o(2^b)$. For any low output word the top $k$ pre-shift digit ranges freely. Its two copied digits have the forms $z\oplus p_0,z\oplus p_1$ for fixed masks. Compare the values where the first digit is 0 and $N-1$. Their unwrapped difference in the high coefficient $cz_0+r z_1$ is at least $(c-|r|)(N-1)$, and the low term changes by at most $|r|(N-1)$. Their circular distance is $\Omega(2^bcN)$, because the entire unwrapped range is $o(m)$. Every connected interval containing all unary phases therefore has this length on **every** label. If such intervals are assigned from a unary word and all potentially intersecting pairs are materialized, the actual right phase falling inside a given shifted left interval already forces a visit. Conditional uniformity gives $\Omega(N^3c/2^b)$ visits per tile on average. This explains the $9.5m_0$ boundary for this reporter even with full unary interval preprocessing. The full Wave 11C heights $(12.4037,15.4037)m_0$ for $(r,c)$ admit its seed reporter. At those heights charged reporting of all deterministic interval hits remains open.

**Unrestricted cell probes and shared advice.** In the usual static cell-probe convention, local computation is free. For actual arithmetic with public $M,I,J,G$, an exact decoder can enumerate a requested tile locally with **zero probes and zero advice bits**, including its interval edges or its seed answers. With hidden setup parameters they fit in $O(n^2)$ bits, readable in $O(n)$ word probes before the same computation. If the cost includes writing outputs, their length must also be paid. In a one-way communication formulation the setup participant can likewise transmit these $O(n^2)$ bits. Thus a positive exponential probe or one-way communication lower bound in that unrestricted formulation would contradict direct local evaluation. An ideal random permutation requires a different description size. The generator construction above implements a nonlocal index in the word-RAM model with $O^*(2^{20m_0})$ shared bits, strictly within $2^{(56.5-\varepsilon)m_0}$ for every fixed $0<\varepsilon<36.5$. Its tile time includes reading the index, constructing the colors and checking the resulting proposals. A general word-RAM time lower bound for unstructured multipliers and dense matrices remains open.


**Target-specific offline advice.** If arbitrary preprocessing is allowed to see the query target and only online time is charged, there is also an all-multiplier $O^*(N)$ mean online reporter at $k=10m_0$, including the full two-band family. Store one bit per physical tile indicating whether it contains any deterministic interval hit. This needs exactly $2^{n-2k}=2^{44m_0}$ bits on a transverse graph, within the proposed budget for $\varepsilon\le12.5$. Build the bitmap in $O^*(2^n)$ time by one traversal of the target fiber. Run (7) on every tile and scan all $N^2$ physical edges only on marked tiles. The expected number of marked tiles is at most the mean number of interval pairs, $2W+1$, by bijectivity of $V$ and uniform targets. Hence the total online work is $O^*(2^{n-k}+N^2(2W+1))=O^*(2^{54m_0})$. This separates target-specific space from charged construction time. The $20m_0$-bit-exponent generator table above is target-independent and its construction is included in the end-to-end bound.

## 6. Verification and remaining range

The checks use ordinary integer modular arithmetic, seeded component generators, and independent forward evaluation of the original equation. They include wrap, signed residuals, inverse-direction sparse multipliers, coincident high-table sums, both orientations of asymmetric cuts and genuine shared completions.

| Audit | Comparison |
|---|---|
| Complete $n=12,\ldots,24$ | 39 targets and **100,651,008** forward seed evaluations. All 39 mixed-prefix lists and all 39 asymmetric projected lists were equal to brute force (61 total seed answers). On 26 of the same targets an independent traversal checked the raw chart filters across the entire fiber. |
| Native matrix slices | Three 65,536-seed slices for the forward mixed solver, and three independent 65,536-point raw-output slices for the projected solver. The reference for each projected slice inverts the left output and tests the right. |
| Singular chart joins | 28 sparse/thick affine fibers or slices, including two full singular fibers at $n=12$ and both native joins. The 11,520 physical pairs collapse to 5,728 bases. All 33 seed answers matched. Every case has shared completions and both half projections singular. |
| Native residual-height sweep | At heights 8, 10, 12 and 14 bits, 8,192 raw pairs included 128 deterministic interval hits and 64 genuine seed hits. Every hit survived. The coarse test passed 77, 255, 166 and 695 of 2,048 pairs respectively. Each height used a different odd residual. |
| Generator-limb identities | 2,800 checks of true and deliberately incorrect block choices with $H=1,-3$. Another 28 independent 256-pair slices checked exact progression membership against the deterministic interval and seed predicate. |
| Physical tile reporters | 2,099,584 physical edges, including **two full $1024^2$ native tiles**. All 50 deterministic interval hits and all 632 true same-cell pairs were visited. The native tiles had 2 interval hits and 127 same-cell pairs. |
| Additional finite certificates | 672 signed-circuit completions and 369 reverse edges, 14,336 labeled unordered-table completions, **57,344** physical augmented-tag checks, all 64 three-bit stride pairs, 120 periodic masks, and 21,504 coarse address pairs on one- through seven-ray packing instances. |

The C++ matrix audit implements the exact graph completion on a coarse hit using its affine fiber, with a separate exhaustive multiset comparison for the unordered high tables. Its full-fiber sparse/thick filter audit uses the true exterior labels to isolate arithmetic correctness. The singular-fiber program also constructs the exterior candidates from their transcripts or block guesses before applying its join. The finite traversals use direct comparisons or exact sorted-ray queries where these are cheaper. The packed constructions prove the large-width resource bounds. Native verification covers the slices and complete physical tiles counted above.

Run the following commands in this directory. The CSV files are the checked outputs.

~~~sh
g++ -std=c++20 -O3 -march=native -Wall -Wextra audit.cpp -o .audit
./.audit 12 24 > audit.csv
./.audit 64 64 > native.csv
./.audit prefix > prefix.csv
python -B certify.py > certificates.csv
python -B certify.py --sweep > sweep.csv
python -B joins.py > joins.csv
python -B invariants.py
~~~

[Matrix and full-fiber audit](audit.cpp) · [Complete widths](audit.csv) · [Native slices](native.csv) · [Augmented tags](prefix.csv) · [Arithmetic, tiles and high tables](certify.py) · [Counts](certificates.csv) · [Native residuals](sweep.csv) · [Singular joins](joins.py) · [Join counts](joins.csv) · [Exact exponents and finite bounds](invariants.py)

The logarithmic weight threshold is order-sharp for the slowly advancing phase-mask method. An unrestricted maximum weight or a guarantee for every $o(n)$-weight multiplier is open. The retained upper generator certifies every thick final residual below $14.3n/64$ with linear slack. Reaching $24n/64$ on every residual remains open. Formulae (5), (5a) and (6) give sufficient matrix classes and an exact obstruction to adding a second rank discount to a target-independent coarse predicate. Necessity for all matrix solvers, charged linear-time tiles for the entire independent two-band first-inverse family, and an improvement for fully unrestricted $K_1,K_2,G,M$ remain open.

[Campaign](../../MATH_AND_WAVES.md) · [Wave 13B shifted bands](../xsetseed_astra_w13_fullcube/REPORT.md) · [Wave 14B thick chart](../xsetseed_astra_w14_dissection/REPORT.md) · [Wave 14C cyclic cells](../xsetseed_astra_w14_stridecarry/REPORT.md) · [Wave 14A projected joins and partitions](../xsetseed_astra_w14_adaptiveflag/REPORT.md) · [Wave 13A asymmetric high and low cuts](../xsetseed_astra_w13_densetile/REPORT.md) · [Wave 12C generator relation](../xsetseed_astra_w12_twosided/REPORT.md) · [Wave 11C two independent bands](../xsetseed_astra_w11_highoverlap/REPORT.md)

