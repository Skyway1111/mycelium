# Wave 16A · Sparse first multipliers, physical tiles and crossed interior joins

Write $t_0=n/64$. Each seed solver lists every solution for each target. The expected times average over the uniform target for fixed arithmetic and observation. Tile estimates also average over the transverse tiles of that target.

| Hypothesis | Result |
|---|---|
| $K_1$ or $K_1^{-1}$ has signed weight $s=o(\log n)$, arbitrary $K_2,G,M$ | $2^{7n/9+o(n)}$, or $49.77778\,t_0+o(n)$ in the exponent. Strictly below $113n/128$ also for $\limsup s/\log_2 n<0.17648826\ldots$. |
| $K_2$ or $K_2^{-1}$ has growing signed weight | The sufficient logarithmic coefficient rises from $0.21376328\ldots$ to **$0.24431304\ldots$** in either direction, and **$0.32329927\ldots$** for $K_2^{-1}$. The sublogarithmic exponent stays $49n/64+o(n)$. |
| Random positive taps, $s/\log n\to\infty$ | Simultaneous expansion for **every** linear-density physical cut in the undirected graph. In the direction used by multiplication, every such cut has a linear number of leaking source bits from the taps or the downward shift $b$. |
| Thick $K_2^{-1}$ with arbitrary residual | At $g=14.3t_0$ the Wave 15A volume charge is sharp for a common bounded-doubling packing shape on its two-limb chart, even using the exact joint progressions. The obstruction includes the clipped low copy and the top digit. |
| $I=K_1^{-1}=r+2^bc\bmod 2^{2b}$, both heights at most $D$, physical $k=10t_0$ tile | Charged interval and same-cell reporting in $O^*(2^{\max(10t_0,(13t_0+D)/2)})$ for $0\le D\le12t_0$. Sub-$N^{5/4}$ for $D<(12-\epsilon)t_0$. |
| Purely mixed interior rows, invertible halves, full joint bottom $15t_0$ and top $27t_0$ column cuts | **$O^*(2^{55.5t_0})$** on an explicit family for every $K_1,K_2,G$. Shifted ownership with a short final residue also gives **$O^*(2^{52t_0})$** on a separate interior family. |

The required seeds are the $u\in\mathbb Z/P$ satisfying $M_LF(u)\oplus M_HF(u+G)=t$ for uniform $t\in\mathbb F_2^n$. The unrestricted uniform-target bound remains $O^*(2^{113n/128})$. Throughout, $P=2^n$, $a=\lfloor(30n+32)/64\rfloor,\ b=\lfloor(27n+32)/64\rfloor,\ h=n-2b$, $I=K_1^{-1}$, $J=K_2^{-1}$. Write $v=A_a(u),\,Y=K_1v,\,w=A_b(Y),\,x=K_2 w$, where $A_j(z)=z\oplus(z\gg j)$. The two inputs are $u,u+G$ modulo $P$. $M=[M_L\mid M_H]$ has row rank $n$. Since $A_j^{-1}$ is the XOR of the surviving shifts by $0,j,2j,\ldots$, both $F$ and $V(x)=I A_b^{-1}(Jx)$ are permutations. Check a raw pair by inverting the left output and mixing the seed plus $G$. Every ordered output pair occurs in exactly one target fiber and has weight $1/P$ in the mean. $O^*$ suppresses polynomial factors. Linear cuts admit bounded integer rounding. [Campaign](../../MATH_AND_WAVES.md) · [Wave 15A](../xsetseed_astra_w15_crossjoin/REPORT.md) · [Wave 15B](../xsetseed_astra_w15_condcube/REPORT.md)

## 1. A mask on the first multiplier

**Theorem 1.** If either $K_1$ or $I$ has a representation by $s=o(\log n)$ signed powers of two modulo $P$, the whole-domain time is $2^{7n/9+o(n)}$. For $c=\limsup s/\log_2 n>0$, it is at most
$$
  2^{\,7n/9+(16/3)\eta n+o(n)}
  \quad\text{when}\quad
  2^{-1/c}<\eta<\frac3{16}\left(\frac{113}{128}-\frac79\right).
$$
The feasible coefficient is $1/\log_2(18432/363)=0.17648826\ldots$, with the exact expression equivalently $1/\log_2(1/\eta_*)$ for the displayed upper endpoint $\eta_*$.

*Phase masks.* Take $p=\lfloor n/\log^2 n\rfloor,\ T=\lfloor p/\log^3 n\rfloor$. There is $1\le z\le T$ with all nonzero tap phases $ze/p$ within $\eta$ of zero on the unit circle, and $za/p,zb/p$ within $1/\log n$. A uniformly translated torus box with these **side lengths** contains an expected $(T+1)\eta^{s-1}/\log^2 n>1$ of the indexed points at times $0,\ldots,T$. Subtract two times inside that box. A scan finds $z$. For sublogarithmic weight let $\eta=o(1)$ decrease slowly enough. A minimum-weight signed expansion, when needed, follows from the binary digit recurrence choosing $d=0,\pm1$ of the incoming parity and passing the integer carry $(\mathrm{bit}+\mathrm{carry}-d)/2$, with free terminal carry modulo $P$.

A phase arc of length $\alpha$ selects the positions $i$ with $zi/p$ on that arc. In every consecutive interval of length $m\le n$ it selects $\alpha m+o(n)$ positions, uniformly in the endpoints. The reduced period $p'=p/\gcd(p,z)$ lies between $\log^3 n$ and $p$. Complete periods and one partial period give error $O(n/p'+p')$. There are $O(1+nz/p)$ physical runs. These estimates hold for any bounded union of arcs.

*Projected arithmetic.* In one selected arc $C$, a signed product $y=D x$ can be run from $x_C$ to $y_C$, or in reverse. Guess the bits of $x$ outside $C$ whose translates enter $C$. Together they lie in two exterior endpoint strips, of total length at most $2\eta$ in phase. Guess the incoming signed carry on each run ($O(s+1)$ possibilities). Inside a run scan upwards. The coefficient at position zero is odd, so the equation modulo two determines the missing input or output bit, after which ordinary signed division updates the carry. The actual carry has magnitude $O(s+1)$ by the same recurrence. The cost per projection, including false guesses, is at most $2^{2\eta n+o(n)}$. An XOR shift or its inverse costs $2^{o(n)}$, since the boundedly many displaced arcs differ only on $o(n)$ sites. Addition or subtraction of $G$ costs one guessed carry per run.

Delete the top $k$ raw **output** bits on both branches. Each unary label knows the bottom $n-k$ bits of $w=Jx$, even for dense $J$. On an arc of density $\alpha$, complete its missing high $w$ bits in $2^{\alpha k+o(n)}$ ways. From that arc's full $w$ projection undo $A_b$, the first multiplication and $A_a$, add the stride, then apply $A_a,K_1,A_b$. This predicts a list of opposite **low** $w$-projections. Starting on the right uses $-G$. The two product traversals cost at most $4\eta n+o(n)$ extra bits, including when the supplied sparse unit is the inverse. The list depends only on the starting low arc tag. Deduplicate its tags.

*Opposite lookup directions.* Use two disjoint arcs of density $\theta/2$ each. A left record carries its actual second tag and lists predicted right first tags. A right record carries its actual first tag and lists predicted left second tags. Join on both fields. The two disjoint arcs give **independent** tests on the uniform ambient word pair. For each arc the accepting fraction is at most its list bound divided by $2^{(\theta/2)(n-k)+o(n)}$, the size of the opposite low-tag alphabet.

For completeness the affine fiber has a $k$-space fixing the left low output and a $k$-space fixing the right one, by rank-nullity. If their intersection has dimension $q$, split off this common space, use the two private complements and complete a kernel basis. This gives $2^{n-2k+q}$ blocks with $2^{k-q}$ records per list. Expand the $2^q$ shared labels only on matches. Every physical pair has one block and one expanded label. Each pair of records has at most one matching key, since its two actual tags determine that key. The time exponents for building the lists and expanding all matches are respectively
$$
 n-k+\theta k/2+4\eta n+o(n),\qquad
 n-\theta(n-2k)+8\eta n+o(n).
$$
The second follows by weighting every full ambient pair by $1/P$, including singular observation halves. At $k=n/3,\theta=2/3+8\eta$ the terms agree. At zero loss the balanced saving at $k=xn$ is $nx(1-2x)/(1-3x/2)$, maximized at $x=1/3$. This proves the stated rate. The dense final multiplier enters only in obtaining a unary prefix and in exact verification.

## 2. Unequal masks on the final multiplier

**Theorem 2.** With $s=o(\log n)$ on $J$ or $K_2$, the mean time is $2^{n-a/2+o(n)}$. At positive limiting coefficient $c$, choose fixed $\eta>2^{-1/c}$. For the ranges giving improvement, the exponents are
$$
 \begin{array}{c|c|c}
 \text{sparse unit}&\text{exponent up to }o(n)&
     \text{sufficient ceiling on }c\\ \hline
 J& n-a/2+\eta n &1/\log_2(128/15)=0.32329927\ldots\\
 K_2& n-a/2+2\eta n &1/\log_2(256/15)=0.24431304\ldots .
 \end{array}
$$
The change is to give the sparse product's **destination** a wider hole, in either direction of the inversion problem.

*Packing and counting lemma.* Let raw output holes have $k$ sites, middle-word holes $e$ sites in $j$ contiguous bands. Suppose a computable incidence relation between exteriors contains all genuine edges and has degrees $D_x$ from the raw and $D_y$ from the middle exterior. Given a raw exterior, list its distinct incident middle exteriors in $O^*(D_x)$ time (or with a common subexponential overhead). Clear the middle holes. A seed pair satisfies
$$
 \|V(x_H)-V(x_L)-G\|_P\le W=2(2^{n-a}-1),
$$
since each first shift changes its input by at most $2^{n-a}-1$. Thus join the cleared anchors scaled by $I$, with noise $[-W,W]$ and one ray $I2^{p_i}$ of radius $r_i=2^{l_i}-1$ per missing band starting at $p_i$, of length $l_i$.

Here is a shared index in growing dimension. Round phases down at step $v=2^{n-a}$. On the circle of $P/v$ addresses let $D_t$ consist of residues whose multiple by $v$ is within $4tv$ of some ray sum with radii $t r_i$. $D_s+D_t\subset D_{s+t}$. Select each first unowned address as a center and cover its still-unowned $D_2$-translate. Center $D_1$-translates are disjoint. The floor error is at most one coarse unit, so a true pair has address difference in $D_1$ and reaches center difference in $D_5$. Storing these neighbors confines reported address differences to $D_9$. For fixed $t$, split each enlarged digit interval into $O(t)$ translates and the noise into $O(t)$ subarcs of radius at most $2v$. Rounding their centers to the coarse circle fits the remaining $D_1$ slack. Hence $|D_t|\le 2^{O(j+1)}|D_1|$ and each center has $2^{O(j+1)}$ neighbors, by disjoint packing inside $D_6$. Enumerating digit tuples for $D_2,D_5$ costs $2^{e+O(j+1)}$. Filling owners and testing neighborhood addresses costs $2^{a+O(j+1)}$. Restored full middle-word differences occupy at most $2^{n-a+e+O(j+1)}$ residues, by enlarging each digit radius and the noise by constants.

In the affine blocks of §1 the list cost is $2^{n-k+O(j+1)}D_x$. To bound reported anchors, fill both middle holes arbitrarily. Every restoration of a reported pair passes the enlarged test. The difference of two independent full middle words times the odd $I$ is uniform, so there are at most $2^{2(n-e)+e-a+O(j+1)}$ reported anchor pairs in the ambient product. Each anchor attaches to at most $2^kD_y$ full raw words per branch. Weighting by $1/P$ bounds the leaf cost by
$$
                2^{n-a-e+2k+O(j+1)}D_y^2.                 \tag{1}
$$
Recompute the correct two anchors before emitting to avoid duplicate guesses. This proves the index and the counting bound used below.

*Degrees of the two exteriors.* Let the sparse product's source holes occupy a narrow phase arc $T$. Give its destination holes $U$ an arc containing $T$ and every tap translate of $T$, widened by at most $2\eta$ in phase. On the exterior of $U$, all operand bits feeding the equations are known from the exterior of $T$. Forward enumeration guesses only the run carries. In reverse, first guess the input bits in $U\setminus T$, then scan the exterior of $U$ upwards, solving with the same allowed carries. These are the two enumerations of the same relation, including false edges. Thus the degrees are at most $2^{o(n)}$ and $2^{|U|-|T|+o(n)}$. Composing with $A_b$ or $A_b^{-1}$ changes a hole boundary by $o(n)$, since $b$ has phase $o(1)$. More explicitly, use equal arc holes for that extra step and guess the $o(n)$ source bits crossing into its exterior in the forward equation. The same guesses support the downward reverse scan.

Put $w=2\eta n+o(n)$. For sparse $J$, take raw holes of size $k$, middle holes of size $e\le k+w$. Then $D_x\le2^{o(n)}$, $D_y\le2^{e-k+o(n)}$. The listing and leaf exponents are at most $n-k,\ n-a+k+w$, up to $o(n)$. Choose $k=(a-w)/2+O(1)$. For sparse $K_2$, start with narrow middle holes of size $e$ and take $k\le e+w$ raw holes. Now $D_y\le2^{o(n)}$, $D_x\le2^{k-e+o(n)}$, and the two exponents are at most $n-e,\ n-a+e+2w$. Choose $e=(a-2w)/2+O(1)$. Both shared table builds are smaller. The thresholds follow by comparison with $113n/128$. Thus even a one-dimensional character raises the previous coefficient when its two hole widths can differ.

## 3. Expansion for every cut, including the word endpoints

**Theorem 3.** Choose $s=\omega(\log n)$ distinct positive tap positions uniformly from $1,\ldots,n-1$. With probability tending to one, for all disjoint $A,B\subset[0,n)$ the number $E(A,B)$ of sampled undirected edges across them satisfies
$$
 E(A,B)=\frac{s}{n}|A||B|+o(s)\sqrt{|A||B|}.
$$
In particular a cut with both densities bounded below has $\Omega(sn)$ edge crossings and $\Omega(n)$ distinct incident vertices on either side. A uniformly sampled nonadjacent tap set obeys the same conclusion for $\log n\ll s\ll\sqrt n$, with zero included as the unit tap.

*Proof.* Embed the word into the first half of $\mathbb Z/(2n)$. Add both signs of each sampled length. Between physical sites exactly one of the two signs gives the undirected edge, without any artificial end-to-start edge. The nontrivial eigenvalues are sums of $2\cos(\pi j e/n)$, by direct Fourier diagonalization. The population means have magnitude at most $2/(n-1)$ by summing all roots and removing zero and $n$. For a sample without replacement the exponential moment of the sum is at most the corresponding with-replacement moment because the normalized elementary symmetric polynomial of the positive numbers $\exp(t X_e)$ is bounded by their arithmetic mean to the $s$-th power (pairwise averaging increases the symmetric polynomial). For a centered variable of range four, the logarithm of its moment generating function is at most $2t^2$, by bounding its second derivative, the tilted variance, by four. Exponential Markov and a union bound over the $2n-1$ frequencies give a common $O(\sqrt{s\log n}+s/n)=o(s)$ bound with high probability. The constant eigenspace contributes $2s|A||B|/(2n)$. Cauchy–Schwarz bounds the remainder as stated. Degree at most $2s$ gives the vertex claim. At $s=o(\sqrt n)$, adjacent sampled taps or a tap next to zero have probability $O((s^2+s)/n)=o(1)$, so conditioning preserves the conclusion. For any prescribed $\log n\ll s=o(n)$ one can also construct a nonadjacent example of that size by starting with $\min(s-1,\lfloor\log^2 n\rfloor)$ hard nonadjacent positive taps, adjoining the unit tap at zero and extending greedily. Each occupied position forbids at most three sites. Adding taps preserves the lower bound on the number of leaking vertices.

*Directed interpretation.* A terminal interval has **zero** outgoing multiplication leaks, for every positive tap set. For the actual multiplier-plus-shift circuit there is a uniform alternative. Let $S$ have both densities at least $\epsilon>0$, $c=n-|S|$, and $d=|S\cap[0,c)|=|S^c\cap[c,n)|$. If $d\ge\delta n$ for any fixed $\delta>0$, apply the theorem to these two ordered sets. All resulting edges go upwards from $S$, giving $\Omega(n)$ leaking source sites. Otherwise $S$ differs from the terminal interval in $2d$ positions. The terminal interval has exactly $\min(b,n-b,c,n-c)$ source sites whose downward $b$-shift leaves it inside the physical word. Editing $2d$ memberships changes this count by at most $4d$. Choose $\delta$ smaller than one eighth of the minimum density in this expression. This proves the alternative for every $S$ simultaneously. Together with the sublogarithmic masks, it gives the growth-order obstruction for arbitrary cut **geometry**. It prices boundary sites, without imposing a lower bound on algorithms which avoid guessing them.


## 4. Why keeping the two progressions can still fill the XOR box

Use the Wave 15A chart. Let $0\le\delta\le h,\ p=h-\delta,\ B=2^b,\ m=2^{n-\delta}=2^pB^2$. The raw word varies in two $\ell$-bit digits starting at $p,p+b$ and in its top $\delta$ bits. Write the pre-shift word $w=Jx$ as a $p$-bit bottom word, two $b$-bit limbs $w_0,w_1$, and a top digit $w_2$. Put $L=g+\ell\le b,\ j=(p+L-b)_+$. A unary label may include the **actual** high blocks $\lfloor w_i/2^L\rfloor$ of both limbs. A common shape means that within every such labeled raw coset, the possible phase words $IY\bmod m$ lie in one translate of the same set $E$. Its translate can depend arbitrarily on the coset and both actual blocks.

**Theorem 4.** At $g=(143/10)t_0+O(1)$, there is an allowed $J$ with $H=1$ and one odd $I$ for which **every** cut of this chart has either listing exponent at least $56.5t_0-O(1)$ or
$$
   2^n\,\frac{|[-W,W]+2E-2E|}{m}
         \ \ge\ 2^{56.5t_0-O(\log n)}.                       \tag{2}
$$
This includes any common shape designed using the exact coupled progressions. In particular, a certificate charging the volume of a constant enlargement of a bounded-doubling common body cannot push the threshold higher. Here listing means the $2^{n-2\ell-\delta}$ unary charge of this chart. Equation (2) is a support-volume obstruction. Label-specific shapes, finer labels splitting an actual high block, additional predicates, and direct word-RAM reporting have different costs.

*The XOR witness.* First use an effective lower digit length $l\le\ell$. Write $L'=g+l,\ j'=(p+L'-b)_+$. Take
$$
 R_0=2^{g-1}+3,\qquad J=R_0(1+B)\pmod P .
$$
Then $J(B-1)=-R_0\bmod B^2$. Assume $g-1\ge p+l,\ g\ge l+2,\ R_0\ge2^\delta,\ L'\le b$, and $p\ge j'+2$ when $j'>0$. These conditions hold for the effective cuts used below. The top suffix of this $J$ is a legal choice under the arbitrary-suffix promise.

Choose the bottom $p$-bit word $t$ divisible by three, and put $w_2=0$,
$$
 w_0=(2^{L'}-1-R_0)/2,\qquad 0\le w_1<2^{L'} .
$$
Increase the lower raw digit by one and decrease the upper raw digit by one. Since $J\equiv3\bmod 2^{p+l}$, the initial lower raw digit modulo $2^l$ is $3^{-1}w_0\equiv-2/3\pmod{2^l}$, distinct from the maximum. Exclude initial upper raw digits zero modulo $2^l$. Exactly a $2^{-l}$ fraction of $w_1$ are excluded for each $t$, by odd triangular multiplication in that limb. Neither digit change crosses a raw block boundary. Their combined pre-shift difference is $2^p R_0(1-B^2)$. Adjust the free top raw digit to keep $w_2=0$. Now $w_1$ has stayed **fixed** and $w_0$ has toggled all $L'$ low bits while staying in the same high block.

Put $z=(w_0\mathbin{\rm xor}w_1)\bmod 2^{L'}$. The two labeled words have the following exact ordinary difference in their low $p+b$ bits after $A_b^{-1}$, given by
$$
 2^p(2^{L'}-1-2z)+(2^{j'}-1-2v),\qquad
 v=(t\mathbin{\rm xor}(z\gg(b-p)))\bmod 2^{j'}.              \tag{3}
$$
The first term comes from the flipped main band. The clipped copy lies in the bottom $j'$ sites, where $Y_i=w_i\mathbin{\rm xor}Y_{i+b}$. All other sites agree. For each low $j'$-bit residue choose one $t$ divisible by three, using $t=0$ at $j'=0$. The assumed clearance guarantees such a choice. Before the exclusions, $z$ and $v$ run through a full $L'$-by-$j'$ digit rectangle. The integer spacing $2^{p+1}$ of the first term and the smaller second term give bounded multiplicity, also after low-limb wrap. The exclusions remove only a $2^{-l}$ fraction. Thus there are $\Omega(2^{L'+j'})$ **distinct** differences with the upper limb fixed. The factor $2^g$ in an aligned lower window survives fixing the upper progression coordinate.

Independently start a second coset at zero and change only its upper raw digit by $0\le z'<2^l$. Set the top pre-shift digit by the free top raw digit. The upper middle limb becomes $R_0 z'\mathbin{\rm xor} w_2$, producing $2^{l+\delta}$ distinct upper digits because $R_0 z'<2^{L'}$ and the starts are at least $2^\delta$ apart, hence in distinct aligned $2^\delta$-blocks. Again both true high blocks stay zero. Add these changes to (3). For a given resulting residue its upper digit determines the second upper digit up to a bounded carry, because each low-limb difference has absolute value below $2^{p+b}$. For a given second choice, translation preserves the distinct first changes. We have constructed a set $Z$ of sums of two physical within-label differences with
$$
              |Z|=\Omega(2^{L'+j'+l+\delta}) .                \tag{4}
$$
It is independent of $I$, and $IZ\subseteq 2E-2E$ for **any** choice of the unary translates. At $l=\ell$, (4) matches the old progression-plus-window product through an absolute factor in this parameter range. Signed-bit hulls for a prescribed output difference cannot discard these distinct physical displacements from a common support.

The matching geometric upper bound for this witness follows directly. Relative to the raw coset representative with both digits cleared, $w_0=w_0^*+R_0u\bmod B$ and $w_1=w_1^*+R_0(u+v)+c_0\bmod B$ with $c_0\in\{0,1\}$, since $R_0u< B$. Between any two words of the same label, the upper middle limb thus changes by $R_0(\Delta u+\Delta v)+e\bmod B$, $|e|\le 2^{\delta+1}+2$. The fixed high blocks confine all lower changes to widths $L,j$, including the downward copy of the top digit since $\delta\le L$. The resulting common sum of four integer intervals on fixed rays has $O(2^{L+j+\ell+\delta})$ residues even after any fixed dilation. Together with (4) this proves sharpness of the digit-volume exponent in the stated range.

*Noise and cuts.* For any $Z\subseteq\mathbb Z/m$ and uniform odd $I$, two distinct scaled points are within $2W$ with probability $O(W/m)$, capped at one. On their valuation layer the scaled difference is uniform. If its valuation unit exceeds $2W$ the probability is zero, and otherwise counting on that layer gives the bound. The expected number of coincidences among the $(2W+1)|Z|$ indexed sums with noise is consequently $O(W|Z|(1+W|Z|/m))$. Markov with a polynomial factor, a union bound over the $O(n^2)$ cuts and Cauchy–Schwarz give **one** $I$ for which every resulting support has size at least $\min(m,W|Z|)/\mathrm{poly}(n)$.

Smaller cuts pay the listing charge, so take $2\ell+\delta\ge7.5t_0$. For $\delta<7.5t_0-O(1)$ take $l=(7.5t_0-\delta)/2+O(1)$, rounding down within the available digit. The constructed pairs also share the true high blocks at the original, larger $L$. Here $p+l\le13.75t_0+O(1)$, $L'\le18.05t_0+O(1)$. The preceding conditions hold with linear slack wherever needed. Writing $d=\delta/t_0$, the exponent from (4) and the noise, before capping at $n$, in units of $t_0$, is
$$
  34+7.5+14.3+d+(1.05-1.5d)_+
       =55.8+d+(1.05-1.5d)_+\ \ge\ 56.5 .
$$
Equality is at $d=0.7,\ l=3.4t_0$. For $\delta\ge7.5t_0-O(1)$, vary only $w_2$ from zero to $2^\delta-1$ with both lower limbs fixed. In the two copied $\delta$-bit bands, the initial bits of $w_1$ and $w_0\mathbin{\rm xor}w_1$ can be independently prescribed by choosing the base $w$. Both copies toggle, yielding $\Omega(2^{2\delta})$ within-label differences (the two copies below the modulus are disjoint since $p+\delta=h<b$). The same noise argument gives candidate-volume exponent at least $n-a+3\delta-O(\log n)$. This proves (2). Since the promise is an upper height bound, the same obstruction belongs to every larger promised class. The construction also permits $R_0\equiv3\bmod 2^{\lceil13.75t_0\rceil+3}$ with arbitrary intervening digits below its leading bit. Those digits can give linear signed weight. [Positive two-limb bound and cut optimization](../xsetseed_astra_w15_crossjoin/REPORT.md)

## 5. Refining a physical tile for deterministic interval hits

**Theorem 5.** On transverse $k=h=10t_0$ tiles let $N=2^k$, $I=r+2^bc\bmod 2^{2b}$, $\max(1,|r|,|c|)\le2^D$. For any $1\le k'\le k$ the expected per-tile time to find the actual same-cell pairs and all deterministic interval hits is
$$
 O^*(2^{2k-k'}+
 N^2\min(1,A/2^{n-k'})+N),\qquad
 A=W+2^{h-k'}(2^{k'}-1)\bigl(|r|+2^b(|r|+|c|)\bigr).        \tag{5}
$$
All construction is charged. The deterministic predicate is the actual full-word circular test $\|V(y)-V(x)-G\|_P\le W$, including hits which fail the seed equation.

*Proof.* Label each axis of the transverse $N$-square in kernel coordinates. A raw word is a bitwise XOR of its base and the two linear contributions. Its own record fixes its low $n-k$ bits. The opposite record contributes only to the top $k$. Partition each axis by the first $k-k'$ bits of its contribution to the opposite top digit. At most $2^{k-k'}$ groups occur on each axis, including for deficient cross projections. Inside a group-pair each unary record now fixes the bottom $n-k'$ raw bits on its branch. Summing the lengths of the two lists over all group-pairs costs at most $2N\,2^{k-k'}$. Each physical edge belongs to exactly one pair of groups.

Put $s=h-k'$, $m'=2^{n-k'}$. From this unary prefix compute $Jx\bmod m'$, pad by zero, undo $A_b$, then clear the two $k'$-bit windows beginning at $s,s+b$. For the resulting anchor $C$, every true completion satisfies $Y=C+2^s(z_0+2^b z_1)\bmod m'$, $0\le z_i<2^{k'}$. Thus its phase uncertainty is $2^s[r z_0+2^b(cz_0+r z_1)]\bmod m'$. Sort the left scaled anchors and query right circular intervals of radius $A$, splitting at wrap. Restoring both actual digits enlarges this radius by at most a constant factor. An independent uniform raw pair has a uniform restored difference modulo $m'$. Averaging the global count across targets and tiles gives the proposal term of (5), despite the data-dependent occupied groups. Check every proposal at full precision.

For the fine-cell pass use the original tile width. First bin the transformed phase $K_1 V=Y$ on its low $b$ bits in aligned intervals of width $2^k$. Each left label determines one bin, and the subtraction of $K_1G$ allows at most two adjacent right bins. Sort the occupied left bin IDs, group successive batches of $\lceil \#\mathrm{occupied}/(B_0-1)\rceil$ into a color, and give their complement a separate color, with $B_0=2^{\lfloor a/4\rfloor}$. Index left records by color and post each right label at its possible colors. Conditional on the ambient left word, the left bin set is fixed (the tile projects to a coset of the fixed left directions) and the independent actual right transformed phase is uniform. A right posting to the left color puts its actual bin at most one bin away from this color. Thus the work is $O^*(N+N^2(1+N/(B_0-1))2^{k-b})=O^*(N)$. Full checks and deduplication give both actual edge sets.

Writing cuts in bits per $t_0$, the two leading exponents of (5) are $20-k'$ and $k'+D-7$. The $W$-term is smaller. Taking $k'=\min(10,(27-D)/2)$ in these units proves the table. At $D=11t_0$ the bound is $N^{6/5}$. Beyond $12t_0$ the worst-case estimate no longer beats $N^{5/4}$. The earlier connected-interval obstruction used one interval on an entire original unary class. Here opposite records first select a physical subdivision. Raw-seed compatibility guards cannot be used to discard deterministic interval hits. The entire $12.4037,15.4037$ pair of independent heights remains open for this reporting problem. [Two-band seed guards](../xsetseed_astra_w11_highoverlap/REPORT.md) · [Generator-related tiles](../xsetseed_astra_w12_twosided/REPORT.md)

## 6. Crossed interior windows

Let branch $i=L,H$ use output window $[s_i,c_i)$ of width $p_i=c_i-s_i$, $c_i\le\min(a,n-b)$. Quotient the observation by the span of all exterior columns, giving rank $r$. Write $r_i$ for the dimension of its row space supported on branch $i$ alone. For the odd residue $q_i=K_2\bmod 2^{c_i}$ in $[1,2^{c_i})$, put $J_i=\min(q_i,2^{s_i})$.

Partition residues modulo $a$ into two owners in a bounded number of intervals. List A owns $v$ raw seed bits and list B owns the others. Guess carries of $u+G$ at the bounded number of physical run boundaries. Each list computes its own stride digits and enforces the outgoing guesses. $A_a$ preserves ownership, so the two middle words are $A_i+B_i\bmod P$ for unary middle contributions from the respective lists. Each raw seed occurs in one compatible transcript. Let $b_L$ be the number of **B-owned residue positions** in $[0,c_L)$, and $a_H$ the number of **A-owned residue positions** in $[0,c_H)$. In one branch each such position supplies only one first-shift bit, even when it has two or three raw representatives. The numbers of possible $B_L\bmod2^{c_L}$ and $A_H\bmod2^{c_H}$ are consequently bounded by $2^{b_L}$ and $2^{a_H}$.

**Theorem 6.** Crossed lookup gives
$$
 O^*\left(2^v+2^{n-v}
  +2^{v+b_L+p_L-r_L}J_L
  +2^{n-v+a_H+p_H-r_H}J_H
  +2^{n-r}\right).                                           \tag{6}
$$
The two branches and the two ownership lists can be interchanged. On a positional slice, use its free dimension for the two list sizes and the candidate term. The digit-alphabet bounds remain valid with the fixed raw bits.

*Proof.* Row elimination writes the $r$ quotient tests as $r_L,r_H$ private equations and $r-r_L-r_H$ mixed ones. Each branch independently enumerates its $2^{p_i-r_i}$ permitted output window digits, storing its contribution to the shared mixed syndrome. A digit $z$ has at most $O^*(J_i)$ disjoint dyadic preimage pieces for the low $c_i$ bits of the pre-final word. Use the wrap intervals $z2^{s_i}+j2^{c_i}\le q_i w<(z+1)2^{s_i}+j2^{c_i}$, $0\le j<q_i$, or invert the $2^{s_i}$ possible low output completions. Decompose intervals into aligned dyadic blocks.

On the **left** branch an A record guesses $\beta=B_L\bmod2^{c_L}$ and a carry $e$ into bit $b$ of $A_L+B_L$. Each permitted preimage piece $D$ imposes the following interval condition on the B upper digit at $b$, namely
$$
  (B_L\gg b) \in
      \bigl(D\mathbin{\rm xor}((A_L+\beta)\bmod2^{c_L})\bigr)
        -(A_L\gg b)-e \pmod{2^{c_L}} .
$$
XOR preserves aligned blocks and the translation splits into at most two intervals. On the **right** branch use a B record, guess $\alpha=A_H\bmod2^{c_H}$, and impose the corresponding interval on the A upper digit. Each record carries its actual opposite lower digit. Group by $(\beta,\alpha)$ and complementary mixed-syndrome keys. The lists of actual possible lower digits may be read from the records.

Inside a group, an A posting is a horizontal segment (permitted B upper digit, fixed A upper digit), and a B posting is a vertical segment (fixed B upper digit, permitted A upper digit). Sort by the first coordinate. Insert and remove horizontal segments at their interval boundaries and range-report their second coordinates at each vertical segment. A balanced ordered multimap gives polylogarithmic work per event and reported intersection. Half-open endpoints resolve ties. This establishes the two independent posting costs in (6). For a fixed record pair and two carry guesses the two lower digits and two output window digits are determined, selecting a single projected syndrome. Disjoint pieces yield at most one intersection for those guesses. Uniform target gives at most $4\cdot2^{n-r}$ expected intersections, including false carry guesses. Check actual carries and the full observation. This proves (6).

*Both exterior cuts full.* At $n=64t_0$, take $s_L=15t_0,\ p_L=p_H=r=8.5t_0,\ s_H=0$ (use even $t_0$ or round). In $M=[S\mid S\Pi]$ take any invertible $S$. Match the bottom $r$ right positions in reverse to the left interval $[15t_0,15t_0+r)$, and reverse-pair the remaining two ordered coordinate lists. Both halves are invertible, so all rows are purely mixed. The two bottom $15t_0$-column sets are disjoint before row mixing because the right low observed interval maps above the left low cut, and the other right low positions map to the top of the left complement. The two top $27t_0$ sets map to disjoint ends of complement lists of length $55.5t_0>54t_0$. These are full **joint column ranks** $30t_0,54t_0$, respectively, and the separately specified windows have projected rank $r$.

Give A precisely the left observed interval modulo $a$. It owns $v=2r=17t_0$ raw sites, $b_L=15t_0,\ a_H=0,\ r_L=r_H=0$. For every final multiplier use $J_L\le2^{15t_0}, J_H=1$. The two posting exponents are $17+15+8.5+15=55.5$ and $47+8.5=55.5$. The candidate exponent is also $55.5$. Low-prefix row rank at the balanced $15t_0$ cut and top-cut nullity through $b$ are both zero.

There is a separation from the published one-sided prefix cost (Wave 15A, formula (6)) even when it uses its stride table. Choose the odd stride with $G\bmod 2^a=1$ and $G\gg a$ consisting of radix-four digits 1. For bottom length $d\le b$, its table obeys $\log_2|T_d|\ge1.5d-O(1)$. Fix the bottom radix-four digit of both raw limbs to zero and the entering carry into $a$ to zero. On every subsequent full digit the lower limb $u$ is arbitrary and the upper $v$ may be 0 or 1. The first-shift digit $u\mathbin{\rm xor}v$ is arbitrary, and its XOR change is independently 1 or 3. Neither addition carries to the next digit. This gives eight different pairs per digit.

In bits per $t_0$, let $q_L,q_H\le27$ be any prefix cuts, $q=\max(q_L,q_H)$, $P_\Sigma=q_L+q_H$, and $r'$ the quotient rank after removing the exterior column span. The complementary reverse lists contribute zero at these cuts. For $r'>7.5$, reversed interior positions require $q\ge15+r'>22.5$ and $P_\Sigma-r'\ge15+8.5=23.5$. To beat the frontier the old B-list term requires $m_A>7.5$, where $m_A\ge2(q-d)$ for ownership $[d,q)$. Its lookup exponent is $m_A+P_\Sigma-r'+\min(P_\Sigma,\log_2|T_{\lfloor d t_0\rfloor}|/t_0)$. If capped at $P_\Sigma$, this exceeds $7.5+23.5+31$. Otherwise $m_A+1.5d\ge1.5q+m_A/4>35.625$, so the lookup exceeds $59.125-O(1/t_0)$. Smaller $r'$ already pays the candidate term. This comparison prices the published certificate. Exploiting further data-dependent bucket sparsity is a separate possibility.

*The one-sided range variant.* For equal windows $[s,c)$ of width $p$, give A the residues $[d,c)$, $0\le d\le c$. The two B low digits together have at most $Z_d\le2^{2d+1}$ values. Enumerate the bottom $d$ raw bits at positions zero and $a$ and the carry into $a$, form both first-shift digits and multiply their contributions by $K_1$. Alternatively use the actual distinct pairs in the B buckets. For each A, lower pair, allowed output pair and two carries, intersect the two dyadic interval descriptions on a two-dimensional index of B upper digits. A range tree costs polylogarithmic time per rectangle plus its outputs (canonical nodes on the first sorted axis, with a sorted second axis at each node). There are $2^{2p-r}$ allowed output pairs. The same uniqueness and uniform-syndrome argument gives
$$
 O^*(2^v+2^{n-v}+2^{2p-r}+2^{v+2p-r}Z_d J_LJ_H+2^{n-r}).    \tag{7}
$$
At $s=12t_0,\ p=6t_0,\ d=4t_0,\ q_i<2^{8t_0}$, take $r=12t_0$ singleton window rows and complete them to full rank on exterior columns. Here $v=28t_0$. The lookup exponent is at most $28+8+16=52$ per $t_0$, and the candidate exponent is $52t_0$. Prefix ownership $[0,18t_0)$ gives $v=40t_0$ and posting exponent $56t_0$ in the previous two-dimensional bound at the same height. Equation (7) combines shifting the ownership with the range index. Equation (6) additionally moves one arithmetic lookup to each list. [Earlier ownership and projected joins](../xsetseed_astra_w15_crossjoin/REPORT.md) · [Interior range construction](../xsetseed_astra_w15_condcube/REPORT.md)

## 7. Exact checks and remaining openings

All **102 seed answer lists** agreed with their exact references, totaling **148 seed occurrences**. The interval tests used the full deterministic predicate independently of the seed equation.

| Check | Exact comparison |
|---|---|
| First-multiplier masks | Every seed and every point of the target fiber at each $n=12,\ldots,24$, plus two full $1024^2$ native physical tiles. The 15 cases had 35,647,488 oracle points and 36 answers. The two native tag joins proposed 950,272 and 4,083 pairs respectively. [Projected circuits](masks.py) · [Counts](masks.csv) |
| Unequal final-multiplier masks | 28 singular affine fibers or slices with shared completions in both orientations, including two complete fibers at $n=12$ and two native slices. 11,520 physical pairs, 5,760 projected bases, 29 answers. The finite auditor traverses the projected bases and checks the exact rays and wrong exterior guesses. [Exterior audit](exterior.py) · [Counts](exterior.csv) |
| Coupled-limb obstruction | For every $n=12,\ldots,24$ and two native height-15 slices, all 62,926,240 constructed sums were distinct within their respective runs. The native $j'=2,1$ cases each gave **31,457,280** distinct displacements. The native union was counted exactly in disjoint upper-digit groups. A further 65,876 top-only displacements matched the independent-copy count. [Geometry audit](geometry.py) · [Witness counts](witness.csv) · [Top-only and rate checks](constants.py) |
| Physical interval reporter | 42 complete tiles and 3,149,376 physical edges. Sorted subtiles issued 102,038 proposals and returned exactly all 88 deterministic hits. The separate fine pass covered all 878 same-cell edges. Three $1024^2$ native tiles contained 3 interval hits and 217 same-cell edges, including one tile with deficient top cross projections. [Tile counts](tiles.csv) |
| Crossed mixed windows | The dense point specialization matched 27 complete seed-domain runs at $n=12,\ldots,24$ (67,104,768 seed evaluations, 45 answers) and three native $2^{16}$-seed slices (2 answers). The general dyadic segment sweep matched another 14 slices with mixed and private rows, 8,704 seeds, 59,434 postings, 3,339 intersections and 14 answers. [Dense join](cross.cpp) · [Complete domains](cross.csv) · [Native slices](native-cross.csv) · [Segment reporter](rectangles.py) · [Sweep counts](rectangles.csv) |
| Shifted one-sided join and expansion | The range tree matched all 15 references over 389,376 seeds, with 22 answers, including native residues 205 and 3 at precision 18. The physical Fourier inequality was checked on 140,624 cuts, exhaustively through 16 bits and on seeded masks at larger widths. The finite mask script also checked 59,964 tap inclusions. [Shifted join](shifted.py) · [Counts](shifted.csv) · [Cut counts](cuts.csv) |

The finite mask circuits use explicit small arcs. The asymptotic run-count and boundary estimates follow from the phase construction in §1. Some reduced-width masks accept an entire fiber. The two-mask audit compares the predicate on complete reduced graphs and performs both keyed postings on the native tiles. The mixed-window dense implementation uses the distinct actual complementary digit types when cheaper than the full alphabet. The Python segment sweep implements the interval form of (6), including final carry and full observation checks. All scripts use deterministic seeds. The Python arithmetic, range-tree and affine-slice helpers imported from earlier waves are read-only.

Run in this directory with Python 3.10+, NumPy and a C++20 compiler.

~~~sh
set -eo pipefail
g++ -std=c++20 -O3 -Wall -Wextra cross.cpp -o .cross
./.cross 12 24 | diff - cross.csv
./.cross 64 64 | diff - native-cross.csv
python -B masks.py | diff - masks.csv
python -B exterior.py | diff - exterior.csv
python -B geometry.py witness | diff - witness.csv
python -B geometry.py tiles | diff - tiles.csv
python -B geometry.py cuts | diff - cuts.csv
python -B rectangles.py | diff - rectangles.csv
python -B shifted.py | diff - shifted.csv
python -B constants.py
~~~

The sparse first-multiplier exponent is below $101n/128$. Reaching $49n/64$ on that whole class remains open. The logarithmic ceilings are sufficient constants, while physical expansion rules out sublinear boundary guessing for general superlogarithmic supports. For the thick inverse, progressing beyond $14.3t_0$ calls for exploiting information outside the common-volume certificate of Theorem 4. The full independent two-band tile heights and an improvement for simultaneously unrestricted $K_1,K_2,G,M$ also remain open.
