# Wave 10B — Carry cubes and the two-round shift diagram

**The unrestricted Minecraft-shift running-time bound remains \(O^*(2^{113n/128})\).** A different seed partition gives a concrete way past it. On the cubes formed by the actual carries of \(u+G\), the middle-word difference is an integer affine function of the free seed bits. The exact worst-stride exponent of the sum of square roots of cube sizes is **0.839995063**. A complete per-cube solver costing \(O^*(H^{0.6380})\) on a cube of size \(H\) would already improve the unrestricted bound. Constructing such a solver is open.

There is an unconditional running-time improvement for growing strides with enough trailing zeros. For \(G\ne0\), the inverse-chart formula admits \(\max(a,\nu_2(G))\) in place of \(a\). At \(n=64m\), the exponent drops from \(56.5m\) to \(55.5m\) at \(\nu_2(G)=34m\), and to \(46m+O(1)\) at \(G=2^{n-1}\). Both multipliers and the observation matrix remain arbitrary. A separate forward solver gives the better bound in parts of the shift diagram.

Write \(A_s(z)=z\oplus(z\gg s)\), \(v=A_a(u)\), \(y=K_1v\), \(w=A_b(y)\), \(x=K_2w=F(u)\). Words have modulus \(2^n\). Subscripts \(L,H\) start the two branches at \(u,u+G\). The task is to list every \(u\) with \(M_Lx_L\oplus M_Hx_H=t\), for every target. Runtime expectations below average only over the uniform target. The joint matrix has rank \(n\). Its halves may be singular. The shift ratios are fixed as \(n\) grows. Rounding a shift or a cut changes the exponents by \(O(1)\). [Problem and previous frontier](../../MATH_AND_WAVES.md)

## 1. Two uniform algorithms across the shift diagram

![Attained uniform-target exponent over the two shift ratios](phase.png)

**Inverse direction.** Let \(\alpha=a/n,\ \beta=b/n,\ f=\lfloor1/\beta\rfloor,\ d=1-f\beta\). Define the saving
\[
 \kappa(\alpha,\beta)=
 \begin{cases}
 \alpha/(f+2),&\alpha\le(f+2)d,\\
 (\alpha-d)/(f+1),&\alpha\ge(f+2)d.
 \end{cases}
\]
The box-and-lattice solver gives exponent \(E_I=1-\kappa\). To derive it, allow the top \(k\) bits in one output to vary. Odd inverse multiplication preserves the low \(n-k\) bits. The bit positions that can change in \(Y(x)=A_b^{-1}(K_2^{-1}x)\) are the union \(U_b(k)\) of \([n-k-jb,n-jb)\cap[0,n)\), \(j\ge0\). For \(k\le b\) their total length is \(fk+\min(k,n-fb)\), including the top window. At \(k=b\) they already cover the word. The anchor work is \(O^*(2^{n-k})\). The mean leaf work is \(O^*(2^{n+\min(0,|U_b(k)|-a)})\). Balancing gives \(k+|U_b(k)|=a\).

For completeness, the first shift gives the circular interval \(|v_H-v_L-G|_{\rm circ}\le W=2(2^{n-a}-1)\). Work modulo \(2^{n-k}\). Each lower window contributes an independent signed digit of its length to a relaxed modular box. The fixed-dimensional dual-lattice range index reports all true pairs with at most a constant enlargement of each digit range. The dimension is at most \(\lceil1/\beta\rceil+1\) for fixed \(\beta\). Each full pair occurs once across all targets, so the two full words are independent uniform in this average. Dividing the enlarged box volume by the modulus gives the leaf bound. Shared directions in the two kernels change the tile shape and preserve the anchor count. For unequal widths the larger width controls the nested window envelope, while the smaller width controls total anchor construction. Equalizing down to the smaller width improves or preserves this accounting. [Lattice lifting and reporting proof](../xsetseed_astra_w3_lll/REPORT.md)

At Minecraft proportions \(d=10/64\) and \(k/n=7.5/64\). At \(\beta=1/2\) the saving is \(\alpha/3\). For \(\beta>1-\alpha/3\) the sole lower window clips too, giving the larger saving \((\alpha+\beta-1)/2\).

**Forward direction.** All lengths in the next formula are fractions of the word. Define
\[
 B(P,Q;\alpha)=\left|[0,Q)\ \cap\!
 \bigcup_{j\ge1}[P-j\alpha,1-j\alpha)\right|,\qquad
 \gamma=\log_2(\lambda)-1,
 \quad \lambda^4=3\lambda^3+2\lambda+4,\quad \lambda>3 .
\]
Here \(|\cdot|\) denotes length. For \(0\le z<1/2\), put
\[
 D_\alpha(z)=
 \min_{1/2+z\le P\le1}
 \big[P+\gamma B(P,1+2z-P;\alpha)\big].
\]
The endpoint \(P=1\) includes a full scan. \(D_\alpha(0)\) is the one-shift raw-prefix bound. A proved forward exponent is
\[
 E_F=\begin{cases}
 D_\alpha(\beta),&\beta<1/2,\\
 \min(1,D_\alpha(0)+2(1-\beta)),&\beta\ge1/2 .
 \end{cases}
\]
Thus \(E_{\rm attained}=\min(E_I,E_F)\) is an explicit classical upper bound everywhere. The plotted envelope optimizes these constructions. A matching unrestricted lower bound, or a proof that every other construction is weaker at every ratio, is open.

To see how the first inverse shift helps, fix a long low prefix of \(v_L\) of length \(P\), and generate a short low prefix of \(v_H\) of length \(Q\le P\). In bit units the last tap needed for \(u_i\) is \(i+\lfloor(n-1-i)/a\rfloor a\). At the positions counted by \(B\) it is outside the long prefix. On each consecutive run of those positions, enumerate the possible pairs \((v_{L,i},v_{H,i})\) by processing the two addition carries at \(i,i+a\). Allow all incoming carries. The Wave 4 carry-language theorem bounds the number of distinct output strings on length \(l\) by \(O(\lambda^l)\), uniformly in the stride digits. Overlapping raw lanes can be relaxed to independent ones for this upper bound. Fill the other long bits freely. On each remaining run, the long prefix determines the two raw input substrings. Guess the two entering carries and compute the short substring. Split a run where \(i+a=n\) and deduplicate the at most four possible short substrings on each run. There are \(O(1/\alpha)\) runs. The resulting number of generated labels is \(O^*(2^{n(P+\gamma B)})\), and the deterministic carry automaton emits them at that cost. [Two-lane carry certificate](../xsetseed_astra_w4_ylang/REPORT.md)

For \(\beta<1/2\), use \(Q=1+2\beta-P\). The raw prefixes determine output prefixes \(p=P-\beta,\ q=Q-\beta\) with \(p+q=1\). Multiplication by either growing constant costs polynomial work. For a prescribed prefix pair, solve the remaining linear system on exactly \(n\) output coordinates. If these columns have rank \(r\), a uniform target is compatible with probability \(2^{r-n}\) and then has \(2^{n-r}\) completions. Enumerate those completions **after** the consistency test. Check both full words and both generating raw prefixes, so repeated projected prefixes give each true seed exactly once. A full long word can instead be evaluated directly.

For \(\beta\ge1/2\), use the same raw generator at \(z=0\). Guess the \(n-b\) high bits of each \(y\). Each low prefix of \(w=y\oplus(y\gg b)\) can now be computed without revealing the intervening bits. This costs at most \(2^{2(n-b)}\) per label. A nontrivial bound has \(P<\beta\) and \(1-P>1-\beta\), so both guessed shadow words are visible in the prefixes. The same target lifting proves the claim.

The formula is finite to evaluate. For \(P\le1-\alpha\), \(B=Q\). Otherwise the shifted intervals are disjoint. Sum their clipped lengths and minimize the resulting piecewise-linear function at the endpoints, \(1-\alpha\), or an in-range point \(j\alpha,\ 2z+j\alpha,\ (1+2z+j\alpha)/2\). At \(30/64,27/64\) the direct forward generator already needs \(P\ge59/64\). The first-round \(4/64\) clip is real, but this use of it pays for too many long prefixes.

| \(64\alpha\) | \(64\beta\) | Inverse | Forward | Better attained |
|---:|---:|---:|---:|---:|
| 30 | 1 | .992788 | .795041 | .795041 |
| 30 | 8 | .947917 | .904416 | .904416 |
| 30 | 27 | .882813 | 1 | .882813 |
| 30 | 30 | .864583 | 1 | .864583 |
| 30 | 32 | .843750 | 1 | .843750 |
| 30 | 59 | .804688 | .935666 | .804688 |
| 8 | 62 | .953125 | .922824 | .922824 |
| 48 | 4 | .955882 | .742662 | .742662 |

[Phase values](phase.csv) · [Formula and integer-window checker](structure.py)

**An explicit obstruction to swapping the two clips.** Let \(j=n-k,\ r=j\bmod b\) at the Minecraft balancing width, so \(r<\min(a,n-a)\). Set \(w=A_b^{-1}(2^j)\) and \(u_*=(2^n-1)\oplus2^r\). Both \(w\) and \(A_a(u_*)\) have valuation \(r\). Choose \(K_1\equiv(w/2^r)(A_a(u_*)/2^r)^{-1}\pmod{2^{n-r}}\) and \(K_2=1+2^{n-1}\). Then \(F(0)=0,\ F(u_*)=2^j\). A single chart-bit change flips **\(n-1\) raw seed bits** under full inversion. For scaling widths, \(r>0\) and one can freely set the leading bit of \(K_1\). This rules out propagating the first shift's small bit envelope through an arbitrary intervening multiplier. A reporter keeping arithmetic correlations could use different information.

## 2. A stride-sensitive running-time theorem

Let \(G\ne0,\ j=\nu_2(G)\). For \(j\ge a\), \(v_H-v_L\) has valuation exactly \(j-a\). Indeed the first differing raw bit is \(j\), and the right shift copies it to \(j-a\) with no lower difference. Therefore \(D=v_H-v_L\) lies in the ordinary first-shift circular interval around \(G\) **and** in a single residue class modulo \(2^{j-a+1}\). In place of the interval digit with \(O(2^{n-a})\) choices, one arithmetic-progression digit has \(O(2^{n-j})\) choices. For \(j<a\) use the ordinary interval. The resulting exponent is
\[
 \boxed{\,1-\kappa\big(\max(\alpha,j/n),\beta\big)\,}.
\]
The entire progression is indexed at once. In \(y\) coordinates multiply its step and center by \(K_1\), then append the signed lower-window digits. If the modular box has no unit coefficient, append a coefficient-one digit of radius one. This enlarges volume by at most a constant and lets the usual weighted dual-lattice proof apply. The construction cost stays \(O^*(2^{n-k})\), the space stays \(O^*(2^k)\), and the mean leaf bound uses the smaller digit range. Each emitted graph point is checked against the original seed equation.

There is an exact support law when \(G=2^{n-h}g\), \(g\) odd and \(1\le h\le\min(a,n-a)\). The attainable values are exactly
\[
 D=G+2^{n-h-a}(1-2^h+2e)\pmod{2^n},\qquad 0\le e<2^h.
\]
Write \(z\) for the raw top word of length \(h\). The top \(h\) bits of \(v\) contribute \(G\) modulo the word. The only other change is the lower copy, where the unshifted raw substring \(C\) is independent of \(z\). Its ordinary difference is \((C\oplus(z+g))-(C\oplus z)\), with \(z+g\) reduced to \(h\) bits. This difference is odd and has absolute value at most \(2^h-1\). Choose \(z\) with \(2z=-1-g\bmod 2^h\). The two arguments of the XOR are then complements and varying \(C\) realizes every odd difference in the interval. For \(G=0\), solve \((M_L+M_H)x=t\) and invert \(F\) on each answer, in polynomial time plus output and polynomial target-mean time.

| \(\nu_2(G)/m\) at \(n=64m\) | Work exponent per \(m\) |
|---:|---:|
| \(0\) through \(30\) | \(56.5\) |
| \(34\) | \(55.5\) |
| \(40\) | \(54\) |
| \(48\) | \(154/3\) |
| \(56\) | \(146/3\) |
| \(64-1/m\) | \(46+O(1/m)\) |

An odd stride has \(j=0\). The universal quantifier over \(G\) includes such strides. [Exact phase generation](instances.py) · [Range index and exhaustive oracle](probe.cpp)

## 3. Carry cubes, selected representations and target rows

**Partition by the actual addition.** Record every carry of \(u+G\), including the outgoing carry at the word boundary. Let \(c_i\) be the incoming carry and \(B_i=G_i\oplus c_i\), so \(B=u\oplus(u+G)\). If \(B_i=0\), the raw bit \(u_i\) is free and \(c_{i+1}=G_i\). Otherwise \(u_i=c_{i+1}\) is fixed. Branching over allowed carry transitions enumerates disjoint cubes in time polynomial in \(n\) per cube. For \(P=A_a(B)\),
\[
 D=P-2\big(A_a(u)\mathbin{\&}P\big)\pmod{2^n}.
\]
At a set bit \(P_i\) exactly one of \(B_i,B_{i+a}\) is one, with out-of-range bits zero. The corresponding \(u\)-bit is pinned by the trace. Thus the bit of \(A_a(u)\) in the formula is constant or is one free bit, possibly complemented. **Both \(D\) and \(y_H-y_L=K_1D\) are affine integer sums of the free bits.** All mixed second differences between disjoint free coordinate sets vanish modulo \(2^n\). The coefficients can be built by examining the shift edges once. This supplies an additive middle-word key even for dense growing \(K_1\). The earlier worst-case algorithm merged first-round prefixes over a few translated windows. [Earlier transfer construction](../xsetseed_astra_w3_worstcase/REPORT.md)

**Exact worst-stride moments.** Give a cube of size \(H\) weight \(H^\theta\), \(0\le\theta\le1\), and write \(q=2^\theta\). Carry-state weights \(x,y\) update to \((qx+y,y)\) or \((x,x+qy)\) according to the stride bit. Starting at \((1,0)\), the exact maximum total after \(n\) bits is
\[
 A_0=1,\quad A_1=2,\quad A_{n+2}=A_{n+1}+qA_n,\qquad
 \lim_n n^{-1}\log_2 A_n=\log_2\frac{1+\sqrt{1+4q}}2.
\]
To prove the maximum, write the value with \(l\) steps remaining as \(a_l\max(x,y)+b_l\min(x,y)\), initially \(a_0=b_0=1\). If \(x\ge y\), choosing the smaller weight to be the inactive carry gives coefficients \((a_l+b_l,qa_l)\) on \((x,y)\). The other choice exchanges these coefficients. The inequalities \(a_l\ge b_l\ge(q-1)a_l\) persist under the update for \(1\le q\le2\), so the first choice attains the maximum. Alternating stride bits starting with a low one realize it. This theorem holds for the whole seed space and all strides.

| Per-cube exponent \(\theta\) | Worst aggregate exponent per \(n\) |
|---:|---:|
| 0 | .694241914 |
| .5 | .839995063 |
| .6 | .870899424 |
| \(\log_2[L(L-1)]\), \(L=2^{113/128}\) | .882812500 |
| 1 | 1 |

The critical \(\theta\) is **.6380702574**. At \(n=12\) the exact maximum of \(\sum\sqrt H\) over all 4,096 strides is \(592+409\sqrt2\). Finding an offset from these cubes still requires connecting the affine middle difference to the final observation. Charging a separate full-word computation per possible offset loses the moment saving.

**What the older physical cubes cost.** At \(n=64m\), fix the low \(P\) bits of \(v_L\) and its top \(4m\) bits. The remaining \(h=60m-P\) bits affect two raw bands, ending at positions \(30m\) and \(60m\). On the first band the incoming raw value is the free word XOR a known mask. One integer threshold decides the carry entering \(30m\). Splitting the two threshold intervals into dyadic intervals gives \(O(n)2^{n-h}\) physical cubes of dimension at most \(h\), with all seeds covered exactly once. The short observed raw prefix can have length \(P-30m\), or be shortened. This contains the \(47m+17m\) construction and a \(40m+10m\) construction with a \(44m\)-bit outer budget. [Physical partition](../xsetseed_astra_w9_global/REPORT.md)

For this construction \(\sum H^\theta=O^*(2^{n-(1-\theta)h})\) by concavity. The matching lower bound follows from \(H\le2^h\) and \(\sum H=2^n\). For \(P=47m\), two complete side lists encoding every seed once or more therefore cost at least \(2^{57.5m}\), even if their eventual join were free. For \(P=40m\), the square-root charge is \(2^{54m+o(n)}\), leaving \(2.5m\) bits of exponent for overhead. The carry partition above has a square-root charge \(2^{53.759684m+O(1)}\) in the worst stride. These prices distinguish the three cube families.

**A target-filtered two-list experiment.** On a cube, choose a positional split \(i,j\) of its free coordinates and let \(S(i,j)\) be the observed \(n\)-bit syndrome. Compute
\[
 V=\operatorname{span}_{\mathbb F_2}
 \{S(i,j)\oplus S(i,0)\oplus S(0,j)\oplus S(0,0)\}.
\]
The quotient modulo \(V\) is the largest linear projection of the observed syndrome admitting arbitrary unary XOR summands for that split. Necessity follows by taking a mixed difference. Sufficiency follows by using the two boundary rows as keys. The implementation joins against the target in this quotient *before* expanding matched pairs. With \(r=n-\dim V\), the exact mean number of checked pairs is \(H/2^r\). Computing the exact quotient from the truth table costs \(O^*(H)\) and is charged separately. Row selection after seeing the target cannot exceed this quotient on the whole chosen product.

A single certificate covers all nontrivial positional splits of a cube. Expand \(S(z)=\bigoplus_T c_T\prod_{i\in T}z_i\). A linear row that splits additively must annihilate every coefficient crossing the cut, by uniqueness of the multilinear expansion. For each \(j>0\), take the rank of all \(c_T\) with \(\{0,j\}\subseteq T\). If every rank is \(n\), every nontrivial cut crosses a full-rank edge of this star. The same test rules out an arbitrary number of positional lists by grouping parts into two sides.

| Native physical family | Cubes | Free bits in checked cell | Unordered bipartitions per cube | Minimum star-edge rank | Available additive target rows on any cut |
|---|---:|---:|---:|---:|---:|
| \(47+17\) | 8 | 12 | 2,047 | 64 | 0 |
| \(40+10\) | 8 | 19 | 262,143 | 64 | 0 |

These are 16 actual 64-bit cubes using the production constants and two dense invertible observation halves. The certificate covers **2,113,520** cube/cut combinations. It allows different unary functions and different output row combinations on every target and cut, with equality required on the full product of that cut. Target-dependent *subsets* of representations, nonlinear filters, coordinate changes and implicit joins remain open. [All finite quotient measurements](cubes.csv) · [Möbius and rank checker](probe.cpp)

**An obstruction for a filter that selects only low-carry representations.** Use the physical long-prefix-zero cube with \(K_1=1+2^{n-1}\), \(G=2^{n-1}\), \(v_L=2^P z\), and \(K_2\equiv-1\bmod 2^d\) for the free \(d\)-bit limb. Then \(w_L=2^{P-b}z+2^Pz\). Since \(d<b\), the low variable limb of the product is \(-z\bmod 2^d\). One may take \(d=13m\) in the explicit \(47+17\) partition. A full-rank observation may include the entire limb.

For **every** positive disjoint decomposition \(z=A+B\) into two nonempty parts, the carry into bit \(j\) of \((-A)+(-B)\) is exactly \([j>\max(\nu_2 A,\nu_2 B)]\), for \(1\le j<d\). Indeed two nonzero disjoint low residues have sum less than \(2^j\), so their negatives sum to at least \(2^j\). With smaller part size \(s\), and set positions \(p_1<\cdots<p_w\), the minimum number of internal carries over **all possible selected representations** equals \(d-1-p_{w-s+1}\ge s-1\). Assigning the top \(s\) occupied bits to the smaller part attains it. A target-aware selector with budget below \(s-1\) misses every representative of the whole weight slice.

For two arbitrary signed summands let \(a_j,b_j\) be their residues modulo \(2^j\). Whenever both are nonzero, at least one of the additions \(A+B,\ (-A)+(-B)\) carries into \(j\), since either \(a_j+b_j\ge2^j\) or \(2^{j+1}-a_j-b_j\ge2^j\). If each limb has at least \(s\) distinct occupied signed positions, its valuation is its lowest occupied position, at most \(d-s\). The sum of the two internal carry counts is at least \(s-1\). This applies to target-selected balanced signed summands that demand sparse carries on both interfaces. In the positive example a symbolic reporter can encode the entire carry suffix with one boundary. [All 49,147 finite disjoint splits and signed residue checks](structure.py)

## 4. Higher-order invariants of the composed map

Let \(L=n-a-b>0\). For two raw words whose first unequal bit is \(e\ge a+b\),
\[
 \nu_2\big(F(u')-F(u)\big)=e-a-b .
\]
Each shift moves the first unequal bit down by its shift distance. Odd multiplication preserves that position. Hence on any fixed low \(a+b\) raw bits, the map from the top \(L\) raw bits to the low \(L\) output bits is a binary-tree isometry and a permutation. If only the highest \(h\le L\) bits vary, the low \(L\) outputs traverse an entire residue class \(c\bmod 2^{L-h}\), once each. This holds on both branches for arbitrary \(G\), since translation also preserves the first unequal bit.

Several exact tests follow. Writing \(J=2^{n-1}\), both the modular and the XOR difference for \(u,u+J\) equal \(2^{L-1}\bmod 2^L\). Applying any further arithmetic-translation or XOR-translation difference to that constant gives zero modulo \(2^L\). On a top-\(h\) orbit the modular sum is \(2^hc+2^{L-h}2^{h-1}(2^h-1)\bmod2^L\), and for \(h\ge2\) the XOR integral is zero there. An additive character nontrivial on the varying subgroup has zero orbit sum. For odd \(c\) and \(L-h\ge1\), the orbit is also a multiplicative coset of the units congruent to one modulo \(2^{L-h}\), giving the same cancellation for characters nontrivial on that subgroup. For \(h>1\), adding \(2^{n-h}\) cycles the high word and can carry within it. The single XOR toggle identity holds for \(h=1\).

In particular \(F(u)\oplus F(u+G)\bmod2^L\) and \(F(u+G)-F(u)\bmod2^L\) are invariant under \(u\mapsto u+J\) for **every** stride. For a row using only these low bits on the two branches, the change in the observed parity is the XOR of its two coefficients at position \(L-1\). An arbitrary output mixing matrix can also read the higher bits. On the width-24 arbitrary-odd-stride control, the modular and XOR second differences with steps \(2^{23},2^{22}\) each varied at every bit from 3 through 23 across the full seed domain. The exact two variation masks were both \(16{,}777{,}208\), with \(L=3\). [All-width derivative masks](solver.csv)

**The next bit can already fail.** At Minecraft proportions let \(r=L-1\ge1\), and \(K_1=1+J\). With \(K_2=1+J\), the modular mixed derivative at zero with steps \(J,2^r\) is \(2^L\bmod 2^{L+1}\). With \(K_2=3+J\), the XOR of the four output words for steps \(J,2^{r-1}\) is \(2^L\bmod2^{L+1}\). Before the last multiplication the top step toggles just bit \(r\) at this precision and the small step contributes itself. In the first construction the signed overlap contributes \(-2^{r+1}\). In the second the term \(3\cdot2^{r-1}\) changes the carry into bit \(r+1\) when bit \(r\) is toggled. Both assertions are checked through \(n=320\). At native proportions \(L=7m\), and explicitly visiting the \(2^{a+b}=2^{57m}\) orbits already exceeds the budget. A legal \(M\) can use only the upper \(n-L\) coordinates on each branch and still have rank \(n\). For the allowed stride \(G=0\), a character times its conjugate is identically one on the units, even when the individual character sums vanish. These examples locate the reach of this integral without assuming random diffusion.

## 5. Deferring observation rows and four-list dissection

Retaining \(n-s\) independent rows expands the affine graph to dimension \(n+s\). In a graph with two invertible original halves, each projection onto one word is still surjective. Its kernel for the low \(n-k\) bits therefore has dimension exactly \(k+s\). Write \(c\) for the intersection dimension of the two kernels. The number of tiles is \(2^{n-2k-s+c}\), with \(2^{k+s-c}\) anchors on each side of a tile. Multiplication gives **exactly \(2^{n-k}\) anchor visits per side** for every \(s\). For general halves choose subspaces of the guaranteed size \(k+s\).

For a canonical predicate of density \(\pi_k\) on full word pairs, applying the omitted rows last gives \(2^{n+s}\pi_k\) mean pairs before that filter. Enforcing them inside the join, including solving on common directions, leaves \(2^n\pi_k\) mean points. Both identities count each full pair across uniform targets. Thus early residual linear matching can remove the extra \(2^s\) charge but gives the same candidate population and the same anchor cost as full elimination. Moving the rows alone supplies no exponent saving. [4,875 finite rank checks](structure.py)

**Adaptive row choice really can buy four localized lists.** Let \(n=2d\), split the \(2n\) output coordinates into four disjoint \(d\)-bit blocks, and choose the syndrome maps of the blocks to be
\[
 x\mapsto(x,0),\quad x\mapsto(0,x),\quad x\mapsto(x,x),\quad x\mapsto(x,Tx).
\]
Take \(T\) with irreducible degree-\(d\) characteristic polynomial, \(d>1\). These four images are pairwise complementary and both observation halves are invertible. Deferring rows means allowing a residual syndrome space \(S\) of dimension \(s\). Four \(h\)-dimensional lists localized to the four blocks need \(s\ge2h\). If \(s=2h\), the first two lists force \(S=A\times B\). The third forces \(A=B\) and the fourth forces \(TA=A\). Irreducibility excludes this for \(0<h<d\). Conversely take \(A=\langle v,Tv,\dots,T^{h-1}v\rangle\), and \(S=A\times(A+TA)\). This realizes all four lists at **exactly \(s=2h+1\)**. Adaptive row choices therefore can circumvent the full-graph disjoint-support requirement on this family. [Finite-field checks for degrees 6 through 12](structure.py)

The residual equations still matter. If \(r\) is the rank of the syndrome image of the four list spaces together, \(r\ge2h\) by complementarity. Each compatible tile contains exactly \(2^{4h-r}\) points of the original target fiber. There are exactly \(2^{n-4h+r}\) compatible tiles, even if every incompatible one is discarded for free. Explicitly forming either complete pair of lists in each compatible tile takes at least \(2^{n-4h+r}2^{2h}\ge2^n\) operations. The calculation allows the retained rows to be chosen after inspecting \(M\). It prices the specified four supports and explicit joined halves. An implicit four-way arithmetic or target filter that prunes inside those halves remains a different possibility.

## 6. Exhaustive checks and reproduction

All **170 complete answer lists** agreed with a raw-seed scan, including multiplicities. The scans evaluated **436,158,464** seeds and found **4,489** solutions across the instances. They include a 4,096-answer target, a shared-halves zero-answer case, two deficient halves with full joint rank, and a matrix whose columns on the forward completion variables have rank zero. Native work used complete selected cubes. The native rank certificates concern those particular cubes.

| \(n\) | Full-domain cases | Top-stride chart leaves | Small-\(b\) forward completions | Large-\(b\) shadow completions | Solutions across all cases |
|---:|---:|---:|---:|---:|---:|
| 12 | 14 | 4,096 | 2,048 | 4,816 | 4,118 |
| 13 | 13 | 8,192 | 13,312 | 10,736 | 23 |
| 14 | 13 | 12,257 | 8,192 | 21,040 | 26 |
| 15 | 13 | 24,633 | 27,056 | 20,016 | 21 |
| 16 | 13 | 49,148 | 16,384 | 67,416 | 19 |
| 17 | 13 | 97,888 | 110,848 | 130,128 | 27 |
| 18 | 13 | 196,826 | 189,952 | 217,640 | 20 |
| 19 | 13 | 393,192 | 218,208 | 415,600 | 31 |
| 20 | 13 | 786,558 | 759,808 | 733,640 | 43 |
| 21 | 13 | 786,137 | 872,288 | 1,206,784 | 30 |
| 22 | 13 | 1,572,497 | 1,526,784 | 1,434,784 | 22 |
| 23 | 13 | 3,146,538 | 1,746,944 | 3,750,912 | 34 |
| 24 | 13 | 6,289,077 | 6,107,136 | 6,732,752 | 75 |

The three work columns show matrix family zero in three separate instances per width. Their shifts, constants and targets differ. They are exact numbers of full checks. The upper bounds are asymptotic and some finite grids saturate. The full data distinguish the exact high-stride support cases (H), the valuation-only progression (V), arbitrary-odd-stride chart controls (C), and both forward algorithms (F and S). Cases use reproducible planted or uniform targets. The uniform-target bounds follow from counting full word pairs. [All integer counts](solver.csv) · [Instance definitions](instances.py)

The independent cube exercise compared target-filtered and direct within-cube lists on 952 cells. It found 953 solutions. On two full-domain instances per width the checker additionally verified bijectivity of \(u\mapsto(u\bmod 2^{a+b},F(u)\bmod 2^{n-a-b})\), and a vanishing mixed middle difference on every seed. The scalar audit checks all 3,939 positive shift pairs at widths 12 through 24 against direct window unions. [Cube results](cubes.csv) · [Structural checks](structure.py)

Run from this directory with Python 3 and a C++20 compiler. The executables reuse the existing Wave 2 binary graph split and Wave 3 exact rational LLL. Plot regeneration additionally uses Matplotlib and NumPy.

~~~sh
set -eo pipefail
python -B structure.py check
python -B structure.py phase | diff - phase.csv
TMPDIR="$PWD" g++ -std=c++20 -O3 -Wall -Wextra -Wno-misleading-indentation probe.cpp -o probe
python -B instances.py 12 | ./probe
./probe cubes 12
python -B instances.py | ./probe | diff - solver.csv
./probe cubes | diff - cubes.csv
MPLCONFIGDIR="$PWD/.mpl" XDG_CACHE_HOME="$PWD/.mpl" python -B structure.py plot phase.png
~~~

The remaining unrestricted question is concrete. An exact target-aware search on the raw carry cubes with exponent below .6380702574 suffices. The affine middle difference, the target-row quotient and the star certificate specify which information survives the two-list split and where a stronger representation would have to enter.
