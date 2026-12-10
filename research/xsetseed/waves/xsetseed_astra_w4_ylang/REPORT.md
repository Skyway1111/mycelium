# Exact carry growth and the inverse-graph join

The worst growing stride has \(\log_2|S_D|=n-a+O(1)\). This holds even for odd strides. The paired low-bit carry language has worst exponential base **3.295845387444707**, the positive real root of \(X^4-3X^3-2X-4\). Combining this sharper result with the lattice yields an expected candidate exponent of **0.880262543** when balanced against anchor construction. I did not obtain an index with this total running time. The established uniform running-time exponent in this investigation remains **113/128**. The target average is uniform throughout, and every solver must enumerate every solution for each individual target.

For the separate regime of a fixed positive integer stride and arbitrary growing odd multipliers, a carry split gives an actual **101/128** expected-time algorithm. It has a poor native constant for the supplied 64-bit stride. All experiments below used CPU arithmetic.

## 1. The modular difference support

Let \(D=A_a(u+G)-A_a(u)\pmod{2^n}\), \(S_D=\{D:u\in\mathbb Z_{2^n}\}\), and \(2a\le n\le3a\). The displayed proportions satisfy these inequalities at sufficiently large widths.

**Worst growing stride.** Take \(B=(2^a-1)2^a\), \(G=B\), and all inputs with \(u\mathbin{\&}B=0\). Then \(u+G=u\oplus B\). The transformed XOR mask is \(P=B\oplus(B\gg a)=2^{2a}-1\), so
\[
D=P-2(A_a(u)\mathbin{\&}P).
\]
The bottom \(a\) bits in the masked word are the free low limb of \(u\). The next \(n-2a\) bits are the free top limb. The remaining masked bits vanish. This gives a complete two-spaced progression of \(2^{n-a}\) distinct residues. For the odd stride \(B+1\), also fix \(u_0=0\). The mask loses bit zero, leaving a four-spaced progression of \(2^{n-a-1}\) residues. The coarse inequality \(\lVert D-G\rVert_{\rm circ}\le 2(2^{n-a}-1)\) gives the upper bound \(4\cdot2^{n-a}-3\). The worst-stride exponent is exactly **34/64** at the stated ratios. In particular, no positive uniform \(\delta_D\) in the proposed support estimate exists. A multi-interval decomposition justified only by a smaller total cardinality has no uniform exponential saving.

**Fixed literal stride.** Let \(G>0\) be fixed, \(L=\lceil\log_2(G+1)\rceil\), and take \(a>L+1\). The input XOR mask \(B=u\oplus(u+G)\) has arbitrary low \(L\) bits. Above \(L\), it has a single initial run of ones, possibly empty. There are \(O_G(n)\) masks. The derivative \(A_a\) of the mask for an interval \([0,j)\) has at most \(a\) set bits. Editing its first \(L\) bits changes at most \(2L\) derivative bits. Each resulting \(P\) therefore gives at most \(2^{a+2L}\) values of \(P-2(A_a(u)\mathbin{\&}P)\).

For the lower bound, fix \(u\bmod 2^a=2^a-G\) and let \(U=u\gg a\) range over even words. The upper word after addition is \(U+1\), with XOR mask 1, and the lower word becomes zero. The full mask \(P\) is fixed, and contains positions \(L,\ldots,a-1\). On those positions \(A_a(u)\) varies freely with \(U\). Multiplication by 2 loses only the top word bit, so distinct settings of these positions give distinct residues. This proves
\[
2^{a-O_G(1)}\le |S_D|\le O_G(n2^a).
\]
The literal zero-extended as an integer has exponent **30/64**. The two asymptotic rates follow from matching integer certificates independently of a numerical spectral estimate. Along \(n=64m\) the corresponding exponential factors per macrostep are \(2^{34}\) and \(2^{30}\).

A left-aligned literal is a third convention. For \(G_n=G_{64}2^{n-64}\), the changed input bits are confined to the top 64 positions. The difference depends only on these bits and the at most 64 shadow positions displaced by \(a\), for sufficiently large \(n\). Its exponent is zero. A fresh sequence of significant bits, such as successive prefixes of an irrational number, defines a different stride family.

**Exact three-limb transfer.** Write \(n=2a+r\). Enumerate the high limbs \(h=D\gg a\) intersecting the circular window. Guess the two inter-limb carries in each of the equations \(u'=u+G\) and \(v'=v+D\), where \(v=A_a(u)\), \(v'=A_a(u')\). The guessed four-bit state labels a row of a \(16\times16\) Boolean relation. Process the first \(r\) columns with three limbs and the remaining \(a-r\) with two. Adding bits in each limb and imposing the two XOR equations supplies the transitions. A completed low-\(D\) digit string is accepted precisely when its relation contains a diagonal entry, equating guessed and produced carries. The counter groups identical relations and adds counts of distinct output strings. Guess multiplicities never enter the count. At width 64 it independently returns **40,106,721,235** for the supplied stride. It also returns **17,179,869,304** for the even progression witness and **23,119,003,727** for its odd neighbor. [Counter](support.py) · [Complete and sampled comparisons](support_checks.jsonl) · [Native stride controls](native_extremal.jsonl)

## 2. Exact worst paired-prefix growth

Use \(v=A_a(u)\) for the pre-\(K_1\) word and \(y=K_1v\). The low pairs of either representation have the same cardinality. At one position let \(x,z\) be the raw bits of the lower and shifted input, \(g,h\) the corresponding stride bits, and \(c,e\) incoming carries. The observable bits are \(x\oplus z\) and \(x\oplus z\oplus g\oplus h\oplus c\oplus e\). The next carries are \(\lfloor(x+g+c)/2\rfloor,\lfloor(z+h+e)/2\rfloor\). Determinization gives subsets of four carry pairs. For each stride column \(d=(g,h)\), let \(T_d\) add the continuation counts for the four possible observed symbols. Empty subsets have weight zero. Start from terminal vector \(w=(0,1,\ldots,1)\).

Here is a finite integer proof of the exponential base. At each length, keep only undominated vectors among \(\{T_dv\}\) under componentwise order. These nonnegative matrices preserve domination. At lengths 12 through 16 there are 24 vectors each, indexed in lexicographic order. Write \(V_i(j)\) for vector \(i\) at length \(j\). The certificate checks the recurrence at length 16 and defines all later vectors by
\[
V_i(j+4)=3V_i(j+3)+2V_i(j+1)+4V_i(j).
\]
For each of the 96 choices \((i,d)\), a *single* index \(p\) satisfies \(T_d V_i(j)\le V_p(j+1)\) at all four lengths \(j=12,\ldots,15\). For each of the 24 successors there is also a single predecessor/digit attaining equality at all four lengths. Since the recurrence has nonnegative coefficients and the maps are linear, both claims persist inductively forever. Thus the 24 vectors dominate every digit product and each is attainable at each length. Their full-subset coordinates are positive at the four initial lengths. Comparing those four coordinates above and below with constant multiples of \(\lambda^j\) and using the same recurrence gives growth \(\Theta(\lambda^j)\), where \(\lambda^4=3\lambda^3+2\lambda+4\). This proves the exact extremal rate for the digit products even though the maximizing digits must be common to all output paths.

Allowing all incoming carries changes the leading count by at most a factor of four compared with the best fixed initial state. Complementing the lower input bits, lower stride bits and lower carry preserves cardinality and can make the lower initial carry zero. If the observed prefix has length \(t<a\), one spare bit below position \(a\) can set the middle incoming carry to either desired value by making its raw and stride bits both zero or both one. The two observed stride limbs may thus be realized by an actual growing stride, with the same exponential rate. The certificate does not require typical-stride assumptions. The density saving is \(d=2-\log_2\lambda=0.27935143466\ldots\) bits per paired position. For the original long/short linear language the uniform upper exponent improves to \((47+4(\log_2\lambda-1))/64=0.779415535\ldots\). [Integer induction](carry_exact.py) · [All certificate integers](carry_exact.json) · [Transition construction](carry_bound.py) · [Direct two-limb truth-table checks](carry_checks.json)

## 3. Conditional lattice count and the indexing cost

Set \(m=2^{n-k}\), \(s=n-2b-k\ge0\), \(t\le s\). Averaging over a full-row-rank matrix's targets visits each full output pair exactly once. Conditional on *any* two fixed low \(v\)-tags of length \(t\), the full difference \(v_H-v_L-G\bmod m\) is uniform on the corresponding residue class modulo \(2^t\). A Wave 3A grid match lifts into a constant enlargement of a box with radii \(W=2(2^{n-a}-1),O(2^k),O(2^k)\). For each fixed pair of the two window digits, at most \(O(W/2^t+1)\) first digits hit the required residue class. Since \(W\ge2^t\), dividing by \(m/2^t\) gives the original \(O(2^{3k-a})\) conditional bound. This establishes the joint upper bound even if the filters are correlated on individual inputs.

Consequently the expected number of compatible grid leaves, including shared completions, is \(O^*(2^{n+3k-a-dt})\). If an index reported just these matches with total overhead \(O^*(2^{n-k})\), one could take \(t=n-2b-k\) and balance at \(k=(a+d(n-2b))/(4+d)\). This gives \(56.336802704/64\). **This is a candidate count and a conditional algorithmic target.** With index replication \(2^{ht}\) per anchor, the same accounting breaks the old exponent only if \(3h<d\). The crossover is \(h<0.09311715\). Enumerating the compatible opposite tags has mean growth \(\lambda/2\), or \(h=0.72064857\) in the worst growing-stride family.

**Boolean products.** Inside a pair of lattice cells, let \(A,B\) be the one-hot incidence matrices of left and right tags. The explicit Boolean product \(ARB^\mathsf{T}\) has \(N_1N_2\) entries. A rectangular multiplication bound, including a quadratic bound for sufficiently thin inner dimensions, does not reduce the cost of materializing this matrix. The implemented grouped product records the tag occupancy mask of each cell and intersects it with a compatible-tag row. Only nonzero groups are traversed. At native width all tested tag alphabets fit a machine word. At growing width a dense row uses \(\lceil 2^t/w\rceil\) words on a machine with \(w=\operatorname{poly}(n)\) bits per word. The resulting guaranteed accounting has an extra \(2^t\) per query in the dense case. At the allowed stride zero the exact low-tag matrix is the identity, which has rank \(2^t\) over every field and admits a direct equality join. Thus a universal low ordinary-rank assumption is unavailable. Both analyses leave sparse, implicitly represented witness products open.

**Exact bicliques.** For a \(B\)-bit segment with arbitrary incoming carries let \(s_0=2^B\), \(E\) be the number of edges and \(J\) the largest rectangle area in its graph. For any exact rectangle cover, including fractional covers of weight at least one per edge, the maximum mean membership \(L\) on its two sides is at least \(E/(s_0\sqrt J)\). To see this, sum \(|X||Y|\le\sqrt J\sqrt{|X||Y|}\) over rectangles with weights and apply Cauchy–Schwarz. The reported pair multiplicity under uniform tags is at least \(P=E/s_0^2\). For the independently reset two-bit graph with \(g=h=0\), direct enumeration gives \(E=14,J=9\), so \((L^3P)^2\ge5764801/2985984>1\). The rectangle-area bound tensorizes for this product relaxation since coordinate projections of a rectangle are rectangles. This rules out the desired replication tradeoff in that reset-graph relaxation. Carry-consistent global covers, covers allowing extra edges, and correlations between duplicated rectangles and lattice matches require separate analysis. [Exact census](rectangles.py) · [Results](rectangles.json)

At width 64, a \(2^{19}\)-point regular slice with \(k=5,t=5\) produced 6,878 coarse pairs. The grouped index returned 2,430 compatible pairs using 6,829 occupied-cell word intersections. Exact lattice inequalities then left 308 candidates. At \(k=7,t=3\) on a doubly singular slice, 295,166 coarse pairs became 175,653 indexed pairs using 72,643 intersections. All solution sets matched their independent oracle. [Indexed implementation](join.cpp) · [Widths 12–28 and four native slices](join_checks.jsonl)

## 4. An asymmetric projection that survives the final multiplier

There is a unary key stronger than clearing the variable windows individually. If an anchor fixes \(x\bmod 2^{n-k}\), the possible \(w=K_2^{-1}x\) have exactly that fixed lower \(w\) word and arbitrary top \(k\) bits. Put \(P_\ell(w)=A_b^{-1}(w)\bmod 2^\ell\) over \(\mathbf F_2\). All possible \(\ell\)-bit \(y\) prefixes then form a **single coset**
\[
P_\ell(w^0)+U_\ell,\qquad
U_\ell=P_\ell(\operatorname{span}\{2^{n-k},\ldots,2^{n-1}\}).
\]
Gaussian reduction gives a canonical, unary \(\ell-\dim U_\ell\)-bit key. It preserves the equality of the copied variable windows. Odd \(K_2\) suffices for this result. For unequal private widths, construct each side's quotient separately.

Let \(s_0=n-2a\), \(q\ge s_0\), \(p=a+q\le n\), \(q\le a\), and \(\gamma=\log_2\lambda-1\). The first \(s_0\) raw \(v\)-pairs have \(O(\lambda^{s_0})\) possibilities. The remaining long-side bits have \(2^{p-s_0}\) choices. For \(s_0\le i<q\) the long bits at \(i,a+i\) identify \(u_i,u_{a+i}\), since \(2a+i\ge n\). Two incoming carries at \(s_0,a+s_0\) determine all the corresponding short-side outputs. This describes an enumerable cover of size \(O^*(2^{p+\gamma s_0})\), including when \(p+q>n\). Multiplication by \(K_1\) maps these prefixes to the \(y\)-prefixes. Reducing modulo both \(U\)'s can only shrink the cover. If the quotient dimensions discarded are \(r_L,r_H\), its fraction of possible quotient-key pairs is bounded by
\[
O\!\left(\min(1,2^{-q+\gamma s_0+r_L+r_H})\right).
\]
Both full \(y\)'s are uniform in the target average. Conditional on the entire long word and the short prefix of length \(q\), the full difference is uniform in one residue class modulo \(2^q\) when \(q\le n-k\). The lattice counting argument in section 3 works for \(2^q\le W\). The quotient density saving therefore multiplies the *upper bound* for grid matches in this parameter regime.

At the original proof's \(47+17\) proportions and \(k=7.5\) units per 64, discarding \(r_L+r_H=15\) gives a nonpositive guaranteed saving. The finite native minimum \(46+18\) and the asymptotic proof split \(47+17\) are different choices. In contrast, \(p=53,q=23\) units per 64 has cover exponent at most **55.882595/64** and quotient-key width **61/64** at \(r_L+r_H=15/64\) of the width. The guaranteed saving is **5.117405/64** on grid pairs, substantially stronger than the untouched-prefix predicate. The cover can be materialized below the historical time budget. Joining its edges to the two anchor lists inside the same grid cells remains the missing operation. Processing an edge once globally does not report its matching anchors across every chart block. If the entire relation could be joined at its construction cost plus anchor builds and reported candidates, balancing all three terms gives 55.680742 units per 64. This second conditional estimate uses \(q=22.798147,k=8.319259\) units per 64 and still exceeds 55/64.

For example, at width 28 the actual \(p=23,q=10,k_L=3,k_H=4\) quotient had 33,243,931 distinct paired keys out of \(2^{26}\) across all seeds. An independent native \(53+23\) anchor-completion check used ranks \(7+8\) and 61 retained bits. Asymmetric list construction costs \(O^*(2^{n-k_L}+2^{n-k_H})\), including any common directions. Thus either private width at or below the old balancing value prevents an improvement by this construction accounting alone. [Quotient and completion checks](quotient.cpp) · [Counts and native checks](quotient_checks.jsonl)

## 5. Fixed-stride joins with growing multipliers

The mask proof for fixed \(G\) also gives a multi-progression cover. Outside the low \(O_G(1)\) bits, each mask \(P\) consists of one interval of ones. Fix the exceptional bits in \(A_a(u)\mathbin{\&}P\) and allow every setting of the interval. This gives \(O_G(n)\) arithmetic progressions, each of length \(O_G(2^a)\) and power-of-two step. In the lattice join use the progression step as the first box coefficient. Divide out the gcd of the three coefficients and the power-of-two modulus, checking the residue class in the index. Among the resulting coefficients one is odd if the reduced modulus exceeds one. Put that coefficient first and invert it. A unit modulus needs only the residue-class test. The lifting and grid arguments apply to the three resulting integer box widths. Equivalently, at most \(O_G(2^{a+2k})\) residues per progression occur in a constant enlargement, including the true omitted digits. This gives \(O_G^*(2^{n-k}+2^{a+3k})\) total expected work for \(k\le n-2b\). Balancing at \(k=(n-a)/4+O(1)\) gives \(55.5/64\).

A stronger split avoids listing every large carry in the grid. For \(0<G<2^h\), the inputs that carry past bit \(h-1\) consist of exactly \(G\) suffixes in each \(2^h\)-word block. Generate them directly in \(G2^{n-h}\operatorname{poly}(n)\) time and verify the observation equation. For the remaining inputs, \(u\) and \(u+G\) agree above bit \(h-1\). Applying \(A_a\) preserves this agreement. Their ordinary \(v\)-difference now has absolute value at most \(2^h-1\). Center the lattice at zero and replace the first box radius by that value. One can exclude exceptional seeds at verification to avoid duplicate outputs.

Take \(h=k=\lfloor b/2\rfloor\). At these ratios \(n-2b\le k<b\). The two lower inverse windows have lengths \(k\) and \(n-2b\); the latter terminates at bit zero. The grid costs
\[
O^*(2^{n-k}+2^n\,2^{h+k+(n-2b)}/2^{n-k})
=O^*(2^{n-k}+2^{3k+n-2b}).
\]
The exceptional enumeration is \(O_G^*(2^{n-k})\). This yields the expected exponent **\(1-b/(2n)=101/128\)** with arbitrary growing odd \(K_1,K_2\) and any fixed positive \(G\). For \(G=2^{o(n)}\) the same result has an additional \(2^{o(n)}\) factor. This is an asymptotic specialization. At 64 bits the supplied \(G\) exceeds \(2^h\). The combined specialized solver passed complete forward-oracle comparisons at every width 12–28. Two native cases intersected a \(2^{26}\)-point affine slice with the planted raw \(2^{21}\)-seed block at \(G=5\). Both enumerated 1,280 exceptional seeds. The regular case made 44,779 lattice leaf checks, and the fully overlapping case made 49,152. Both returned the exact planted solution. These counts are slice results. [End-to-end checks](short_join_checks.jsonl) · [Partition auditor](verify_short.cpp) · [Exact arithmetic checks](short_checks.jsonl)

## Reproduction

The support auditor compares *entire membership bitmaps* at each width 12 through 28, for the truncated native stride, the odd adversarial stride, and a reproducible random odd stride. Native checks cover four 4,096-seed slices, 8,192 signed-window decisions including rejections against the older BDD, and the independent global count. The indexed solver compares every solution with a separate full forward scan at each width 12 through 28 and with a high-branch inverse scan on four native affine slices. The quotient experiments scan all seeds at each width 12 through 28 for both parameter families and check native completion invariance on two \(2^{18}\)-seed slices. Native quotient image cardinalities were not computed.

The following commands run in this directory. The join imports the prior graph/LLL implementation, and the native BDD comparison reads the prior support diagram. All saved computation uses integer operations except printed decimal approximations.

~~~sh
g++ -std=c++20 -O3 oracle.cpp -o oracle
python verify_support.py
python carry_exact.py
python verify_carry.py > carry_checks.json
python rectangles.py > rectangles.json
python -B phases.py
g++ -std=c++20 -O3 -march=native join.cpp -o join
python verify_join.py
g++ -std=c++20 -O3 -march=native quotient.cpp -o quotient
python verify_quotient.py
g++ -std=c++20 -O3 verify_short.cpp -o verify_short
./verify_short > short_checks.jsonl
~~~
