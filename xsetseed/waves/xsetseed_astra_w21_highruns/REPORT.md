# Wave 21A · Partial zero runs, a six-bit dual, and iid stride savings

For a uniform growing stride, the certified saving over \(56.5T\) is **\(0.00017294T\)** with probability \(1-o(1)\), for every odd multiplier pair and every full-rank observation matrix. A separate physical reporter saves **\((R-a)/8+O(1)\) bits** when the upper zero run starting at \(a\) has length \(R>a\), with all higher stride digits free. On a single six-bit joint-constant block, the **unrestricted fractional and integral rectangle optima are exactly one**. The same dual certifies all 496 six-bit stride patterns in which either lane is constant on its first five sites. The other lane and both last bits are free.

| Question | Result |
|---|---|
| Iid exponent | \(O^*(2^{(56.5-0.00017294)T})\). The limiting lower bound on the saving is \(0.000172943335631\ldots T\), 2.73 times the Wave 20 bound. |
| Alternating lower limb, partial upper zero run | \(56.25T+O(1)\) at \(R=32T\), including both alternating phases and arbitrary highest \(2T\) bits. |
| Short zero-vs-alternating prefix | A run of recoverable flip flags restricts a higher right raw digit to two values for a fixed higher left digit. An unrestricted higher-bit reporter at this short run length remains open. |
| Signed Fibonacci reporting | Exact support rank is **at least** \(2^{\lfloor2L/3\rfloor}\) over every field. Adaptive and general multi-list reporting remain open. |
| Single-block threshold | The first strict joint-constant literal cover has length **7–10**. Widths 7–9 have positive repeated-block prices and unresolved single-block optima. |
| Periodic holdouts | No strict cover found for `001/010`, `0001/0010` or any of the 12 period-2/period-3 pairs. Edge counts exclude every bijectively relabeled Fibonacci graph at sufficiently large width for `0001/0010` and all 12 mixed-period pairs. |

## Model and reporting cost

Put \(T=n/64\), \(a=\lfloor(30n+32)/64\rfloor\), \(b=\lfloor(27n+32)/64\rfloor\), \(m=n-a\), \(A_j(u)=u\oplus(u\gg j)\), and \(F=K_2 A_b K_1 A_a\bmod 2^n\). The reporters enumerate every \(u\) with \(M_LF(u)\oplus M_HF(u+G)=t\) for every supplied target. Time bounds average over uniform \(t\). Only the iid result also draws \(G\) at random.

A prefix of \(p=n-g\) output bits gives three runs of \(y=K_1 A_a(u)\), at \([0,p-2b),[n-2b,p-b),[n-b,p)\). Odd \(K_1\) reveals the first \(\ell=p-2b\) bits of \(v=A_a(u)\). On \(L\) of these bits the physical relation is \(x=X\oplus Y,\ y'=(X+s+i)\oplus(Y+t'+j)\bmod 2^L\), with local stride digits \(s,t'\) and both incoming carries \(i,j\) free.

For a cover, let \(\alpha_L,\alpha_R\) be its mean side incidences and \(\beta\) its mean area counting repetitions. The three-run join costs
\[
 O^*\bigl(2^{n-g}\max(1,\alpha_L,\alpha_R)+2^{m+3g}\beta\bigr).
\]
Conditioning on both low raw words fixes the displacement modulo \(2^\ell\) and leaves the higher right digits uniform. Matching also tests the observation syndrome modulo the span of the omitted columns. Each emitted prefix match has an affine lift, and every full output pair belongs to exactly one target. Exact inversion and a forward check on each lift handle singular observation halves and cover overlap. The accounting and the fixed-dimensional reciprocal-grid proof are given in the earlier reports. [Wave 19 §1](../xsetseed_astra_w19_rectjoin/REPORT.md) · [Wave 3 lifting lemma](../xsetseed_astra_w3_lll/REPORT.md)

## 1. A physical constraint with free upper stride bits

Choose either directed stride satisfying \(G=d+H2^{a+R}\), \(0\le d<2^a\). Reversing direction exchanges the endpoints. Write \(E=v_H-v_L-G\) using its centered representative modulo \(2^n\). Since \(|A_a(u)-u|\le2^m-1\), \(|E|\le2(2^m-1)\). The high stride component leaves \(A_a(u+d)\bmod 2^R\) unchanged.

* If adding \(d\) does not carry across \(a+c\), \(u\) and \(u+d\) agree above that cut. Consequently \(E\bmod 2^R\) is represented within \(2^{a+c}+d\) of zero. Intersecting this condition with the global bound places \(E\) in \([-W,W]+2^R[-J,J]\), with \(W=2^{a+c}+d\) and \(J=\lfloor(2(2^m-1)+W)/2^R\rfloor\). The progression has volume \(O(2^{m-R+a+c})\).
* If the carry crosses \(a+c\), the low \(c\) bits of the middle raw limb go from all ones to zero. Thus \(v_L+v_H\equiv d-1\bmod 2^c\). A reflected low-word label has one posting per side and ambient density \(2^{-c}\). It works in either direction.

For the first pass, include both progression generators and the two omitted \(y\)-digit generators \(K_1^{-1}2^{p-b},K_1^{-1}2^{p-2b}\) modulo \(2^p\), with respective omitted-digit radii \(2^g-1\). The reciprocal basis consists of the row of generators starting with 1 and the modulus rows on the other coordinates. Reduce after scaling columns by their radii. Neighboring dyadic cells enlarge this four-dimensional box by a dimension-only factor by the lifting lemma. One can therefore charge the progression volume times \(2^{3g}\) for all proposed lifts. The three work exponents are
\[
 n-g,\qquad m-R+a+c+3g,\qquad m-c+3g .
\]
Set \(c=(R-a)/2,\ g=(a+c)/4\) up to integer rounding. Since \(R\le m\), one can round the two cuts by bounded amounts so that \(c\le p-2b\). The result is \(n-a/4-(R-a)/8+O(1)\). A linear excess \(R-a\) gives a strict exponent improvement. At \(R=m\) this recovers \(56T\). [Physical geometry](geometry.py) · [Reporter](reporter.py)

**Short-window identity.** Write \(X_i=u_i,\ Y_i=u_{a+i},\ Z_i=u_{2a+i}\), with primes after adding \(G\). Let \(f_i=(v_L\oplus v_H)_i\). Suppose one of \(X,Y\) is unchanged through sites \(h,\ldots,h+c\) and \(f_i=1\) at \(h,\ldots,h+c-1\). A zero bottom prefix keeps \(X\) unchanged. On a zero middle segment an entering carry changes the leading ones and the first following zero, after which \(Y\) stays fixed. With no entering carry the entire middle segment stays fixed. Use \(o=0\) or \(a\) for the active limb. At an active bit the incoming carry differs from the stride bit, so the outgoing carry equals the original raw bit. The word of original active bits is therefore \(B_i=G_{o+i+1}\oplus f_{i+1}\). If \(X\) is unchanged, the middle digit is \(Y=B,\ Y'=\overline B\). If \(Y\) is unchanged, \(Y=Y'=B\oplus(v_L)_{[h,h+c)}\).

For \(h+c\le n-2a\), let \(L_*,R_*\) denote the two first-shift digits at \([a+h,a+h+c)\). Their exact addition constraint is
\[
 R_*=Y'\oplus\big((L_*\oplus Y)+(G\gg(2a+h))+e\bmod 2^c\big),
 \qquad e\in\{0,1\}.
\]
Here \(e\) is the actual carry into \(2a+h\). A fixed all-zero or all-one unchanged middle digit gives respectively the positive or negative top-digit displacement. At the balanced cut, \(a+[0,\ell)\) lies in the missing \(y\)-interval \([29.5T,37T)\), up to rounding. For \(K_1=1\), increasing the right prefix to \(p_R\ge a+b+h+c\) exposes the indicated right digit in its middle run. For arbitrary \(K_1\), the observed runs are digits of \(K_1v\), and pricing the missing multiplier digits in a reporting index remains open. The checker includes 4,800 planted two-choice comparisons across both unchanged-limb orientations and both incoming carries. [Bit identities](highbits.py)

## 2. The six-bit rectangle optimum

For \(N=64\) it suffices to give a true-edge probability law \(\mu\) obeying \(\mu(A\times B)\le(|A||B|/N^2)^{5/8}\) for every rectangle. Summing over a fractional cover and applying Hölder with weights \(3/8,3/8,1/4\) gives \((\alpha_L\alpha_R)^{3/2}\beta\ge1\). The single full rectangle attains one.

Use Gray coordinates \(g_i\) of the local word. The joint-constant graph contains every loop and every one-coordinate flip. When \(\epsilon=\bigoplus_{i=0}^5g_i=1\) it also contains every flip of coordinates \(0,j\) for \(j>0\). A single raw increment flips a prefix, and when the low raw bits disagree one of two increments can stop immediately while the other continues. The checker also enumerates all raw inputs and entering carries to validate every positive mass.

Write \(\pi=\bigoplus_{i=1}^5g_i,\ z=(g_1,\ldots,g_4)\). There are four layers \((\epsilon,\pi)\), each a four-cube. Draw the left word uniformly. When source and destination \(\pi\) agree, the transition uses identity \(I\) on \(z\). When they differ it uses the closed cube \(C\) on \(z\), meaning equality or a one-bit flip. Each allowed entry has the following weight divided by 256.

| Source and destination \(\epsilon\) | \(0,0\) | \(0,1\) or \(1,0\) | \(1,1\) |
|---|---:|---:|---:|
| Same \(\pi\), coefficient of \(I\) | 85 | 6 | 5 |
| Opposite \(\pi\), coefficient of \(C\) | 0 | 33 | 16 |

Both row types sum to 256 and the matrix is symmetric. For each cardinality \(s\) compute \(U_s(k)=\max_{|A|=s,|B|=k} C(A,B)\). Simultaneously compressing both sets downward in a coordinate preserves or increases the count because the two-bit slices are all-ones, identity or zero. It suffices to enumerate the 168 four-cube downsets on the left and take the \(k\) highest column masses on the right. Sorting the successive differences of \(U_s\) in decreasing order gives a vector whose first \(k\) entries sum to at least \(U_s(k)\). The identity has the corresponding vector of \(s\) ones.

For each left layer profile \((s_0,\ldots,s_3)\), add the weighted vectors within each right layer, concatenate, and sort. For every total right size \(k\), the first \(k\) entries upper-bound its mass numerator \(h\). All **\(17^4=83,521\)** profiles pass the exact integer check \(h^8\,64^2\le256^8((\sum s_i)k)^5\). This covers arbitrary subsets, asymmetric rectangles and false positives. [Integer dual](dual6.cpp)

A simultaneous invertible binary relabeling and independent endpoint translations transfer this law. Search a translated loop difference \(e\) and a nonzero linear functional \(\lambda\). All six basis differences \(d_j\) must have \(\lambda(d_j)=1\) and \(e\oplus d_j\) available at every row. On one \(\lambda\)-half, each \(e\oplus d_0\oplus d_j\) must also be available. Fixing \(d_0\) reduces the remaining test to binary rank. **496/4,096** ordered six-bit patterns pass. They are exactly the patterns for which the first five sites of at least one lane are constant, including all 32 coordinate Fibonacci translates. Every returned basis is checked on all 64 rows. [Relabeling census](six_patterns.cpp)

| Width | Best squared objective in the cyclic-seam scan | Other single-block result |
|---:|---:|---|
| 6 | 11.46293 | Unrestricted optimum one on the joint-constant graph |
| 7 | 5.81770 | Every source marker set has \(q^5\ge p^3\) |
| 8 | 3.00437 | No strict binary-linear row partition on any stride pattern |
| 9 | 1.48504 | No strict binary-linear row partition on any stride pattern |
| 10 | **0.759963874** | Integral incidences sum to \(2558,2048\), and the area sum is \(81856\) |

The ten-bit cover starts with high equality and four-edge arcs of the low reflection cycle, then deletes redundant memberships while preserving every physical edge. For any rank-\(d\) binary-linear projection, differences of neighbors of any row span the image, since toggling an entering carry supplies each prefix mask as a difference of two neighbors. Each projected row contains at least \(d+1\) labels. A partition needs mean projected degree \(D\) with \(D^5<4^d\), eliminating \(d\le7\). At width nine only 32 patterns survive counting full edges before testing the 511 line kernels per pattern. All 16,352 tests fail. The marker result at widths six and seven follows from the exact vertex boundary of the closed Gray cube, a physical subgraph. For each row-set density \(p\), its neighborhood density \(q\) is at least \(p^{3/5}\). Layer cake and Minkowski extend this inequality to independent products of these blocks. [Seam covers](literal.py) · [Projection census](linear.csv) · [Cube boundary](barriers.py)

## 3. Fibonacci support and periodic holdouts

Translate the Fibonacci differences to masks without adjacent ones. Fix a mismatch at sites \(1,4,7,\ldots\), adding the final site when \(L\equiv1\bmod3\) (sites start at zero). They are independent, and every remaining site neighbors a fixed mismatch. Allow all remaining bits to vary on both shores. The restricted matrix is diagonal up to its row and column labels, with \(2^{\lfloor2L/3\rfloor}\) nonzero entries. This lower-bounds the rank of **every matrix with exactly this support, over any field**, even with arbitrary signed edge weights. Each fixed mismatch can constrain at most two neighbors, so the exponent is sharp for this coordinate-face construction. A direct \(2^{0.093117L}\)-channel signed factorization is excluded. Sparse-incidence dissection and target-guided reporting have different costs. [Support-rank checker](barriers.py)

All period strings below are read least-significant site first. On the three named holdouts and all twelve ordered alternating/period-three pairs, the prior seam, projected-row, signed-digit and midpoint dictionary found zero hits through width 16. At widths through six, arbitrary row-set closures gave **9,813,978** distinct union tests over 114 phase/width subproblems, with no \(q^5<p^3\). Closing a proposed neighborhood includes every row contained in it and gives the largest possible source size. Periodic wildcard marker motifs gave **420,074** further tests through width 48, with zero hits. Asymmetric 20-label midpoint searches at widths six and seven produced no positive witness. These are bounded searches. [Neighborhood census](neighborhoods.csv) · [Periodic motifs](periodic.csv) · [Score searches](period-scores.csv)

| Infinite lane pair | Block length \(B\) | Maximum all-entry edges \(C_B\) over phases | Size obstruction |
|---|---:|---:|---|
| `0001/0010` | 24 | 1,614,987,960,192 | Yes |
| All 12 period-2/period-3 pairs, including `01/001` | 30 | 1,789,224,815,024,474 | Yes |
| `001/010` | Through 120 | \(\log_2(C_{120})/120=1.707117\) | Unresolved |

The all-entry counts come from determinizing the four-carry transfer. Concatenating arbitrary \(B\)-blocks gives \(|E_L|\le 4^{B-1}C_B^{\lfloor L/B\rfloor}\). In both successful rows \(250^B C_B<809^B\), and \(809/250<2\phi\). A full Fibonacci graph has \(2^L F_{L+2}=\Theta((2\phi)^L)\) edges. Even arbitrary independent bijections of the two word alphabets therefore cannot embed it for sufficiently large \(L\). A strict reporter on these periodic families is still open. [Exact counts](period-entropy.csv)

## 4. Iid bound and exact score certificates

The finite alphabet has 64 labels. Integer tables \(U,V\) define positive scores \(f_z(x)=(1+2^{-15})^{5U_{xz}}\), \(g_z(y)=(1+2^{-15})^{5V_{yz}}\). Every column separately satisfies \(\mathbb E f_z^{8/5},\mathbb E g_z^{8/5}\le1\) on the uniform word. For each true edge \(e\) the checker constructs a positive integer label law with denominator \(2^{16}\). Write \(H_e=D_2(Q_e\Vert\mathrm{Unif})\) and let \(\tau_e\) lower-bound the smaller expected log score under this law. Integer powers and directed rational log bounds certify \(D\le2\tau_e-H_e\) and \(D\le2\tau_e/5\) simultaneously.

| Normalized width | True edges checked | Certified gain \(D\) per block, rounded down |
|---:|---:|---:|
| 7 | 1,666 | 0.0282267273 |
| 8 | 3,842 | 0.0861269688 |
| 9 | 8,706 | 0.1445203484 |

There are 32 affine normalizations per width. Both lanes are constant through the first \(L-2\) sites, the next site stays or changes in both lanes, and the last site is free. Independent complements and a common top-bit shear implement the relabelings. Each `scores-*-0-0.npz` stores the integer exponent tables and the 64 probability counts for every true edge in lexicographic order. Verification independently enumerates the raw physical edges and checks the stored witnesses with integer or rational bounds. [Score checker](soft.py) · [Certificates and rates](scores.csv)

For a product batch of \(d\) blocks bin the edges by \(\sum_e\tau_e=K+O(1)\). Draw center labels independently from the tilted edge laws. Both total log scores exceed \(K-O(d^{2/3})\), and the log likelihood is at most \(\sum H_e+O(d^{2/3})\), with probability \(1-o(1)\), uniformly over the product edges. Thus a fair center hits each edge with probability at least \(2^{-2K+\sum D-o(d)}\). Greedy covering uses at most \(2^{2K-\sum D+o(d)}\) centers since the logarithm of the edge universe is \(O(d)\). For **each** center, Markov bounds its side densities by \(2^{-8K/5+o(d)}\) and its area by \(2^{-16K/5+o(d)}\). Summing over centers and moving the cut \(g\) up by \(2K/5\) saves \(\sum D-o(d)\) in both join terms. The second inequality on \(D\) pays for reading the prefix lists. Batches of \(\Theta(\log n)\) blocks have polynomial local setup and \(2^{o(n)}\) global bin combinations. A final short batch can use a complete rectangle.

A weighted interval DP considers every alignment in the first \(2.48T\) joint columns. It prices the three new filters, the previous finite-moment widths 10–12, and all 13,728 distinct literal seam/projected patterns with the improved ten-bit cover. All literal entries contain a normalized seven-bit substring, including the 13,700 nonconstant entries. Transposing literal covers greedily balances the two log incidences to within a constant. For balanced log side and area bounds \(A,B\), the cut increment is \((A-B)/4\) and the saving is \(-(3A+B)/4\). [Interval planner and reporter](iid.py)

For a reproducible lower bound, consider maximal runs of equal iid four-symbol columns. A run of length \(r\) has probability \(3/4^r\), and its exit flips both lanes with probability \(1/3\). Let \(c\in\{0,1,2\}\) sites already be used at its left boundary. Take the most valuable eligible width fitting \(r-c+1\), or \(r-c+2\) at a double flip, charging the lowest price over the unspecified endpoint symbols. The next state is \(\max(0,c+L-r)\), including \(L=0\) when no window fits. The run law and next exit type are independent of the prior state. The stationary weights are \((4292870273,6990248,5591376)/4305451897\), and there are \(3/4\) run starts per site. This construction gives disjoint windows available to the DP.

| Selected width | 7 | 8 | 9 | 10 | 11 | 12 | 14–16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Saving per \(T\), in millionths | 76.720 | 58.523 | 24.550 | 8.353 | 3.239 | 1.419 | 0.139 |

The exact limiting reward is \(3899668622371426692346812604353/22548822758242332309112921627033600\) per \(T\). Its occupied width is \(0.02657509T\) rounded up. Summing worst cut increments over **every** available occurrence, including overlaps, costs at most \(0.004593T+o(T)\) with high probability. This fits the \(0.02T+O(1)\) margin after reserving \(2.48T\) visible columns. Finite-window frequencies and the renewal reward converge, giving every fixed saving below the limiting reward with probability \(1-o(1)\). Summing every offered **price**, even for overlapping choices, gives at most \(0.00032228T+o(T)\). Reordering these fixed-price intervals alone cannot certify \(10^{-3}T\). [Rational renewal calculation](iid_rate.py) · [Exact output](iid-rate.txt)

## Reproduction and verification

Run in the campaign checkout with Python 3, NumPy and a C++20 compiler. Earlier-wave source files are read as dependencies.

~~~sh
cd /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w21_highruns
export OPENBLAS_NUM_THREADS=1
python -B build_native.py
g++ -O3 -std=c++20 dual6.cpp -o dual6
g++ -O3 -std=c++20 six_patterns.cpp -o six_patterns
g++ -O3 -std=c++20 linear.cpp -o linear
g++ -O3 -std=c++20 neighborhoods.cpp -o neighborhoods
./dual6
./six_patterns
./linear 9
./neighborhoods 6
python -B barriers.py
python -B literal.py
python -B highbits.py
python -B periodic.py
python -B period_entropy.py
python -B period_tests.py
python -B period_tests.py --scores
python -B soft.py 7,0,0 8,0,0 9,0,0
python -B iid_rate.py
python -B iid_rate.py --plan
python -B verify.py --public
python -B verify_scores.py --public
python -B verify.py
python -B verify_scores.py
~~~

The optional score search uses seed 21. To regenerate numerical candidates, run `python -B soft_search.py 7,0,0,64,1600 8,0,0,64,1100 9,0,0,64,700`. To quantize and certify those candidates, run `python -B soft.py --freeze 7,0,0 8,0,0 9,0,0`. The supplied integer tables can be checked directly. To solve an instance, run `python -B iid.py instance.json` or `python -B reporter.py instance.json`. Fields are integer `n,K1,K2,G` and `rows` of triples `[left_mask,right_mask,target_bit]`. Each prints a sorted JSON list. The `--python` option selects the arbitrary-precision prefix implementation.

| Reporter and oracle | Sorted lists matched | Oracle points | Indexed lifts |
|---|---:|---:|---:|
| Partial zero run, full widths 12–24 | 26/26 | 67,100,672 | 26,867,569 |
| Partial zero run, native 64-bit sections | 6/6 | 4,194,304 | 1,638,218 |
| Score and literal filters, full widths 12–24 | 14/14 | 37,744,640 | 71,963 |
| Score and literal filters, native 64-bit sections | 10/10 | 4,980,736 | 202 |
| **Total** | **56/56** | **114,020,352** | **28,577,952** |

All recorded runs assert equality of the complete sorted answer sets. Full widths 12–24 use forward evaluation over all seeds. Native 64-bit rows exhaust their indicated affine sections, including an empty answer list, both alternating lower phases under a partial upper zero run, mixed filters and two cuts on the same section. Forced visible windows exercise the filters at small widths. The automatic planner is checked on a 64,000-bit stride. Sixteen additional supplied-matrix comparisons check both implementations against a forward scan. [Physical runs](physical-checks.csv) · [Score and literal runs](score-checks.csv)
