# Wave 19A · Rectangle joins for alternating strides and seven-bit runs

**Both phases of the fully alternating stride strictly beat the universal frontier.** For every pair of growing odd multipliers and every full-rank observation matrix, a deterministic whole-domain solver lists all solutions in uniform-target mean time
\[
O^*(2^{(56.5-0.0000039671)T}),\qquad T=n/64.
\]
For iid stride bits, with probability tending to one, the saving exceeds **\(0.0000018976T\)**, over **1,067 times** the previously reported \(1.7775\times10^{-9}T\). The random-stride proof uses joint constant runs as short as five raw columns and up to two following columns. A seven-column block suffices for the resulting coupled cover. A single eleven-column block already has an integral rectangle cover satisfying the requested inequality.

| Result | Certified scope |
|---|---|
| Fully alternating \(G\), either relative lane phase | All odd \(K_1,K_2\), every full-rank \(M\), whole domain |
| One joint-constant block, arbitrary rectangles | Optimum exactly one through length 5. A strict integral cover exists at length 11. Lengths 6–10 remain unresolved for this literal objective |
| Repeated joint-constant blocks | Seven-bit midpoint construction. Eight is the sharp first length for the singleton-marker construction |
| All joint patterns of length 12 | 860,288 of 16,777,216 have one of the certified repeated-block constructions, including qualifying substrings |
| Arbitrary growing stride | The general strict bound remains open. One constant lane opposite an alternating lane has an all-length expansion obstruction for neighborhood markers |

Here \(F(u)=K_2 A_b(K_1 A_a(u))\), \(A_j(u)=u\oplus(u\gg j)\), \(a=\lfloor(30n+32)/64\rfloor\), and \(b=\lfloor(27n+32)/64\rfloor\). The solver accepts all full-rank binary systems \(M_LF(u)\oplus M_HF(u+G)=t\). Every result includes all carry paths. The probabilities in the input bounds concern uniform output pairs or the specified random stride. The target can be arbitrary for correctness. [Rate enclosures](rates.txt) · [Previous frontier](../xsetseed_astra_w18_automaton_join/REPORT.md)

## 1. Accounting and the local relation

Write \(g=n-p\), \(\ell=p-2b\), \(m=n-a\). The low \(p\) output bits determine the low \(\ell\) bits of \(v=K_1^{-1}A_b^{-1}(K_2^{-1}x)\). In the three visible runs of total width \(k=n-3g\), the packed arithmetic join has conditional ambient acceptance \(O(2^{m-k})\) **for each fixed pair of low raw words**. The low digit fixes the displacement parameter modulo \(2^\ell\) because \(K_1\) is odd. The two higher right digits remain uniform. Every full pair belongs to exactly one target, including for singular observation halves. A cover of the low words with mean incidences \(\alpha_L,\alpha_R\) and area with multiplicity \(\beta\) therefore costs
\[
 O^*(2^{n-g}\max(1,\alpha_L,\alpha_R)+2^{m+3g}\beta).
\]
Matching uses the arithmetic cell, a rectangle label and the linear syndrome modulo both omitted high-column spans. Each prefix match has a lift. Gaussian elimination and the exact right-branch check enumerate the answers. Precomputing the labels on the small low-word alphabet avoids scanning an entire prefix list per rectangle. [Packing proof](../xsetseed_astra_w18_automaton_join/REPORT.md) · [Prefix solver](solve.py) · [Native affine-section solver](join.cpp)

A length-\(L\) column block has two stride digits \(s,t\pmod N\), \(N=2^L\). Its necessary relation consists of
\[
 v=X\oplus Y,\quad w=(X+s+c)\oplus(Y+t+e),\quad c,e\in\{0,1\},
\]
with raw words reduced modulo \(N\). Every such relation is symmetric. Replace \((X,Y)\) by the bitwise complements of \((X+s+c,Y+t+e)\) and keep the same offsets. Also \((v,w)\mapsto(v\oplus N/2,w\oplus N/2)\) is an automorphism, by complementing the top bit of one raw lane.

Thus half of a collection of like covers can be transposed. Put \(A=\log_2\alpha\) for the resulting balanced side load and \(B=\log_2\beta\). The cut increment over \(a/4\) is \((A-B)/4\) and the saving is \(-(3A+B)/4\). For unequal cuts, the proposed cost model gives the exact strict feasibility test \(\alpha_L\alpha_R\max(\alpha_L,\alpha_R)\beta<1\) when the side loads are at least one. Balancing the orientations realizes the geometric mean in the question. At these cuts the next consecutive raw bit is genuinely hidden. Flipping bit \(p\) of \(K_2^{-1}x\) changes the inverse-shift word first at \(\ell\). The odd inverse multiplier preserves that valuation. [Direct visibility checks](seams.py)

## 2. A marker cover for fully alternating strides

Choose a row \(v_0\) of degree \(D\). Use its top-bit translate as a second marker and retain the marker identity in the key. The trigger probability on a uniform posting is \(p_0=2/N\). Each specified marker has a right neighborhood of density \(q=D/N\). For equal stride digits, \(v_0=0\) forces the two raw inputs equal, so the two shifted raw words differ arithmetically by \(0,\pm1\). Their XOR is one of the \(L+1\) masks \(P_j=2^j-1\), \(0\le j\le L\). Complementing one raw lane proves the same degree for opposite digits \(t=N-1-s\). These cover both phases of every fully alternating stride, independent of the parity of \(a\).

Use \(d\) disjoint blocks in each orientation. On a side's own group of \(d\) blocks, call it typical if at least \(k\) markers occur. Choose a family of \(s_0\)-subsets hitting every \(k\)-subset by containment. Greedy set cover gives
\[
 C\le 1+(1+d\ln2)\binom d{s_0}/\binom k{s_0}.
\]
A typical posting uses its **first** contained selector on its own group and records the actual marker identities. In the opposite group it posts all selector and marker labels compatible with its neighborhoods. For a typical–typical physical pair both canonical choices match. For independent ambient words each direction matches at most one canonical label. Let \(f=\Pr[\mathrm{Bin}(d,p_0)<k]\). Exact finite moments for the typical pass are
\[
 \alpha_L=\alpha_R=(1-f)C(2q)^{s_0},\qquad
 \beta=(1-f)^2q^{2s_0}.
\]
The two tail rectangles have moments \((f,1,f)\) and \((1,f,f)\), respectively. Thus every seed missed by the typical pass gets its own complete pass. The construction permits different marker values in different blocks with the same degree.

Write \(t_0=k/d\), \(s=s_0/d\), and \(H\) for binary entropy. Per \(d\), the typical log loads are bounded by
\[
 A=H(s)-t_0H(s/t_0)+s\log_2(2q),\qquad B=2s\log_2 q .
\]
With a separate cut each tail saves \(D_{\rm KL,2}(t_0\|p_0)d/4+o(d)\). A strict improvement exists whenever **\(D^5<N^2\)**. Choose \(t_0<p_0\) close enough that \((2q/t_0)^3q^2<1\), then take \(s>0\) sufficiently small. Even a single combined cover works under that strict condition. The two tail areas then decay faster than the typical area, and their list incidences add at most two.

For the advertised rate take \(L=10\), \(D=11\), \(t_0=(171/250)p_0\), \(s=t_0/5\), with integer rounding. Using the first \(2T\) positions gives \(d=T/10+O(1)\). The typical and tail savings per \(d\) exceed \(0.00003972255\) and \(0.00003967150\), respectively. Both cuts keep the inspected blocks visible.

A second construction gives an explicit **literal** cover on a finite alternating block, with no entropy limit or exceptional pass. Set \(L=16\), use \(k=2^{18}\) blocks per orientation, and label each posting by its first marker's position and identity, or by a fallback key if it has none. The opposite side sends the fallback and every compatible marker label. In one orientation the exact moments are \((1,1+2kq,f+(1-f)q)\), where \(q=17/65536\) and \(f=(1-1/32768)^k\). Taking the product with its transpose gives both side loads **137** on **8,388,608 bits**. Since \(f<e^{-8}<1/2900\), the exact objective is bounded above by \(137^3(1/2900+17/65536)^2<0.939\). This construction can also be repeated at growing width. [Finite cover implementation](covers.py) · [Integer certificate](certify.py)

The length threshold for this marker test is sharp over **all rows of all strides**. For each \(j=1,\ldots,L\), choose \(X+s\) so that incrementing it changes by XOR mask \(P_j\), fix \(Y=X\oplus v\) and toggle \(c\). Two neighbors of the chosen row differ by \(P_j\). These masks span the entire binary word space, so every row has at least \(L+1\) neighbors. Equal lanes attain the bound. The first \(L\) with \((L+1)^5<4^L\) is eight. [Marker dictionaries and exact finite moments](covers.py) · [Minimum-degree witnesses](markers.py)

## 3. Seven-bit midpoint cover and eleven-bit stars

Normalize a joint-constant block to \(s=t=0\) by independently complementing raw lanes. In reflected Gray coordinates \(\gamma(v)=v\oplus(v\gg1)\), XOR by \(P_k\), \(k>0\), flips just coordinate \(k\) (one-based). Put \(j(v)=1+\nu_2(v)\) for nonzero \(v\), and \(j(0)=L\). The exact neighbors are
\[
 \{v\oplus P_k:0\le k\le L\}\ \cup\
 \{v\oplus P_{j(v)}\oplus P_k:j(v)<k\le L\}.
\]
With one incoming increment every prefix can occur. With two increments, their carry lengths differ first after the least significant differing raw bit. This gives the second set, and the longer carry can end at every subsequent position. A double-change edge has \(j(v)=j(w)\).

This normalization also works when the low \(L-2\) joint digits are constant, the next joint digit stays the same or changes in **both** lanes, and the top joint digit is arbitrary. After the complements the upper offsets are multiples of \(2^{L-2}\), with the same bit at \(L-2\). Adding such an offset is an affine binary map. Its linear part adds bit \(L-2\) to bit \(L-1\) if that offset bit is one. The two lanes have the same linear part, so its inverse acts on their observed XOR. The output translation is known. There are exactly 32 such ordered joint patterns at each \(L\ge3\). [Affine maps and exact neighborhoods](midpoint.py)

Map a word to the signs of its Gray bits, using magnitude \(2/5\) at \(j(v)\) and one elsewhere. This vector \(u\) has mean zero under uniform words and constant squared norm \(S=L-21/25\). On a single-change edge, squared distance is at most \(4+2(1-2/5)^2\). On a double-change edge both embeddings attenuate the same changed coordinate, giving at most \(4+4(2/5)^2\). Hence every physical pair \(u,v\) satisfies \(S+u\cdot v\ge C_0=2S-59/25\). For \(L=7\) this already gives \(C_0>8S/5\).

For \(d\) such blocks choose a fair independent sign vector \(z\) of length \(Ld\). A side posts when the sum of its inner products with the corresponding signs exceeds \(\tau d-d^{2/3}-O(1)\). In natural logarithms define
\[
 h=\frac{\tau^2}{C_0[1-(2\tau/C_0)^2]},\qquad
 u_1=\frac{\tau^2}{2S},\qquad u_2=\frac{\tau^2}{S}-\frac{\tau^4}{2S^2}.
\]
The fair-center mean side density is at most \(e^{-u_1d+o(d)}\) by the sign moment bound. For the mean area, tilt the sum of the two scores at \(\tau/S\). Its sign moment on a block is bounded by \(\exp((\tau/S)^2(S+u\cdot v))\). Independent ambient words have \(\mathbb E(u\cdot v)=0\), \(|u\cdot v|\le S\). Convexity bounds the moment of that inner product by the corresponding two-point endpoint moment, at most \(\exp(\tau^4/(2S^2))\). This gives mean area at most \(e^{-u_2d+o(d)}\).

Every physical pair is covered by a fair center with probability at least \(e^{-hd-o(d)}\). For its block use independent biased center signs with means \(\tau(u_i+v_i)/(S+u\cdot v)\). Both scores have mean \(\tau\). The relative entropy of a sign of mean \(m\) against a fair sign is at most \(m^2/[2(1-m^2)]\) nats. Summing the squared means gives \(2\tau^2/(S+u\cdot v)\). All biases are bounded away from one for the chosen parameters. Under the tilted law both total scores and the log likelihood ratio differ from their expectations by at most \(d^{2/3}\) with probability tending to one. Changing measure proves the bound uniformly.

For a deterministic construction give each center cost one plus its side density divided by the mean side density plus its area divided by the mean area. Both sides have the same density under the affine relabelings. Select the center covering the most remaining physical pairs per unit cost. Averaging gives total cost \(O(dL)e^{hd+o(d)}\), by the harmonic set-cover bound. This prices center count, actual postings and pair repetitions simultaneously. Exhaustively constructing the universe, centers and greedy choices costs \(O^*(2^{4Ld})\), within the main time bound since \(Ld\le2T\). The resulting saving per block is
\[
 D_{\rm mid}=(3u_1+u_2-4h)/(4\ln2).
\]
For \(L=7,8,9,10,11\) take \(\tau=0.268,0.618,0.856,1.056,1.232\) respectively, all exact decimals. The savings exceed \(0.00005504,0.00101637,0.00263280,0.00449939,0.00641677\) bits per block. [Exact diameters and rate enclosures](rates.txt)

A simpler integral cover uses the row stars \(\{v\}\times N(v)\). For \(E\) relation edges and \(D=E/N\) its moments are \((1,D,D/N)\). Its strict test is \(E^5<N^7\). The neighbor formula above gives \(D=2L-1+2^{1-L}\), so the first passing length for stars is 11. At that length the exact moments are \((1,21505/1024,21505/2097152)\). Transposing alternating stars balances their incidences. Each length-\(L\) block saves \((L-\tfrac52\log_2D)/4\). [Complete star census](stars.csv)

## 4. Iid saving and exhaustive pattern counts

Read the independent joint symbols in the first \(2T\) sites. Use every maximal joint run of length \(r=5,\ldots,16\) whose previous two runs have lengths at most four. Take \(L=r+2\) if both lanes flip at its end, otherwise \(L=r+1\). Discard \(L=6\). The two short preceding runs keep these extended intervals disjoint. Among run exits, one third flip both lanes. The asymptotic number of selected run starts of length \(r\) per \(T\), before that final length test, is
\[
 2(3/4)^2(1-4^{-4})^2,4^{1-r}.
\]
This follows from the geometric run lengths of iid four-symbol words. All counts have variance \(O(T)\) since the tests use bounded windows. Group the midpoints by \(L\le11\) and use stars at \(12\le L\le18\), balancing orientations to within one bounded log load. All cut increments are at most \(L/4\) per block, keeping the first \(2T\) sites visible up to rounding. Summing the per-block savings gives the interval **\([0.000001897697268,0.000001897697269]T\)** at the limiting frequencies. Any fixed strictly smaller coefficient holds with probability tending to one. This is a certified achievable rate. [Rational calculation](certify.py)

| \(L\) | Joint patterns | Direct stars | Some full-block singleton marker | Including qualifying substrings and seven-bit midpoints |
|---:|---:|---:|---:|---:|
| 2 | 16 | 0 | 0 | 0 |
| 3 | 64 | 0 | 0 | 0 |
| 4 | 256 | 0 | 0 | 0 |
| 5 | 1,024 | 0 | 0 | 0 |
| 6 | 4,096 | 0 | 0 | 0 |
| 7 | 16,384 | 0 | 0 | 32 |
| 8 | 65,536 | 0 | 1,024 | 1,152 |
| 9 | 262,144 | 0 | 2,080 | 6,784 |
| 10 | 1,048,576 | 0 | 4,352 | 35,840 |
| 11 | 4,194,304 | 32 | 33,024 | 179,648 |
| 12 | 16,777,216 | 32 | 68,608 | 860,288 |

The census uses all four raw carry states. For a fixed left suffix word store the number of distinct accepted right suffixes for each of the 16 state subsets. Prepending a joint column and a left bit adds the two child counts for the two possible right bits. Dominated vectors can be deleted because every further transfer is nonnegative. The minimum coordinate at the full entering subset is the exact minimum degree. Keeping both shortened substrings' acceptance flags enumerates the final column of the table. These counts are exhaustive for the displayed constructions. The compressed catalogue contains each individual membership bit for both marker and union classes at every width. [Census](minrows.csv) · [Complete catalogue](patterns.zip) · [Pattern enumerator](minrows.cpp)

## 5. Dual certificates and remaining cases

For a distribution \(\mu\) supported on true edges, suppose \(\mu(A\times B)^8\le (ab)^5\) for every rectangle of normalized side sizes \(a,b\). Hölder, with weights \(3/8,3/8,1/4\), implies
\[
 1\le\sum_R w_R (a_R b_R)^{5/8}
 \le \alpha_L^{3/8}\alpha_R^{3/8}\beta^{1/4}
\]
for every fractional cover of edge weight at least one. The universal rectangle attains equality in the optimization. At lengths 2–4 such an exact integer dual is verified for **all 336 patterns**. For each left subset and right cardinality, summing the largest right-column masses checks every possible rectangle, including false positives. [Dual census](dual.csv) · [Integer certificates](dual.cpp)

For the five-bit joint-constant case, use uniform mass on the loop and all five single Gray-coordinate flips at each word. Simultaneous downward compression in one coordinate on both sides preserves or increases mass. On the remaining bits, equal strings give an all-ones two-by-two slice, distance one gives the identity, and greater distance gives zero. Thus one only needs left downsets and the largest right-column sums. All **7,581** downsets satisfy the integer inequality. This proves the exact literal fractional and integral optimum one. The argument concerns a single block. [Downset certificate](cube_dual.py)

There is an adversarial stride family for the marker route at **every** length. Set one visible stride lane to zero and the other to alternating. The inactive zero lane leaves all discrepancies of the other lane available at each left word. Its flip flag can be any word with no adjacent zeros. An inactive bit forces the next flag to one and an active bit permits either next flag. After a fixed XOR translation the allowed errors therefore include each full coordinate subspace on even sites and on odd sites. For any set of left markers of density \(p\), its union neighborhood has density \(q\ge\sqrt p\), since it contains the cylinders from both projections and the two projection cardinalities multiply to at least the original set size. This excludes \(q^5<p^3\) even for arbitrary single-set neighborhood triggers. For singleton rows the same sublanguage has \(F_{L+2}\) masks. It achieves the largest minimum row degree in the exhaustive census through length 12. The unrestricted rectangle optimum on this growing family remains open.

We also tested separate stars for each **entering and exiting** carry pair, retaining a single shared label at every contiguous seam. The exact side and area totals are products of four-by-four integer matrices, charging all matching transcripts. Seven of 36 finite products passed, all on the wholly constant controls. Neither fully alternating nor the constant/opposite-alternating family passed in these fixed experiments. More general chained covers and combining the higher digit runs with carry-group compression remain open. [Exact seam totals](seams.csv)

## Reproduction and finite verification

Run from this directory with Python 3 and a C++20 compiler in the campaign checkout.

~~~sh
g++ -O3 -std=c++20 census.cpp -o census
g++ -O3 -std=c++20 minrows.cpp -o minrows
g++ -O3 -std=c++20 dual.cpp -o dual
g++ -O3 -std=c++20 join.cpp -o join
./census 12
./minrows 12
./minrows --list 12 > qualifying-12.csv
python -B patterns.py --build
python -B patterns.py 12 0x555 0x555
./dual 4
python -B cube_dual.py
python -B markers.py --check
python -B markers.py
python -B certify.py
python -B seams.py
python -B verify.py --smoke
python -B verify.py --public
python -B verify.py
~~~

All **33/33** recorded sorted answer sets agreed over **72,359,936** brute-force oracle points and **30,791,193** indexed lifts. The cases cover every full width 12–24, six native 64-bit affine slices totaling 5,242,880 points, both rank-deficient observation halves, an empty target, production constants, alternating strides and the top-bit shear. Every planted seed occurred in its oracle. Eighteen further supplied-matrix cases checked both the C++ engine and the independent arbitrary-precision prefix implementation, including overlapping false-positive rectangles and multi-block midpoints. A separate-cut marker union and nine exact finite moment identities were also checked. Short-width and native tests exercise the reporting logic. The rates concern growing width. [Verification rows](verification.csv) · [Checks](verify.py)

For a supplied instance run `python -B solve.py instance.json` (add `--python` for the prefix implementation). Input fields are integers `n,K1,K2,G` and `rows` containing \([M_L,M_H,t_i]\). Output is a sorted JSON seed list. An optional `cut` and `factors` select concrete rectangles. For example, `{"kind":"table","blocks":[[0,2]],"rectangles":[[[0,1,2,3],[0,1,2,3]]]}` supplies a complete two-bit rectangle. Explicit tables are checked against every local physical edge. The automatic route inspects all marker alignments, normalized midpoint runs and the mixed iid construction. [Solver](solve.py)
