# Direct raw-prefix lifting through the final multiplier

**For one explicit growing family, every rectangular prefix cut costs at least \(2^{57.065625n/64-O(1)}\) in the proposed affine-cover model.** The result allows arbitrary affine flats mixing the two words, different covers and budgets for every prefix pair, and arbitrary full-rank observation matrices. At the specific \(47+17\) cut, every attainable pair requires at least \(10.6568n/64-O(1)\) bits of overhead on the scale \(\log_2\max(r,V/2^n)\). The proposed allowance was \(6.6174n/64\). The obstruction comes from a quadratic constraint on the next multiplication carry. No assumption about random multipliers or random observations enters the proof.

The cost model constructs target-independent covers of the product of completions for each raw-prefix pair, visits their flats, and enumerates each flat's intersections with the target. Cost is summed over prefix pairs. This includes amortizing a nonuniform budget across them. Sharing exponentially many incidences through a global index, exploiting the common seed inside a product, or directly solving nonlinear equations are stronger models. Section 6 gives the consequences for specific hybrids.

## 1. Product geometry and the energy test

Word arithmetic has modulus \(2^n\). Write \(A_j(u)=u\oplus(u\gg j)\), \(v=A_a(u)\), \(y=K_1v\), \(w=A_b(y)\), \(x=K_2w\). The branches start at \(u,u+G\) and satisfy the target equation \(M_L x_L\oplus M_H x_H=t\). All binary linear operations below use \(\mathbb F_2\). The prescribed shifts are the nearest integers to \(30n/64,27n/64\) with ties rounded up. Odd \(K_1\) bijects raw and middle prefixes independently modulo the corresponding powers of two.

Fix a middle prefix of length \(s\) and let \(c\) be its zero extension. The full set before \(K_2\) is the translate of the image of all \(2^s z\) under \(A_b\), of dimension \(n-s\). For \(s=p\) at the balanced native cut the two variable intervals are \([20,37)\) and \([47,64)\), carrying copies of the same 17 free bits. The fixed positions are \([0,20)\) and \([37,47)\). Multiplication preserves the fixed low 20 bits. Every branch has a fixed low prefix of at least \((s-b)_+\). With \(q=\lfloor(n-a)/2\rfloor\) and \(p=n-q\), one has \(p=a+q+((n-a)\bmod2)\).

Write \(S_s(c)\) for the post-multiplier set and \(S=S_p(c_L)\times S_q(c_H)\), of size \(H=2^{2n-p-q}\). Define ordered XOR energy by
\[
 E(A)=\#\{(x_1,x_2,x_3,x_4)\in A^4:\bigoplus_j x_j=0\}.
\]
The four-tuples separate by coordinate, giving \(E(S)=E(S_p)E(S_q)\).

Suppose \(r\) affine flats of sizes \(v_i\) cover \(S\), with \(V=\sum v_i\). Assign each point to one covering flat, leaving \(h_i\) assigned points there. Their differences occupy at most \(v_i\) values, so Cauchy–Schwarz gives energy \(E_i\ge h_i^4/v_i\). The assigned quadruple sets are disjoint. Hölder with exponents \(4,4,2\) gives
\[
 H\le E(S)^{1/4}V^{1/4}r^{1/2},\qquad r^2V\ge H^4/E(S).
\]
Equality occurs for a single flat. If \(D=3\log_2 H-\log_2 E(S)\), the expected visit-plus-enumeration charge \(C=r+V/2^n\) therefore obeys
\[
 \log_2 C\ge \max\bigl(0,n-p-q,(n-p-q+D)/3\bigr).
 \tag{1}
\]
Each point hits exactly one of the \(2^n\) targets. This expectation holds for every fixed matrix, including two deficient halves, with multiplicity for points visited in multiple flats.

## 2. A growing multiplier with a computable obstruction

Take \(n=64m\), so \(a=30m,b=27m\), and let the bits of `0xd1b54a32d192ed03` be \(k_j\). The actual multiplier at width \(64m\) is
\[
 K_{2,m}=\sum_{j=0}^{63} k_j2^{jm}.
\]
It is odd and has bit length \(63m+1\). A uniform algorithm must handle this subsequence. The 64-bit integer specifies tap positions. Zero-extending it would give a different family.

Start with a prefix of length \(sm\), for an integer \(0\le s\le64\). Split the word into 64 limbs of width \(m\). Read one bit at the same offset in every limb, then advance the offset. At each column the allowable vectors of \(w\) bits form a coset of the same \(h=64-s\) dimensional space
\[
 U=A_{27}\bigl(\operatorname{span}\{e_s,\ldots,e_{63}\}\bigr).
\]
The unmultiplied column choices at different offsets are independent. Let \(T\) be 64-bit carryless multiplication by the tap word, truncated to 64 bits. This lower triangular binary matrix has unit diagonal. For incoming integer carries \(c_j\), output bit \(j\) is \((Tw)_j\oplus(c_j\bmod2)\). Ordinary multiplication may carry from the end of one limb to the start of the next. Guess all entering carries once for each of the four words and permit every ending value. Each carry is at most 64 by induction on the ordinary word positions. This relaxation costs at most \(65^{256}\), independent of \(m\).

For fixed incoming carries, zero XOR of the four current outputs determines the XOR \(\alpha\) of the four inputs, because \(T\) is invertible. In a feasible column \(\alpha\in U\). For fixed first input \(w\), the other three can be written as \(w+u,w+v,w+u+v+\alpha\), where \(u,v\in U\). Thus there are at most \(2^{3h}\) current choices. To continue, the vector of XORs of the four outgoing carry parities must belong to \(TU\).

The outgoing parity of one carry is the second bit of an ordinary integer sum. For summands \(z_i\in\{0,1\}\) and carry \(c\), it equals
\[
 \binom c2+(c\bmod2)\sum z_i+\sum_{i<j}z_i z_j \pmod2.
\]
Polarizing the quadratic term gives the 64-bit vector
\[
 B(u,v)=(Tu)\mathbin{\&}(Tv)+T(u\mathbin{\&}v).
\]
Indeed the first term counts all ordered input-index pairs and the second cancels the diagonal. In the four-word derivative, the offset \(\alpha\), common base and incoming carries change only the constant and linear terms in \(u,v\). For \(\eta\in(TU)^\perp\) let \(r_\eta\) be the binary rank of the bilinear form \(\eta B\) on \(U\times U\). Its character bias after any affine perturbation has absolute value at most \(2^{-r_\eta}\). Summing over \(v\) first leaves only \(u\) solving a rank-\(r_\eta\) linear system. Character orthogonality now bounds the continuing fraction by
\[
 \Phi_s=2^{-s}\sum_{\eta\in(TU)^\perp}2^{-r_\eta}
 =\Pr_{u,v\in U}[B(u,v)\in TU].
 \tag{2}
\]
The homogeneous probability is attained for one transition with zero carries and zero input offset. Every perturbed transition satisfies the same upper bound. Iterating the bound on the number of continuing paths, allowing a free last transition, proves **uniformly in the entire fixed prefix**
\[
 E(S_{sm}(c))\le O(1)\,2^{3hm}\Phi_s^{m-1}.
 \tag{3}
\]
The constant can be large. This asymptotic certificate makes no estimate of a full native energy from the native slices.

For a nonmultiple of \(m\), the columns consist of at most two contiguous groups with adjacent prefix dimensions. Drop the continuation check at the last column in each group. The guaranteed deficit in (3), in units of \(m\), is the linear interpolation of \(\delta_s=-\log_2\Phi_s\), up to \(O(1)/m\). All constants are uniform in the cut.

## 3. Exact rank computation

Use the syndrome map \(P_s=\operatorname{low}_s A_{27}^{-1}T^{-1}\), so \(\ker P_s=TU\). With a basis \(w_i=A_{27}e_{s+i}\) of \(U\), form the table of \(s\)-bit syndromes \(P_sB(w_i,w_j)\). For \(s\le h\), enumerate syndrome characters and rank the resulting binary matrices. For \(h<s\), enumerate the first argument \(u\) and rank the linear map \(v\mapsto P_sB(u,v)\). Its kernel contributes \(2^{h-\operatorname{rank}}\) pairs. Both are integer computations.

| Prefix units | Exact \(\Phi_s\) | Guaranteed deficit per \(m\) |
|---:|---:|---:|
| 47 | \(534844/2^{34}\) | 14.971241369 |
| 17 | \(140811301009126/2^{64}\) | 16.999243547 |

At the balanced cut these give \(\log_2 E(S)\le 3n-31.9704849m+O(1)\), below the proposed energy threshold \(3n-19.852215m\). The per-pair lower bound from (1) is \(10.6568283m-O(1)\). This holds for arbitrary \(G,K_1\) on the stated \(K_2\) family, even for raw pairs with particularly simple bit patterns. Assuming \(E(S_H)=O(|S_H|^2)\) would be incorrect. Cauchy–Schwarz in the ambient word gives \(E(S_H)\ge |S_H|^4/2^n\), or \(2^{124m}\) at this cut. The certificate is within \(0.000757m+O(1)\) bits of that floor on the short-prefix side.

For uncomputed dimensions use
\[
 \delta_{s-1}\ge\delta_s-1,\qquad \delta_{s+1}\ge\delta_s-2.
\]
Enlarging \(U\) by one dimension drops half the characters in (2) and can only increase the ranks of those retained. Shrinking \(U\) restricts both arguments with probability \(1/4\) and tightens the syndrome-membership requirement. These two observations prove the inequalities. The checker rounds computed deficits down to multiples of \(1/32\) by integer powering and applies both inequalities. [Rank counter](carry_rank.cpp) · [Exact ranks](ranks.csv)

## 4. A single stride for every rectangular cut

Use the same \(G\) for all cuts. In the first two \(a\)-bit limbs its digit pairs \((g_i,g_{a+i})\) are the period \((0,0),(0,1),(1,1),(1,0)\), from the bottom upwards. Set bit zero and the top bit, with all other third-limb bits zero. Any growing odd \(K_1\) works, for example \(1+2^{n-1}\). Reversing the branches replaces \(G\) by \(-G\), whose digits above bit zero are the complements. Below put \(P=\max(p,q)/m,Q=\min(p,q)/m\).

For two free raw bits \(x,z\) a paired column emits \(x\oplus z\) and \(x\oplus z\oplus g_i\oplus g_{a+i}\oplus c\oplus e\), with successor carries \(\lfloor(x+g_i+c)/2\rfloor,\lfloor(z+g_{a+i}+e)/2\rfloor\). Determinize by the two emitted bits on subsets of the four carry pairs. Each label maps a subset to the union of its successors on that label. The terminal count is one on nonempty subsets and zero on the empty subset. At every phase, for both complements and every single entering state, 128 consecutive periodic digits give at least
\[
 788767872819329420031708275972227016034647045157539258793823129832
 \ > 2^{1.7\cdot128}
\]
distinct paired strings. For each string choose one feasible ending state and concatenate. On a segment of length \(L\) this gives \(2^{1.7L-O(1)}\) strings. The exact integer comparison and all eight phase/complement cases are in the checker.

Let \(N(p,q)\) count attainable prefix pairs. Always \(N\ge 2^{mP}\) since a branch is a permutation. For \(P\le58<60\), the stronger bound is
\[
 \log_2 N(p,q)\ge m[P+0.7J(P,Q)]-O(1),
 \quad J=\min(4,Q)+[\min(30,Q)-\max(4,P-30)]_+ .
 \tag{4}
\]
Here the \(P\) term counts the observable long bits. In the first \(4m\) positions of a limb, a third raw bit is available. Whenever the short prefix observes the pair, the first two inputs can generate the paired language and the third input can independently set an observed upper long bit \(v_{a+i}\). In the remaining positions up to \(\min(q,p,a)\), both inputs are available for that language exactly when the upper long bit is unobserved, i.e. \(i/m\ge P-30\). Outside the counted paired segments, select all observed long bits freely and ignore extra short observations. Use one feasible path per emitted string at every segment boundary. The number of boundaries is constant. To enforce inter-limb carries, set the last raw bit in each of the first two limbs equal to its stride bit, making the outgoing carry that bit for every incoming carry. Dropping these positions and the modified low stride position costs \(O(1)\) in the exponent. Thus all counted strings extend to physical seeds. The argument applies in either orientation.

Let \(d=64-P-Q\). Equations (1)–(4) bound the total charge, in log units of \(m\), from below by
\[
 P+0.7J(P,Q)+
 \max\left(0,d,\frac{d+\delta(P)+\delta(Q)}3\right)-O(1)/m.
 \tag{5}
\]
For \(P\ge58\) listing the labels suffices for the lower bound. The checker evaluates (5) on the entire triangle \(0\le Q\le P\le58\) with grid spacing \(1/64\). The raw count term is nondecreasing in both arguments. Moving from a lower grid point to any point in its cell decreases \(d\) by at most \(2/64\), and decreases each interpolated deficit bound by at most \(2/64\). Subtracting \(2/64\) from the grid minimum therefore covers the full continuum, including cuts chosen as functions of the constants, width or matrix. After this subtraction the integer certificate gives \(3506112/61440=57.065625\). This is a lower bound on the optimum. It does not assume the optimizer is the grid minimizer. [Cut and stride certificate](verify.py)

## 5. Finite-width checks

The energy table gives ordered quadruple counts on one physically attainable prefix pair at each width. The seed, stride and first multiplier are reproducible truncations described in the code. The four multiplier columns use the native constant, a reproducible width-specific odd draw, a full-width odd candidate selected on a small long-side slice, and the tap word truncated to the test width. The last equals the theorem's multiplier at native width. Hardness at growing widths uses the dilation in section 2.

| \(n\) | \(p,q\) | Native \((E_L,E_H)\) | Random \((E_L,E_H)\) | Selected \((E_L,E_H)\) | Tap word \((E_L,E_H)\) |
|---:|:---:|---:|---:|---:|---:|
|12|9,3|200, 19140512|200, 22298432|176, 19247744|248, 19239080|
|16|12,4|928, 4996241752|856, 5423112304|760, 5284908472|1144, 4957863496|
|20|15,5|3680, 1134086838872|3968, 1129590868328|3320, 1139646319592|7592, 1134401836760|
|24|18,6|14440, 289174400272720|23824, 289095232396192|13744, 288036790510960|20512, 288764901231520|
|28|21,7|59192, 74673312012876896|56768, 74804292274281128|60176, 73894023611804240|97184, 75100896025432280|
|64, slices|47,17|50599096, 50430640|50512792, 50422720|50708128, 50437336|50500528, 50471680|

Through width 28 each word set is complete. At 64 each slice varies 12 raw middle bits directly above that word's prefix while fixing the other bits to their planted values. The slices have \(2^{12}\) points apiece. At full width 28 the native normalized deficit \(D/3=4.032\) exceeds the proposed \(2.895\) bits. At width 64 the four slice products have \(D/3=6.939\)–\(6.941\) for **volume relative to slice size**. They certify slice energies only. The exact integer data include every width 12 through 24. The long-side counter sorts unordered nonzero XOR differences. The short-side counter uses the exact dual formula \(2^{-n}\sum_\xi\widehat{1_S}(\xi)^4\) with a signed integer Walsh transform and 128-bit accumulation. Both methods agree for both sides through width 16. [Exact energies](energy.csv) · [Counter](energy.cpp)

A separate exhaustive seed scan counts physical prefix labels for the periodic witness stride at two cuts and in both orientations. For native width it scans an explicit 16-dimensional raw-seed slice. Representative counts follow; opposite orientations agree on these entries.

| \(n\) | Balanced cut labels | Alternative cut and labels |
|---:|---:|---:|
|12|1024|\(8+2:\ 512\)|
|16|8192|\(10+3:\ 2048\)|
|20|196608|\(13+3:\ 38912\)|
|24|1589248|\(15+4:\ 188416\)|
|64, slice|65536|\(40+10:\ 65536\)|

The independent carry audit uses integer multiplication-column carries on small free-coordinate slices. It exhausts both direction vectors, checks equality with the rank formula for homogeneous transitions, and checks the upper bound for perturbed carries and arbitrary coset bases. It covers every width 12–24 and three native slices. A fourth native check reconstructs the short-prefix character sum for \(s=4\) directly from ordinary second bits and agrees with the stored rank numerator. [Forward census](raw.csv) · [Forward enumerator](raw.cpp) · [Carry checks](check_carries.py)

## 6. Carry branching, elimination and nonlinear intersections

The opposite behavior also occurs among growing multipliers. Multiplying by \(1+2^{n-1}\) just XORs the bottom input bit into the top bit. It maps every \(W_s\) to a single affine flat, giving \(E(S_s)=|S_s|^3\). Thus even a multiplier of full bit length can permit a one-flat lift. The hard family above is an existential obstruction to a guarantee for all growing constants.

* Any target-independent branching on multiplication carries, arithmetic borrows or affine changes of binary coordinates that produces affine leaves and enumerates their target intersections pays (5). The proof permits arbitrary orientations, overlaps and overcoverage. It also includes using only the fixed low output bits as one flat or choosing different cover sizes for different pairs. Subexponential reuse of flat visits and reported points leaves the exponent intact.
* Explicit meet-in-the-middle lists require at least \(2^{n-\max(p,q)}\) entries per raw pair even if the other word can be recovered in polynomial time. Multiplying by \(N\ge2^{\max(p,q)}\) gives \(2^n\). Caching a complete unary list once per distinct prefix on a branch still generates \(2^n\) words, since every prefix occurs and the corresponding sets partition the word domain.
* A uniform bounded-degree ANF for the natural free bits already fails on one admissible growing multiplier. Take \(K_2=2^n-1\) and the balanced zero long prefix. The bottom variable output window equals \(-z\bmod2^{n-p}\). Its bit \(j>0\) is \(z_j\oplus \bigvee_{i<j}z_i\), of algebraic degree \(j\) for \(j\ge1\). Auxiliary carry variables permit quadratic equations. A runtime bound for solving those equations with a dense observation would require a separate argument.
* Direct target-dependent elimination can be powerful for particular matrices. For \(M=[I\mid 0]\) the inverse first branch gives the unique seed in polynomial time. Energy controls the specified flat-cover accounting. It leaves open a global nonlinear index or a solver that keeps the common-seed constraint during intersection. No general algorithmic lower bound for those operations follows from this result.

## Reproduction

Run from this directory with Python 3 and a C++20 compiler supporting unsigned 128-bit integers. The 28-bit dual transform allocates about 1 GiB for its indicator. The first two Python commands verify the stored integer certificates and the independent local checks. The remaining commands regenerate and compare all primary data.

```bash
set -o pipefail
python3 verify.py
python3 check_carries.py
for name in energy carry_rank raw; do
  g++ -std=c++20 -O3 -march=native "$name.cpp" -o "$name" || exit 1
done
./energy 12
./carry_rank 0xd1b54a32d192ed03 59 5
./raw 12
{
  head -1 energy.csv
  for n in {12..24} 28 64; do ./energy "$n" || exit 1; done
} | diff - energy.csv
{
  head -1 ranks.csv
  ./carry_rank 0xd1b54a32d192ed03 {1..23} {38..63}
} | diff - ranks.csv
{
  head -1 raw.csv
  for n in {12..24} 64; do ./raw "$n" || exit 1; done
} | diff - raw.csv
```

The preceding raw upper bound and the original exact language construction are in the [Wave 4 language report](../xsetseed_astra_w4_ylang/REPORT.md) and the [Wave 3 bridge report](../xsetseed_astra_w3_wbridge/REPORT.md).
