# Output-sensitive enumeration for the xSetSeed linear-observation problem

**I found no algorithm below $2^{55}$ equivalent seed evaluations for arbitrary dense full-rank observations.** Choosing ten exceptionally light rows, forcing the ten lowest bits of the right branch, and retaining ten rows in two 37-bit windows all worked as linear algebra. On the tested dense instance, none yielded a ten-bit pivot. Complete native searches at widths 12–24, including the algebraic coset traversal, still visited every candidate. I found two results that locate the gap more precisely.

* **A per-instance oracle lower bound applies to every fixed selection of rows** when the two half-matrices are invertible. For $2\le k\le n/2$, every always-correct enumerator using only forward and inverse queries to an unknown word permutation needs at least $2^{n-1}$ queries. Even supplying a valid seed for free saves at most two queries from this bound. An argument about the actual multiplication, shifts or carries is therefore essential to obtaining the requested speedup.
* **A genuine mixed-row pivot exists for the actual mixer.** Six particular mixed rows at full width admit exactly one completion for each of $2^{58}$ free assignments. A full-width slice took 4.56 ms versus 9.49 ms for a native scan. The tested arbitrary row space contains none of these pivots. The example answers the single-parity question positively for a structured mixed equation and demonstrates the difference between reducing leaves and reducing elapsed time.

## Model and scope

Let $A_s(z)=z\oplus(z\gg s)$, $F=K_2 A_b K_1 A_a$, and $P(u)=(F(u),F(u+G))$. Arithmetic uses unsigned words of width $n$. The final invertible right shift in each Minecraft output is folded into the observation matrix. The game seed is $u\oplus\mathtt{0x6a09e667f3bcc909}$. This report counts or enumerates $u$, a bijective relabeling. At $n=64$, $(a,b)=(30,27)$, $K_1=\mathtt{0xbf58476d1ce4e5b9}$, $K_2=\mathtt{0x94d049bb133111eb}$ and $G=\mathtt{0x9e3779b97f4a7c15}$. At smaller widths the constants are truncated and the shifts rounded to nearest proportional integers with ties up. The main input at each width uses two independently sampled invertible halves. Six further distance experiments and 64 window experiments sample uniform full-rank matrices without conditioning on the halves. [Cubiomes implementation](https://github.com/Cubitect/cubiomes/blob/master/rng.h) · [instance generator](instance.py) · [64-bit input](input64.json)

A rank-$k$ system has $2^{2n-k}$ solutions in the **ambient pair space**. The graph of $P$ intersects it in a variable number. Averaging over all target syndromes gives $2^{n-k}$ seeds exactly. A planted target is biased toward larger fibers. At fixed $k$, writing that many answers already costs $\Theta(2^n)$ on average over targets. At $n=64$, the concrete target is a factor greater than 512 relative to a complete seed scan. At $k=10$ the expected $2^{54}$ candidates leave less than two equivalent evaluations per survivor for both traversal and final verification.

## A lower bound even with an inverse oracle

Let the selected observations be $L F(u)\oplus H F(u+G)=t$, with $L,H$ both of rank $k$. This holds for every independent selection of $k$ rows if the original halves are invertible. It places no independence requirement on the combined $2k$ masks. Put $N=2^n$, $Q=2^k$, $B=N/Q$, with $2\le k\le n/2$. Index seeds by $iG$ around the cycle and write $f_i=F(iG)$.

**Theorem.** An algorithm that is correct for every permutation $F$, with access to $F$ and $F^{-1}$, requires at least $N/2$ word queries on *each* permutation and target to enumerate all matching edges. The statement includes deterministic algorithms and zero-error algorithms on any fixed correct randomness path.

**Proof.** A query in either direction reveals at most one domain–range pair. Suppose the algorithm stops with a set $U$ of more than $N/2$ untouched positions. Each possible right label $Hf_i$ occurs exactly $B$ times globally. At least $Q/2$ labels must occur twice or more in $U$. Otherwise $|U|\le(Q/2-1)B+(Q/2+1)\le N/2$ because $B\ge Q$. The desired predecessor labels $Lf_{i-1}\oplus t$, for $i\in U$, take more than $Q/2$ distinct values by the same global multiplicity bound. Choose $i\in U$ whose desired label $s$ is represented at least twice among the right labels in $U$.

If $Hf_i\ne s$, choose another untouched $j$ with label $s$, excluding $i-1$. If $Hf_i=s$, choose an untouched $j$ with a different label, again excluding $i-1$. The latter exists because $|U|-B\ge2$. Swapping $f_i$ and $f_j$ preserves every forward and inverse answer in the transcript and flips acceptance at edge $i-1$. The reported answer cannot be correct on both permutations. For $k=1$, the same proof with $|U|>N/2+1$ gives $N/2-1$ queries. A supplied valid seed can be protected by removing its two endpoints from $U$, yielding $N/2-2$ for $k\ge2$. The protected seed also preserves a promise about a compatible *full* syndrome. ∎

This argument applies to sparse, diagonal, Krylov-related and windowed masks alike. It allows unlimited computation between oracle calls. Its quantifier over other permutations is essential. A program exploiting the known instructions of this particular $F$ can violate the query bound. There is no unconditional computational lower bound for the explicit Minecraft mixer here. A word-oracle query is also a different unit from a complete two-branch forward evaluation. [Small permutation/transcript checks](oracle_check.py) · [274,560 width-four transcript checks plus width-three controls](oracle_checks.txt)

## Codeword weight, common support and windows

For any allowed coordinate set $S$, the shortened row space has dimension $64-\operatorname{rank}(M'_{\bar S})$. A rank test therefore certifies window optima. The generalized Hamming weight $d_k$ is the smallest union support of a $k$-dimensional subcode over *all* coordinate sets. An independent low-weight basis optimizes a different quantity, the largest individual basis-word weight.

| $k$ | Exact minimum largest basis-word weight | Union of this light basis | Arbitrary support $d_k$, certified interval | Exact bottom paired width per word | Exact best common contiguous width | Exact minimum sum of asymmetric low-prefix widths |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15 | 15 | 15 | 33 | 30 | 60 |
| 2 | 16 | 29 | 26 | 33 | 32 | 64 |
| 4 | 16 | 51 | 41 | 34 | 34 | 67 |
| 8 | 16 | 79 | 46–60 | 36 | 36 | 72 |
| 10 | 16 | 93 | 48–65 | 37 | 37 | 74 |
| 12 | 17 | 100 | 50–68 | 38 | 38 | 76 |
| 16 | 17 | 110 | 54–74 | 40 | 40 | 80 |

A paired width $p$ retains the same $p$ indices on both branches, hence $2p$ individual coordinates. The contiguous column allows sliding equally on both branches. For one row the minimizing sliding interval was $[21,51)$, and asymmetric prefix lengths $(53,7)$ achieved sum 60. Arbitrary-support intervals above are deterministic bounds on this matrix. The four remaining intervals are for $d_8,d_{10},d_{12},d_{16}$. All upper bounds have explicit bases. For the larger dimensions I also searched flats of the dual. If a size-$64-k+e$ coordinate set contains an $e$-dimensional dual subcode, its complement supports at least $k$ primal dimensions by rank-nullity. [Windows and support witnesses](geometry.json) · [exact window search](geometry.py) · [flat search](flats.cpp) · [dual construction](dual.py)

The unique weight-15 word is high/low hexadecimal `c114110020180000:4002000000012200`. Its left bits are 9, 13, 16, 49 and 62. Its right bits are 19, 20, 29, 40, 44, 50, 52, 56, 62 and 63. There is also a literal eight-left/eight-right weight-16 row, `0104412104000800:6040000020011410`. On the main sample, a basis for the **entire 64-dimensional code** comprises one word of weight 15, nine of weight 16, 35 of weight 17 and 19 of weight 18. No basis can have smaller maximum than 18. [Full basis](light_basis64.json)

| Exact word weight | 1–14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Number of codewords | 0 | 1 | 9 | 35 | 200 | 1,128 | 6,525 | 33,011 |
| Cumulative span dimension | 0 | 1 | 10 | 45 | 64 | 64 | 64 | 64 |

Stern trials choose a random information set, split its 64 systematic rows 32/32, enumerate the weight-three sums on each side, join on nine zero signature bits and check true weight. With weight cap 20, 1, 10, 100 and 1,000 trials took 0.245, 1.90, 16.5 and 164 ms. Their lightest hits weighed 18, 18, 15 and 15. After 100 trials the words of weight at most 17 spanned 20 dimensions, after 1,000 trials all 45. These are discovery times. To certify completeness through weight $w$, I used two disjoint information sets covering the coordinates. One half of each qualifying word has weight at most $\lfloor w/2\rfloor$. Exhaust both halves through this bound, encode their mates, filter and deduplicate. Certification through 17, 19 and 21 took 5.15, 38.83 and 244.95 seconds. The six additional uniform samples had distances 16, 15, 16, 16, 15 and 15. Each had at least 26 independent words at weight at most 17. [ISD and exhaustive implementation](weights.cpp) · [complete words through 21](exact21.txt) · [independent sample records](samples.jsonl)

For $d_2$, the three nonzero words in a two-dimensional subspace have total weight twice the union size. With minimum distance 15, union at most 25 would force the two lightest words to have weights at most 16 and 17 respectively. Checking the full lists excludes such a pair. A pair with union 26 exists. I also certified $d_3=34$. For a $j$-dimensional subcode of support $s$, at least one hyperplane has support $s'\le\lfloor s(2^j-2)/(2^j-1)\rfloor$ by averaging. Some word outside that hyperplane has weight at most $s-\lceil s'/2\rceil$ by summing weights in its coset. These two inequalities give an exhaustive flag search using the certified weight-21 list for $d_3\le33$ and $d_4\le37$. In the latter search there were 1,950 eligible two-dimensional supports, one eligible three-dimensional support and zero four-dimensional supports. A separate witness search found a 41-coordinate four-space. [Flag algorithm](supports.cpp) · [exclusion at 33](sub3_e33.log) · [three-space at 34](sub3_e34.txt) · [exclusion at 37](sub4_e37.log) · [four-space at 41](sub4_h41.txt)

**The exact four-dimensional minimum is 41.** I extended the exhaustive two-information-set certificate through weight 23, using contiguous SIMD tables of the last three selected positions and six disjoint shards. The result adds exactly 162,819 words of weight 22 and 747,076 of weight 23. For a putative four-space of support at most 40, the hyperplane support bounds in descending order are 37, 31 and 20. A second word outside a one-space can have weight at most $31-\lceil15/2\rceil=23$. A fourth word outside a three-space can have weight at most $40-\lceil34/2\rceil=23$. The third-word bound exceeds 23 only for a parent two-space of support exactly 26 and child support 37. There is exactly one such parent support, and its shortened code contains an odd word of weight 21. The outside coset has mean weight 24 in this exceptional case. Its words cannot all weigh 24, because adding the odd word flips weight parity. It has a representative of weight at most 23 as well. The complete flag search covered 7,898 one-dimensional supports, 172,006 two-dimensional supports and 4,441 three-dimensional supports, with **zero** four-spaces supported on 40 coordinates. Averaging upward from 41 gives the tabulated deterministic lower bounds for higher dimensions. [Exhaustive SIMD kernel](triples.cpp) · [complete words through 23](exact23.txt) · [exception check and proof verifier](certify4.py) · [certificate](certificate4.json)

For 64 further unconditioned matrices the first nonzero bottom window had width 30, 31, 32 or 33 in respectively 2, 10, 34 and 18 instances. All 64 needed 37 bits on each branch to obtain ten rows. A row-space basis change cannot improve those exact ranks. Generalized weights on a uniform random code also admit a separate first-moment bound. For each $k$, the expected number of $k$-spaces of support at most $s$ is at most
$$
\frac{\prod_{i=0}^{k-1}(2^{64}-2^i)/(2^{128}-2^i)}
{|\mathrm{GL}(k,2)|}
\sum_{j=1}^s {128\choose j}(2^k-1)^j.
$$
Count generator matrices with nonzero columns on their support, divide by the number of ordered bases and multiply by the containment probability of a fixed subspace. For $k=1,2,4,8,10,12,16$, this certifies **at least 99% probability separately** that $d_k\ge13,25,40,56,61,65,72$ respectively. This probability calculation does not certify a particular sampled code. [Numerical bounds](probabilities.json)

The Gilbert–Varshamov bound gives no universal small-word guarantee. In a uniform $[128,64]$ code the expected number of words of weight at most 15 is 0.823661. An explicit contrary example uses the binary BCH code of length 127 with roots $\alpha^1,\ldots,\alpha^{18}$ in $\mathbb F_{128}$. Their Frobenius closure here has size 56. At weights at most 18 the first as many consecutive root equations as nonzero positions form a nonsingular scaled Vandermonde system, contradicting a nonzero codeword. Extending by overall parity gives minimum distance at least 20, and taking any 64-dimensional subcode preserves this. The computed generator polynomial is `0x12b7f8913932c11`. A dense change of row basis preserves the distance. [Reproducible construction](geometry.py)

## What fails in each traversal

**A. Light parity rows.** Evaluating a few output coordinates can save projections. The weight-15 example uses the high bits of both odd products, so its arithmetic dependencies remain broad. I tested a stronger necessary condition for any elimination of one unrestricted input bit. In a chart $z$, let $S(z)$ be the original 64-bit syndrome. A selectable row $c$ has constant directional derivative along $e$ precisely when it annihilates every vector
$$
S(z)\oplus S(z\oplus e)\oplus S(0)\oplus S(e).
$$
A constant derivative of one would let that row solve the corresponding pivot immediately. A derivative of zero would make the row independent of that direction. Once these vectors span the syndrome space, **both possibilities are excluded for every nonzero row combination**, including choices made after seeing the certificate.

At 64 bits, every direction of weight 1, 2 or 3 reached rank 64 in each of the charts $u,x_L,x_H,y_L$. This is 43,744 directions per chart. A finite collection of actual differences proves full rank regardless of sampling randomness. In the 12-bit model, **all 4,095 nonzero directions** reached full rank in each chart. Thus even an arbitrary invertible *linear* change of an entire 12-bit input chart cannot furnish a global constant pivot. This leaves nonlinear coordinates, more complex conditioning and dense untested directions at width 64 open. Maximal algebraic degree alone could never establish such a lower bound. [Full-width certificate generator](directions.cpp) · [rank counts](directions.txt) · [smaller-width and all-directions results](structures.json)

**B. All of $x_L$ and only low bits of $x_H$.** If the right half is invertible, row reduction gives $C x_L\oplus (x_H\bmod2^k)=t$. For an arbitrary full-row-rank matrix the shortening dimension is still at least $k$, but the surviving right projection need not be invertible. When both halves are invertible, $C$ has rank $k$. For a **fixed** right prefix $h$, the affine equation $Cx_L=t\oplus h$ supplies exactly $2^{n-k}$ left candidates. The $2^k$ prefixes have disjoint cosets and cover all $2^n$ left outputs. Enumerating the right inversion from a prescribed prefix likewise takes $2^{n-k}$ candidates for *each* $h$. Fixing $w_H\bmod2^k=K_2^{-1}h\bmod2^k$ determines $k$ XORs of $y_H$ bits. For $k=10$ they involve positions $[0,10)$ and $[27,37)$. The low 37 bits before the first multiplication suffice to calculate them. Choosing the correct $h$ as a function of the unknown left state remains the missing step.

To test direct correction, choose a right inverse $D$ of $C$ and an $x_0\in\ker C$. In its fiber let $x_L=x_0\oplus Dz$. The exact equation is
$$
z=t\oplus\bigl(F(F^{-1}(x_0\oplus Dz)+G)\bmod 2^k\bigr).
$$
For 256 uniformly sampled distinct full-width fibers at $k=10$, I enumerated all 1,024 values of $z$ in each. There were 260 qualifying seeds altogether, distributed as follows.

| Solutions in fiber | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| Fibers | 86 | 107 | 41 | 18 | 3 | 1 |

No fiber's ten-bit syndrome map was a permutation. No fiber contained a nonzero affine combination of its ten syndrome bits, as certified by the rank of the degree-at-least-two ANF coefficient vectors. Along all ten coordinate directions, the derivative variation spanned all ten syndrome bits on every fiber. Iterating the proposed correction from $z=0$ found a fixed point in only 15 fibers. The iteration missed 245 of the 260 solutions. The full fiber enumeration is exact on the sample. It makes no claim about unmeasured fibers. [Fiber experiment](fibers.py) · [all widths and $k$](fibers.json) · [fiber multiplicity figure](fiber-multiplicity.png)

**C. Bottom windows and diagonal alignment.** Ten independent rows exist on the bottom 37 bits of both words. The main matrix has no nonzero row confined to the bottom 32 bits of both. Suppose a traversal optimistically gets the bottom $d$ bits of *both* first products $y_L,y_H$ at once from a single assigned $d$-bit prefix. For $d<64$, this guarantees the bottom $\max(0,d-27)$ bits of each $x$. Its first observable prefix equation appears only at $d=60$ on the main matrix. A traversal materializing all prefixes before using these equations already reaches $2^{60}$. This floor is specific to consecutive-prefix propagation. A method using carry relations between branches or noncontiguous mixed wires requires separate analysis.

Choosing rows with $r_L\oplus r_H$ confined to $k$ bits likewise gives $r_L\cdot(x_L\oplus x_H)\oplus (r_L\oplus r_H)\cdot x_H$. A dense observable of the *unknown* difference remains. Low support of $r_L\oplus r_H$ gives no low-weight output difference or known difference value. In all A–C choices on the main instance, each selected half has rank exactly $k$ because each full half is injective on combinations. Projecting out a whole branch therefore removes all $k$ restrictions. This identifies exactly where the rank-54 example's ten pure-branch equations disappeared.

**D. Exact carry-prefix branching and algebraic enumeration.** At raw depth $d<n$, put $p=\max(0,d-a-b)$. The contiguous low $p$ bits of both $x$ are known. When $d=a+b+p$, the next bit of $x_L\oplus x_H$ is known too because the two appearances of the as-yet-unassigned raw bit cancel. At each depth the implementation eliminates all hidden coordinates from the entire selected row space and evaluates newly eligible rows. It jumps over empty levels. At full depth it checks the remaining equations. On the main inputs **the entire original row space** has no eligible row at any proper depth, at every width tested. Consequently this tree has one root and exactly $2^n$ terminal candidate tests, with zero preleaf predicate evaluations. The stronger unit-direction certificates rule out a missed globally invariant row on such a coordinate prefix.

The algebraic traversal constructs a kernel basis and a right inverse for the selected left matrix. It walks the $2^k$ cosets and their $2^{n-k}$ elements in Gray order, maintaining the left syndrome, inverts $F$ on the left, and checks the right contribution. Its $2^n$ candidates are *distinct*. For comparison a forward baseline computes $P$ directly. The full observed solution sets of all three methods agreed bit-for-bit through width 24. At widths 24 and 64 the extended files test every $k=1,\ldots,16$ across all four row families. A full 64-bit run was not performed. The scan samples a contiguous $2^{20}$-seed interval and the coset traversal samples its first $2^{20}$ Gray indices, all within its first coset. They describe different seed sets. [Predicates and eliminations](design.py) · [native enumerators](enum.cpp) · [all timings, candidate counts and cost per solution](enumeration.csv)

For the low-right-prefix family the columns below use $k=1,2,4,6,8,10$ in that order. Times are single-thread wall milliseconds on a Ryzen 7 7800X3D. The two checksums and the separate bitset-verification runs are retained.

| Width | Solutions | Scan milliseconds | Coset milliseconds |
|---:|---|---|---|
| 12 | 2,030 / 1,007 / 268 / 70 / 20 / 8 | .035 / .019 / .011 / .009 / .009 / .009 | .044 / .025 / .016 / .013 / .013 / .013 |
| 16 | 32,948 / 16,486 / 4,108 / 1,012 / 243 / 66 | .446 / .311 / .178 / .147 / .139 / .138 | .566 / .408 / .248 / .225 / .201 / .200 |
| 20 | 524,178 / 261,769 / 65,149 / 16,353 / 4,046 / 1,067 | 7.29 / 5.45 / 3.47 / 2.99 / 2.89 / 2.86 | 9.70 / 6.92 / 4.54 / 4.00 / 3.86 / 3.82 |
| 24 | 8,385,304 / 4,192,705 / 1,046,824 / 262,323 / 65,372 / 16,267 | 116.8 / 87.5 / 55.6 / 48.0 / 46.2 / 45.7 | 156.0 / 111.0 / 72.6 / 64.0 / 64.7 / 61.0 |
| 64, sampled | 523,792 / 262,006 / 65,539 / 16,334 / 4,143 / 1,076 on scan interval | 9.33 / 8.02 / 6.42 / 6.02 / 5.94 / 5.90 | 10.86 / 8.60 / 6.59 / 6.13 / 6.01 / 5.99 |

At width 24 the scan's exact visits per solution for these $k$ were 2.001, 4.002, 16.027, 63.956, 256.642 and 1,031.365, rounded to three decimals. At $k=10$, sparse rows, low-right rows, paired windows and untouched dense rows gave 16,368, 16,267, 16,467 and 16,466 solutions in the complete scan. The four counts on the common full-width scan interval were 994, 1,076, 1,030 and 1,020. These are implementation costs and observed outputs. They do not establish the minimum attainable cost of all algorithms. [Original 24-bit run](enum24.txt) · [extended 24-bit run](extended24.txt) · [full-width measurements](enum64.txt)

**CDCL.** I encoded both truncated multiply–xorshift branches as Z3 bitvectors, asserted the chosen parities, blocked each raw seed model, and validated each answer with a separately evaluated mixer. At width 12 the full low-right family completed in 5.70, 1.61, .29, .17, .20 and .18 seconds respectively. At width 16, complete enumeration in 512 seven-free-bit cubes took 15.74, 13.11, 13.63, 14.59, 11.93 and 13.07 seconds respectively. At $k=10$ that involved 578 SAT calls, 211,422 decisions and 195,619 conflicts. An uncubed width-16 run for $k=10$ finished in 5.74 seconds. Z3's full-domain runs at widths 20, 24 and 64 were capped. At $k=10$ they found 15, 9 and 2 models in one second respectively and did not certify completeness. A 40-second width-20 run at $k=10$ found 220 of the 1,067 seeds. Complete seven-free-bit planted slices took about .04, .06 and .34 seconds at those widths. I have no full-domain CDCL completion time for widths 20, 24 or 64. Raw decisions, conflicts, model counts and completion status are in the JSONL files, including the sparse, paired-window and dense controls. [CDCL driver](sat.py) · [cubed enumerator](cubesat.py) · [width 24 full-domain run](sat_full24.jsonl) · [full-width slice runs](sat_slice64.jsonl)

## A real output-sensitive control

For $j$ with $a+b+j<n$, odd multiplication is triangular with coefficient one on its diagonal. The only path from raw bit $u_{a+b+j}$ to $F_j(u)$ uses both right shifts and both diagonal bits, so
$$F_j(u)=u_{a+b+j}\oplus h_j(u\bmod 2^{a+b+j}).$$
In the mixed row $F_j(u)\oplus F_{j-1}(u+G)$ the right term depends only on raw bits strictly below this pivot. For $j=1,\ldots,k=n-a-b-1$, fix the bottom $n-k$ raw bits, start the rest at zero, and solve the $k$ remaining bits in increasing order. Each assignment has **exactly one** completion with the prescribed syndrome. Both projections of these $k$ mixed rows have rank $k$. They can be extended to dense full-rank systems with both halves invertible by separately completing each half basis and applying the same invertible row scrambler. They are absent from the measured arbitrary input.

| Width | Mixed rows | Scope | Direct leaves | Scan leaves | Direct time | Scan time |
|---:|---:|---|---:|---:|---:|---:|
| 20 | 2 | Complete | 262,144 | 1,048,576 | 1.25 ms | 1.62 ms |
| 24 | 2 | Complete | 4,194,304 | 16,777,216 | 18.78 ms | 30.97 ms |
| 64 | 6 | 18 free low bits and six pivots, others fixed | 262,144 | 16,777,216 | 4.56 ms | 9.49 ms |

The direct implementation evaluates the mixed predicate $k$ times per emitted seed. The scan is suitable for compiler vectorization. At width 64 the 64-fold leaf reduction translated into a 2.08-fold wall-time improvement on this slice. The proof gives $2^{58}$ emitted seeds on the unrestricted domain. For a single one of these mixed rows the same proof gives a true $2^{63}$-leaf enumerator. [Implementation](pivot.cpp) · [full-width control data](pivot64.txt)

## Reproduction and limitations

All inputs, selected bases, code and data are in this directory. Native programs use C++20 and the distance kernel uses AVX-512 vector popcount. The original main matrices use the generator from the preceding track so that comparisons are reproducible. To regenerate the central runs from this directory:

```bash
python instance.py
g++ -O3 -march=native -std=c++20 weights.cpp -o weights
./weights exact 64 21 0 > exact21.txt
./weights exact 64 17 0 > exact17.txt
for n in 12 16 20 24; do ./weights toy "$n" "$((n/4+3))" 0 > "words$n.txt"; done
g++ -O3 -march=native -std=c++20 triples.cpp -o triples
./triples 64 23 0 1 | LC_ALL=C sort -u > exact23.txt
g++ -O3 -march=native -std=c++20 supports.cpp -o supports
python certify4.py
python design.py
g++ -O3 -march=native -std=c++20 enum.cpp -o enum
./enum 24 verify
./enum 64
g++ -O3 -march=native -std=c++20 directions.cpp -o directions
./directions 3
python fibers.py fiber
python sat.py 12 lowH 0 12
```

The complete 12- and 16-bit generalized-weight hierarchies were independently computed by exhaustive flat search. For $k=1$ through the word width they are $(3,6,9,11,13,15,17,19,20,22,23,24)$ and $(4,8,11,13,16,18,20,21,23,25,26,27,29,30,31,32)$. Every support witness was checked by rank. I also supplied the exact optimum-union subspaces to the native enumerators at widths 12 and 16. For example, the width-16 ten-space has jointly minimal support 25, gave 61 seeds and still took 65,536 candidates under all three traversals. The same experiment at 64 used the best rank-certified support witnesses. [Support experiments](best_union.py) · [16-bit optimal unions](union_enum16.txt) · [64-bit support witnesses on slices](union_enum64.txt). The 18,000-trial Stern run peaked at 68,064 KiB RSS and the full 24-bit native bitset verifier at 8,620 KiB. All reported experiments fit the 24 GB budget. At full width the general scans and number of survivors remain unmeasured beyond the specified slices. Full 64-bit support minima at the four larger tabulated dimensions, all large-width CDCL completion times, and the existence of an arithmetic algorithm below the bounty threshold remain open. [Exhaustive toy supports](toy_support.cpp) · [native scan peak RSS](rss_enum.txt) · [large Stern run peak RSS](rss_stern.txt)
