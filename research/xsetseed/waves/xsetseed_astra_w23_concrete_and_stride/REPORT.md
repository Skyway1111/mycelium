# Recovering 64-bit Minecraft seeds from dense linear observations

**On the production constants, the cut-6 center index materializes an average of \(2^{44.18304}\) complete output pairs per target. Its final inverse-seed equality runs an average of \(137667411449/16\simeq 2^{33.00240}\) times.** Both counts use the exact attainable signed displacements of Minecraft’s stride. A separate cut-6 AVX-512 solver has a uniform-target mean of at most \(62107973686892267072490703/2^{24}\simeq2^{61.68298}\) named operations for **every** full-rank matrix. It uses two 8 KiB lookup tables and checks more complete pairs. The portable 64-bit bitmap and scalar solver has a \(2^{62.42980}\) bound under its accounting. On a physical RTX 5080, P6635 measured 8.050 trillion logical affine points/s and the stride, center and displacement kernel measured 5.615 trillion/s. These rates extrapolate to 26.52 and 38.02 days on the tested regular geometry. The published forward scan takes about 459.2 days at its quoted rate. A \(2^{56}\) total-work single-target algorithm remains open.

**The certified iid saving is \(0.000214354519452T\)** for every odd pair of multipliers and every full-rank observation matrix, with high probability over the growing stride, up to a sublinear term. Even with the entire raw prefix free of cut charges, disjoint scheduling of the enlarged 36,128-word price catalogue has a certified ceiling of \(0.000248319892437T\). A stationary carry law rules out arbitrary independent score factors on overlapping contiguous groups of up to three sites for the three periodic families. All 79 periodic origins have unrestricted one-block rectangle optimum one through width 11. The 31 certified origins at width 12 comprise the three `001/010` phases, all four `0001/0010` phases and the 24 mixed origins represented by `01/001`. The joint-constant single-block threshold remains 7–9.

## Problem and quantifiers

Let \(A_s(x)=x\oplus(x\gg s)\), \(F(u)=K_2 A_b(K_1 A_a(u))\pmod {2^n}\), and \(N=2^n\). At native width \(n=64\), \(a=30\), \(b=27\), \(G=\mathtt{9e3779b97f4a7c15}\), \(K_1=\mathtt{bf58476d1ce4e5b9}\), and \(K_2=\mathtt{94d049bb133111eb}\). A Minecraft world seed is \(u\oplus\mathtt{6a09e667f3bcc909}\). The two observed words are \(A_{31}F(u)\) and \(A_{31}F(u+G)\). In `minecraft` mode the solver applies \(m\mapsto m\oplus(m\ll31)\bmod N\) to each supplied row mask, then returns signed 64-bit world seeds. In `solve` mode it accepts already folded masks and returns hexadecimal \(u\).

The solvers list every solution for each individual target, including on singular halves and overlapping high subspaces. A fixed full-rank \(64\times128\) matrix gives exactly \(2^{64}\) affine points per target. A uniform point in a uniform target fiber has two independent uniform output words because each ordered pair has one syndrome. Consequently the exact target mean for any necessary full-word predicate of probability \(P\) is \(2^{64}P\). The mean number of actual solutions is one. The asymptotic results use \(n=64T\) with proportionally rounded shifts and growing constants. [Problem formulation](../../MATH_AND_WAVES.md)

## The production stride

The joint columns, in order from least to most significant, have lanes `1010100000111110010100101111111010` and `1010011101100111101110110001111001`. For offset \(h\) and width \(L\), let \(s,t'\) be the two stride digits. The physically attainable endpoint relation is
\[
 (x,y)=\big(X\oplus Y,\ (X+s+i)\oplus(Y+t'+j)\bmod 2^L\big).
\]
At \(h=0\), \(i=0\). At every tested positive offset the carry \(i\) is free because the lower stride is nonzero. The gap between the two lanes contains both digit values throughout this census, so it can force either value of \(j\) irrespective of the first lane's outgoing carry. Counting the language of the deterministic subsets of the four carry states counts each distinct \((x,y)\) once. Direct enumeration of raw words and carries independently agrees for every window through width 7. All 325 windows at widths 4–16 exclude at least one ambient pair. [All offsets, edge counts, postings, proposals and bitmap bytes](windows.csv) · [Counter](structural.py)

| Width | Offsets minimizing area | Physical edges | Pass probability | Packed table bytes |
|---:|---|---:|---:|---:|
| 4 | 5, 15, 24, 27, 28, 29 | 114 | 57/128 | 32 |
| 5 | 27, 28 | 290 | 145/512 | 128 |
| 6 | 27 | 706 | 353/2048 | 512 |
| 7 | 27 | 2,472 | 309/2048 | 2,048 |
| 8 | 25 | 7,630 | 3815/32768 | 8,192 |
| 9 | 24 | 20,958 | 10479/131072 | 32,768 |
| 10 | 23 | 67,432 | 8429/131072 | 131,072 |
| 11 | 23 | 227,872 | 7121/131072 | 524,288 |
| 12 | 21 | 684,268 | 171067/4194304 | 2,097,152 |
| 13 | 20 | 2,280,948 | 570237/16777216 | 8,388,608 |
| 14 | 20 | 7,697,168 | 481073/16777216 | 33,554,432 |
| 15 | 18 | 25,295,660 | 6323915/268435456 | 134,217,728 |
| 16 | 17 | 76,400,808 | 9550101/536870912 | 536,870,912 |

For \(E\) edges the all-word mean is \(E\,2^{64-2L}\) proposals. With singleton right labels a right word has one posting and a left word averages \(E/2^L\) postings. A packed bitmap has \(4^L/8\) bytes. The strongest width-16 window keeps 1.779% of full pairs. A top cut \(k\) exposes only \(\max(10-k,0)\) contiguous bottom raw bits before lifting. Thus at \(k=6\) the exposed bottom four-bit relation keeps \(118/256\). The best four-site window begins at offset 5. The joint counts below retain the dependence between the two predicates. Wave 20's 54.72% proposal reduction and 18.15% unit-work reduction were measured on its held-out sections with its posting scheme. [Wave 20 calibration](../xsetseed_astra_w20_universal_mult/REPORT.md)

## Native lattice and exact filter counts

For \(I=K_1^{-1}=\mathtt{96de1b173f119089}\), \(J=K_2^{-1}=\mathtt{319642b2d24d8ec3}\) and \(IJ=\mathtt{a0afb9cba3c2165b}\), the following are the Euclidean shortest vectors \((q,r)\) with \(qD\equiv r\pmod{2^p}\), up to overall sign. Each scalar lattice has covolume \(2^p\). The certificate contains all 33 scalar lattices, including \(p=50,\ldots,58\). Rational \(\delta=3/4\) LLL followed by exhaustive Fincke–Pohst enumeration certifies optimality and all ties. [All bases for the three-window lattices, scalar shortest vectors, squared lengths and covolumes](geometry.json) · [Enumeration](structural.py)

| \(D\) | \(p=27\) | \(p=54\) | \(p=64\) |
|---|---:|---:|---:|
| \(I\) | (3702, 7462) | (96257993, −37684591) | (1682898648, 838328728) |
| \(J\) | (1723, −9615) | (81216599, 67915845) | (1633227091, −630506439) |
| \(IJ\) | (5243, −9799) | (40477186, −84098378) | (349167699, −3840811135) |

Put \(p=64-k\), \(m=2^p\), \(s_1=p-27\), \(s_2=\max(0,p-54)\), \(d=2^k-1\), \(e=2^{\min(k,10)}-1\) and \(W=2(2^{34}-1)=34,359,738,366\). Clearing the two lower copies of the missing top digit in \(A_b^{-1}(Jx)\) gives a unary anchor. The interval for a physical pair has radius \(W\), since \(A_a(u)-u\) has magnitude at most \(2^{34}-1\). The lower-digit generators are \(c_i=I2^{s_i}\bmod m\). The weighted lattice is generated by \((1,c_1,c_2),(0,m,0),(0,0,m)\) with columns scaled by \(W,d,e\). Its integer covolume is \(m^2Wde\), and its modulus-normalized covolume is \(Wde/m\). The table gives the shortest vector before scaling. The JSON also records every per-axis radius and the integer minima proving saturation. [Lattice construction](../xsetseed_astra_w3_lll/REPORT.md)

| \(k\) | Shortest \((q,r_1,r_2)\) | Dyadic bins | Neighbor bins | Palette size | Always saturated |
|---:|---|---|---:|---:|---:|
| 6 | (15289, 144038170722304, −293183056486384) | 8×8×4 | 27 | 15 | 0 |
| 7 | (15289, 72019085361152, −146591528243192) | 4×4×2 | 18 | 17 | 0 |
| 8 | (15289, 36009542680576, −73295764121596) | 2×2×1 | 4 | 19 | 0 |
| 9 | (15289, 18004771340288, −36647882060798) | 1×1×1 | 1 | 20 | 4 |
| 10 | (15289, 9002385670144, −18323941030399) | 1×1×1 | 1 | 20 | 16 |
| 11 | (144713, 2543761489920, 8601745789969) | 1×1×1 | 1 | 19 | 19 |
| 12 | (80001, 1761238581248, −4861097620215) | 1×1×1 | 1 | 21 | 21 |
| 13 | (32356, −122339459072, 6731421705092) | 1×1×1 | 1 | 21 | 21 |
| 14 | (32356, −61169729536, 6731421705092) | 1×1×1 | 1 | 21 | 21 |

The first three axes lift \(qc_1,qc_2\) coherently. Subsequent axes lift each signed bit generator separately on the circle. On each axis the minimum single-branch width is the sum over digits of the smaller absolute step among the two permitted signs. A digit below the clipped window has one choice of step. If twice that minimum plus \(2qW\) reaches \(m-1\), every pair passes. This certifies all 82 palette entries across cuts 11–14 and the native solver skips those comparisons. At \(k=7\) the exact gain from 3 to 17 axes is 8.4396×. Averaging the stride conjunction over the actual cleared residues gives a further reduction to 0.40579% of all affine points. [Exact whole-domain stage counts](wrapped.csv) · [Wrapped counter](wrapped.cpp) · [Wave 5 result](../xsetseed_astra_w5_omegak/REPORT.md)

| Cut | Three coherent axes | Full palette | Full palette and stride | Coherent-to-wrapped gain |
|---:|---:|---:|---:|---:|
| 6 | 0.709217% | 0.084641% | 0.039014% | 8.3791× |
| 7 | 5.767938% | 0.683435% | 0.405790% | 8.4396× |
| 8 | 43.722506% | 11.621105% | 8.715829% | 3.7623× |
| 9 | 94.466568% | 71.483955% | 71.483955% | 1.3215× |
| 10 | 100.000000% | 98.497251% | 98.497251% | 1.0153× |
| 11 | 100.000000% | 100.000000% | 100.000000% | 1.0000× |
| 12 | 100.000000% | 100.000000% | 100.000000% | 1.0000× |
| 13 | 100.000000% | 100.000000% | 100.000000% | 1.0000× |
| 14 | 100.000000% | 100.000000% | 100.000000% | 1.0000× |

The wrapped counter integrates inclusive modular intervals. For \(k\le10\), \(3^k\) mask profiles suffice because swapping the two shore masks at a single digit preserves total width and midpoint modulo \(m\). The highest cleared chunk gives a uniform cycle with step \(2^{37}\). The low and middle differences have triangular masses. Replacing the bottom triangle at difference \(v-u\) with the number of pairs \((u,v)\) for which \((Iu,Iv)\bmod 2^{10-k}\) is a physical stride edge gives the exact joint measure. A single unsaturated axis \(q\) can be integrated over period \(2^{37+\nu_2(q)}\), with multiplicity \(2^{\nu_2(q)}\). Direct preimage integration cross-checks that shortcut. [Counter and cross-check](wrap_run.py)

The center index sorts all \((2d+1)(2e+1)\) signed lower-digit centers modulo \(m\) and probes the inclusive radius-\(W\) range with a 65,537-entry 32-bit offset table. For each resident center the low residue fixes the required top difference. An eight-state subtraction-borrow automaton tests simultaneous membership of all three XOR-coupled differences, retaining both unknown top-digit bits at every site. For \(k>10\) the lowest \(k-10\) top positions lack a bottom-copy bit. The automaton leaves that borrow channel at zero until its first physical site. All matching shared completions undergo a final mixer check. This implements the actual three-digit correlation, including the two-digit mask of Wave 22A. [Native implementation](native.cpp) · [Correlated-mask derivation](../xsetseed_astra_w22_corr_mask/REPORT.md)

| \(k\) | Exact mean final verifications, stride and three-digit support | \(\log_2\) mean | Fraction removed by adding stride to exact support |
|---:|---:|---:|---:|
| 6 | \(330986215354993072381015779444/2^{52}\) | 46.06269 | 53.90625% |
| 7 | \(391735157897891363651927367846/2^{50}\) | 48.30579 | 40.62500% |
| 8 | \(454645568671171854165750106870/2^{48}\) | 50.52066 | 25.00000% |

The minimum center gaps at these cuts are 940963871280, 470481935640 and 75788133152, respectively, all larger than \(2W=68719476732\). An accepted lower-center witness therefore identifies a unique candidate difference interval. The exact integer sums reuse the mask transfer and the upper-chunk sweep with the physical bottom-pair weights. The computation covered 16, 64 and 256 batches at the respective cuts. At \(k=9,\ldots,14\), a rigorous full-domain upper bound on final verifications is \(4^k(2W+1)\). For each of the \(4^k\) choices of XOR offsets on the two shores, the completed words are permutations of independent uniform words. A union bound on their displacements proves the claim even when centers overlap. An exact whole-domain mean for that last predicate at these six cuts remains open here. [Combined counter](ideal_count.py) · [Prior unfiltered numerators](../xsetseed_astra_w4_setjoin/ideal_means.jsonl)

### Exact attainable displacement on the native stride

For \(X=A_{30}(u)\), \(Y=A_{30}(u+G)\), define the signed integer \(d=(Y-(u+G\bmod 2^{64}))-(X-u)\). It is congruent to \(Y-X-G\) modulo \(2^{64}\). For each \(x=X\bmod 2^v\), compute the **entire** set \(D_{v,x}\) of attainable \(d\), for \(0\le v\le4\). With no conditioning it contains exactly 40,106,721,235 integers. Its extrema are −23,610,424,336 and 25,781,699,552. The independently reported global extrema agree. Keeping the low raw bits records their dependence on the rest of the same 64-bit seed. [Language construction](displacement.py) · [Exact interval table](displacement.bin) · [Cardinalities](displacement.json) · [Earlier extremum proof](../xsetseed_astra_w3_gpu/prove_bound.py)

Split the original seed into limbs of 30, 30 and 4 bits. Guess the two carries entering the upper limbs and enforce both at the far seam. At column \(i\), let \(l,m\) be adjacent-limb bits and \(l',m'\) the corresponding bits after adding \(G\). Their signed contribution to \(d\) is \(2^i[m'(1-2l')-m(1-2l)]\). The first four columns also contribute the middle/top terms at weights \(2^{30+i}\). Enumerating these columns fixes the four-bit raw label, the low four displacement bits, the signed low carry and the upper contribution. For the remaining 26 columns a state consists of two addition carries and the signed displacement carry in \(\{-2,-1,0,1\}\). Each input displacement bit advances a Boolean relation on these 16 states. Equal relations merge without counting the same word twice. The largest layer contains 45 distinct relations and the final one accounts for all \(2^{26}\) middle words.

For each visible left residue and each \(d\bmod1024\), the program computes exactly the inclusive intervals of \(\lfloor d/1024\rfloor\) by reversing those transitions. The 31,744 entries share 243 distinct lists with 1,350 stored intervals in total. The binary file is 74,788 bytes including its 12-byte header. Checking every member of the resulting sets against forward scans on 20 small instances used 94,080 seeds. An independent native bit-vector query agreed on 662 satisfiable and 630 unsatisfiable cases, including signed interval boundaries and planted seeds. Every satisfiable row carries an independently evaluated seed witness. [Compression](displacement_ranges.py) · [Brute-force and SMT checker](verify_displacement.py) · [Native queries and witnesses](displacement-sat.csv)

For independent uniform output words the two inverse raw words are independent and uniform because the mixer stages are permutations. The pair \((X,d)\) is also uniform modulo \(2^{64}\). Therefore the **exact** target mean of full pairs satisfying the physical predicate is \(2^{-v}\sum_x|D_{v,x}|\). The raw low bits determine the right label via \(Y\equiv X+d+G\pmod{2^v}\). Any full pair satisfying this predicate has a valid actual choice of the missing top digits, a displacement within radius \(W\), and the required bottom stride edge. It passes all the preceding center filters. Applying the four-bit version to each completed pair consequently gives the exact final equality count in the last row at **every** cut. This last stage needs the two fully specified outputs.

| Available left raw bits \(v\) | Sum of physical displacement counts | Exact mean satisfying full pairs |
|---:|---:|---:|
| 0 | 40,106,721,235 | 40,106,721,235 |
| 1 | 56,481,283,998 | 28,240,641,999 |
| 2 | 77,134,430,060 | 19,283,607,515 |
| 3 | 106,800,086,734 | 53,400,043,367/4 |
| 4 | 137,667,411,449 | 137,667,411,449/16 |

**Before completing either output**, a resident center supplies its signed residual modulo \(2^{64-k}\). There is at most one representative within \([-W,W]\) at all native cuts in this report. The new CPU index rejects that center unless the residual belongs to \(D_{v,x}\), using \(v=\max(10-k,0)\). It then enforces the joint top/middle/bottom subtraction borrows. At cuts 6–8 the center gaps make the resulting whole-fiber target mean computable without counting a pair twice. For each bottom-digit difference, sum the displacement interval start and end weights across all compatible left digits. Sweep these signed events through the same two modular triangle counts as the original mean. Direct enumeration of both remaining digits, all four anchor masks and the forward physical displacement sets checked the integer sweep at three reduced widths. [Integer sweep](delta_mean.py) · [Reduced-width checks](delta-mean-checks.jsonl)

| Cut | Exact mean complete pairs materialized by the new center search | \(\log_2\) mean | Reduction from the earlier stride-plus-borrow count |
|---:|---:|---:|---:|
| 6 | \(89945409504510906771083065080/2^{52}\) | 44.18304 | 72.8250% |
| 7 | \(128158515583376890929435535576/2^{50}\) | 46.69384 | 67.2844% |
| 8 | \(168678691401819137292860274798/2^{48}\) | 49.09019 | 62.8989% |

At cuts 9–14, \(4^k2^{-v}\sum_x|D_{v,x}|\) is a rigorous upper bound on complete pairs reaching the last filter. Its logarithms in cut order are 52.71705, 55.22312, 57.22312, 59.22312, 61.22312 and 63.22312. Each of the \(4^k\) xor displacements of the actual high digits defines a permutation on each independent shore. A union bound gives this count even with overlapping centers. The exact precompletion means for these six cuts remain open. [Cut 6](delta-mean-6.json) · [Cut 7](delta-mean-7.json) · [Cut 8](delta-mean-8.json)

## One-shot work, bytes and memory

Row elimination gives two \(k\)-dimensional subspaces that preserve the low word on opposite shores. If their intersection has dimension \(c\), each of \(D=2^{64-2k+c}\) tiles has two lists of length \(H=2^{k-c}\) and \(2^c\) shared completions per surviving pair. Thus every cut constructs exactly \(2DH=2^{65-k}\) unary records. With \(B\) neighbor bins the center implementation makes \(2^{64-k}B\) head probes. Its expected number of bucket entries is \(2^{64-c}P_{\rm grid}\). This explains why enumerating every dyadic grid survivor is expensive from cut 8 onward even if only \(2^{50.52}\) final verifications survive at cut 8.

The word implementation records up to 64 left words in a bitmap, builds each cyclic neighborhood by rolling XOR over disjoint singleton-bin bitmaps, and intersects the queried right masks with the bottom stride mask. It then verifies every surviving full completion. Direct scalar checks take over on short private lists when their deterministic count is smaller. The choice is made from the actual shared dimension before searching. The whole-domain counts below use the joint distribution of grid bins and bottom labels. With \(f=2^{\max(10-k,0)}\), the cleared word before multiplication by \(I\) is \(x+2^{10}y+2^{37}z\), where \(0\le x<f\) and \(y,z<2^{27-k}\). The last term gives uniform cycles. A rank table on \(Iy\bmod2^{27}\) counts the exact mass of each bin, and circular sums combine the three dimensions. [Word solver](word.cpp) · [Exact bin counter](grid.cpp) · [Every tested grid plan](work.csv)

| Cut | Bins per axis | Unary records | Mean final verifications | Named work, \(\log_2\) | Active bitmap scratch |
|---:|---:|---:|---:|---:|---:|
| 6 | 16 | \(2^{59}\) | \(6094804241953986496463941/2^{24}\) | 62.0108 | 768 B |
| 6 | 32 | \(2^{59}\) | \(2292081738134670516885457/2^{23}\) | 62.1919 | 1,280 B |
| 7 | 32 | \(2^{58}\) | \(226722013880935017566101/2^{17}\) | 62.0078 | 1,152 B |
| 8 | 32 | \(2^{57}\) | \(21665700914571868363607/2^{11}\) | 63.3923 | 832 B |

These rows have \(c=0\). Define the work accounting explicitly. Let \(S=\lceil H/64\rceil\), \(R=DS\), let \((B_j,r_j)\) be the active axis bin counts and radii, let \(e\) be the physical bottom relation size, and \(u=\mathbf1_{e<f^2}\). Set \(a_*=\#\{\text{active axes}\}+u\). For a bitmap pass the terms are

\[
 Q=RHa_*,\quad V=DHa_*,\quad P=R\sum B_j,\quad
 A=R\sum(2r_j+1),\quad C=Rfu,\quad E=Reu .
\]
The named work is the unary count plus the final verification count plus the smaller of \(Q+V+3P+A+2C+E\) and \(DH^2a_*\). These count right bitmap lookups, singleton bucket updates, cyclic bin processing, initial neighbor visits, raw array initialization, row ORs or individual scalar predicates. Logical reads of the mutable bitmap tables are \(8(V+A+2P+E+Q)\) bytes and writes are \(8(V+2P+2C)\) bytes. The direct path reads \(4DH^2u\) logical bytes from the immutable bottom row-mask table. Instruction counts, CPU cache misses and DRAM bytes require a different measurement. The model omits loop control, scalar address arithmetic, section input loads and output writes. Streaming actual results takes one record per solution. [Every \(k,c\) and exact numerator](shared-work.csv) · [Stage accounting](shared_work.py)

At cut 7 with 32 bins, the following target-mean work entries all have denominator 131072. The maximum occurs at \(c=3\). For \(c=0\) the implementation performs \(2^{60}\) word lookups, logically reads 18,933,132,833,465,565,184 bitmap bytes and writes 8,358,680,908,399,640,576 bitmap bytes. These tables are reused in cache. Each of the eight shared dimensions has an independent native slice comparison with the predicted deterministic counter values. [Overlap audit](overlap-slices.csv)

| Shared bits | Path | Exact work numerator | \(\log_2\) work |
|---:|---|---:|---:|
| 0 | Bitmap | 607757959467479515746197 | 62.00784 |
| 1 | Bitmap | 532200095741565192327061 | 61.81631 |
| 2 | Bitmap | 648783518287409558540181 | 62.10208 |
| 3 | Bitmap | 881950363379098290966421 | 62.54504 |
| 4 | Scalar | 868963855551206766628757 | 62.52364 |
| 5 | Scalar | 566732400647549472952213 | 61.90701 |
| 6 | Scalar | 415616673195720826113941 | 61.45960 |
| 7 | Scalar | 340058809469806502694805 | 61.17013 |

An early-exit scalar implementation improves the uniform bound at cut 7. For the three 32-bin axes and the stride predicate, integrate each subset of the four predicates under the exact joint grid mass. Testing axis 1, axis 2, the stride, then axis 3 minimizes the mean number of scalar predicates among all 24 orders. If \(S_j\) is the subset preceding stage \(j\), its mean scalar cost is \(2^{64-c}\sum_{j=1}^4\Pr(S_j)\). Use the existing bitmap path for \(c\le2\) and the ordered scalar path otherwise. The exact total-work logarithms for \(c=0,\ldots,7\) are 62.00784, 61.81631, 62.10208, **62.42980**, 61.83563, 61.41131, 61.14082 and 60.98382. Its worst target mean is \(3180631208033388210477/512\) under the same accounting. On the scalar path the expected number of logical four-byte stride table reads is \(2^{64-c}\Pr(\mathrm{axis\ 1,axis\ 2})\). The exact traffic per shared dimension and gate order are recorded with the work. [Subset integrals](early-grids.csv) · [All counts](early-work.csv) · [Eight controlled shared dimensions](early-overlaps.csv)

### Two byte-shuffle tables at cut 6

The 16-bin plan assigns each word three four-bit axis coordinates and four physical raw bits. Pair the first two axes into one eight-bit label. Pair the third axis and the raw bits into a second eight-bit label. Each table has 256 right labels with a 32-byte left-membership row. The first row enforces both cyclic radii. The second enforces the remaining radius and the physical stride. Their conjunction is exactly the original grid predicate. For a strip of up to 64 left records, store the row-byte index and the one-hot bit for each label. Two AVX-512 byte permutes and two byte-mask tests return the complete 64-lane result. Zero membership bits suppress padding. The singleton path reads one byte from each table. [Implementation](shuffle.hpp) · [Exact work and bytes by shared dimension](shuffle-work.csv)

Write \(D=2^{52+c}\), \(H=2^{6-c}\), and \(C=6094804241953986496463941/2^{24}\) for the exact mean number of completed full-word verifications. For \(c=0,\ldots,5\), the target requires exactly \(2DH=2^{59}\) unary records, \(4D\) left-vector loads and \(DH=2^{58}\) vector batches. Each batch uses two 32-byte broadcast loads, two permutations, two mask tests and one mask extraction. Set-bit enumeration uses two more operations per surviving private pair, with exact mean \(C/2^c\) such pairs. The resulting named work is \(2DH+4D+7DH+C+2C/2^c\). At \(c=6\) the singleton path uses two one-byte table lookups, two bit tests and a Boolean AND per private pair, giving \(2DH+5D+C\). These units charge the full candidate check once and count a 512-bit instruction once. Address calculation, loop control, matrix elimination, one-time setup and streaming the answers are outside both work models.

| Shared bits | Exact named work in \(\log_2\) units | Logical lookup-table bytes read | Left-strip bytes read |
|---:|---:|---:|---:|
| 0 | 61.68298 | \(2^{64}\) | \(2^{60}\) |
| 1 | 61.54173 | \(2^{64}\) | \(2^{61}\) |
| 2 | 61.47775 | \(2^{64}\) | \(2^{62}\) |
| 3 | 61.46930 | \(2^{64}\) | \(2^{63}\) |
| 4 | 61.51323 | \(2^{64}\) | \(2^{64}\) |
| 5 | 61.62517 | \(2^{64}\) | \(2^{65}\) |
| 6 | 61.04621 | \(2^{59}\) | \(2^{60}\) |

All dimensions write \(2^{60}\) logical left-strip bytes after its one-time 256-byte initialization. The 16,384 immutable lookup bytes are reused throughout the scan. The byte totals describe the source-level accesses. Cache traffic, register spills and DRAM traffic depend on the compiled executable and hardware. Four native matrix sections and all seven shared dimensions matched the opposite-branch sorted-list oracle and the original word index, including the number of grid survivors in each case. The separate 20-case matrix-file suite includes a two-solution section and public signed world seeds. [Counts and native CPU times](shuffle-slices.csv) · [Matrix-file audit](public-shuffle.csv) · [Work checker](shuffle_work.py)

Nine interleaved CPU comparisons on the same regular planted \(2^{18}\)-point section gave medians of 146,263 ns for the byte-shuffle solver and 121,102 ns for the 64-bit word index. Both checked the same 5,267 completed pairs. On the fully shared section the corresponding medians were 78,221 ns and 81,412 ns. The operation exponents and elapsed times measure different costs. [All paired CPU runs](shuffle-bench.csv)

### Complete targets with a low-rank half

Let \(r_L,r_H\) be the binary ranks of the two halves and \(r=\min(r_L,r_H)\). Projection of the full target fiber onto its left word has dimension \(r_H\). Indeed, quotienting the equations by the image of \(M_H\) gives \(64-r_H\) independent constraints on the left word. Projection onto the right word similarly has dimension \(r_L\). The native rank solver eliminates the supplied matrix, enumerates the smaller projection in Gray order and recovers a unique seed from each projected word. It computes the opposite word forward and checks its original syndrome. Thus a rank-48 half gives exactly \(2^{48}\) probes for **every** target, and a rank-40 half gives exactly \(2^{40}\). Dense coefficients are compatible with either rank. When both halves have rank 64 this enumeration takes \(2^{64}\) probes. [Original rank argument](../xsetseed_astra_math/REPORT.md) · [Native full-target implementation](projection.hpp)

Every probe uses one inverse mixer, one forward mixer, one stride addition or subtraction, eight eight-byte syndrome-table loads, seven syndrome XORs and one equality. Each of the \(2^r-1\) Gray transitions takes a trailing-zero count and two XORs. The table has 16,384 bytes and the logical table reads total \(64\cdot2^r\) bytes. Counting each listed operation once gives \(22\cdot2^r-3\) after setup. A separate oracle constructed the entire projected set directly from its prescribed basis. All 48 complete native runs matched, across ranks 0, 1, 4, 8, 12 and 16, both projection directions and both seed conventions. They covered 559,256 projected words, with zero to five solutions per run. [Full-target oracle](projection_cases.py) · [Exact case counts](projection-cases.csv)

### Real affine slices

Each row is the first planted dense regular section for its cut. The remaining rows in the CSV cover doubly singular projections, shared projections and empty targets. Cuts 9–14 use restricted private lists so their measurements remain tractable. The widths in the second column are the actual enumerated domains. Every row matched the sorted independent scan that inverts the right output and evaluates both branches forward. [All center counters and native timings](slices.csv)

| Cut | Affine points | Posts | Head probes | Bin entries | Coherent | Wrapped | With stride | Final checks | Static index bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 | 262,144 | 8,192 | 110,592 | 27,933 | 1,909 | 211 | 82 | 1 | 601,448 |
| 7 | 262,144 | 4,096 | 36,864 | 147,191 | 15,064 | 1,819 | 1,109 | 13 | 1,403,264 |
| 8 | 262,144 | 2,048 | 4,096 | 262,144 | 114,706 | 30,451 | 22,769 | 24 | 4,583,832 |
| 9 | 32,768 | 512 | 256 | 32,768 | 30,960 | 23,306 | 23,306 | 14 | 17,203,604 |
| 10 | 32,768 | 512 | 256 | 32,768 | 32,768 | 32,270 | 32,270 | 59 | 67,436,900 |
| 11 | 512 | 64 | 32 | 512 | 512 | 512 | 512 | 3 | 134,447,436 |
| 12 | 512 | 64 | 32 | 512 | 512 | 512 | 512 | 9 | 268,599,644 |
| 13 | 512 | 64 | 32 | 512 | 512 | 512 | 512 | 29 | 536,904,028 |
| 14 | 512 | 64 | 32 | 512 | 512 | 512 | 512 | 73 | 1,073,512,796 |

At cut 7 the planted section used 2,218 offset loads, 3,426 center-key loads, 584 resident-center visits and 1,173 borrow-table transitions to send 13 complete candidates to verification. The instrumented index read 18,858,365 logical bytes and wrote 67,584. The CSV charges 4-byte bin heads and links, 24-byte unary records, two 16-byte envelopes plus an axis index and multiplier per axis call, 4-byte raw and offset rows, 8-byte center keys and coordinates, and one byte per borrow transition. Static index bytes use the logical sizes of the center array, envelope array, prefix offsets, multiplier arrays, geometry and carry tables. Matrix elimination, allocator capacity, process image and streamed output lie outside those figures.

### Resource tiers and actual GPU timing

| Available memory | Single-target implementation and cost |
|---|---|
| 16 GB GPU | The measured P6635 regular-geometry implementation fits. Its explicit device heap allocations are 40,960 bytes for the axis tables, 65,536 bytes for the delta table and 2,064 bytes for output. Compiled device symbols and the CUDA context require additional resident memory. |
| 32 GB GPU | The same dispatch and counts apply. The full cut-6 CUDA center experiment uses another 1,156,136 bytes of device symbols and the same tile dispatch. |
| 128 GB or 512 GB host | The AVX-512 VBMI/BW/DQ solver fits with 16,384 lookup bytes and 256 bytes of left-strip storage, plus section vectors. On other CPUs the cut-7, 32-bin word plan with \(c=0\) has 7,088 bytes of listed table, tag and section-vector elements. The cut-14 center index uses 1,073,512,796 static bytes plus the active tile. |
| 16 TB NVMe or cluster | The same streaming single-target searches fit in RAM. Splitting disjoint affine coordinate ranges across workers preserves completeness and total logical work. The implementation needs no temporary on-disk join runs. |
| Unconstrained RAM, fixed \(M\), many targets | A separate sorted index of \((t,\mathrm{seed})\) uses \(16\cdot 2^{64}=2^{68}\) bytes, or 256 EiB, before sorting workspace. Building it costs \(2^{64}\) forward syndrome evaluations plus sorting. A subsequent target query takes at most 130 binary-search comparisons plus output. |

For the word solver the full section holds \(2H\) 16-byte pairs, \(2^c\) shared pairs and \(64-2k+c\) outer pairs. Two tag arrays use \(8H\) bytes. These are working-data sizes for the specified entry point. More storage by itself gives no established single-target work reduction in these tiers.

P6635 is already a filtered inverse-graph join. The published forward baseline was `xsetseed_glory` at 464.95 billion seeds/s, corresponding to 459.20 days from the quoted rounded rate. The published profiled P6635 result was 8.2854 trillion affine points/s, or 25.77 days. The new paired measurements used CUDA events on a physical RTX 5080 and alternated run order over eight \(2^{38}\)-point sections per kernel. At the measured median the full-domain extrapolations are 26.55 days for P6635 and 33.24 for the fused stride kernel. These are regular-geometry extrapolations. The production driver falls back to its generic kernel when the high subspaces overlap. [Published profiling](../../gpu/REPORT.md) · [Paired raw measurements](gpu.jsonl) · [Build](cuda_build.py)

| Planted \(2^{25}\)-point native section | P6635 instrumented leaves | Fused stride leaves | Solutions from each |
|---:|---:|---:|---:|
| 2304, deficiency 0 | 128,321 | 59,444 | 1 |
| 2305, deficiency 2 | 128,157 | 58,768 | 1 |
| 2306, deficiency 4 | 127,578 | 58,672 | 1 |

The fused variant retained about 46% of the verifications on these sections. Measured throughput fell from 8.042912025 to 6.422397395 trillion logical points/s. The new uninstrumented specialization had eight bytes of spill stores and loads in its compiled report. The baseline reported zero spill stores and loads. These timings apply to the compiled kernels on the tested RTX 5080.

The CUDA center implementation uses a 19-bit bucket on the signed lower-center target. Adding \(2W\) to the bucket width \(2^{39}\) gives less than the minimum cut-6 center gap. Every occupied bucket therefore needs one 16-bit encoded center. Construction verifies each assignment and the query checks the exact residual. The GPU then tests the same physical displacement table, the six three-digit borrow steps, the full-pair displacement, and finally the inverse-seed equality. The host file entry point is `tmp/native_gpu --scan-center matrix.txt first bits` for folded matrix masks. Its generic fallback handles overlapping high subspaces. The CPU `minecraft-delta` entry point also handles the public signed-seed convention. [CUDA kernel](gpu_center.cuh) · [Integration](cuda_build.py)

| \(2^{25}\)-point native GPU section | After stride | After physical center and borrow | After full-pair displacement | Sorted solutions |
|---:|---:|---:|---:|---:|
| 2304, deficiency 0 | 59,444 | 27 | 1 | 1 |
| 2305, deficiency 2 | 58,768 | 18 | 1 | 1 |
| 2306, deficiency 4 | 58,672 | 18 | 1 | 1 |

Nine interleaved \(2^{38}\)-point native sections per kernel on the RTX 5080 gave medians of **8.049868630 trillion points/s** for P6635, **6.570825170** with the four-bit stride filter, and **5.614930980** with stride, physical centers and borrow filtering. The corresponding full-fiber extrapolations are 26.52, 32.49 and 38.02 days on regular geometry. Against the published forward rate of 464.95 billion seeds/s, the first and third times correspond to \(2^{59.88618}\) and \(2^{60.40588}\) ordinary forward evaluations. This conversion compares separate benchmark sessions and measures elapsed-time equivalence on the tested geometry. For the cut-7 planted CPU section the new filter checked 584 center residuals and 8 complete output pairs, reached one final equality, and logically read 12,468 bytes from the displacement table in addition to the original index traffic. The CPU table lists all operation and byte counters across 36 cases. [Paired GPU measurements](gpu-center.jsonl) · [CPU materializations, equality counts and bytes](delta-slices.csv)

## Periodic stride dictionaries

At growing width define the one-site carry relation by the two raw addition tracks. For a block of \(r=2,3\) observed sites, augment the four carries with the last \(r-1\) symbols on each shore and the periodic phase. A nonnegative rational flow on this finite graph is conserved at each state and has total mass one per phase. Sampling its outgoing arcs conditional on the state constructs a genuine physical path across every seam. For each block and phase its observed law has uniform endpoint marginals. The independent-label factors may use arbitrary nonnegative \(f_z(x),g_z(y)\) of unit \(L^{8/5}\) norm on the local binary words.

In the normalized Walsh basis, restrict the joint law to the centered functions and call its matrix \(U\). The certificates give a diagonal \(H\) for which \(|\langle f,Ug\rangle|\le \sqrt{\langle f,Hf\rangle\langle g,Hg\rangle}\). They use either row and column absolute-sum dominance by \(H\), or positive rational LDL pivots for \(H\pm U\) when \(U\) is symmetric. Extend \(H\) by eigenvalue one on constants. Each comparison matrix is a convex mixture of binary noise with correlation \(3/5\) in an invertible binary basis, and the scalar \(q\)-ary noise \(\lambda I+(1-\lambda)\Pi\). Here \((q,\lambda)=(4,71/125),(8,257/500)\). Each has \(\langle f,Hf\rangle\le\|f\|_{8/5}^2\).

For the scalar check maximize \(\lambda E f^2+(1-\lambda)(Ef)^2\) at fixed \(E f^{8/5}\) on \(f\ge0\). An extremizer has no zero coordinate since the numerator has strictly positive directional derivative there. Its Lagrange equation has the form \(a z^{3/5}-b z=c\), with at most two positive roots. Scale the levels to \(1,(1+t)^5\), choose their multiplicities, and raise to the fourth power. The integer polynomial difference has nonnegative coefficients in every case. Binary noise follows from the two-point hypercontractive inequality and tensorization. Thus the expectation under the physical block law of each normalized label affinity is at most one. Jensen's inequality bounds the expectation of its logarithm by zero. Summing those bounds over any finite collection of overlapping contiguous factors gives an actual edge where their product affinity is at most one. Projection gives the same conclusion for one-site factors. [Six rational flows and exact verifier](flow.py) · [Positive-pivot discovery](psd_flow.py)

| Periodic family | Positive arcs in two-site flow | Positive arcs in three-site flow | Exact unrestricted one-block results |
|---|---:|---:|---|
| `001/010` | 52 | 159 | All 3 phases through width 12, inherited |
| `0001/0010` | 69 | 212 | All 4 phases through width 12 |
| Alternating / nonconstant period 3 | 102 | 756 | All 72 origins through width 11, 24 through width 12 |

Phase shifts and raw-lane complements furnish the labeled copies. The all-length obstruction permits arbitrary nonlinear recoding inside each local factor. Dependence on exterior history or labels correlated between factors changes the proof. For explicitly correlated labels we also tested 12,480 Markov chains at widths 10–14 using 2- or 3-bit score groups, four radial weight vectors, four persistence probabilities, two transitions and three recodings. Each negative case includes raw words and incoming carries for an edge with normalized affinity at most one. A fourth-power integer comparison checks the failure. More general Markov covers remain open. [Chain definitions](markov.py) · [Every raw witness](markov.csv)

For the unrestricted finite results, each physical symmetric integer kernel has row sum \(d=65536\). For all endpoint subset sizes \(i,j\), the verifier combines row profiles, a certified spectral cap and centered two-step quadratic estimates to bound \(h=U(A,B)\). Every size pair passes \(h^8(2^L)^2\le d^8(ij)^5\). Consequently the physical law gives each rectangle of endpoint densities \(p,q\) mass at most \((pq)^{5/8}\). Summing over arbitrary fractional covers and applying Hölder with weights \(3/8,3/8,1/4\) gives \((\alpha_L\alpha_R)^{3/2}\beta\ge1\), and the full rectangle attains equality. At widths 10 and 11 the canonical phases `01/001`, `01/100` and `10/010` each certify 24 mixed origins. The nineteen new kernels pass 60,314,112 unordered size-pair checks. The two remaining mixed classes at width 12 account for 48 open origins. [Origin census](periodic-origins.csv) · [Exact kernel results](finite-duals.csv) · [Integer checker](verify_dual.py)

The stronger two-step bound redistributes integer mass between orientations. Set \(Q=UU^\top\) and choose any integer skew-symmetric matrix \(T\). For every vertex set \(S\), \(\sum_{i,j\in S}(Q_{ij}+T_{ij})=\sum_{i,j\in S}Q_{ij}\) exactly. For each candidate cardinality \(k\), add each row's diagonal to its \(k-1\) largest other entries after redistribution. The sum of the \(k\) largest resulting row bounds upper-bounds the two-step mass of every \(k\)-set. Centering this value and applying Cauchy–Schwarz gives the stated rectangle bound. Each oriented certificate stores an integer vertex potential, the upper triangle of a signed 16-bit skew correction and its positive integer scale. The verifier reconstructs both orientations. It also checked the bound against exhaustive subsets on 72 small integer matrices. [Integer construction](skew_profile.py) · [Certificate search](heal_skew.py)

## Joint-constant width and iid prices

The known width-9 literal certificate has objective \(1351619/1440000<1\). A fresh search at widths 7 and 8 added Gray-coordinate pullbacks of that certificate and bisections by physical graph distance. The two pools contained 7,945 and 14,844 columns, respectively. The auxiliary typed linear objectives returned one in both finite dictionaries. A second search used alternating exact one-shore best responses to LP duals, with unrestricted binary endpoint membership, symmetrized over the four detected Gray-cube automorphisms. The two unrestricted single-block optima remain open. The positive seven-site repeated-block price below concerns a different objective. [Literal search](pullback.py) · [Unrestricted rectangle proposals](price_literals.py) · [Earlier width-9 certificate](../xsetseed_astra_w22_periodic_scores/REPORT.md)

A separate exact width-8 test allows each of the 256 left and 256 right vertices to choose its own inserted bit in a pullback of the **fixed** width-9 certificate. For each of nine positions in ordinary or Gray coordinates, a low edge forbids precisely the bit choices whose lifted coverage is below 30. The resulting two-literal clauses determine every feasible pair of vertex maps. Contracting implication-graph components leaves at most two Boolean choices in each satisfiable instance. All 28 feasible maps were enumerated. The smallest squared literal objective was \(235464452212201/167961600000000>1\). This excludes every such per-vertex one-digit pullback at the original rectangle weights. Reweighting, different coordinate maps and different covers remain possible. [Implication graphs and integer objective](lift_literal.py) · [All 18 families](literal-lifts.csv)

Four additional fits varied every left and right membership continuously in \([0,1]\). Independent uniform thresholds on the two shores convert each such pair into a distribution of literal rectangles with exactly its product coverage and area. After 3,200 updates per fit, the best observed objectives were 1.22127 at width 7 and 1.07353 at width 8. These are numerical results for the initialized models. The integer verifier in the fitter sums every physical edge if a strict candidate appears. [Continuous search](soft_literals.py) · [All four fits](soft-literal-search.csv)

The new seven-bit score dictionary has 128 labels. Its two integer tables encode scores \(2^{5U/32768},2^{5V/32768}\) with each column's \(8/5\) moment at most one. For each of 1,666 physical edges an integer label law of denominator 65,536 supplies expected logs \(l,r\) and an upper bound \(H\) on relative entropy against the uniform labels. The uniform local price is at least \(\min(2\min(l,r)-H,\,2\min(l,r)/5)\). All moment, entropy and price rounding directions were verified. The certified price is \(131709897047/4398046511104\) bits and the cut charge is at most \(678742185/1073741824\). This gives 29,947 microbits after rounding down. [Integer score](score7.npz) · [Checker](new_score.py) · [Physical reporter comparisons](score-cases.csv)

A second pass assigns integer endpoint potentials \(u_x,v_y\) with \(u_x+v_y\) bounded above by the certified physical edge price, measured in units of \(1/4096\) bit. Repeated windows can then separate rare endpoint types. At a positive integer tilt \(h\) a certified price is
\[
 -\frac{\log_2\big(\mathbb E_x 2^{-hu_x/4096}\,\mathbb E_y2^{-hv_y/4096}\big)}{4+h}.
\]
The certificate checks the edge inequalities and bounds the exponential moments and logarithm outward. At width seven the resulting price is \(14009167993817891/405815459930746840\) bits, or 34,521 microbits rounded down. Of 373 directly priced representatives, 368 improve the frozen catalogue. A second pass from the saved integers reproduces every gain, cut and edge count. [Price and witness generation](bulk_price.py) · [Endpoint potential witnesses](potentials/) · [Width-seven integer result](verified-7.csv) · [Typed-pass proof](../xsetseed_astra_w22_periodic_scores/REPORT.md)

| Width | Direct tables tested | Improved representatives | Ordered words improved |
|---:|---:|---:|---:|
| 7 | 1 | 1 | 32 |
| 8 | 6 | 5 | 192 |
| 9 | 28 | 27 | 1,312 |
| 10 | 123 | 122 | 6,688 |
| 11 | 130 | 129 | 7,136 |
| 12 | 85 | 84 | 4,384 |
| Total | 373 | 368 | 19,744 |

For the achieved rate, use independent slabs of 8,192 consecutive joint stride sites within the initial \((49687/20000)T\) sites. The two raw intervals supplying this prefix are disjoint, hence all joint digits are iid and uniform. The automaton keeps at most 180,000 states and rounds prices down to five microbits. On reaching capacity it drops unfinished alternatives. The remaining interval schedule is feasible. At each positive replacement it charges the entire incoming cut price, an upper bound on the cut eventually selected. The file reporter maximizes the integer price within the same span and cut budget, retaining only nondominated cost/gain pairs if the unconstrained optimum overspends. It matched exhaustive feasible subset selection on 320 small budgeted interval problems. [Budgeted selector](iid_plan.py)

An independent Bellman sum rounds gain down and charge up with scale \(2^{24}\). The unused visible margin after charge is \(4032218342479253/343597383680000000000\) per \(T\). Concentration of the independent bounded slabs establishes the rate for a uniform growing stride. The resulting uniform-target time exponent is at most \((56.5-0.000214354519452\ldots)T+o(T)\). [Renewal computation](bulk_iid.py) · [Directed integer sums](bulk-renewal.csv) · [Exact result](bulk-iid.json)

| Quantity per \(T\) | Exact rational | Decimal |
|---|---:|---:|
| Achieved saving, repriced catalogue | \(589213216509747313/2748779069440000000000\) | 0.000214354519452 |
| Upper cut charge at that saving | \(5373266836249520747/343597383680000000000\) | 0.0156382647001 |
| Enlarged catalogue, upper bound for every disjoint schedule | \(1666446589/6710886400000\) | 0.000248319892436 |
| Wave 22 achieved saving | \(313928952331087/1717986918400000000\) | 0.000182730700082 |
| Wave 22 frozen-catalogue upper bound | \(60657408886768963706973/230584300921369395200000000\) | 0.000263059578… |

For the new ceiling round the frozen integer prices **up** to multiples of 100 microbits and grant all \(2.5T\) raw sites. Within a segment, weighted interval scheduling records its best reward and, for each viable unfinished prefix, the gap \(g\) between the current optimum and the best reward before that prefix. At the state cap, end the segment and clear every unfinished prefix. An interval in an unrestricted optimal schedule that crosses this boundary is charged to its first crossing. It foregoes at least its starting gap in the segment it leaves. Conditional on the observed digits, a strict descendant with terminal price \(P\) at depth \(d\) can add at most \((P-g)_+\) on an event of conditional probability \(4^{-d}\). At most one selected interval can cross each boundary. Summing these terms over viable nodes and their descendants upper-bounds the expected missing reward, including intervals that span several resets. Merging identical suffix subtries keeps the smallest gap. The reset event depends only on past and current digits.

The upper automaton adds this conditional charge with upward integer rounding. With 180,000 states the maximum one-step Bellman increment at iteration 256 is bounded by \(1666446589/2^{24}\) microbits per site. Monotonicity and additive homogeneity of the update extend that bound to the asymptotic rate. Changing one digit changes the optimum of a disjoint schedule by at most one maximum price. Bounded differences give the same limiting upper bound with high probability. An independent exhaustive solver enumerated all \(4^7\) strings for each of two overlapping catalogues, testing two price ticks and state caps 1, 2, 4 and 1,024. The uncapped values matched exactly. All forced-reset bounds dominated the exact means. This ceiling applies to the frozen integer prices and disjoint intervals. A new price family or a genuinely coupled overlap may improve on it. [Upper recurrence](renewal_upper.py) · [Integer result](upper-100.json) · [Independent check](check_renewal.py) · [All 16 checks](upper-checks.csv)

The ceiling also survives transferring a frozen price by arbitrary same-width permutations of the two endpoint alphabets that carry the entire physical graph onto another. We exhausted all **89,494,768** canonical stride classes across widths 7–16, including the 679 priced classes. An isomorphism preserves the number of edges and the multiset of left vertex degrees. Edge count left 172 classes in groups with different prices. The degree multisets distinguished every remaining differently priced pair. To compute edge counts, split the stride at its middle and take the dot product of the exact carry-subset prefix counts and suffix completion counts. Every positive partial sum is at most \(4^{16}\), so these integer products are also exact in binary64. Fixing each left word in turn gives its degree using the same transition automaton. Direct enumeration agreed on every edge count and degree in 372 small graphs. [Complete class census](catalogue-isomorphisms.csv) · [Transfer proof checker](iso_catalogue.py)

A price can also transfer when the new graph embeds as a proper subgraph. For widths 7–10 we exhausted inclusions using arbitrary independent XOR translations and either top-bit shear on each shore. For a fixed difference \(d=x\oplus y\), a pair of shifts sends the left fiber to the donor's \(d\oplus b\) fiber by a common translation, where \(b\) is the XOR of the two shifts. The program intersects the surviving translations over every fiber and tests all four shear choices. This family gave zero strict price transfers. The degree sieve left 1,859 donor–recipient pairs and 7,436 shear choices. The translation search matched brute-force transformation enumeration on 120 independent small instances. Other embeddings and genuinely new dictionaries remain open. [Search counts](subgraph-audit.csv) · [Exact inclusion test](subgraph_transfer.py)

We tested two explicit wider constructions that share up to four sites between 7-bit endpoint dictionaries. One normalizes the second factor conditional on each shared symbol, allowing different left and right score tables. The other uses 16,384 joint labels and normalizes each label pair over the full word. The joint \(8/5\) moments are computed by multiplying the two conditional moment arrays over the shared symbol, rounded upward using integers. A product of the two edge label laws gives exact expectations of the resulting label-pair log corrections. The full-word checker enumerates each distinct physical edge with the carry automaton. For tested widths 10–13 these proposals gave nonpositive prices. At width 14 the disjoint factors on the nonconstant word \((0,64)\) gave \(17484848422928384/288230376151711744\) bits across 1,772,546 physical edges. Thus carry compatibility can improve the joint price over twice the separately guaranteed minimum even with disjoint score inputs. These width-14 standalone prices were measured separately from the frozen catalogue used in both renewal bounds. A certificate reaching \(0.000263060T\) or \(0.0005T\) remains open. [Conditional scores](seam_scores.py) · [Joint label normalization](coupled_prices.py) · [Exact wider prices](coupled-prices.csv)

## Reproduction and remaining gap

Run in this directory with the prior waves in their original sibling locations. The CPU code uses C++20. The byte-shuffle commands require AVX-512 VBMI, BW and DQ. The Python verification uses NumPy and SciPy. The optional continuous-membership search also uses PyTorch. The installed SciPy interpreter and local scratch path are shown below. Each command writes only under this wave. GPU reproduction needs the checked-in GPU headers, their carry table, CUDA and an RTX 5080-compatible `sm_120` build.

~~~sh
py=/home/Matthew/claude-code/lol-match-predictor/.venv/bin/python
export OPENBLAS_NUM_THREADS=1
mkdir -p tmp
export TMPDIR="$PWD/tmp"
export XDG_CACHE_HOME="$PWD/tmp/cache" CUDA_CACHE_DISABLE=1
"$py" -B structural.py
"$py" -B displacement_ranges.py
python -B -m pip install --no-cache-dir --no-compile --target "$PWD/tmp/z3" z3-solver==4.15.4.0
"$py" -B verify_displacement.py
g++ -std=c++20 -O3 -march=native grid.cpp -o grid
g++ -std=c++20 -O3 -march=native native.cpp -o native
g++ -std=c++20 -O3 -march=native word.cpp -o word
g++ -std=c++20 -O3 -march=native wrapped.cpp -o wrapped
"$py" -B word_plan.py
"$py" -B shared_work.py
"$py" -B early_work.py
"$py" -B shuffle_work.py
"$py" -B shuffle_work.py --bench
"$py" -B run_native.py
"$py" -B check_word.py
"$py" -B public_cases.py
"$py" -B public_cases.py --early
"$py" -B public_cases.py --shuffle
"$py" -B projection_cases.py --smoke
"$py" -B projection_cases.py
"$py" -B run_native.py --delta
./word early-overlaps 7 32
"$py" -B delta_mean.py --check
"$py" -B delta_mean.py 6 7 8 --workers 7
"$py" -B wrap_run.py --sample
"$py" -B wrap_run.py
for k in 6 7 8; do "$py" -B ideal_count.py "$k" --workers 4; done
"$py" -B flow.py
"$py" -B skew_profile.py
"$py" -B verify_dual.py > finite-duals.csv
"$py" -B periodic_origins.py
"$py" -B markov.py
"$py" -B lift_literal.py
"$py" -B pullback.py 7 > literal7.csv
"$py" -B pullback.py 8 > literal8.csv
"$py" -B price_literals.py 7 --prices 1.45,.8,.5 --steps 28
"$py" -B price_literals.py 8 --prices 1.45,1.15,.8,.55 --steps 36
"$py" -B new_score.py > score7.json
"$py" -B priced.py > iid.json
"$py" -B score_cases.py
"$py" -B bulk_price.py 7 8 9 10 11 12 --workers 3
"$py" -B bulk_price.py 7 8 9 10 11 12 --workers 3 --verify
"$py" -B bulk_iid.py --slab 8192 --states 180000
"$py" -B iso_catalogue.py --smoke
"$py" -B iso_catalogue.py
"$py" -B subgraph_transfer.py --check
"$py" -B subgraph_transfer.py
"$py" -B renewal_upper.py --states 180000 --tick 100 --slab 256
"$py" -B check_renewal.py > upper-checks.csv
"$py" -B iid_plan.py
"$py" -B typed_report.py --all --workers 2
"$py" -B seam_scores.py
"$py" -B coupled_prices.py
"$py" -B cuda_build.py
"$py" -B gpu_runs.py
"$py" -B gpu_center_runs.py
"$py" -B gpu_file_cases.py
~~~

To regenerate the last two mixed width-10 kernels from their physical graphs, run the following before the integer checker.

~~~sh
for phase in '01 100' '10 010'; do
  read -r first second <<< "$phase"
  LAW_STEPS=72 "$py" -B flatten.py "$first" "$second" 10
  "$py" -B heal.py "$first" "$second" 10 240
done
~~~

The supplied integer kernels reproduce all 19 proofs directly. The following commands also rebuild the width-12 candidates from the raw graphs. The width-11 mixed searches used the oriented profile at 390 iterations. The four continuous literal fits are optional discovery runs.

~~~sh
for pair in '0001 0010' '0010 0100' '0100 1000' '1000 0001'; do
  read -r s t <<< "$pair"
  LAW_SPECTRAL_ONLY=1 LAW_STEPS=72 "$py" -B flatten.py "$s" "$t" 12
  "$py" -B heal_skew.py "$s" "$t" 12 --steps 450 --rounds 2
done
LAW_SPECTRAL_ONLY=1 LAW_STEPS=64 "$py" -B flatten.py 01 001 12
"$py" -B heal_skew.py 01 001 12 --steps 500 --rounds 3
for args in '8 1.45 23704' '8 .55 23705' '7 .9 23701' '7 1.45 23702'; do
  read -r width price seed <<< "$args"
  "$py" -B soft_literals.py "$width" --price "$price" --seed "$seed" --steps 3200 --extras 96
done
~~~

For a supplied matrix, place exactly 64 hexadecimal rows `left_mask right_mask rhs` in a file, with `rhs` zero or one. An aligned start and width select affine coordinates. Start 0 and width 64 enumerate the entire target fiber. Both programs stream every seed, including a negative signed result in `minecraft` mode. The width-13 public file tests include a constructed two-solution section and its adjacent empty section. [Independent file oracle](public_cases.py) · [Output counts](public-cases.csv)

~~~sh
./word early-minecraft 7 32 matrix.txt 0 64
./word shuffle-minecraft 6 16 matrix.txt 0 64
./native minecraft-delta 6 16 matrix.txt 0 64
./word rank-minecraft matrix.txt
~~~

Verification covered 36 center-index cases, 60 word-index cases, 8 controlled-overlap cases, and 20 supplied matrix/mode/range cases through **both** CPU executables. All sorted lists matched. The new score reporter matched its native and small-width oracles on 32 cases, plus two supplied whole-domain matrices with multiple solutions under both finite and formal score passes. The typed reporter separately matched all 368 repriced dictionaries and six formal native passes, covering 48,529,408 oracle points. [Typed reporter](typed_report.py) · [All 374 comparisons](typed-cases.csv)

The displacement center implementation passed 36 further center cases. The ordered scalar implementation passed four ordinary sections and all eight deliberately chosen shared dimensions. Both cut-6 and cut-7 public file suites returned the independently computed sorted lists, including the two-solution and negative-seed cases. [Cut-7 public file cases](public-early.csv)

The GPU checks compared nine complete \(2^{25}\)-point result lists with their CPU oracles. Twelve additional GPU matrix-file sections exercised regular and fallback geometry, empty results and a two-solution section. [GPU matrix-file cases](gpu-file-cases.csv) The runtime extrapolations use measured native sections. [Word-index slices](word-slices.csv) · [Controlled overlaps](overlap-slices.csv) · [GPU measurements](gpu.jsonl)

The unresolved single-target cost is reporting the compatible high-digit sets *before* paying for a large number of anchor pairs. At cut 6 the center method already spends \(2^{59}\) unary constructions alone. Increasing the cut eventually saturates all tested wrapped axes and enlarges the center table. Achieving \(2^{56}\), \(2^{54}\) or \(2^{52}\) total work for every full-rank matrix remains open. The reported bottleneck applies to these joins. An algorithm-independent threshold at \(2^{48}\) or \(2^{40}\) also remains open.

