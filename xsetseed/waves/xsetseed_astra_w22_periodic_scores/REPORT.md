# Wave 22B · Periodic rectangle duals, a nine-bit cover and iid stride prices

A nine-bit joint-constant block admits a strict fractional cover. All 79 requested periodic origins have unrestricted single-block rectangle optimum **exactly one through width 9**. The three origins of `001/010` have optimum one through **width 12**. For iid strides the certified exponent saving increases to **\(0.00018273T\)**. The frozen prices also give a ceiling of **\(0.000263060T\)** on the same interval planner, below both requested milestones. A separate two-dimensional grid gives \(55T+O(1)\) for every stride when the centered low \(b\) bits of \(K_1\) have magnitude at most \(2^{a-b}\).

Here \(T=n/64\), \(a=\lfloor(30n+32)/64\rfloor\), \(b=\lfloor(27n+32)/64\rfloor\), \(A_j(u)=u\oplus(u\gg j)\), and \(F=K_2A_bK_1A_a\bmod 2^n\). The reporter lists every solution of \(M_LF(u)\oplus M_HF(u+G)=t\) for each target. Exponents average over uniform \(t\) for every full-rank \(M\). The iid theorem also takes \(G\) uniform.

## The nine-bit literal cover

For local stride digits \(s,t'\), the physical edges are \(x=X\oplus Y, y=(X+s+i)\oplus(Y+t'+j)\bmod 2^L\) with both incoming carries free. The certificate stores 72 pairs of 512-bit membership masks and includes both directions. Of these pairs, 68 have weight \(1/30\) in each direction and four have weight \(8/30\). Every one of the **8,706** physical edges at \(s=t'=0\) has total weight at least one. Writing \(\alpha_L,\alpha_R\) for mean side incidences and \(\beta\) for mean area, integer summation gives

\[
 \alpha_L=\alpha_R=43/30,\qquad \beta=51/160,\qquad
 (\alpha_L\alpha_R)^{3/2}\beta=1351619/1440000.
\]

This transfers to all 32 affine copies. Batching the fractional product and rounding by weighted greedy set cover loses a polynomial in the batch size. With the earlier six-bit dual, the first strict length lies in **7–9**. Widths 7 and 8 remain open after seam, asymmetric, orbit and learned-score level-set searches. The nine-bit fractional LP uses a side price of \(0.55\). Rounding its paired weights to thirtieths and checking the actual edges produces the displayed certificate. [Masks](literal-9.json) · [Integer checker](proofs.py) · [LP discovery](literal_search.py)

## Periodic families

Strings are least-significant bit first. There are \(3+4+12\cdot6=79\) labeled origins. Each width has ten affine classes. Independent lane complements, interchange of the raw lanes, the free top translations and the common top-bit shear preserve the graph up to endpoint relabeling. A dual at a longer width restricts to a shorter substring by taking inverse images of the endpoint sets under the digit projection.

| Family | Origins | Exact unrestricted single-block optimum one | Tensorizing finite-block result |
|---|---:|---|---|
| `001/010` | 3 | Every width through 12 | All three origins at widths 8 and 9 |
| `0001/0010` | 4 | Every width through 9 | All-length bitwise obstruction below |
| Alternating lane against any nonconstant period-three lane | 72 | Every width through 9 | All-length bitwise obstruction below |

For each finite dual an integer symmetric matrix \(U\) has row sum \(d=65,536\) and positive entries only on physical edges. For all source and target set sizes \(i,j\), the checker upper-bounds the unnormalized mass \(h=U(A,B)\) and verifies \(h^8 N^2\le d^8(ij)^5\), \(N=2^L\). Under the resulting edge probability law every fractional cover has mass at least one. Hölder with exponents corresponding to \(3/8,3/8,1/4\) gives the lower bound on the literal objective. The full rectangle attains it.

The mass bounds use sorted row sums, a certified centered spectral radius and Cauchy–Schwarz applied to \(U^2\). The last test bounds the quadratic mass of a size-\(k\) set. For any integer penalties \(p_j\), add the diagonal to the largest \(k-1\) off-diagonal entries of \( (U^2)_{ij}-p_j\) in row \(i\), then add \((k-1)p_i\). The sum of the largest \(k\) such row bounds is valid because the penalties cancel on the chosen set. This settles the last two mixed width-nine phases and the last width-twelve phase. Spectral certificates use integer Gram residuals or dyadic matrix squaring with a proved rounding bound. The latter uses binary64 dot products only after bounding every absolute partial sum inside the exact integer range. For the stronger laws the checker sandwiches \(U/d\) on centered functions between \(\pm H\), where \(H\) is a mixture of products of binary and four-symbol noise operators. At an extremum of the normalized scalar moment inequality the stationarity equation has at most two positive roots. Enumerating their multiplicities reduces the binary and four-symbol cases to exact nonnegative-coefficient tests, which give \(\langle f,Hf\rangle\le\|f\|_{8/5}^2\). The resulting \(L^{8/5}\to L^{8/3}\) contraction tensorizes over independent copies. Actual consecutive carry blocks have additional seam constraints. [Finite proofs](periodic_proof.py) · [Phases](periodic_census.py) · [Tensor duals](zero_census.py) · [Two-step profiles](square_profile.py)

**An all-length obstruction for bitwise scores.** Allow arbitrary triangular bijections at either endpoint. Bit \(h\) can be flipped by *any* Boolean function of that endpoint’s entire earlier word. Each site may have its own alphabet and normalized nonnegative scores, evaluated on its transformed bit. The center labels factor independently over sites. There is a physical edge law under which the absolute correlation of the two transformed fair bits is at most \(24/49, 299/525, 4/7\) respectively for the three rows of the table. Each is below \(3/5\).

To construct the law, take independent raw lanes over a two-sided periodic past. One lane is fair. The other is fair except for `0001/0010`, where its independent bit-one probabilities repeat \(1/2,1/2,1/3,2/3\) on the first lane. The fair lane makes each observed XOR word uniform, including after addition. Condition on both raw histories up to two sites before \(h\). In each incoming carry state enumerate the two recent bits in each lane. Make a \(4\times4\) matrix of the signed masses of their observed left and right histories, with sign equal to the two current bits’ product in sign notation. The maximum over both arbitrary history signs is \(\max_{f\in\{\pm1\}^4}\|f^\top M\|_1\). Average these exact bounds over the stationary carry probabilities obtained by the one-bit addition recurrence. Conditioning gives the bound even when both endpoints know the whole older history. Period shifts and lane complementation cover all 79 origins.

The binary \(8/5\to8/3\) inequality now bounds the expected per-site affinity by one. Jensen bounds the expected **sum** of the logarithms by zero under the same physical law, so some physical edge has product affinity at most one at every length. Uniform endpoint marginals also rule out rescuing this particular product dictionary by the three endpoint-potential tests below. General dictionaries with correlated labels across sites remain possible. Dense searches on all ten classes at widths \(8,9,10,11,12\) used respectively 64, 128, 128, 128 and 256 labels and found no strict certificate. An all-multiplier strict whole-domain reporter on the infinite periodic families remains open. [Two-bit checker](triangular.py) · [All phase bounds](triangular.csv) · [Width-12 search](periods12.csv)

## Nonconstant patterns and the iid exponent

All **22,000** affine classes at widths 7–10 received a direct score fit. Positive prices come from 591 frozen integer dictionaries at widths 7–12 and the inherited fits. A shorter certified filter applies to a longer word by ignoring the extra bits. The zero column counts physical patterns with a tensorizing obstruction, including the Fibonacci law and projections of the new laws. The remaining patterns have undetermined score optimum.

| Width | Classes searched | Positive full-width classes | Positive full-width patterns | Positive including substrings | Proved zero | Total patterns |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 272 | 3 | 96 | 96 | 5,696 | 16,384 |
| 8 | 1,056 | 14 | 576 | 736 | 10,880 | 65,536 |
| 9 | 4,160 | 44 | 2,080 | 4,160 | 224 | 262,144 |
| 10 | 16,512 | 158 | 8,256 | 21,600 | 32 | 1,048,576 |

At width seven the two new orbits have representatives \((16,16)\) and \((16,48)\), multiplicity 32 each, and gains of at least **246** and **52 microbits per block**. The previous normalized orbit has 32 patterns. Thus 96 are certified positive, 5,696 are certified zero and 10,592 remain unclassified at this width. [Coverage audit](coverage.csv) · [Width-seven certificates](transport-prices7.csv) · [Exhaustive searches](train.py)

**Asymmetric score prices.** The new tables encode \(f_z(x)=2^{5U_{xz}/32768}\) and \(g_z(y)=2^{5V_{yz}/32768}\). For each edge choose a strictly positive integer label law of denominator \(2^{16}\). Let \(l,r\) be expected binary log scores and \(H\) its relative entropy in bits against a fair label. Each score column on each side has \(8/5\) moment at most one. The three balanced-cut savings are
\[
 (8l+2r)/5-H,\quad(2l+8r)/5-H,\quad
 ((8/5)(l+r)-H)/4 .
\]
For each cost separately certify integer endpoint potentials \(u_x+v_y\) below that cost, in units of \(1/4096\) bit. For positive integer \(h\) the price in bits is bounded below by
\[
 -\log_2\big(\mathbb E 2^{-h u}\,\mathbb E 2^{-h v}\big)/(4+h),
\]
where the displayed potentials have been converted to bits. Use the minimum of the three prices. In a batch of \(d\) blocks, bin the endpoint potential sums. A deficient sum has product ambient area at most \(2^{-4dD+O(1)}\) by the exponential moment bound and gets its own rectangle pass. Otherwise bin the separate score expectations and entropy. A greedy cover needs at most \(2^{\sum H+o(d)}\) centers. Markov bounds each center’s two densities by \(2^{-(8/5)\sum l+o(d)}\) and \(2^{-(8/5)\sum r+o(d)}\). Balancing the two posting terms and the lift term gives the three costs above. Batches of logarithmic size have polynomial local construction and subexponentially many global bin combinations. The price checker validates integer masses, moment bounds, every edge inequality and all rounding directions. Floating point proposes witnesses. [Certificate construction](transport.py) · [Rounding](proofs.py) · [Reporter](reporting.py)

**Disjoint-window rate.** A prefix cut \(g\) gives raw low bits through \(n-g-2b\). The three-run join costs \(O^*(2^{n-g}\max(1,\alpha_L,\alpha_R)+2^{n-a+3g}\beta)\). Fixing the two low raw words fixes the displacement modulo the observed low width. The higher right digits remain uniform when summing over targets, including for singular observation halves. Use the first \(2.48T\) iid joint columns. The planner prices 36,128 ordered words across widths 7–16, solves weighted interval scheduling and enforces its cut budget. A finite-state lower policy keeps viable unfinished intervals and their reward gaps, rounds rewards down to multiples of five microbits and drops pending alternatives at the state cap. This constructs feasible disjoint schedules. Charging the full cut at every positive replacement bounds the eventual schedule’s cost from above. Independent slabs of 8,192 columns and outward integer Bellman rounding give the following rates. The strict charge margin yields the claimed saving with probability \(1-o(1)\) by the law of large numbers.

| Per \(T\) | Exact rate | Decimal |
|---|---:|---:|
| Achievable limiting gain, lower bound | \(313928952331087/1717986918400000000\) | 0.000182730700082 |
| Selected cut charge, upper bound | \(5901041504875251/429496729600000000\) | 0.013739432919 |
| Unbudgeted DP gain for the frozen prices, upper bound | \(60657408886768963706973/230584300921369395200000000\) | 0.000263059578 |

For the ceiling, charge position \(i\) the largest \(P/L\) of any priced length-\(L\) occurrence covering it, rounded up to \(1/256\) microbit. These charges cover every disjoint schedule. A pattern automaton counts each upper level set exactly over all \(4^{31}\) centered words. The ceiling even grants the full cut budget for free. Thus rearranging these prices cannot reach the earlier overlapping sum \(0.00032228T\) or \(10^{-3}T\). The achievable uniform-target time for iid strides is \(O^*(2^{(56.5-0.00018273)T})\), for every odd \(K_1,K_2\) and every full-rank \(M\). [Planner](planner.py) · [Lower policy](renewal.cpp) · [Ceiling](price_ceiling.cpp) · [Exact rates](rates.csv)

## Higher digits and a growing first multiplier

For \(k=a+h\), let \(K_1=1+2^jJ\), \(1\le j\le k\), and \(y=K_1v\). The entire high word \(J\) is free. Knowing \(y_{[j,k+c\)}) and \(v\bmod 2^{k+c-j}\) gives \(v_{[k,k+c\)}) by subtracting \(Jv\bmod 2^{k+c-j}\) from \(y\gg j\) before extracting the digit. Apply this on both sides of the Wave 21 unchanged-limb flip event. If \(Y,Y'\) are its determined middle digits, the right digit is one of
\[
 Y'\oplus\big((L_*\oplus Y)+(G\gg(2a+h))+e\bmod2^c\big),\quad e=0,1 .
\]
The right digit can be re-encoded from its known lower bits. The checker decoded 19,500 digits and verified 3,886 two-choice events, including both carries and both unchanged-limb orientations. The reporter enumerates the remaining local carry cases as well. [Identity and reporter](high_window.py)

**A separate two-dimensional grid gives \(55T+O(1)\) at every stride when \(K_1\equiv1\bmod 2^b\).** More generally put \(I=K_1^{-1}\), take an odd \(q\), and let \(d\) be the centered representative of \(qI\bmod 2^b\). With \(p=n-g\), the two omitted \(y\)-digit generators are \(I2^{p-b},I2^{p-2b}\bmod2^p\), each with radius \(2^g-1\). The physical error \(v_R-v_L-G\) has circular radius \(W=2(2^{n-a}-1)\). After dilation by \(q\), the first omitted generator equals \(d2^{p-b}\). Absorb it into radius \(R=|q|W+|d|2^{p-b}(2^g-1)\). The other generator supplies the second grid dimension.

The fixed-dimensional lattice lifting lemma bounds the number of accepted residues, with neighboring cells and cleared-to-full correction, by \(O(R2^g)\). The full scaled displacement is uniform modulo \(2^p\) over all output pairs because \(q\) is odd. Averaging over targets therefore charges \(O(R2^{2g})\) lifts, in addition to \(O^*(2^{n-g})\) unary work. For \(q=d=1\) choose \(g=b/3+O(1)\). Both exponents are \(n-b/3+O(1)=55T+O(1)\). The same rate holds whenever the centered representative \(q=K_1\bmod 2^b\) has \(|q|\le2^{a-b}\). Then \(d=1\) and \(|q|2^{n-a}\le2^{n-b}\). For sufficiently large \(n\) this gives \(2^{a-b}\) distinct low residues and a \(2^{-24T+O(1)}\) fraction of all odd first multipliers, with every higher bit free. The automatic selector tests both dilations. This includes either orientation of a short zero-vs-alternating prefix, arbitrary higher stride bits, every odd \(K_2\) and every full-rank \(M\). The \(K_1\) restriction is essential to this result. [Grid](folded_grid.py) · [Lifting lemma](../xsetseed_astra_w3_lll/REPORT.md)

## Reproduction

From this directory run the following commands with Python 3, NumPy and a C++20 compiler. The full script checks the frozen certificates, regenerates both exact rate tables and compares the whole answer lists. CPU verification uses the frozen integer assets. The optional training scripts use SciPy and CUDA PyTorch.

```sh
bash reproduce.sh
python -B reporting.py instance.json
python -B reporting.py instance.json --python
```

An input has integer fields `n`, `K1`, `K2`, `G` and `rows`, an array of \(n\) triples `[left_mask, right_mask, rhs]`. An explicit odd `dilation` selects the two-dimensional grid. The default compares the folded bound with the available score-plan saving. The literal-discovery command is `python -B literal_search.py 9 --mode basic --output tmp/literal-9-fitted.json`. For the direct census use `python -B train.py L all --labels 64 --steps S --batch B --log tmp/scan-L.csv`, taking \((L,S,B)=(7,240,24),(8,220,24),(9,220,16),(10,160,6)\). The integer rerun from the supplied witnesses is sufficient to reproduce every published bound. [Full commands](reproduce.sh)

| Oracle suite | Sorted-list comparisons | Points enumerated |
|---|---:|---:|
| Every frozen dictionary, one compatible full word and one native slice apiece | 1,182 | 2,286,645,248 |
| Ordinary, higher-digit, literal, product and type-bin passes | 40 | 106,532,864 |
| Short-dilation grids | 30 | 75,489,280 |
| Every periodic origin, inherited relabelings and an indexed asymmetric pass | 163 | 284,307,456 |
| **Total** | **1,415** | **2,752,974,848** |

All sorted lists matched across full widths 12–24 and 688 native 64-bit affine slices. Eleven supplied-matrix cases separately checked both implementations against forward enumeration, including planted rare and asymmetric-bin cases. Wide local windows at these small word sizes need shallower cuts than in the asymptotic proof. The point counts measure exactness on those inputs. [Oracle manifest](model-verification.csv) · [Suite totals](verification-summary.csv) · [Supplied marginal cases](formal-public.txt)
