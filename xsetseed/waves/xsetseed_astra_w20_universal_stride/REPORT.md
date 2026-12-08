# Wave 20A · The Fibonacci rectangle optimum and a physical carry reporter

**The unrestricted fractional and integral rectangle optima on the Fibonacci Cayley graph are exactly one at every length.** This includes asymmetric rectangles, false positives, and overlapping or weighted covers. An all-length finite-state certificate identifies exactly which two-lane stride blocks contain a translated copy of this graph on the original raw-word coordinates.

| Result | Scope |
|---|---|
| Physical reporter in \(O^*(2^{56T})\) | Every signed stride magnitude below \(2^a\), including an alternating lower limb and an identically zero upper limb. Every odd multiplier pair and every full-rank observation matrix |
| Longer growing strides | For magnitude below \(2^{a+h}\), save \((2.5T-h)/5\) bits when \(0\le h<2.5T\) with linear slack |
| Zero lower limb, alternating upper limb | The physical displacement modulo \(2^{n-a}\) takes **exactly** \(2^{n-a-1}\) values for the low-first phase `10…` and \(2^{n-a-2}\) for `01…`. The first one or two upper stride bits suffice for these exact counts |
| Ten-bit joint-constant block | Explicit integral cover with \((\alpha_L,\alpha_R,\beta)=(2,3,1/16)\). Its squared objective is \(27/32\). Together with Wave 19, the first literal passing length lies in **6–10** |
| Uniform iid growing stride | With probability tending to one the uniform-target exponent is at most **\((56.5-0.0000633031)T\)**. The certified saving is over **33.35 times** the Wave 19 guarantee |
| Sixteen-bit catalogue | **363,429,632 / 4,294,967,296** ordered pairs qualify, or **8.4617555%**, under the tested constructions and their substrings |
| Arbitrary growing stride | The universal strict improvement remains open. Prescribing only a zero lane and an alternating lane on the inspected prefix leaves both orientations unresolved when the remaining stride digits are free |

Here \(T=n/64\), \(a=\lfloor(30n+32)/64\rfloor\), \(b=\lfloor(27n+32)/64\rfloor\), \(A_j(u)=u\oplus(u\gg j)\), and \(F(u)=K_2 A_b(K_1 A_a(u))\) modulo \(2^n\). The solvers enumerate every solution of \(M_LF(u)\oplus M_HF(u+G)=t\) for each target. Time bounds average over uniform \(t\). The iid assertion also specifies a probability over \(G\).

## 1. A rectangle dual for every Fibonacci word length

Complementing one endpoint turns the allowed differences into masks **without adjacent ones**. Write \(a_R,b_R\) for the uniform densities of a rectangle’s two sides. The three moments sum \(a_R,b_R,a_Rb_R\), respectively, with the rectangle weights. It suffices to construct a probability law on true edges such that
\[
                    \mu(A\times B)\le (\Pr A\Pr B)^{5/8}.                 \tag{1}
\]
Indeed, summing over a cover and applying Hölder with weights \(3/8,3/8,1/4\) gives \(1\le\alpha_L^{3/8}\alpha_R^{3/8}\beta^{1/4}\). One full rectangle attains equality.

**The four-point inequality.** On a uniform four-letter alphabet put \(p=8/5\), \(\lambda=27/50\). For every real \(f\),
\[
 (1-\lambda)(\mathbb Ef)^2+\lambda\mathbb Ef^2\le (\mathbb E|f|^p)^{2/p}.
\]
Taking absolute values can only increase the left side. At a nonnegative maximizer with fixed \(p\)-norm, every coordinate is positive, since raising a zero has a positive first derivative of the objective and zero first derivative of the constraint. The multiplier equation is \(\lambda x+(1-\lambda)\mathbb Ef=Cx^{3/5}\), which has at most two positive roots. Scale the smaller value to one and write the larger as \((1+z)^5\), with multiplicity \(k=1,2,3\). Set \(P_j=k(1+z)^j+4-k\). All 41 coefficients of
\[
             64\,50^4P_8^5-[4\cdot27 P_{10}+23P_5^2]^4
\]
are nonnegative in each case. This proves the inequality, including the one-value case. Equivalently the operator multiplying nonconstant four-point Fourier coordinates by \(\sqrt\lambda\) contracts \(L^p\) into \(L^2\). Tensorization follows by applying the single-coordinate bound and Minkowski’s mixed-norm inequality, since \(p\le2\). A singleton binary endpoint can be padded with an unused fair bit. [Integer certificate](fib_dual.py)

**A hard-core noise law.** Draw independent fair hidden bits \(Z_0,\ldots,Z_L\). At each descent \((Z_i,Z_{i+1})=(1,0)\), flip an error bit with independent probability \(23/25\). All other error bits are zero. Adjacent errors are impossible. Draw \(X\) uniformly and independently and set \(Y=X\oplus E\).

The Fourier coefficient of the error law factors over the consecutive runs of a frequency mask. A run of length \(r\) has coefficient \(h_r\), with \(b_0=23/50\),
\[
 h_0=1,\quad h_1=1-b_0,\quad h_{r+2}=h_{r+1}-b_0h_r.
\]
The fair-bit transfer matrix has rows \((1,1)/2\) and \((1-46/25,1)/2\), trace one, and determinant \(b_0\). Separate runs use disjoint hidden bits. For \(r=1,2,3\), direct substitution gives \(h_r^2\le\lambda^{r+1}\). At larger \(r\), the conjugate roots have modulus \(\sqrt{b_0}\), giving
\[
 h_r^2\le b_0^r\left(1+\frac{(1/2-b_0)^2}{b_0-1/4}\right).
\]
The parenthesis is \(529/525\) and its product with \((b_0/\lambda)^4\) is \(148035889/279006525<27/50\). This proves the run bound for all \(r\).

Use both pairings of consecutive bit coordinates, one starting at zero and the other offset by one with singleton endpoints. Write \(m_0(S),m_1(S)\) for the number of touched groups of each pairing. A run of length \(r\) contributes exactly \(r+1\) across them. Thus
\[
 |\widehat\mu_E(S)|\le \sqrt{\lambda^{m_0(S)}\lambda^{m_1(S)}}
 \le [\lambda^{m_0(S)}+\lambda^{m_1(S)}]/2 .
\]
In the Fourier pairing of any \(f(X),g(Y)\), apply Cauchy–Schwarz separately for each grouping. The tensorized four-point bound gives \(|\mathbb E f(X)g(Y)|\le\|f\|_p\|g\|_p\), proving (1). The program additionally checks 8,190 individual Fourier coefficients through width 12 by an independent integer Walsh transform. [Proof checker](fib_dual.py)

The lower bound also excludes a subexponential union of differently priced complete-pass contributions on this interface. If every pass saves \(s\) bits with its own cut, then the input and lift inequalities give \(\max(1,\alpha_L,\alpha_R)^3\beta\le2^{-4s+O(1)}\) in each pass. Their fourth-root bounds must sum to at least one. The same argument applies to multi-bit or nonlinear midpoint embeddings whenever they report through these rectangle moments.

**Sparse Walsh reporting.** The exact unnormalized Walsh coefficient of the Fibonacci *indicator* obeys \(z_j=z_{j-1}+(-1)^{S_j}z_{j-2}\), starting with \(z_{-1}=z_0=1\). Adjacent coefficients in this recurrence stay coprime. At least one choice of the last sign is nonzero, so the convolution rank is at least \(2^{L-1}\). It is full whenever \(3\nmid L+2\), since every coefficient has parity \(F_{L+2}\). This rules out an exact sparse Walsh expansion of the indicator. Sparse input sets, approximate filters and other reporting algorithms have different costs. The checker also tests skewed translated Hamming balls and linear coset partitions at widths 4–18. [Ranks and finite cover counts](walsh.csv) · [Checker](walsh.py)

## 2. Exactly which stride blocks contain the translated Fibonacci graph

For a local digit pair \(s,t\), the all-entry relation consists of \(v=X\oplus Y\) and \(w=(X+s+c)\oplus(Y+t+e)\), with both incoming carries free. **For every \(L\ge3\), a translate of the entire Fibonacci difference language is present at every left word exactly when the first \(L-1\) joint columns have one constant lane and one alternating lane. The last joint column is arbitrary.** There are exactly 32 ordered patterns at each such length. A fixed physical period with both lanes taken from cyclic shifts of the same nonconstant word cannot itself be constant in one infinite lane and alternating in the other.

The all-length certificate propagates the physical four-carry subset for every left bit and both legal hard-core error bits. For one fixed translation prefix it retains the inclusion-minimal physical subsets separately for each previous error bit. An empty successor defeats that translation. The outer subset construction tries each possible next translation bit, shared by all left/error choices. The reachable complete DFA has 46 states. A synchronous reachability check against the stated one-constant/one-alternating characterization visits 54 joint states, with equal acceptance in every state. An independent word-level enumeration checks all translations, rectangles’ underlying edges and stride patterns through length four. This characterizes this particular subgraph certificate. Other edge laws may also obstruct rectangles. [Automaton and equivalence proof](fib_language.py) · [All transitions](fib_language.txt)

The obstruction survives fixing the physical starting carries, even for the lower-zero orientation where \(2^\ell\mid G\). On an adversarial segment, reserve the first two raw positions. In the constant lane one can reset the carry to the stride bit. In the other lane two opposite stride digits permit either exit from either entry. On the interior, the constant raw limb is unchanged. The alternating limb’s flip flag is forced to one after zero and has both successors after one. Every admissible mask and every left word can therefore be realized by choosing the alternating raw limb and then the constant limb. For the low visible prefix the two raw limbs are disjoint. Setting the spare raw bit \(u_{a-1}=G_{a-1}\) fixes the actual middle entry independently of the selected bottom digits.

More generally, with \(h\) discarded columns for exceptional sites and these two-site bridges, take independent dual laws on the retained interiors and complete each realized pair physically. Projection of an arbitrary side set increases its uniform density by at most \(2^h\). Tensorization of (1) now gives objective at least \(2^{-5h}\). In particular \(o(n)\) defects, switches of orientation or changes of phase leave an \(o(n)\) maximum exponent saving on this raw-prefix rectangle interface. The remaining \(34T-\ell\) digits can matter to the physical algorithm.

## 3. A physical reporter for a small signed upper stride digit

Put \(m=n-a\), \(p=n-g\), \(\ell=p-2b\), and let \(d=\min(G,2^n-G)<2^{a+h}\). Reverse the two branches conceptually for a negative stride. Take \(c>0\) with \(h+c\le\ell\), and set \(z=a+h+c\). There are two covering passes.

1. If the positive addition by \(d\) does not carry across bit \(z-1\), the two raw inputs agree above \(z\). Their first-shift words also agree there. Hence their ordinary displacement has magnitude below \(2^z\). Packing around the actual stride with circular radius \(2^z+d\) suffices.
2. A carry across that bit propagates through the whole zero stride digit \([a+h,z)\). Its raw bits are ones before addition and zeros afterwards. In the *lower* raw digit \([h,h+c)\), the input changes by \(\lfloor d/2^h\rfloor+e\), where \(e\) is the carry from lower sites. Thus the two observable first-shift digits obey
\[
 (v_L\gg h)+(v_H\gg h)\equiv \lfloor d/2^h\rfloor-1+e\pmod{2^c}.
\]
At \(h=0\), \(e=0\). This symmetric test covers wraparound and either orientation of the signed stride. One side posts its digit. The other posts at most two reflected digit keys.

For completeness, a low \(p\)-bit output gives three runs of \(y=K_1A_a(u)\), namely \([0,\ell),[n-2b,p-b),[n-b,p)\), of total width \(k=n-3g\). The odd inverse multiplier recovers the first \(\ell\) raw bits. Three-run packing for a displacement interval of width \(W\) costs \(O^*(2^p+2^{n-k}W)\). In the second pass use the ordinary interval of width \(O(2^m)\) around \(G\). Even after fixing both low raw words, at most \(O(2^{m-\ell})\) displacement parameters remain, and the higher right digits are uniform on \(2^{k-\ell}\) possibilities. The reflected key accepts at most \(2^{1-c}\) of ambient low pairs. Matching uses complementary syndromes modulo the span of both omitted column sets. Every matched prefix pair has an affine lift. Invert the left branch and check the complete right branch on every lift. Uniform targets charge every full output pair with weight \(2^{-n}\), including for singular halves. The implementation uses the equivalent reciprocal grid for the two missing digits. [Three-run packing](../xsetseed_astra_w18_automaton_join/REPORT.md) · [Physical reporter](physical.py)

The total exponent is at most \(\max(n-g,\,a+h+c+3g,\,m-c+3g)+O(1)\). Set \(x=(2.5T-h)/5\), \(g=7.5T+x\), \(c=4x\), allowing integer rounding. The exponent is at most \(56.5T-x+O(1)\). At \(h=0\) this gives **\(56T\)**. A stride alternating below \(a\) and zero everywhere above it is included in both alternating phases. With arbitrary digits above the inspected zero segment, the short-displacement premise needs its own proof. For a zero lower limb and an alternating upper limb the implementation retains the baseline. [Exact dichotomy checks](certificates.py) · [Full-list verification](verification.csv)

**Exact displacement spectrum with an identical lower limb.** Suppose \(a<n\le3a\), \(G\ne0\), and \(\nu_2(G)=a+j\). Then
\[
 \{A_a(u+G)-A_a(u)\bmod 2^m:u\in\mathbb Z_{2^n}\}
   =\{d\bmod 2^m:d\equiv2^j\pmod{2^{j+1}}\}.
\]
The first changed raw bit is \(a+j\), so the first changed output bit is \(j\). Both shifted words agree below \(j\), and right-shifting either by \(j\) commutes with \(A_a\) at width \(n-j\). It suffices to realize every odd residue in the reduced width, with upper stride digit \(s=G/2^{a+j}\) odd and \(h=m-j\) output bits of displacement.

Let \(w=\min(a,h)\). The lower raw \(a\)-bit limb \(x\) is unchanged. Choose the next \(w\)-bit limb \(y\) with \(2y\equiv-1-s\pmod{2^w}\), so addition complements it. The low \(w\) XOR bits therefore go from \(X=x_{<w}\oplus y\) to \(2^w-1-X\). Their difference covers every odd residue. This completes the case \(h\le a\).

For \(h>a\), fix the desired low \(a\)-bit residue. The two compatible \(X\) values differ by \(2^{a-1}\), so their ordinary differences differ by \(2^a\). This chooses either borrow into the first upper displacement bit while the middle addition carry stays fixed. Write \(z\) for the remaining \(h-a\) top bits. If top bit \(z_i\) flips, the two XOR bits at site \(a+i\) agree because \(y_i\) also flips. The subtraction borrow persists and the top carry exits as \(z_i\). If \(z_i\) stays fixed, the top carry exit is fixed and the borrow exits as \(y_i\oplus z_i\). In either case the next displacement bit equals \(z_i\) plus a known prefix bit modulo two. Choosing the top bits consecutively completes any requested residue.

There are exactly \(2^{m-j-1}\) residues for arbitrary remaining upper stride digits. Thus explicit displacement enumeration has full exponential size for both alternating upper phases. The proof constructs a raw witness for any prescribed residue. When only the two short lanes are prescribed in either orientation, choosing the free bit \(G_{a-1}\ne G_a\) also yields a full parity coset by the Wave 18 seam theorem. [Witness constructor and exhaustive checker](certificates.py) · [Parity-coset theorem](../xsetseed_astra_w18_automaton_join/REPORT.md)

**Unequal prefix cuts.** Set \(p_0=\min(p_L,p_R)\). If both geometry and reporting labels depend only on the low \(p_0\) output bits of each branch, replacing both cuts by \(p_0\) weakly reduces the standard prefix-list work bound. For a fixed target the number of indexed lifts, including repeated labels, equals the sum of the common predicate’s multiplicity over every full output pair satisfying the observation. Grouping that sum by either pair of cuts leaves it invariant. The coarser cut enumerates fewer prefixes and moves the extra columns into the same Gaussian elimination. Each emitted prefix match has at least one lift. This argument also holds for singular matrix halves. An asymmetric improvement therefore needs to use information from the longer prefix in the predicate or in another reporting primitive. Extracting an additional carry condition from the two higher visible runs remains open. [Exact unequal-cut checks](certificates.py)

## 4. A ten-bit integral cover and general seam covers

In the normalized joint-constant relation the two incoming carries add either zero or one to each raw limb. Partition at bit \(k\). If neither carry crosses it, the upper \(L-k\) observed bits agree. If a carry crosses it, one raw lower limb is all ones and becomes zero. On the first **\(k+1\)** bits the two observed words sum to \(-1\) or zero. To see the extra bit, adding one to that limb exchanges its bit \(k\). The two possibilities for that bit complement the top bit of both raw operands in the XOR computation and leave the low sum invariant modulo \(2^{k+1}\).

Use a high equality label and a separate low row label. Every left word has two labels, every right word three. The mean area is \(2^{k-L}+2^{-k}\). At \(L=10,k=5\) this is \(1/16\) and the squared objective is \(27/32\). Repeated transposed copies balance the two list loads. All 32 normalized ten-bit patterns inherit the cover, including the simultaneous upper shear. The exact optimum for unrestricted single blocks at lengths 6–9 remains undetermined.

For general digits, choose one good entering carry pair at the seam. If the two corresponding high additions are affine with the same binary linear part, the high XOR is an invertible affine function of the left high word. This happens when the two corrected upper addends are multiples of \(2^{L-k-2}\) with the same bit at \(L-k-2\). On the other three seam states, compute the exact projected relation on the low \(k+1\) bits. With \(q=2^{k+1}\) and \(E\) projected edges, the moments are \((2,1+E/q,2^{k-L}+E/q^2)\). After any low word pair, the number of choices for the last paired symbol is twice the number of different carry parities still present after removing the good state. This gives an integer transfer and exact census. A second literal family groups rows by all but their lowest 0–3 bits and attaches each adjacent right word. With group size \(b_1\), \(E\) incidences and \(N=2^L\), its exact test is \(b_1^2E^5<N^7\). Neither of these two searches passes at lengths 6–9. [Seam search](seams.cpp) · [Projected row search](projected.cpp) · [Cover implementation](local.py)

## 5. Certified iid saving and periodic tests

The rate improvement uses the **exact finite sign moments** of the attenuated Gray midpoint. Write \(u(v)\) for the Gray signs with integer magnitudes five, except magnitude two at \(j=\nu_2(v)+1\), using \(j=L\) for zero or the top-bit boundary. Each vector has squared norm \(S=25L-21\). On a block with a fair sign center \(Z\), choose the threshold \(\tau\) and rational base \(R>1\). For a fixed center set \(m(Z)=\mathbb E_v R^{u(v)\cdot Z}\). In bits the side and ambient-pair tail exponents are bounded below by
\[
 u_1=\tau\log_2R-\log_2\mathbb E m(Z),\qquad
 u_2=2\tau\log_2R-\log_2\mathbb E m(Z)^2 .
\]
Both expectations are rational. For each true edge \((v,w)\) take independent tilted center signs with means \(m_i=\tau(u_i(v)+u_i(w))/(S+u(v)\cdot u(w))\). Both expected endpoint scores equal \(\tau\). Compute the worst edge entropy \(H\) by summing \(((1+m_i)\log_2(1+m_i)+(1-m_i)\log_2(1-m_i))/2\) exactly to outward rational bounds. Across \(d\) blocks the tilted sums and log likelihood concentrate within \(O(d^{2/3})\). Thus physical hit probability is at least \(2^{-Hd-o(d)}\). The weighted greedy cover prices center count, postings and area together, giving log side load at most \((H-u_1)d+o(d)\) and log area at most \((H-u_2)d+o(d)\). The saving per block is \((3u_1+u_2)/4-H\). Greedy setup takes \(O^*(2^{4Ld})\), with all groups inside the visible prefix. [Exact tilt and moments](cap_rates.py) · [Weighted set cover](../xsetseed_astra_w19_rectjoin/midpoint.py)

| Normalized block length | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---:|---:|---:|---:|---:|---:|
| Certified midpoint saving per block, rounded down | .00217251 | .03908012 | .10629712 | .19668899 | .30510835 | .42779164 |

Use the first \(2.48T\) joint columns. As in Wave 19, pick each maximal joint run of length \(r=5,\ldots,16\) whose previous two runs have length at most four. Extend one column, or two when both stride bits change at the exit. Discard length six. The extensions are disjoint. Their limiting start count per \(T\) before the length-six exclusion is \(2.48(3/4)^2(1-4^{-4})^2 4^{1-r}\). One third of exits change both bits. Bounded dependence gives variance \(O(T)\). Use the displayed midpoints through 12 and the projected row pairs beyond 12. Their limiting occupied width is below \(.04806T\). Each block’s cut increment is at most a quarter of its length, so these blocks remain visible with probability tending to one. Summing the certified savings gives **\([0.000063303108284,0.000063303108287]T\)**. This establishes any fixed smaller coefficient. The requested \(10^{-4}T\) threshold remains open. [Rate certificate](rates.txt)

The following union includes qualifying substrings, the complete Wave 19 minimum-row dictionary through 12, endpoint markers beyond 12, normalized midpoints, the two new literal families, and a signed-digit Hamming midpoint. For the last test write each lane offset plus an incoming bit as a common signed-digit offset and a residual of magnitude at most one. An addition by \(\pm2^j\) flips an interval starting at \(j\). In Gray coordinates its lower endpoint is fixed and its upper endpoint contributes one unknown flip. Remove deterministic top toggles. If the two short signed weights are \(w_s,w_t\), the translated Gray difference has weight at most \(r=2+w_s+w_t\). In dimension \(U=Ld\), equal Hamming balls of relative radius \(R_0\) have side exponent \(u=1-H_2(R_0)\) and worst intersection exponent \(h=(1-\delta)[1-H_2((R_0-\delta/2)/(1-\delta))]\), \(\delta=r/L\). This follows by splitting the disagreeing coordinates evenly. The greedy gain \(5u/4-h\) is positive near \(R_0=1/2\) for \(5r<L\). The implementation checks a rational radius for each passing parameter. Products of independent local covers multiply their objectives. The public verification also checks overlapping keys in a marker/midpoint product. [Hamming construction](signed.py) · [All-pattern census](census.csv)

| Width | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qualifying ordered patterns | 0 | 32 | 1,152 | 6,784 | 35,840 | 179,648 | 860,288 | 4,006,848 | 18,280,448 | 82,013,952 | 363,429,632 |

For two specified periodic words the dictionary test is exact over one joint period, for **arbitrary** period and relative phase. Equivalently, periodic words escaping this finite dictionary are closed walks in the order-15 joint-symbol avoidance graph, with every 16-column window outside the displayed union. The physical-period census checks every primitive binary word with a designated origin and every relative phase through period **20**. A hit at any cyclic start repeats at positive density. For two independently chosen primitive words, rotation pairs with the same phase difference modulo the gcd belong to one synchronous orbit. Counting these orbits gives **46,200 / 222,784** qualifying ordered word pairs over the 64 combinations of periods 1–8. The period-2/period-3 combination has **0/12** hits, and period-4/period-5 has **80/360**. [Physical periods](periods.csv) · [Independent lane periods](mixed-periods.csv) · [Arbitrary-period query](period_query.py)

| Physical period | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qualifying word/phase pairs | 4/4 | 6/18 | 16/48 | 30/150 | 60/324 | 126/882 | 288/1,920 | 828/4,536 | 1,820/9,900 |

| Physical period | 12 | 13 | 16 | 19 | 20 |
|---|---:|---:|---:|---:|---:|
| Qualifying word/phase pairs | 8,736/48,240 | 20,046/106,470 | 200,384/1,044,480 | 2,090,570/9,961,434 | 4,413,360/20,950,800 |

**Low-weight periods of arbitrary length.** Let \(w\) be the minority-bit count of a fixed period-\(P\) physical word. If \(P>12w\), every relative phase qualifies. Across the two cyclic lanes at most \(2w\) sites differ from the joint majority symbol. Each such site can spoil only six starts of a six-site run. At least \(P-12w\) starts therefore have six constant joint columns, and the seventh column can be arbitrary for the normalized midpoint. In particular both the one-hot period and its complement qualify in all phases for every \(P\ge13\). For independent periods the same proof applies when their two minority fractions sum to less than \(1/6\). The test is a sufficient condition, and the periodic-window solver applies the certified cover to every repetition of a hit. [Periodic solver](repeated.py)

For the phase-shifted period-three pair `001/010`, **no singleton marker passes at any block length**. In every 12-column window, each fixed entry and each left word has at least 37 distinct right words. For `01/001` the corresponding certificate is 1,079 in 24 columns. For `0001/0010` it is 91 in 16. Each full block can follow any realized exit of the previous one. An all-entry residual prefix is checked at every shorter length and phase. The exact inequalities \(D^5\ge4^B\) tensorize this lower bound on row degree. These obstructions concern singleton markers. They supply additional periodic cases escaping the bounded dictionary, without asserting a general rectangle lower bound for them. [All-length row certificates](row_period.py) · [Counts](row-period.txt)

## 6. Reproduction and verification

Run from this directory in the campaign checkout with Python 3 and GNU C++20. All published decisions use integer arithmetic or rational outward log bounds. The existing arbitrary-multiplier lattice, elimination and forward oracle are reused from earlier waves.

```sh
g++ -O3 -std=c++20 physical.cpp -o physical
g++ -O3 -std=c++20 projected.cpp -o projected
g++ -O3 -std=c++20 seams.cpp -o seams
./projected 16 > projected.txt
python -B seam_budget.py 16 | ./seams 16 > seams.txt
python -B fib_dual.py
python -B fib_language.py > fib_language.txt
python -B walsh.py > walsh.csv
python -B row_period.py > row-period.txt
python -B census.py > census.csv
python -B certificates.py > rates.txt
python -B verify.py --smoke
python -B verify_local.py --smoke
python -B verify.py --public
python -B verify_local.py --public
python -B verify.py > verification.csv
python -B verify_local.py > local-verification.csv
```

All **90/90** sorted answer lists matched, covering **211,279,872** oracle points and **63,258,418** indexed lifts. Each runner checks every width from 12 through 24 by scanning every seed. At native width the oracle scans the specified affine section by inverting the opposite branch. [Physical verification](verification.csv) · [Local-factor verification](local-verification.csv)

| Verification suite | Lists matched | Oracle points | Indexed lifts | Native 64-bit slices |
|---|---:|---:|---:|---:|
| Physical carry passes and reverse-orientation controls | 46/46 | 106,958,848 | 49,356,421 | 6 |
| Local rectangle and midpoint factors | 44/44 | 104,321,024 | 13,901,997 | 5 |
| Native subset of the two rows above | 11/11 | 9,961,472 | 2,566,353 | 11 |

The cases include dense matrices, singular halves, shared directions, negative strides, wraparound, an empty target, both adversarial lane orientations and the native multipliers. Full-output cuts exercise factors wider than the balanced native prefix. The two public JSON checks cover a further six physical and ten local cases with both implementations, including two marker/midpoint products. The separate displacement check exhausts **648** zero-lower-limb strides over **1,433,832** raw seeds and constructs **4,464** additional prescribed witnesses, including **864** at native width. The exponent bounds apply at growing widths. [Arithmetic certificates](rates.txt)

For a supplied instance use `python -B physical.py instance.json` for the physical bound or `python -B local.py instance.json` for the iid algorithm. The JSON fields are `n`, `K1`, `K2`, `G`, and `rows` containing `[left_mask,right_mask,target_bit]`. Each command prints the sorted seed list. `--python` selects the arbitrary-precision prefix implementation. `local.py` also accepts `cut` and `factors`, including `seam`, `projected`, `midpoint`, `markers` and `signed`. For example, a ten-bit normalized seam uses `{"kind":"seam","blocks":[[0,10]],"k":5,"good":0,"normalized":true}`. `python -B period_query.py 001 010` tests a pair of periodic words, written low site first. `python -B repeated.py instance.json --lanes 01 10` applies a qualifying family of disjoint windows, checking the actual stride digits at every chosen position. [Repeated-window solver](repeated.py)
