# Wave 21C · Multiplier measure and visible stride bits

| Promise | Uniform-target result, in bits per \(T=n/64\) |
|---|---|
| Arbitrary odd \(K_2\), stride \(G\) and full-rank \(M\) | **\(7.5\) is the exact infimum of the first-multiplier deficit for the independent top-hole geometric box.** An additive-energy bound covers exact modular support, arbitrarily many basis changes, all three limbs and shortened precision. A smaller unrestricted deficit remains open. |
| Two zero stride windows of length \(8T\), arbitrary other bits | **Time \(56T\) for every odd \(K_1,K_2\)**. Only the first \(2T\) bits of each window are needed. |
| One zero lane opposite the repeating word \(0^6 1^6\), over \(2T\) columns | **First-multiplier fraction \(2^{-6.90T+o(T)}\), time \(56.49T\)**, arbitrary higher stride bits, odd \(K_2\) and full-rank \(M\). |
| Zero lane opposite a bitwise alternating lane, unprescribed higher stride | The raw-prefix rectangle and independent-box charges together require a first-multiplier deficit of **at least \(6.8063T\)**. Near-total coverage for this stride is open. |
| Two separated raw bands, three independent numerator digits and a growing odd denominator of \(J=K_2^{-1}\) | **Limiting distinct final-multiplier deficit \(2.5T\)**, improving the \(19.5T\) separated-digit result by \(17T\). One fixed point gives deficit **\(11.295T\)** and time **\(56.475T\)** for arbitrary \(K_1,G,M\). |
| Joint class \(J=r+2^b C\pmod {2^{2b}}\) | **Every odd residual digit \(r\pmod {2^b}\)**, including centered height **\(27T+O(1)\)**. At each \(r\) there are **\(\Theta(2^{13.5T})\)** choices of \(C\), including \(C=r\), and independently **\(\Omega(2^{21T})\)** choices of \(K_1\). Time **\(55T\)** with arbitrary upper \(J\), stride and matrix. |

## Model and reporting

Set \(N=2^n,\ B=2^b,\ I=K_1^{-1},\ J=K_2^{-1}\), with \(a=\lfloor(30n+32)/64\rfloor,\ b=\lfloor(27n+32)/64\rfloor\). Write \(A_i(u)=u\oplus(u\gg i)\) and \(F=K_2A_bK_1A_a\). We list all \(u\) with \(M_LF(u)\oplus M_HF(u+G)=t\). For each output \(x\), write \(w=Jx,\ y=A_b^{-1}(w),\ v=Iy\). A physical pair satisfies \(\|v_H-v_L-G\|_N\le W=2(2^{n-a}-1)\). Each full ordered output pair is counted with weight \(1/N\) over uniform targets. Correctness holds at every target. Heights and positions in rate calculations below are divided by \(T\), so \((n,a,b,n-2b)=(64,30,27,10)\). Fractional cuts have \(O(1)\) rounding error. Time exponents suppress polynomial factors.

A \(K\)-bit hole mask per word leaves two \(K\)-dimensional spaces in the affine target fiber fixing the opposite exteriors. Quotient their common directions, then build the two private lists in each block. The total unary work before extra labels is \(O^*(2^{n-K})\). Modulo \(2^c\), a scalar noise interval and a fixed number of arithmetic progressions are indexed by the reciprocal lattice grid. Reduce the rows \((1,C_1,\ldots,C_j),2^c e_i\) scaled by their corresponding widths. Neighboring bins include every true difference. Bounded orthogonality defect in fixed dimension places each reported difference in a constant enlargement. Restoring the actual digits costs the same enlargement again. Expand the shared directions and verify the exact opposite output. This works for singular matrix halves. [Wave 20B grid and uniform-pair proof](../xsetseed_astra_w20_universal_mult/REPORT.md) · [Wave 3 lattice](../xsetseed_astra_w3_lll/REPORT.md)

## 1. How much a retained geometric box can gain

Let \(m\) be a power of two, \(D\) any fixed set of distinct residues independent of the odd multiplier \(I\), and \(V\) an interval of \(w\le m\) consecutive residues. Put \(S_I=ID+V,\ L=w|D|\). For any \(H\) with \(L\ge2H\),
\[
             \Pr_I\{|S_I|\le H\}=O(H/m).                                      \tag{1}
\]
To prove it, count representations \(r_z\) of each residue. For distinct \(d,d'\), \(I(d-d')\) is uniform on its dyadic valuation class. Its chance of lying within circular distance \(w-1\) of zero is \(O(w/m)\), including zero chance when the valuation step is too large. Each such shift yields at most \(w\) ordered noise pairs. Hence \(\mathbb E\sum_z r_z(r_z-1)=O(L^2/m)\). On the event in (1), Cauchy–Schwarz gives at least \(L^2/H-L\ge L^2/(2H)\) off-diagonal collisions. Markov's inequality proves the claim.

Omit \(k>7.5\) top raw bits with linear slack. In the full \(n\)-bit independent box the missing \(y\)-digits occupy three width-\(k\) limbs at \(s=10-k,s+b,s+2b\) for \(k\le10\). Its one-sided set \(D\) already has \(2^{3kT+O(1)}\) points. Projection to any \(c\)-bit modulus loses at most \(2^{n-c}\) points per fiber. Thus \(L/2^c\ge2^{(3k-30)T+O(1)}\) while a support charge \(N|S_I|/2^c\le2^{56.5T}\) requires \(H/2^c\le2^{-7.5T}\). For larger cuts use the nested box at \(k=10\). When \(W\) covers the modulus, the support is already full. Applying (1) gives fraction \(O(2^{-7.5T})\). It also applies to a subexponential menu of independently specified boxes, with an \(o(T)\) exponent term.

Splitting either digit, adjoining the untruncated third digit, finding several short vectors, or reducing both axes by a unimodular basis preserves this support. An additional band that retains the original independent box contains it. For a replacement raw-hole pattern the same test applies whenever its actual independent set \(D\) satisfies \(w|D|\ge2H\). In the other direction, the two-limb relation below attains any deficit \(7.5+\epsilon\) strictly below \(56.5\). This establishes the exact infimum for this geometric cost.

There is information outside this bound. At cap \(n-k\) the two missing digits on one branch have the form \((z,z\oplus m_0)\), where \(m_0\) is a known \(w\)-digit. At a bit where the branch masks agree, the local integer difference vector has three choices. At a bit where they differ, it has four. Two independent uniform output prefixes consequently have at most \((7/2)^k\) difference vectors on average, by multiplying the per-bit upper bounds. Exploiting that count requires an index whose cost tracks the two masks. Equation (1) addresses the independent geometric envelope.

### Counting distinct retained inverses beyond height 7.5

With \(c=n-k,\ s=c-2b\), divide the lower \(k\)-bit digit by odd \(q\) and send \(h\) times its quotient into the upper digit using
\[
                        I(q-Bh)=E\pmod {B^2}.
\]
Take \(q\asymp X=2^{xT},\ 1\le h\le q,\ (q,h)=1,\ x\le k\). For \(I=A+BC\pmod{B^2}\) and \(0\le j<K\asymp 2^{(x-3)T}\), choose
\[
       qC=Ah-\lfloor Aq/B\rfloor+j\pmod B,\qquad E=(Aq\bmod B)+Bj .
\]
Here \(A\) is odd. The scaled quotient error has height \(s+(24+x)+(k-x)=34\). The remainder has height \(x\) and the upper ray stays at \(k\). Without stride labels the charges are \(64-k\) and \(34+2k+x\).

For every fixed **\(3<x<9\)** these choices give \(\Theta(BX^2K)\) distinct low inverses. The odd \(K_1\) fraction, with all high bits free, is
\[
                              2^{-(30-3x)T+o(T)}.                              \tag{2}
\]
Here is a collision bound at the higher \(x\)'s used below. A fixed primitive slope has probability \(K/B\) over \(A,C\). For two slopes partition the possible \(A\)'s into \(O(1+X/K)\) intervals so that both floor terms vary by \(O(K)\) within each. On one interval, forget its restriction on \(A\). The integer pair \((qC-hA,q'C-h'A)\bmod B\) must lie in a translate of a square of side \(O(K)\). Its first coordinate is uniform. Given that coordinate, the second is uniform on a coset with step \(g=(q'h-qh',B)\). Restricting to odd \(A\) costs at most a factor two. The square probability is \(O((K^2+Kg)/B^2)\).

Fixing primitive \((q,h)\) with \(X/2\le q<X\), each nonzero determinant \(q'h-qh'\) arises \(O(1)\) times, since it determines \(q'\bmod q\) and then \(h'\). Its absolute value is \(O(X^2)\), so summing \(g\) over the other slopes costs \(O(X^2\log B)\) by dyadic valuation. The sum of double-hit probabilities divided by \(K/B\) is
\[
                  O\big((1+X/K)X^2(K+\log B)/B\big)
                    \le 2^{(3x-27)T+o(T)} .
\]
A vanishing fraction of descriptions collide. There are \(\Theta(X^2)\) primitive slopes, and distinct \(j\)'s on one slope give distinct \(C\)'s. This proves (2). Taking \(k=7.5+\eta,\ x=7.5-3\eta\) also recovers the arbitrary-stride lower construction for (1). Searching \(q,h\) costs \(O^*(X^2)\). [Finite collision censuses](certificates.txt)

## 2. Stride savings, visibility and the alternating lane

Write \(L_s\) for the larger side's log posting multiplicity and \(D_s\) for minus the log of the ambient area of a complete stride cover, in rate units. With \(v\) visible on the tested prefix, the retained charges become
\[
                 64-k+L_s,\qquad 34+2k+x-D_s .                                 \tag{3}
\]
Fixing the two prefixes fixes one congruence class for their displacement. Every noise interval is much wider than the prefix modulus, so conditioning changes the fraction accepted by that interval by at most a constant. Summing the independent ray choices gives (3), including rectangle overlap. The same conditioning applies to a union of intervals of length at least \(W\). Averaging the unary incidences uses the uniform full-word marginals. Published rectangle factors can be used directly with the new grid. [Catalogue adapter](catalogue.py) · [Wave 19A accounting](../xsetseed_astra_w19_rectjoin/REPORT.md)

* **Two zero windows.** On the first \(\mu T\) bits the low raw limb is unchanged and the upper one receives a carry zero or one. The two \(v\)-prefixes differ by one of \(O(n)\) low-prefix masks. A dictionary probes these neighbors with \(L_s=0,\ D_s=\mu\). For a promised length \(\lambda T\), put \(z=\min(\lambda/4,1/2)\), \(k=7.5+z,\ \mu=4z\le10-k\). Use the original two entire rays, each of width \(k\). Both charges are at most **\(56.5-z\)** for every \(I,J\). Length \(8T\) gives \(56T\) already at \(k=8,\mu=2\). The retained anchor exposes only \(10-k\) bits. Guessing another \(t\) consecutive missing low bits per side costs \(t\) in the build, so the effective visibility at a strict cut remains below \(2.5\). The \(9T\) visible prefix in Wave 20B's joint chart came from a different raw cut.
* **Qualifying blocks.** When \(D_s>3L_s\) with linear slack and the blocks fit, the same two full rays suffice for all first multipliers. When \(2L_s<D_s\le3L_s\), (3) can still enlarge the certified first-multiplier fraction. Take \(k\) just above \(7.5+L_s\), and \(x\) just below \(7.5+D_s-2L_s\), with \(x\le k,\ x<9\). Formula (2) counts the additional multipliers. A density reduction by itself does not price the lookups.
* **A single zero lane opposite six-bit runs.** Take two \(T\)-bit blocks inside the first \(2T\) columns. A constant raw lane changes by a prefix mask, even with an incoming carry. For the other lane, let \(c_i\) be the incoming carry. Its flip bit is \(g_i\oplus c_i\). If the bit is zero the next carry is forced, and otherwise either next carry is possible. The two carry-count transitions are the two unit shears. For repeated runs of six zeros and six ones the number of masks per bit has log growth \(\alpha=\log_2((6+\sqrt{40})/2)/6<0.44\), from the product of the two six-step shears. Entry states and partial end runs cost a constant. Assign one block's neighboring prefixes to each side. The original constant lane contributes only a polynomial multiplier. This gives \(L_s\le0.44,\ D_s\ge1.12\). At \(k=7.95,\ x=7.70\), the visible width is \(2.05\), build is at most **56.49**, and candidates at most **56.48**. Equation (2) gives **deficit 6.90**. This is a retained-chart measure statement. Other stride covers can qualify on the same input.

**The zero-versus-bitwise-alternating obstruction.** On a constant/alternating block the true graph contains a translate of the Fibonacci difference language, apart from \(O(1)\) entry sites. Its relative density is \(\Theta((\varphi/2)^{\lambda T})\) at width \(\lambda T\). The all-length rectangle dual gives \(D_s\le3L_s+o(1)\). Let \(\gamma=1-\log_2\varphi\). Even counting the actual graph area gives \(D_s\le\gamma\lambda+o(1)\). A strict build requires \(k>7.5+L_s\), hence \(\lambda\le10-k<2.5-L_s\). Combining the three inequalities gives
\[
             D_s \le \frac{2.5\gamma}{1+\gamma/3}+o(1)
                    =0.6936943321\ldots+o(1).
\]
For a strict improvement with fixed slack the uncompressed box satisfies the premise \(w|D|\ge 2H\) of (1), since \(3(k-7.5)>D_s\). The required normalized support is at most \(2^{-(7.5-D_s)T}\). Thus even an exact support calculation paired with a complete raw-prefix rectangle cover in this product charge can certify at most **\(2^{-6.8063056679\ldots T+o(T)}\)** of the first multipliers. This also holds for a subexponential union of such complete alternatives. A hypothetical index giving a positive \(D_s\) at zero posting overhead would instead beat the baseline for *all* multipliers at a sufficiently small cut increment. Designing such a different index remains open. [Fibonacci edge law and both physical orientations](../xsetseed_astra_w20_universal_stride/REPORT.md)

## 3. Two raw bands of the final inverse

Omit the top \(kT\) bits and two raw bands of width \((x+u)T\) starting at \(sT,(s+t)T\), both above \(n-b\). In integer coordinates write \(p=c-s\) and require
\[
                     dJ=A+2^t C\pmod {2^p}.
\]
Here \(d\) is odd with height \(x\), and both numerator blocks have height \(g\). All higher bits of \(J\) are arbitrary. Write each unknown raw digit as \(i_j+d z_j\) with \(0\le i_j<d\). The three product blocks at \(s,s+t,s+2t\) have variable parts
\[
                        A z_0,\qquad C z_0+A z_1,\qquad C z_1 .
\]
The two contributions to the central block share one interval of width \((g+u)T+O(1)\). Put all three blocks below \(2b\). Each then has **one** downward copy. Above \(n-b\), the inverse XOR shift is the identity, so the entire unshifted product is retained in just two raw quotient rays of width \(u\) each.

For each remainder tuple, compute the reference word. Guess each variable block's carry exit and clear its downward copy below \(n-b\), along with the two downward copies of the top hole. On the unshifted high part keep the reference alone. To bound a false label, translate the full raw word by the two signed remainder differences. Starting with the lowest product interval, add a bounded multiple of \(2^{\rm end}\) to change its actual exit to the guessed exit. Each fixed translation permutes full words, and the unshifted part receives only a fixed translation besides the two quotient rays. This costs \(O(d^4)\) possible translations across both branches. The unary \(d^2\) labels per side cancel the two extra raw widths \(x\). Thus the build and candidate exponents are
\[
                          64-k-2u,\qquad 34+3k+5u+3g+4x .                       \tag{4}
\]

For \(0<u\le1\) set \(g=.20u,\ x=.05u,\ t=3u,\ k=7.5-2u+u/40,\ s=54-7.25u\). Split \(A\) into two independent dense digits of heights \(.09u,.09u\) separated by a gap \(.02u\). The third digit \(C\) has height \(.20u\). Choose odd \(A,d\) with \((d,A)=1\). A constant fraction is primitive since the free low interval of \(A\) is wider than \(d\)'s height. Cross-multiplication modulo \(2^p\), with \(x+g<t\) and \(x+g+t<p\), forces \(d'A=dA'\) and \(d'C=dC'\) over the integers. Primitivity recovers the denominator. The actual low-multiplier entropy is \(.43u\), including \(d\), and \(p=2.5+9.225u\). The deficit is **\(2.5+8.795u\)**. The two times are **\(56.5-u/40,\ 56.5-u/8\)**. The constants can be recognized by scanning \(d\) and reading the three digits.

At \(u=1\) the deficit is **11.295**. Both a single lowest modulus of width \(t=3\) and the full literal scalar numerator of height \(3.2\) lie below the previous scalar precision requirements for these same coefficients. The aggregate low-precision scalar family previously approached deficit 2.5 with different promises. This construction reaches that rate with three separated digits. Within the all-below-\(2b\) geometry, the total numerator height is at most \(54-s\), so its deficit is at least \(10-k-x\). Equation (4) requires \(3k+2u+4x\le22.5\), giving at least \(2.5+(2u+x)/3\). Hence \(2.5\) is the infimum for this layout. [Earlier scalar precision cliff](../xsetseed_astra_w19_jointbridge/REPORT.md) · [Separated-digit construction at precision \(b\)](../xsetseed_astra_w20_universal_mult/REPORT.md)

## 4. Full-height joint residuals by dilating the physical interval

Use full precision, \(s=n-2b,\ H=s+b=n-b\), and two raw holes at \(s,H\). Write \(x=x_*+2^s(u+Bv)\), \(w_*=Jx_*\), and \(U=2^{\ell T}-1\) for the integer raw-digit maximum, up to rounding. For \(J=r+BC\bmod B^2\), \(0<r<B\), the high digit of \(w\) is the high reference digit plus \(Cu+rv+c_0\bmod B\), where
\[
                       c_0=\left\lfloor\frac{(w_*\gg s\bmod B)+ru}{B}\right\rfloor
                          \le \left\lceil rU/B\right\rceil .
\]
Above \(H\) the inverse shift is the identity. Below \(H\) allow a single unrestricted integer \(Y<2^H\).

Let \(Q=\lceil\sqrt B\rceil\). Among \(0,r,\ldots,Qr\bmod B\), two fall in one of \(Q\) intervals of width at most \(Q\). Some \(1\le P\le Q\) therefore has \(|e_r|=|\operatorname{center}(Pr,B)|\le Q\), for **every odd \(r\)**. Choose any upper digit with \(|e_C|=|\operatorname{center}(PC,B)|\le Q\). If \(2^v\parallel P\), exactly \(2^v(2\lfloor Q/2^v\rfloor+1)=\Theta(Q)\) digits qualify for large \(b\), including \(C=r\). Choose \(d\) with \(dI=P\bmod N,\ |d|\le2^{21T+O(1)}\). Scaling the physical displacement by \(d\) gives each side the phase \(P\,2^H\lfloor w_*/2^H\rfloor\). Its difference from the true scaled first-shift word consists of
\[
                          PY+2^H\big[e_Cu+e_rv+P c_0\big]\pmod N .
\]
Consequently a **single circular interval** suffices. Its difference radius is \(|d|W+P(2^H-1)+2^H((|e_C|+|e_r|)U+P\lceil rU/B\rceil)\). This absorbs the main digit, spill and carry. Even \(d\) is allowed. The ambient scaled difference is uniform on a subgroup of step \((d,N)\), and the interval radius is at least that step. Taking \(\ell=4.5\), the two exponents are \(64-2\ell=55\) and \(\max(34+21,37+13.5+\ell)=55\).

For fixed \(r,P\), every positive \(d=2^v d_0\) in the height band with \(d_0\) odd gives \(I=(P/2^v)d_0^{-1}\bmod 2^{n-v}\), with all \(v\) higher bits free. Distinct \(d_0\)'s give distinct low inverses. This counts \(\Omega(2^{21T})\) first inverses independently of the choice of \(C\). The even pivot is essential for digits such as \(r=B/2+1\), where \(P=2\) works. For a supplied \(K_1\), scan \(P\le Q\), compute \(d=\operatorname{center}(PK_1,N)\), and test the dilation and both modular residues. The scan costs \(2^{13.5T+O(1)}\).

## 5. Reproduction and verification

Run in this directory with Python 3, a C++20 compiler and GMP. The native programs use word sizes 12–64. Each reduced-width oracle scans every seed forward. Each native oracle traverses the entire specified affine section, inverts the opposite output, and checks the first. The public-matrix checks include singleton, full-fiber and empty lists.

~~~sh
set -eo pipefail
make -j3
python -B verify.py --widths 12 64
python -B catalogue.py --widths 12 64
python -B verify.py --public
python -B verify.py | diff - verification.csv
python -B catalogue.py | diff - catalogue.csv
python -B certify.py | diff - certificates.txt
~~~

| End-to-end suite | Sorted lists matched | Oracle points | Full candidate checks |
|---|---:|---:|---:|
| Two-band final inverse, including signed and overlapping products | 28/28 | 71,557,120 | 56,332,594 |
| Full-height joint digits, distinct upper digits and even dilations | 42/42 | 103,796,736 | 43,039,595 |
| Two-zero, Fibonacci in both orientations, single-lane and constant-block factors | 70/70 | 169,062,400 | 126,933,706 |
| Retained first inverse with unrestricted stride | 14/14 | 33,812,480 | 24,969,123 |
| Published projected, seam and midpoint factors with the retained grid | 16/16 | 35,123,200 | 23,605,778 |
| **Total** | **170/170** | **413,351,936** | **274,880,796** |
| Native subset of the total | 14/14 | 10,747,904 | 288,494 |

The eleven main configurations each ran at every integer width 12–24 and on a native slice. They also checked true unary phases word by word at widths 12 and 13 and on deterministic samples above them. Twelve full-list runs were empty. A further **36/36** sorted lists passed through the two public JSON entry points. The arithmetic checks exhaust 1,022 one-lane carry languages and 8,190 odd residual digits across small moduli. [Main results](verification.csv) · [Catalogue results](catalogue.csv) · [Exact rate and collision checks](certificates.txt)

For an input file with an integer target, \(n\) pairs of row masks and a chart, run the following commands for the main and published-factor reporters respectively. The reproducible constructors show the accepted fields and signed constants. [Instance constructors](verify.py) · [Catalogue constructors](catalogue.py)

~~~sh
python -B solve.py instance.json
python -B catalogue.py catalogue-instance.json
~~~

