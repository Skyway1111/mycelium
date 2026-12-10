# Wave 20B — Independent multiplier digits and two successive modular quotients

| Promise or experiment | Result, in units of \(T=n/64\) |
|---|---|
| Three independently chosen separated numerator digits of \(J=K_2^{-1}\), growing odd denominator, arbitrary \(K_1,G,M\) | Limiting odd-multiplier measure **\(2^{-19.5T}\)**, a gain of **\(10T\)** over the Wave 19B independent-digit family. An interior point has measure \(2^{-21.35T+o(T)}\) and time \(56.45T\). |
| Two limbs of \(I=K_1^{-1}\), one retained and one divided, arbitrary \(K_2,G,M\) | **\(2^{-(7.5+\epsilon)T+o(T)}\)** of all odd first multipliers for every fixed \(\epsilon>0\). This counts distinct multipliers. |
| Joint upper-ray relation, arbitrary stride, geometric remainders | The exact infimum of the determinant gap in the shifted box calculation is **\(7.5T\)**. A positive quotient length costs extra. |
| Same joint relation, two zero stride windows, arbitrary observation matrix | At shortened determinant **\(53T\)** the admissible coefficient box has entropy **\(53.7T\)** and time **\(56.4T\)**. A second box gives a usable pivot for all but an exponentially small fraction of first inverses for each fixed height-12 joint digit. |
| Joint upper and spill relations, arbitrary stride and matrix | Residual height **\(18.5625T\)** at time **\(56.4625T\)**. Heights approach **\(18.75T\)**. |
| Scalar relation on each stage, arbitrary stride and matrix | Reusing the first-stage relation on **both** downward copies gives second-stage deficit **\(0.7T\)** at \(x=g=x_1=0.5\) and time **\(56.475T\)**. |
| Native Minecraft constants, 16,384 held-out affine pairs | Best scalar score **0.04675293**. Adding the exact four-bit stride relation gives **0.03826904** with the same unary posting count. |

Limiting rates mean arbitrarily close from the strict side at fixed positive slack. The independent-digit comparison concerns that family. The older low-precision scalar promises already have larger aggregate measure than the two-digit benchmark. The unrestricted all-stride, all-multiplier time remains \(O^*(2^{113n/128})\).

## Model and reporting

Write \(N=2^n,\ B=2^b,\ a=\lfloor(30n+32)/64\rfloor,\ b=\lfloor(27n+32)/64\rfloor\), and \(A_i(u)=u\oplus(u\gg i)\). The mixer is \(F(u)=K_2 A_b(K_1 A_a(u))\). Enumerate all seeds with \(M_L F(u)\oplus M_H F(u+G)=t\). Only the time averages over uniform \(t\). For output \(x\), let \(w=Jx,\ y=A_b^{-1}(w),\ v=Iy\). A physical pair obeys \(\|v_H-v_L-G\|_N\le W=2(2^{n-a}-1)\). Positions and log-radii in rate formulas are divided by \(T\), giving \((n,a,b,n-2b)=(64,30,27,10)\).

At precision \(c=n-k\), anchor each word by clearing the uncertain intervals of \(y\) and retaining the stated arithmetic progressions. A difference box with noise radius \(W'\) and ray radii \(R_i\) costs \(O^*(2^k(1+W')\prod_i(1+R_i))\) in uniform-target checks before any extra residue charge. To index it, scale the rows \((1,C_1,\ldots,C_m),2^c e_i\) by the noise and ray widths and LLL-reduce them. Bin each row's scalar phase in intervals of its row 1-norm. Adjacent bins contain all genuine matches. Cofactors and the bounded orthogonality defect in fixed dimension put every neighbor match in a constant enlargement of the box. Independent uniform full words have uniform scaled difference. Each ordered full pair belongs to precisely one target.

The affine fiber has dimension \(n\). For \(K\) omitted bits per word, each side has a \(K\)-space fixing its exterior. Split off their common directions and join the two private lists per block. This gives \(O^*(2^{n-K})\) postings before unary multiplicity. Deduplicate passing private pairs, expand common directions, invert the left output and check the right output. Singular halves are included. The equivalent whole-output quotient dictionary from Wave 19B handles the older joint charts. The implementation accepts supplied row masks and a target. It timestamps duplicate hits once per block. The Wave 18A reference initializes a bitmap of the private-list length per right record on its hashed path, adding work when matches are sparse.

## 1. Independent digits of the final inverse

Cut off the top \(k\) raw output bits. Set **\(s=c-b\)** and free a second raw band at \(s\), of width \(x+u\). Its digit is \(i+dz\), \(0\le i<d\), where the positive odd \(d\) has height \(x\) and \(z\) has height \(u\). Use

\[
 dJ=A+2^t C\pmod B .
\]

The upper \(n-b\) bits of \(J\) are entirely free. Equivalently there is a full third limb \(BD\) in the expansion modulo \(2^{n-s}\). A separate construction below uses three independently restricted digits *below* \(b\).

The omitted top already clears the two downward intervals \([s,s+k)\) and \([s-b,s-b+k)\). If \(g_0+u\le k\), the changes from \(Az\) and its downward copy fit inside them. A bounded carry out of this block is posted. Place \([s+t,s+t+g_1+u)\) in \([n-b,2b)\), where \(g_0,g_1\) bound the two coefficient heights. Its upper copy stays as the single arithmetic ray \(I2^{s+t}Cz\). It contributes one downward interval of width \(g_1+u\). The rate charges are

\[
 64-k-u,\qquad 34+3k+2u+g_1+2x. \tag{1}
\]

To see the false-label factor, for a guessed remainder translate the full raw word by \(2^s(\hat i-i)\). There are \(O(d)\) fixed translations per side. At each end of a merged product interval, the carry from all lower products has constantly many exits. Fixed increments at those ends take the translated word to the guessed exterior blocks in ascending order. Each fixed translation permutes full words, and changes the retained upper part by only a fixed translate or one of constantly many boundary carries. Restoring the actual interval digits and retained quotient enlarges the same box by a constant. This charges \(O(d^2)\) false cases in the full-pair count. For construction, one factor \(d\) per side cancels the \(x\) additional raw bits. The code partitions \(z\) exactly where a signed floor \(\lfloor(\mathrm{base}_{<e}+S_ez)/2^e\rfloor\) changes. Each endpoint has constantly many breakpoints. One sample per joint interval supplies every possible anchor, including for negative digits.

If \(x+g_0<t\) and \(x+g_1+t<b\) with slack, two descriptions of the same low multiplier give \(d'A=dA'\) and \(d'C=dC'\) as integer identities. Restrict to \(\gcd(d,A)=1\). A constant fraction qualifies when the free contiguous low digit of \(A\) is longer than \(x\). Indeed the union bound over odd common divisors \(j\ge3\) costs at most \(\sum j^{-2}<1\), up to vanishing endpoint errors. Thus the denominator contributes \(xT\) actual bits at fixed numerator heights.

For three restricted digits take \(A=A_0+2^h A_1\), with independent dense intervals of heights 2 and 3.2 separated by a gap of 0.2. At
\((k,u,x,g_0,g_1,t)=(6.55,1,.1,5.4,.35,13)\), the two charges are 56.45 and 56.2. The free low-modulus entropy is \(2+3.2+.35+.1=5.65\), giving deficit **21.35** from modulus 27. The digit at offset 13 exceeds the old equal-digit height cutoff.

For small \(u>0\) take \(k=7.5-.95u,\ x=u/10,\ g_0=7.5-2u,\ g_1=u/3,\ t=13\) and a gap \(u/10\) inside \(A\). Both charges are strict. The deficit is \(19.5+5u/3\). Conversely (1), \(g_0\le k-u\), and \(k+u\ge7.5\) imply \(g_0+g_1+x\le7.5-u-x\). Hence 19.5 is the limiting deficit for these charges. Different lower raw widths on the two sides replace the build gain by the smaller width and the shared box widths by the larger ones. Additional separated digits can occupy the first cleared interval with their gaps charged once.

**The literal shifted two-limb denominator.** Keep the Wave 19B layout with \(\delta=0,\ s=10+\tau<b,\ dJ=A+BC\bmod 2^{64-s}\). Divide both raw digits by \(d\), producing quotient widths \(u_0,u_1\) and two remainders per branch. Put \(U=u_0+u_1\). In the unsaturated regime a common pre-shift extent satisfies \(L\ge\max(g_0+u_0,g_0+u_1,g_1+u_0)\). The charges are \(64-U\) and \(34+L+(s+L-27)_++U+4x\). Hence \(2L+s\le49.5-U-4x\) and \(g_0+g_1\le2L-U\). The full multiplier entropy is at most \(s+x+g_0+g_1\le34.5-3x\). For small \(x\), the boundary \(u_0=u_1=3.75,\ L=15-4x,\ s=12+4x,\ g_0=g_1=L-3.75\) attains equality. The literal denominator costs **\(3xT\)** of optimized measure in this reporter. The gain in (1) comes from aligning the lower product to the already cleared intervals. The divided-limb implementation also accepts unequal raw widths.

## 2. Counting first multipliers through a retained limb

Use only the top \(k\) raw holes. The two missing middle digits have width \(k\) at \(s=10-k\) and \(s+b\). For the first inverse seek

\[
 I(q-Bh)=E\pmod {B^2},\qquad q>0\text{ odd}.
\]

Divide the lower digit by \(q\), retain its remainder, add \(h\) times its quotient to the upper digit, and put \(2^s E\) times the quotient into noise. Choose \(k=7.5+\eta,\ x=7.5-3\eta\). Take \(q,h\) of height \(x\), with \(h\le q\), and \(E\) of height \(24+x\). The upper width stays \(k\) and noise stays at 34 because \(s+k=10\). Build and candidate exponents are both **\(56.5-\eta\)**. Searching the \((q,h)\) box costs \(O^*(2^{2xT})\).

**Distinctness.** Put \(X\asymp2^{xT},\ K\asymp2^{(x-3)T}\). Write \(I=A+B C\), with \(A\) odd in \([0,B)\). Choose primitive \((q,h)\) in the stated ranges and \(0\le j<K\). Exactly one upper digit solves

\[
 qC=Ah-\lfloor Aq/B\rfloor+j\pmod B .
\]

It gives \(E=(Aq\bmod B)+Bj\). For distinct primitive slopes let \(\Delta=q'h-qh'\). A collision requires \(\|A\Delta\|_B\le2X(K+1)\), by cross multiplication and cancellation of the two real terms \(Aqq'/B\). Here \(0<|\Delta|<B\). As \(A\) ranges over odd residues, \(A\Delta\) is uniform on its valuation class. The chance of circular magnitude \(\le D\) is \(O(D/B)\), including zero chance if its valuation step exceeds \(D\). A union bound over the \(O(X^2)\) other slopes excludes only \(O(X^3(K+1)/B)=2^{-12\eta T+o(T)}\) of the \(A\)'s for each slope. Distinct \(j\)'s on one slope always differ. There are \(\Theta(X^2)\) primitive slopes by the same elementary coprimality count.

This proves \(\Theta(BX^2K)\) distinct low first inverses, with the high \(n-2b\) bits free. The fraction of all odd \(K_1\) is \(2^{-(7.5+9\eta)T+o(T)}\). Inversion preserves the count. Even allowing widened noise \(W_0\) and an upper ray of height \(U_0\), the coefficient entropy is at most \(x+U_0+W_0-s-2(k-x)\). The candidate charge is \(k+x+U_0+W_0\), so 46.5 is the sharp entropy supremum for this retained-limb box. At \(b=14\) the independent enumeration found 1,322,087 distinct residues from 1,327,104 descriptions.

## 3. Joint determinant and residual height

For a lower raw start \(s\), cap \(c=64-\delta\), equal raw widths \(\ell\) at \(s,s+b\), and \(J=r(1+B)\bmod 2^{c-s}\), divide the upper variable by \(Q\) of height \(q\). The relation is \(I[B(Qr-H)-D]=E\bmod2^{c-s}\). Write \(z=\ell-q\ge0\). Let \(M_0,H_0,W_0\) be the final main, upper-carry and noise log-radii, and \(j\ge0\) the spill width. The coefficient heights obey \(d\le M_0-z,\ h\le H_0-z,\ e\le W_0-s-z\). The geometric candidate charge is at least \(\delta+M_0+H_0+W_0+q+j\). Subtracting the entropy from determinant \(c-s\) gives

\[
 (c-s)-(q+d+h+e)\ \ge\ 7.5+j+3z. \tag{2}
\]

Each extra independent destination of height \(R\) costs \(R\) and supplies at most \(R-z\) coefficient bits. This covers the tilt from one independent digit into another. The Wave 19B boundary approaches equality, so shifting the modulus alone leaves the **exact geometric infimum 7.5**. This lower bound applies to the stated geometric remainder cost.

**A stride cover closes the gap.** Suppose the stride has zeros on \([0,\lambda)\) and \([a,a+\lambda)\); intervening and higher bits are arbitrary. Write the visible low first-shift word as \(v=X\oplus Y\). On the other branch it is \(X\oplus(Y+c_a)\), \(c_a\in\{0,1\}\), in the same width. Their XOR is one of the \(\lambda+1\) low-prefix masks. Store each left posting once, keyed also by its low \(v\). Probe the possible neighbors on the right. With zero spill and \(\lambda\le s\), the anchor supplies all these bits. For each corrected carry translation in the full-word count, the two scaled words remain independent uniform words. The allowed prefix pairs have density \(O((\lambda+1)2^{-\lambda})\). Conditional on their prefixes the displacement is uniform in one congruence class, and an interval of radius \(W'\ge2^\lambda\) contains \(O(W'/2^\lambda)\) members of that class. Thus the candidate exponent loses \(\lambda/T\) while the build exponent stays fixed.

Take \(\delta=0, s=11, g=12, \ell=3.8,q=3.65,\lambda/T=9\). The main pre-shift extent is \(15.8\), giving zero spill. Set \((M_0,H_0,W_0)=(16,2,43.5)\). The coefficient heights \((q,d,h,e)=(3.65,15.85,1.85,32.35)\) sum to **53.7**, versus **53** determinant. Build and candidates are **56.4** and **56.15**. A useful positive \(Q\) in the specified dyadic band is required. Classical volume alone also allows a zero pivot or a much shorter pivot. The zero-window promise is essential to this calculation.

**A usable pivot for almost every first multiplier.** Keep the same stride and cuts and fix any odd \(r\) between \(2^{12T-1}\) and \(2^{12T}\). Choose coefficient heights \((q,d,h,e)=(3.65,15.85,1.85,31.70)\). Their sum is **53.05**, so pigeonholing the nonnegative coefficient box modulo \(2^{53T+O(1)}\) gives a nonzero signed relation for every \(I\). For a putative relation with \(|Q|\le2^{3.55T}\), put \(S=B(Qr-H)-D\). A nonzero triple has \(0<|S|<2^{53T}\): an integer zero would first force \(D=0\) since \(|D|<B\), then \(Qr=H\), impossible for nonzero \(Q\) because \(|H|<r\). For uniform odd \(I\), the valuation-class argument of §2 bounds the probability of \(\|IS\|\le2^{31.70T}\) by \(O(2^{(31.70-53)T})\). Summing over the small triples gives **\(2^{-0.05T+O(1)}\)**. The all-zero triple forces zero residual. Outside this exceptional set, take the sign of the pigeonhole vector so \(Q>0\). Its quotient height is at most \(3.8-3.55=.25\). The worst noise, main and upper-carry heights are 42.95, 16.10 and 2.10, giving candidate exponent **55.8** and total **56.4**. A deterministic scan of \(Q,D,H\) costs at most \(2^{21.35T+O(1)}\). The verifier searches the certificate boxes on every width, including the native slice.

**Two modular equations.** For independent \(A,C\) let both upper equations use the same main coefficient \(D\), with residuals \(E_A,E_C\). Their lower \(b\) bits must agree. Parameterize \(E_C=E_A+B e'\). At precision \(p=c-s>b\) the integer lattice in these coordinates has index **\(2^{2p-b}\)**. Subtracting and dividing the second row by \(B\) leaves moduli \(2^p,2^{p-b}\), with separate unit residual coordinates. If \(|E_A|,|E_C|<B/2\), then \(e'=0\), and oddness of \(I\) gives \(Q_A A-H_A=Q_C C-H_C\bmod2^{p-b}\). The reporter exercises two live pivots with this common residual using \(A=5r+2,C=3r+1\). Counting two independent full residuals in this parameterization would overstate the available volume.

**Increasing the height.** Keep \(s=10,\delta=0\). Choose a fixed power of two \(m\), \(V=2^{\lceil b/m\rceil}\), and a small odd \(k_0<V\). Factor \(V^m-k_0^m=zr\) by assigning \(V-k_0,V+k_0,V^2+k_0^2,\ldots,V^{m/2}+k_0^{m/2}\) to the two factors. Every split degree is available. For a growing odd \(d_1\), set

\[
 d_1 I=-z+B k_0^m\pmod N,\qquad J=r(1+B)\pmod {B^2}.
\]

Since \(B\mid V^m\), **\(I(d_1Br-d_1)=z\bmod B^2\)**. Divide the upper ray and the spill by \(d_1\). For \(m=16\) give \(z\) degrees 1 and 4, hence \(r\) degree 11 and height \(g=297/16\). At \(\ell=3.8,\ \log_2 d_1/T=\log_2 k_0/T=.05\), the spill is \(j=g+\ell-17=5.3625\). The two errors have heights at most \(10+(27-g)+\ell-.05\) and \(27+.8+j-.05\), both below 34. The charges are 56.4 and **56.4625**. Choose larger fixed dyadic \(m\) to approach any desired degree fraction, and decrease the parameter heights with the remaining slack. In this full-precision chart retaining the main interval geometrically forces \(34+g+\ell\le56.5\) and \(2\ell\ge7.5\). Its exact height supremum is **18.75**. A separate native instance has \(z=293,r=458081,zr=B+5\) and two productive divisions.

## 4. The scalar precision cliff

Let \(dJ=r\bmod2^p\), \(P=p/T\), and set \(s=c-P\) in rate units, with \(s\ge54\). A raw interval of width \(x+u\) has quotient height \(u\) and pre-shift width \(L=g+u<P\). The two downward copies have width \(L\) at \(s-2b,s-b\). The upper ray is \(I2^s r\) on the quotient.

Use a first inverse satisfying

\[
 I(d_1-Br h)=E_0+2^{b+p}E_1\pmod {2^{2b+p}}. \tag{3}
\]

Dividing the lower copy by \(d_1\) sends \(rh\) times its quotient into the middle copy and adds \(2^{s-2b}(E_0+2^{b+p}E_1)\) times that quotient to noise. Divide the *updated* middle copy by the same \(d_1\). Its higher residual vanishes modulo the word precision. It adds \(2^{s-b}E_0\) times its quotient to noise and sends \(h\) times its quotient into the existing upper ray. Write \(x_1=\log_2 d_1/T<L\). Require \(\log_2|h|/T+L-x_1\le u\), which also gives \(\log_2|rh|/T\le x_1\). If the two errors fit the 34-bit-rate noise, the charges are

\[
 64-k-u,\qquad 34+3k+u+2x+2x_1. \tag{4}
\]

At \(x=g=x_1=.5, h=1, u=1.1, k=6.425,P=1.7\), allow independent heights 4 and 2 on \(E_0,E_1\), with \(E_0\) odd. The two noise heights are 33.675 and 33.975. The charges are 56.475 and 56.375, and the second determinant deficit \(P-x-g\) is **0.7**. Equation (3) allows arbitrary higher first-inverse bits and can be constructed by odd modular inversion. Its price is substantial. At this point the first relation has determinant \(55.7T\) and at most \((.5+4+2)T=6.5T\) coefficient entropy at fixed \(r,h\), for a first-stage box deficit of **49.2T**. This comparison strengthens the condition on \(I\) as it lowers the required precision on \(J\).

More generally take \(x=g=x_1=\rho, h=1, u=2\rho+\eta, k=7.5-u+\eta/4, P=3\rho+2\eta\) for small positive \(\rho,\eta\). The deficit approaches \(\rho\) as \(\eta\downarrow0\) at fixed heights. With one downward copy left geometric, the Wave 19B charge in the same separated geometry requires \(u>g+2x+x_1=4\rho\), hence deficit at least \(3\rho\). Both constructions have zero infimum if all coefficient heights may vanish in rate units.

**Single-stage boundary.** If a supplied scalar relation covers the full productive band and \(P<2.5\), a top cut with \(k<7.5\) forces \(s\ge c-P>54\). Moving the raw band below \(n-b=37\) then requires representing the unknown higher part of \(dJ\). Clearing its unrestricted tail \([s+p,n)\) would already clear over \(24.5T\) bits in the first downward copy below 37, for a charge exceeding \(58.5T\) with physical noise alone. The independent-digit result works because that tail has additional structure. Adaptive addition hulls use two carries for a prescribed translation. For an arbitrary incoming carry on a block of width \(w\), two pairs with the same outgoing carry satisfy \(r(x-x')=d(y-y')\). For primitive \((d,r)\) with \(\max(d,|r|)\ge2^w\), this forces equality of the two pairs. In particular *every* one- or two-bit exit class is a singleton once the larger coefficient is at least four. At a prefix shorter than its bit height, changing the framing cannot merge full exits. The checker compares adaptive one/two-bit scans with direct exact carries. For the actual production relation \(13w=-25x\), an unpinned six-bit digit has **38** distinct integer exits \((-25x-13w)/64\). Applying the two-state translation recurrence directly would lose exits. Neither this control nor (2) excludes a different global index. The arbitrary-\(K_1\), arbitrary-\(G\), rank-independent **2.5** single-stage deficit remains open outside the previously certified chart.

## 5. Production filtering and exact verification

The calibration and holdout are the original deterministic Wave 18A sections, generated by its sampling routine with seeds 180718 and 180719. Calibration uses 512 pairs. Holdout uses eight planted sections of 2,048 pairs each with the production \((K_1,K_2,G)\). The **4,082 settings** comprised eight top cuts, 2,015 retained-scalar settings, 1,844 shifted two-limb settings and 215 split-numerator settings. Each family and cover choice was selected on calibration by unit work, then posting count and lexicographic parameters. The score is \((\text{passing pairs}+\text{total unary postings}/2^{\text{raw hole count}})/\text{pairs}\).

| Calibrated family | Held-out passing pairs | Held-out total postings | Unit work |
|---|---:|---:|---:|
| Top cut, six holes | 254 | 32,768 | 0.04675293 |
| Retained scalar, best cut, same six contiguous holes | 254 | 32,768 | 0.04675293 |
| Retained scalar with a separated raw band | 126 | 65,536 | 0.07019043 |
| Separated band, growing-denominator construction with a live quotient | 1,606 | 114,776 | 0.20748138 |
| Wave 19 shifted point, \(s=12,\ell_0=\ell_1=4\) on each branch | 16,384 | 32,768 | 1.00781250 |
| Split numerator, best tested cut | 16,384 | 159,032 | 1.00118488 |
| Top or best retained scalar, exact four-bit stride cover | **115** | **32,768** | **0.03826904** |

For the finite cover, write \(X=u\bmod 2^m\), \(Y=(u\gg a)\bmod2^m\). The incoming low carry is zero. For fixed \(X\), the carry into \(a\) ranges from its value with intervening bits all zero to its value with those bits all one. Enumerate both endpoints and all \(X,Y\). Exactly 118 of 256 low-word pairs pass at \(m=4\). Each arithmetic cell stores one bit mask of its occupied left prefixes and one list per occupied prefix. A right lookup intersects that mask with a precomputed allowed-neighbor mask before reporting. A posting is stored once. The measured improvement is **18.15% in unit work** and **54.72% in proposals**. GPU throughput and full-domain wall time remain unmeasured.

All **196/196 sorted seed lists** matched independent enumeration over **558,964,736 oracle points**. Fourteen configurations each ran at every integer width 12 through 24 on the entire seed domain, and on 64-bit sections totaling 89,260,032 points. The native affine sections invert the opposite output and test every member. Native output-mask sections exhaust all allowed left outputs. The suites include production constants, negative digits, unequal branch widths, duplicated observation halves, singular halves, uniform and planted targets, and 21 empty lists. Fourteen additional supplied-matrix comparisons returned exactly all 4,096 seeds or the empty list. All 14 chart configurations also returned the unique seed through the public JSON entry point on a left-only observation. Coefficient identities at larger integer precisions and finite collision censuses are separate from the oracle totals.

From this directory with Python 3.10+, NumPy, a C++20 compiler and GMP, run

~~~sh
set -eo pipefail
make -j3
python -B verify20.py --widths 12 64
python -B verify20.py | diff - verification.csv
python -B certify.py | diff - certificate.txt
python -B production.py | diff - production.csv
~~~

The exact coefficient and carry checks are in `certificate.txt`. For a supplied system run `python -B charts.py input.json`. The input contains `chart`, `rows` (one pair of integer masks per equation) and integer `target`. The chart constructors in `verify20.py` give executable examples. The reporter prints sorted seeds. Its native word range is 12 through 64. The rate proofs use fixed-dimensional integer arithmetic at growing widths.
