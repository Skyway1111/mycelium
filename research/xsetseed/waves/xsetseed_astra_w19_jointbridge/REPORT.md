# Wave 19B — Joint multiplier relations and the scalar precision cliff

The joint coefficient budget rises from \(45.8T\) to **\(46.5T\)**, leaving **\(7.5T\)** to determinant \(54T\). A separate change of digit positions enlarges the independent-digit family by **\(2^{2T+o(T)}\)** for arbitrary first multiplier, stride and observation matrix. On the scalar problem, retaining one arithmetic progression changes the precision threshold from \(2.5T+4x+5g\) to **\(2.5T+4x+3g\)** when \(x,g\) are measured in bits. The infimum over heights remains **\(2.5T\)** for the rank-independent charge proved below. A second rational relation or sufficient observation-kernel dimension gives smaller conditional deficits.

Throughout the rest of the report, **rates and log-heights are divided by \(T=n/64\)**. Thus \(n,a,b,h=n-2b\) have limiting values \(64,30,27,10\). Finite algorithms use the specified rounded shifts. Let \(N=2^n,\ B=2^b,\ I=K_1^{-1},\ J=K_2^{-1}\), \(A_s(u)=u\oplus(u\gg s)\) and \(F(u)=K_2 A_b(K_1 A_a(u))\). Definitions on words use integer bit positions. Numerical inequalities use their rescaled values. The algorithms enumerate every seed for every target. Times include construction and average only over the uniform target. All rows allow arbitrary \(G\) and full-row-rank \(M\) except for the indicated nullity condition.

| Multiplier or observation hypothesis | Result per \(T\) |
|---|---|
| \(dJ=r\bmod 2^p\), \(x=g=1,\ p/T=10\) | Time \(56.45\). At these heights the new limiting multiplier fraction is \(2^{-7.5T+o(T)}\), versus \(2^{-9.5T+o(T)}\) at the previous cliff. |
| Same scalar chart, hole-column nullity \(\nu/T\ge4\) | At \(x=2,g=0.5,p/T=4.25\), deficit **1.75**, time \(56.475\). |
| A scalar certificate on each multiplier | Deficit **2** on \(J\) at time \(56.45\). The conditional infimum tends to zero with a quantified first-multiplier restriction. |
| Two independent dense digits of \(J\), arbitrary \(I\) | Equal-digit endpoint \(11.25\) with **\(12T\)** upper bits of \(J\) free. Limiting fraction **\(2^{-29.5T+o(T)}\)**. |
| \(J=r(1+B)\bmod B^2\), one joint upper relation | Entropy **46.25** at \(g=14.31\) and time **56.48**. Supremum **46.5**. |
| Two dyadic upper remainders, arbitrary observation matrix | The augmented binary quotient reduces the optimized time from \(152/3\) to **50** in the height-8 example. |
| Same upper ray, remainder indexed before lifting, \(\nu/T\ge6.64\) | Entropy \(46.14\), time \(56.47\), quotient length \(1.205T\). |
| Upper relation and a first-inverse relation on the spill | Explicit growing family with **residual height 18**, time **56.4**. Two upper pivots also admit independent height-18 digits on a specified first-multiplier family. |

The hole dictionary costs at most \(2^{32T+O(1)}\) at the reported rate points. The general exponent remains \(113/128\). In particular, a volume guarantee supplies a nonzero lattice vector. A universal argument also needs a usable pivot and a chart for every \(J\). For \(J=1+2^{p-1}\), every odd scalar pivot has \(r-d=2^{p-1}\bmod 2^p\). The \(54T\) upper-ray determinant already presupposes a retained-ray chart. [Wave 18A](../xsetseed_astra_w18_universal_lll/REPORT.md)

## 1. Joining the binary syndrome and the actual residues

For output \(x\), set \(w=Jx,\ y=A_b^{-1}(w)\). Physical pairs satisfy
\(\|I(y_H-y_L)-G\|_N\le W=2(2^{n-a}-1)\). On each branch choose raw output holes of total width \(k_i\) and fix the exterior. Project its binary syndrome modulo the span of the hole columns on **both** branches. If their combined rank is \(R\), put \(\nu=k_L+k_H-R\).

Each exterior emits one or more middle-word anchors and integer residue labels. Precompute one dictionary of hole assignments keyed by their **full binary syndrome and both actual cyclic residues**. For a passing exterior pair, look up the complementary syndrome and the two posted residues together. In particular the label \((u+v)\bmod Q\) costs one alphabet of size \(Q\), also for non-dyadic \(Q\). Check the physical equation and require the two canonical anchors before emission. This gives a unique emission even when several guessed carry blocks pass.

Let \(c=n-\delta\) be the retained precision in bits. Suppose the displacement box modulo \(2^c\) has physical noise \(W'\) and ray radii \(R_j\). Let \(D_i\) count the possible residue labels per exterior, up to constants for a fixed number of windows. Write \(V=(1+W')\prod_j(1+R_j)\). A time bound is

\[
 O^*\left(2^{k_L+k_H}+\sum_{i=L,H}2^{n-k_i}D_i+
 2^\delta V\max(1,D_LD_H2^{-\nu})\right). \tag{1}
\]

For radii $w_0,w_1,\ldots$ and coefficients $1,c_1,\ldots$, reduce the rows $(w_0,c_1 w_1,\ldots)$ and $2^c w_j e_j$ by fixed-dimensional LLL, omitting zero rays. For each reduced row $v$, hash $(v_0/w_0)$ times the physical phase modulo $2^c$ into bins of width at least $\|v\|_1$. True differences lie in equal or adjacent bins. Conversely their rowwise rounding errors are $O(\|v\|_1)$. The cofactor bound and the constant LLL orthogonality defect take these errors back to $O(w_j)$ in each original coordinate, modulo the kernel of the phase map. Thus even a match before the final row checks lies in a constant enlargement of the box. Its volume is \(O(V)\). Independent full middle words have uniform scaled difference modulo \(2^c\). Each actual full pair has one target and the cyclic keys select its true residue labels. Guessed high blocks add only constantly many fixed translations per word. For the cost of empty dictionary lookups, give each compatible exterior pair all \(2^{k_L+k_H}\) raw completions. Its projected binary syndrome occurs with probability \(2^{R-n}\). Incorrect residues require \(O(D_LD_H)\) fixed translations as detailed below. This gives the factor \(D_LD_H2^{-\nu}\) in (1). The implementation stores exterior lists and the hole dictionary. [Fixed-dimensional index proof](../xsetseed_astra_w18_universal_lll/REPORT.md) · [Three-run packing](../xsetseed_astra_w18_automaton_join/REPORT.md) · [Mixed quotient precedent](../xsetseed_astra_w18_coupled_elim/REPORT.md)

For upper remainders, augment the binary syndrome with any directly known linear residue bits before projecting. If the upper digit is $u$ and $2^t$ divides $Q$, its remainder supplies the low $t$ bits of $u$, capped at the digit width. For $u+v$ an even divisor supplies the low XOR bit. With two independent upper pivots both sets of bits are available. If the labels fix $t_i$ independent bits per branch, use the augmented column nullity $\nu_\lambda$ and replace $D_i$ by $D_i/2^{t_i}$ in the false-lookup factor of (1) for these alphabets. Indeed fixing these bits leaves $2^{k_L+k_H-t_L-t_H}$ completions, and each false remainder difference is divisible by its coordinate's binary factor. When both independent divisors are dyadic, every passing prefix lookup has exactly $2^{\nu_\lambda}$ lifts for every matrix. The reporter checks that identity separately from its sorted-list oracle.

## 2. Retaining the upper copy of each scalar interval

Take disjoint raw bands \([s_i,s_i+\ell_i)\) in \([n-b,c)\), potentially different on each branch. Require \(c-s_i\le p\) and \(dJ=r\bmod 2^p\), \(d>0\) odd. Decompose each raw digit as \(i_i+d z_i\), \(0\le i_i<d\). The reference pre-shift word is \(w_* = J(x_*+\sum 2^{s_i}i_i)\), with all raw holes clear in \(x_*\). Modulo \(2^c\), the true value is \(w_*+\sum 2^{s_i}r z_i\). Set \(Z_i=\lfloor(2^{\ell_i}-1)/d\rfloor\). Choose disjoint pre-shift bands of width \(L_i\) with \(2^{L_i}\ge |r|Z_i\), clipping at \(c\).

Above the lowest \(s_i\), the inverse shift is the identity. Retain the reference word there and use one ray \(I2^{s_i}r\) per digit, of radius \(Z_i\) per branch. Below that position erase the downward copies of the pre-shift bands and the top band, using one ordinary ray per run of the union. This distinction saves a full \(g=\log_2|r|/T\) on the unshifted copy.

For each residue vector the carry calculation is exact. At a band with current low block \(v\), the outgoing signed carry is \(\lfloor(v+r z)/2^{L_i}\rfloor\), \(0\le z\le\lfloor(2^{\ell_i}-1-i_i)/d\rfloor\). Away from the precision cap, zero and the far endpoint give every possible exit because the displacement fits one block. Propagate each reachable exit to the next band and discard duplicates. This is an adaptive interval hull with no binary overestimate. For a false residue vector, translate the raw word by \(\sum 2^{s_i}(\hat i_i-i_i)\). In ascending band order, adding a signed multiple of \(2^{s_i+L_i}\) of magnitude at most two changes the actual carry to the guessed one. Each fixed raw or pre-shift translation permutes the word domain. The high retained part acquires only the corresponding fixed translate. This proves the false-label count in (1) with \(D=\prod_i\min(d,2^{\ell_i})\).

The carry also constrains the lift. For guessed exit $e$, intersect $0\le z_i\le Z_i$ with $e2^{L_i}-v\le r z_i<(e+1)2^{L_i}-v$. Each transcript gives a Cartesian product of integer intervals on both branches. Within each binary-syndrome/residue bucket, index the quotient tuple by dyadic rectangles. A point has $O(n)$ dyadic ancestors per coordinate, and each queried interval has $O(n)$ disjoint dyadic pieces. This preserves the polynomial factors in (1) for fixed dimension. The lookup enforces both the residue and every actual carry before expanding any solution of the binary system. Given these data, $w=w_*+\sum 2^{s_i}r z_i\bmod2^c$ is the unique completion of the low modular equation for each raw assignment. Adjacent carry pieces are disjoint even if their cleared anchors coincide.

**Exact precision bound for this charge.** Write \(P=p/T\). In the rank-independent bound, the sharp low-precision cliff is

\[
                         P> 5/2+4x+3g. \tag{2}
\]

For the lower bound, work on either branch. Let \(u=\sum_i(\ell_i-x)_+\), \(L\) be the total productive pre-shift width and \(K\) its width at positions at least \(54\), all in rate units. Construction requires \(\delta+u>7.5\). The top alone forces \(\delta<7.5\), as its copies already cost \(30\) at \(\delta=10\) and are nested. A gain requires a productive band starting below \(54\), since above it both downward copies are full and \(L\ge u\). Such a band cannot saturate to \(c\), since its first copy exceeds \(10-\delta\) and its second fills \(10-\delta\), already taking the candidate exponent past \(56.5\) with the top and retained rays. Hence \(L\ge u+g\). The two copy levels occupy disjoint physical limbs. The available room below \(54\) gives \(K\ge L-P-\delta+10\). Both branches need a productive band, so their combined false-residue charge is at least \(2x\) in (1) when \(\nu=0\). We obtain

\[
 \delta+u\ge7.5,\quad L-u\ge g,\quad K\ge0,\quad
 K-L+P+\delta\ge10,\quad 3\delta+L+u+K+2x\le22.5 .
\]

Adding the five nonnegative margins with weights **\(5,3,1,1,2\)** gives exactly \(P-2.5-4x-3g\). The argument applies to unequal branch masks, any fixed number of these intervals, and exact carry exits. An admissible matrix can make all columns of the two upper \(b\)-bit intervals independent because \(2b<n\).

At the cliff use one band with \(\delta=7.5-g-2x,\ u=g+2x,\ L=g+u,\ \ell=x+u,\ s=54-L\). These cuts attain equality when the bands fit and \(\delta>0\), in particular on a neighborhood of the origin and at \(x=g=1\). With strict precision slack decrease \(\delta\) slightly and increase \(u\) slightly more. Thus the overall determinant-deficit infimum is exactly **\(5/2\)** in this chart. At fixed positive heights the improved cliff buys \(2gT\) bits of multiplier measure. Coprime positive odd \(d,r\) give distinct low residues when \(2d_{\max}r_{\max}<2^p\), by the cross determinant, and a constant fraction are coprime by summing \(1/j^2\) over odd \(j\ge3\). The resulting fraction is \(\Theta(2^{(x+g-P)T})\). The previous charge erased the upper \(L\)-bit digit. With \(u=\ell-f>0\) its posting formula gives \(L\ge u+g\), so the same dual adds \(2g\) to the old required precision in this geometry. At \(x=g=1,P\le11.5\), any improving single band lies in the upper \(b\) bits, where the disjoint-copy calculation applies.

**Conditional bridges.** With \(\nu/T\ge2x\), (1) removes the \(2x\) candidate charge. At \(x=2,g=1/2,\delta=6.9,u=5/8,P=4.25\) the scalar deficit is \(7/4\). Independently, suppose \(d_1 I=r_1\bmod 2^{c-(s-b)}\), of heights \(x_1,g_1\). Split the middle-copy digit by \(d_1\), leaving a remainder of height \(x_1\) and adding \(2^{s-b}|r_1|\lfloor(2^L-1)/d_1\rfloor\) to \(W\). With \(s=c-p\ge2b\), \(L=g+u\), \(L>x_1\), and that noise inside \(W\), the charges are \(64-\delta-u\) and \(34+3\delta+L+u+2x+x_1\), for arbitrary \(M\). The table's example takes \((x,g,x_1,g_1,P,\delta,u)=(.2,.2,.1,4.75,2.4,6.55,1)\). The isolated top-run first-rational absorption would require \(g_1<4.5\) at the balanced cut.

For small fixed \(\rho>0\), set \(x=g=x_1=\rho,\ g_1=4.5+\rho,\ P=14\rho,\ u=5\rho,\ \delta=7.5-5\rho+\rho/6\). The time is \(56.5-\rho/6\) and the scalar deficit is \(12\rho\). The separate first determinant deficit is **\(22.5+12\rho\)**. Replacing \(g_1\) by \(\rho\) also permits two balanced rationals. At actual balanced first-stage Minkowski heights \(x_1=g_1=(27+P)/2\), the denominator exceeds every \(L\le P\) for \(P<27\), so this division removes no digit. The pair of independent scalar congruences has index \(2^{p_1+p_2}\), by the two independent residual coordinates.

## 3. A shorter upper limb frees two multiplier bits per 64

Set \(\delta=0,\ s=h+\tau T\). Free two width-\(\ell T\) raw digits \(u,v\) at \(s,s+b\). The needed expansion is only \(J=A+BC\bmod 2^{n-s}\). The lower limb changes by \(Au\bmod B\) and the shortened upper limb by \(Cu+Av+\lfloor(w_0^*+Au)/B\rfloor\bmod 2^{n-s-b}\). Its true high block and the lower high block each lie within one of their reference blocks for \(L=g+\ell+O(1/T)\). Keep the upper reference digit with its two arithmetic rays. Below the upper limb clear the main \(L\)-bit interval and the spill \(j=(g+\ell+\tau-17)_+\) at bit zero. The two most significant changed pre-shift blocks give those same lower windows after shifting by \(b,2b\). The additional upper carry has constant width at the stated cuts. Fixed shifts of the guessed high blocks give the uniform-pair argument of §1.

In the unsaturated region \(s<b,\ L\le27-\tau\), the two exponents are \(64-2\ell\) and \(34+g+3\ell+j\). Substitution of \(\ell\ge15/4\) proves \(g\le45/4\) and **\(2g+\tau\le49/2\)**. Both are attained in the limit at \(g=11.25,\tau=2\), with strict slack below the boundary. Odd \(A\), signed \(C\), and the upper \(10T+\tau T\) bits are independent. Their fraction is \(\Theta(2^{(2g+\tau-54)T})\). This raises the entropy of the low multiplier family by \(2T\), while its equal-digit height endpoint stays \(11.25T\).

## 4. An upper carry absorbs a joint coefficient

Return to \(s=h-\delta T\) and precision \(c=s+2b\). For \(J=r(1+B)\), the upper ray has coefficient \(I2^{s+b}r\) and variable \(u+v\). The main digit has coefficient \(I2^s\), the upper carry has coefficient \(I2^{s+b}\) with radius \(O(2^{\delta T})\), and the spill has coefficient \(I\). Use the joint relation

\[
 I\{B(Qr-H)-D\}=E\bmod B^2 .
\]

Dividing the upper variable by \(Q\) sends its quotient into the main digit with weight \(D\), the existing upper carry with weight \(H\), and physical noise with weight \(2^sE\). The remainder can stay a ray, undergo secondary division, or enter §1's exact mixed index. For independent \(A,C\), replace \(Qr\) by \(QC-PA\), send \(P\) times the quotient into the \(A\)-ray, and optionally eliminate that second ray. All operations use signed integer division or separate nonnegative branch digits. Neither parity nor coprimality of \(Q\) is required.

Write \(q,d_0,e_0,h_0\) for the heights of \(Q,D,E,H\). Their sum is the normalized log-volume of the coefficient box, and the lattice has index \(B^2\) because the residual coordinate has coefficient one. Without increasing the old radii, their allowances are \(d_0\le g+q,\ e_0\le24+\delta-\ell+q,\ h_0\le\delta-\ell+q\). With a geometric remainder the charges are \(64-2\ell-\delta,\ 34+(g+\ell)+j+2\delta+q\), where \(j=(g+\ell-\delta-17)_+\). At \((g,\delta,\ell,q)=(14.31,.70,3.41,3.34)\), the three allowances are \(17.65,24.63,.63\), giving **46.25**. For fixed \(r,Q,D\) with \(D\) odd, odd \(0<E<B\) is recovered from \(-ID\bmod B\). Then \(H\bmod B\) is recovered from the upper congruence. Varying \(H\) therefore supplies genuinely distinct multipliers at fixed \(r,Q,D\).

Even with wider radii, denote their final heights by \(W_0,M_0,H_0\). The candidate charge is \(\delta+W_0+M_0+H_0+j+q\). For a nonzero carry coefficient the normalized coefficient entropy is at most this charge minus \(\delta+s/T+j+3(\ell-q)\), hence at most **46.5**. Equality is approached at \(g=14.3,\delta=.7,\ell=q=3.4\). The certificate includes a strict family with \(g>14.3,\ell>q\). Entropy here measures the coefficient box. Counting multiplier pairs also requires accounting for degeneracies and repeated descriptions.

For indexed remainders the build adds \(q\), and (1) replaces the geometric remainder price \(q\) by \((2q-\nu/T)_+\). With \(\nu/T\ge2q\), \((14.31,1.80,4.525,3.32)\) gives both charges \(56.47\). Even ideal residue lookups retain the 46.5 ceiling in the range \(g\ge14.3\). Indeed \(2\ell+\delta-q\ge7.5\) and \(g+\ell+j+2\delta\le22.5\) imply \(2g+q\le32\) and \(3\ell\ge g+2q-7.5\ge4q\). The entropy with all three widened radii is at most \(46.5+4q-3\ell-j\). The indexed boundary at \(g=14.3,\ q=3.4,\ \delta=11/6,\ \ell=68/15\) retains a quotient of linear length \(17T/15\). If \(H=0\), omitting that coefficient instead gives entropy at most \(39+2q-j\le45.8\) with either remainder policy, by subtracting the upper-carry width and using the respective build inequality. Two simultaneous upper equations with separate residuals have joint index \(B^4\).

**Two dyadic remainders for every matrix.** For independent $A,C$, use the raw residues of both $u,v$ in the augmented syndrome. A concrete comparison uses $g=8$, $\log_2 Q_A/T=\log_2 Q_C/T=1$, and upper relations whose quotients fit the existing main and noise widths. Such relations hold, for example, for $I=B+1$ with $D_t=Q_t t$ and $E_t=-Q_t t$ for $t=A,C$. Pricing the two remainders geometrically gives charges $64-2\ell-\delta$ and at least $44+\ell+2\delta$. Their optimum is $152/3$ at $\delta=0,\ell=20/3$. With both true dyadic residues indexed the charges become $66-2\ell-\delta$ and at least $42+\ell+2\delta$. Their optimum is **50** at $\delta=0,\ell=8$. Both optima have zero spill and follow by weighting construction and candidates $1:2$. The same two-ray chart realizes the improvement with arbitrary hole-column ranks.

**Height 18.** Let \(v=2^{\lfloor b/3\rfloor},\ c_b=2^{b\bmod3}\), so \(B=c_bv^3\). Choose odd \(k,d_1\) of heights \(0.5,0.2\). Put
\[
 r=v^2-vk+k^2,\quad z=v+k,\quad J=r(1+B)\bmod B^2,\quad
 d_1 I=-z-c_b B k^3\bmod N .
\]
Then \(zr=v^3+k^3\) and \(I(c_bd_1Br-d_1)=z\bmod B^2\). Divide the upper ray by \(c_b d_1\) and the spill by \(d_1\). At \(\delta=0,\ell=3.8\), the spill width is \(4.8\). Both quotient errors fit physical noise \(34\), since \(10+9+3.8-.2<34\) and \(27+1.5+4.8-.2<34\). The surviving main and remainder widths cost \(18+3.8+.2+.2\). Thus construction costs \(56.4\) and candidates \(56.2\). Distinct \(k\) give distinct \(r\), and for fixed \(k\) the odd numerator distinguishes the denominators. The high \(h\) bits of \(J\) are free.

For a simple simultaneous two-ray control take \(I=B+i\) with odd \(|i|\le2^{.25T}\). For each independent \(t=A,C\), use \(I(Bt-it)=-i^2t\bmod B^2\), and absorb the spill \(I[{-}2^{4.8T},2^{4.8T}]\) into noise. Both arbitrary digits of height 18 then give construction \(56.4\), candidates \(56.05\). This particular first multiplier also admits a short top-only calculation. The arbitrary-first-multiplier independent-digit measure comes from §3.

## 5. Reproduction

Run from this directory with Python 3.10+, a C++20 compiler and GMP.

~~~sh
set -eo pipefail
make -j2
python -B verify.py --widths 12 64
python -B verify.py | diff - verification.csv
python -B certify.py | diff - certificate.txt
~~~

All **140** sorted-list comparisons passed. Ten chart configurations each cover every width 12 through 24 over the full seed domain and a native 64-bit section with 17 freely varying left output bits. At native width, the oracle scans every such left output, inverts it, evaluates the physical right branch and checks section membership and the observation. The scalar native row uses the production constants and \(13J=-25\bmod2^{14}\). Total oracle work was **336,814,080** points. Separate public row-mask controls include all 4,096 seeds for zero stride, an empty answer and a nontrivial explicit target. A larger shared-matrix control reports all 262,144 seeds through a range bucket with 128 hole assignments. The finite audits include **44,256** exact carry-projection comparisons and **110,144** asymmetric mask pairs. Across the 140 oracle comparisons, 9 lists were empty and 222 seeds were reported. The rate certificates separately check integer identities and exact rational inequalities. [Verification rows](verification.csv) · [Exact certificate output](certificate.txt)

For supplied constants run `python -B bridge.py input.json`. The top-level keys are `chart`, `rows` (one pair of integer masks per target bit), and integer `target`. The executable prints the sorted seeds. A chart supplies `n,K1,K2,G,kind,sides`. Each side gives `top` and `bands` as start/width pairs. Scalar charts take `d,A` or `scalar_search`. Two-limb charts take `A,C` or `digit_precision`. Optional `tilt_search` and `first_scalar_search` find the upper pivots and the first-inverse relation in supplied integer boxes. Searching \(Q,D,H\) at the 46.25 point costs at most \(2^{21.62T+O(\log n)}\). The two independent pivots admit successive searches. Concrete supplied and searched inputs are exercised in `controls()`. [Compiler](bridge.py) · [Reporter](bridge.cpp) · [Certificate checks](certify.py)
