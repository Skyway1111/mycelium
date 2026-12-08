# Wave 18A · Short lattice relations with growing coefficients

A joint relation between the two multipliers gives **\(2^{56n/64+O(\log n)}\)** mean time on a family with final-inverse residual height \(15.5n/64\), beyond the previous \(14.3n/64\) cutoff. A separate, single-multiplier construction admits **two independent dense digits** of height up to \((11.25-\epsilon)n/64\) each. Its fraction of all odd final multipliers approaches \(2^{-31.5n/64}\) in exponential rate. The earlier polynomial-generator class has rate \(2^{-39.7n/64+o(n)}\). The unrestricted bound is still \(113/128\).

Let \(T=n/64,\ N=2^n,\ B=2^b,\ h=n-2b\), with the canonical rounded \(a,b\). Put \(I=K_1^{-1}, J=K_2^{-1}, A_s(u)=u\oplus(u\gg s),Y(x)=A_b^{-1}(Jx)\). Both shifts invert by iterated right shifts. Each method lists every seed for every target, arbitrary stride and every full-row-rank matrix. Costs include construction and average over a uniform target. In rate calculations, lengths, log-heights and exponents are measured **in units of \(T\)**, so \((n,a,b,h)=(64,30,27,10)\). Strict inequalities require fixed linear slack. Finite bounds below use actual integer quantities.

| Promise | Constructive result |
|---|---|
| \((d+cB)J=r\bmod B^2\), \(d>0\) odd, \(x=\log d,\ y=\log\max(1,|c|),\ g=\log|r|,\ z=(y-x)_+\), in rate units | Strict improvement when **\(g+2z+4x<15\)** and **\(5g+8z+12x<71.5\)**. Includes growing \(H\) and \(R\) in \((B-H)J=R\). |
| \(J=A+BC\bmod B^2\), independently chosen signed digits of height \(g\) | **\(g<11.25\)**. At \(g=10\), time \(2^{56T+O(\log n)}\). |
| \(dJ=r\bmod 2^b\), both heights growing | Saving \((60-4x-3g)/5\) below \(64\) when **\(4x+3g<22.5\)**. At \(x=g=3\), time \(2^{56.2T+O(\log n)}\), with the upper \(37T\) bits free. |
| \(J=r(1+B),\ I(Br-1)=E\bmod B^2\) | Every \(g<16\) is attainable with a sufficiently short \(E\). At \(g=15.5,\ \log |E|=19T\), time \(2^{56T+O(\log n)}\). In forward constants the joint equation is \(B-K_2=E K_1K_2\bmod B^2\). |
| \(J=A+BC,\ I(BC-1)=E\bmod B^2\) | Both independent digits can have height \(14T\) at time \(2^{(394/7)T+O(\log n)}\), with \(\log |E|\le19T\). |

## 1. The join and the information in a short vector

On a physical pair, \(\|I(Y_H-Y_L)-G\|_N\le W=2(2^{n-a}-1)\). Each first shift changes only the low \(n-a\) bits. On the affine target fiber, choose \(k\) kernel directions fixing each word's exterior outside a \(k\)-bit mask. Both spaces exist by rank-nullity. Split their common \(c_0\) directions and extend to a basis. There are \(2^{n-2k+c_0}\) blocks with two private lists of \(2^{k-c_0}\) records. After joining compatible records, expand the \(2^{c_0}\) shared directions, invert the left word and evaluate the right branch. Deduplicating record pairs within a block emits each seed once. Each full ordered pair of output words has weight \(1/N\) in the mean, including with singular matrix halves.

The index tests a cyclic box \([-W,W]+\sum_i q_i[-U_i,U_i]\bmod m\) in fixed dimension. For completeness, scale the rows \((1,q_1,\ldots,q_j),m e_1,\ldots,m e_j\) by the positive column widths \(D=\operatorname{diag}(W,U_1,\ldots,U_j)\). Drop zero rays. LLL-reduce the resulting row basis to \(L\). On row \(v\), hash the phase \((v_0/W)z\bmod m\) into dyadic bins of width at least \(\|v\|_1\), omitting a saturated axis. A true difference passes the row's circular inequality and adjacent bins suffice. Conversely a hit gives \(L D^{-1}(z,0,\ldots)^t/m\) within \(O(\|v\|_1/m)\) of an integer on each row. Subtracting its rounded integer vector and applying \(mD L^{-1}\) leaves coordinates within constant multiples of the given widths, by cofactors and the fixed-dimensional LLL orthogonality-defect bound. The subtracted vector belongs to the integral kernel of the box map, by evaluating it against the original rows. For index rank \(t=j+1\), \(K_t=\lceil4t^{3/2}2^{t(t-1)/4}\rceil\) suffices even for adjacent-bin candidates before the row checks. Indeed their row errors are at most four times the normalized row widths. Size reduction and the Lovász inequality give \(\|b_i\|^2\le2^i\|b_i^*\|^2\) for zero-based rows, so the orthogonality defect is at most \(2^{t(t-1)/4}\). Bounding each cofactor by the product of the other row norms gives the displayed factor. Restoring another true difference adds at most one to each radius multiplier. Setup is polynomial in the word size for fixed dimension, with a constant number of probes per record. [Previous chart and index proofs](../xsetseed_astra_w13_fullcube/REPORT.md)

Minkowski gives a nonzero vector in the coefficient box (or directly pigeonhole \(\prod_i(\lfloor H_i\rfloor+1)\) residue sums, including the residual coordinate). A volume guarantee alone leaves two issues. Shifts may have a short **integer identity**, such as \(8\,2^{27}-2^{30}=0\). A nonzero combined denominator may also be even. Dividing by its common power of two with the residue consumes that many precision bits. For instance \(J=1+2^{p-1}\) forces \(|r-d|\ge2^{p-1}\) for every odd scalar pivot \(d\) and signed representative \(r\). A determinant argument cannot impose a prescribed unit pivot. Even when an odd pivot exists, its radix carries and the size of the observable digit windows enter the running time.

## 2. A retained upper digit for growing denominators

Write \((d+Bc)J=r\bmod B^2\). Multiplying the equation by \(-1\) normalizes the sign of \(d\). Choose \(0\le\delta\le h,\ s=h-\delta,\ m=2^{n-\delta}\). Free the top \(\delta\) output bits and two digits \(u,v\in[0,U]\), \(U=2^\ell-1\), starting at \(s,s+b\). Let \(x_*\) have the three holes clear. Decompose
\[
 u=i+dz,\qquad v=j+cz+dt,\qquad 0\le i,j<d .
\]
Ordinary Euclidean division makes this unique, also for negative \(c,t\). Relative to \(x_{ij}=x_*+2^s(i+Bj)\), the change of \(Jx\) above bit \(s\) is **\(r(z+Bt)\bmod B^2\)**. This removes the denominator without multiplying the physical noise by \(d^2\).

Define \(Z=\lfloor U/d\rfloor\), \(V=\max_{v=0,U; z=0,Z}|\lfloor(v-cz)/d\rfloor|\), \(q_*=\lceil |r|Z/B\rceil\), and choose \(D=2^L\) to cover \(\max(2^\delta,|r|Z,|r|V+q_*)\), rounding upwards and capping at \(B\). Write \(j_*=(s+L-b)_+\). Stars below denote the two \(b\)-bit limbs of \(Jx_{ij}\) above bit \(s\). The true limbs obey
\[
 w_0=w_0^*+rz\pmod B,\qquad
 w_1=w_1^*+rt+q\pmod B,\qquad
 q=\lfloor(w_0^*+rz)/B\rfloor,\quad |q|\le q_*.
\]
When \(L<b\), each true high block \(\lfloor w_i/D\rfloor\) differs from the corresponding starred block by at most one modulo \(B/D\). At \(L=b\) there is just one block. Guess both blocks. Build a pre-shift word with those high blocks, zero low blocks, the known low \(s\) bits and zero top. Undo \(A_b\). Below \(s+b\) clear \([s,s+L)\) and \([0,j_*)\) and replace the upper limb by \(w_1^*\). This is the anchor. To check the two lower windows, shift the two missing blocks down by \(0,b,2b\) and intersect with \([0,s+b)\). The top digit's copies lie inside the same windows since \(L\ge\delta\). In the upper limb the true value is \(w_1\oplus w_2\) with \(w_2<2^\delta\).

The resulting product of three physical digit coordinates is packed through the single scaled phase \(I C\bmod m\). The exact difference box for true labels has noise \(W\) and the generator-radius pairs given by
\[
 (I2^s,D-1),\quad(I,2^{j_*}-1),\quad
 (I2^{s+b}r,2V),\quad(I2^{s+b},2(q_*+2^\delta-1)).
 \tag{1}
\]
Reducing the product to one phase retains the upper arithmetic progression. In particular its price is \(V+1\), even for very large \(|r|\). This is the three-run packing ingredient combined with the retained limb. [Three-run displacement packing](../xsetseed_astra_w17_3listcarry/REPORT.md) · [Polynomial-generator chart](../xsetseed_astra_w15_crossjoin/REPORT.md)

**False labels.** For a physical word charged to a guessed residue pair \((\hat i,\hat j)\), translate the whole raw word by \(2^s[(\hat i-i)+B(\hat j-j)]\). There are \((2d-1)^2\) fixed translations per branch, and each determines the guessed pair for a given word. The translated word has the same \(z,t\) relative to the guessed base. Its true high blocks are within one of the guessed base blocks. Move each high block cyclically to the guessed block, preserving all lower bits. Each limb has at most five possible increments, and each fixed increment is a permutation. Undo the shift. Its restored lower bits agree outside the cleared windows, and the restored upper limb has only one extra fixed translate \(2^{s+b}D\,\Delta\beta_1\) in addition to (1). For each fixed choice both transformed full middle words remain independent and uniform on the ambient product. Their scaled difference is uniform modulo \(m\). A reported pair consequently has probability at most a constant times the enlarged box volume over \(m\). The two branches together need at most \((2d-1)^4 5^4\) translation choices. This charges guesses before filtering and shared completions.

It follows that the exact finite **upper charge** is
\[
 O^*\left(2^{n-2\ell-\delta}d^2+
  2^\delta d^4 (W+1)2^{L+j_*}(1+V)(1+q_*+2^\delta)\right).
 \tag{2}
\]
Widths of unit radii change absolute constants. One can always cap by enumerating the domain. The optimization below applies to this certificate.

Certificates can be discovered from the constants. Scan odd denominators and signed upper coefficients inside dyadic height bounds and take the centered residual. The retained scan needs \(O^*(2^{(x+y)T})\) trials. For (3), a strictly improving cut has \(x<11.25\), so all scalar denominators and precisions can also be scanned inside the solver budget. The independent digits are read directly. For the joint search below, scan \(Q,D\) and evaluate the centered \(E\) with one multiplication per pair. For the stated examples and the \(45.8T\) joint window these searches fit the reporting exponent, including a preceding retained-certificate search (there \(d=1,c=-1\)). [Certificate search](discover.py)

**The feasible region.** Set \(v=\ell-x+z,\ z=(y-x)_+\) in rate units. At the useful cuts \(\ell\ge x,\ L=\max(\delta,g+v)\le b,\ q_*=O(1)\). The exponents in (2) are \(64-2(\ell-x)-\delta\) and \(34+L+j_*+v+2\delta+4x\). To test the \(56.5\) boundary take \(\ell-x=(7.5-\delta)/2\). Using \(L\ge g+v\), the remaining condition is
\[
 g+2z+4x+\delta+(g+z-13.25-1.5\delta)_+<15 .
\]
The minimum occurs at \(\delta=\tfrac23(g+z-13.25)_+\), giving the two inequalities in the summary. At those cuts \(0\le\delta\le0.7,\ L=g+v\ge\delta,\ L<b\). They are attained with an arbitrarily small increase in \(\ell\) under strict slack. Cuts with \(\ell<x\) buy no saving from the lower digits under the residue-posting charge. If \(\delta\ge7.5\), the two top-copy errors alone in (2) together with \(L\ge\delta\) rule out improvement. A saturated \(L=b\) also loses. This proves exactness **for this height-only charge**. The supremum of \(x+y+g\) is \(14.3\), since \(x+y\le2x+z\) and \(5g+8z+12x\le71.5\). At precision \(54T\) the exact determinant-budget gap is **\(39.7T\)**. With three equal heights the cutoff is \(3T\), a \(15T\) height gap to the balanced \(18T\). Three or more terms above offset \(b\) can be folded into the actual signed \(c=\sum_{s_i\ge b} h_i2^{s_i-b}\) whenever no tap lies strictly between zero and \(b\). This prices cancellations exactly before applying the height bound.

For \((B-H)J=R\), take \(d=H,c=-1,r=-R\) for positive odd \(H\). The cut \(x=0.5,g=12,\delta=0,\ell=4.5\) gives exponent \(56\). For positive odd \(H,R\) in these height ranges the fraction of odd multipliers is \(\Theta(2^{(x+g-54)T})\). Indeed if two fractions agree modulo \(B^2\), their cross-products \(RH'\) and \(R'H\) agree modulo \(B\). Both are smaller than \(B/2\), so they agree as integers. It follows that \(R=R'\bmod B\) and both parameters coincide. The same calculation excludes every polynomial-value competing \(H'\) at the previous \(14.3T\) cutoff for this example, allowing signed residuals. All top \(h\) bits are free.

**Independent digits.** When \(J=A+BC\bmod B^2\), no residue guesses are needed. The two limb changes are \(Au\) and \(Cu+Av+q\), where \(q=\lfloor(w_0^*+Au)/B\rfloor\). Use \(q_*=\lceil |A|U/B\rceil\), choose \(2^L\) to cover \((|A|+|C|)U+q_*\) and \(2^\delta\), and replace the third ray of (1) by rays with coefficients \(I2^{s+b}C,I2^{s+b}A\), each of radius \(U\). The preceding proof applies with \(d=1\). At \(\delta=0\) and \(g\) near the cutoff, \(L=\ell+g,\ j_*=0\), giving exponents \(64-2\ell,34+3\ell+g\). Taking \(\ell=(30-g)/5\) proves the stated \(11.25\) boundary. Under the same two-ray charge, \(2\ell+\delta\ge7.5\) implies \(3\ell+g+2\delta\ge11.25+g\), so varying \(\delta\) cannot raise it. For smaller \(g\), weakening the promise or the same cut with its spill check suffices. Odd \(A\) and unrestricted \(C\) uniquely specify the low \(2b\) bits, giving fraction \(\Theta(2^{(2g-54)T})\). At the old polynomial \(H\), a small \((B-H)J\) forces \(A=HC\) on these two positive short digits, except for bounded sign conventions. Only an exponentially small fraction satisfies that condition.

## 3. A scalar rational at arbitrary precision

Let \(dJ=r\bmod 2^p\), \(d>0\) odd. For a promise \(QK_2=P\), use \(d=P,r=Q\) after sign normalization. Choose a top hole of width \(\delta\), a lower raw interval \([s,s+\ell)\) and a lower pre-shift interval \([s,s+L)\), both below \(D_0=n-\delta\). Require \(D_0-s\le p\). Let \(E\) be the union of the pre-shift intervals (including the top) shifted down by \(0,b,2b\) and clipped to the word. Put \(e=|E|, k=\ell+\delta\). The charged exponent, up to an additive constant, is
\[
 \max(n-k+f,\ n-a+e+2f),\qquad
 f=\min\{\ell,\ \log_2(1+d+|r|2^{\ell-L})\}.                    \tag{3}
\]
Minimizing (3) over the four integer endpoints gives an explicit polynomial-size curve in \((\log d,\log|r|,p)\). It includes high-prefix freedom and unequal raw and pre-shift window widths.

**Proof.** In an exterior, split the free raw digit as \(u=i+d t\). For each \(i<\min(d,2^\ell)\), the pre-shift digit above \(s\), modulo \(2^{D_0-s}\), varies in an ordinary progression of step \(r\), translated by the known \(J(x_*+2^si)\). Listing its occupied aligned width-\(L\) blocks costs \(O(1+|r|2^{\ell-L}/d)\) per residue when \(|r|\le2^L\). For larger steps, enumerate the progression. Negative steps and wraps give the same counts. The resulting pre-shift exterior edges are exact. In reverse the roles of \(d,r\) and \(\ell,L\) exchange. Each cleared middle anchor has \(2^{e-(\delta+L)}\) possible pre-shift exteriors, by invertibility of \(A_b\) and the definition of the downward closure. Its number of adjacent raw exteriors, multiplied by \(2^{k-e}\), is therefore at most a constant times
\[
 2^{\ell-L}\min(2^L,\ 1+|r|+d2^{L-\ell})=O(2^f).
\]
Clear \(E\) and use one digit ray \(I2^i\) of radius \(2^w-1\) per run \([i,i+w)\). A passing anchor pair still lies in the enlarged box after arbitrary restoration, of which there are \(2^{2e}\) per pair. Independent middle words have uniform scaled difference. Multiply the passing fraction \(O(2^{e-a})\) by at most \((2^e O(2^f))^2\) adjacent full raw pairs per cleared pair and divide by \(N\) for the target. The two list builds cost \(O^*(2^{n-k+f})\). This proves (3).

At \(p\ge b\), choose \(s=n-b-\delta,L=\delta\). The top and lower copy close to exactly \(3\delta\) bits for \(\delta\le h\). For a strict improvement the lower interval must save something after posting, so \(f<\ell\). Increasing \(\ell\) until \(\ell=\delta+x-g\) improves the first term at fixed second-term cost. Beyond this point the first-term saving is constant. Balance \(2\delta-g=30-3\delta-2x\). This gives the scalar summary row, with its stated cuts valid throughout that row's strict region. The minimum determinant deficit at \(p=b\) in this aligned construction is **\(19.5T\)**. Coprime odd pairs in the height rectangle specify \(\Theta(2^{(x+g)T})\) distinct low residues if \(2d_{\max}|r|_{\max}<2^p\), by the ordinary cross determinant. A constant fraction of the pairs are coprime because the odd pairs have density \(1/4\) and \(\sum_{k\ge3,\ k\rm\ odd}1/k^2<1/4\) bounds the density with an odd common divisor (compare \(1/(k^2-1)\) and telescope). Thus the fraction of all odd multipliers is \(\Theta(2^{(x+g)T-p})\).

**The low-precision endpoint.** Write \(P=p/T\). At the cliff \(s=2b-L\), \(e=3\delta+2L\). The strict inequalities with \(\ell=L+x-g\) are \(\delta+L-g>7.5,\ 3\delta+2L+2x<22.5,\ 10-\delta+L\le P\). Thus \(x+g<3.75,\ P>2.5+4x+5g\) suffice. Choose \(\delta\) strictly between \(\max(0,(17.5+g-P)/2)\) and \(7.5-2x-2g\), then take \(L\) just above \(7.5+g-\delta\). All bands fit and the two lower copies are disjoint from the top copies.

Over **all** single-lower-interval cuts in (3), the infimum deficit \(P-x-g\) is exactly **2.5**. To see necessity suppose the deficit is at most 2.5. Success requires \(\delta<7.5,\ f<\ell,\ f\ge x,\ L>7.5+g-\delta\). Indeed the top alone has union width \(3\delta\) up to \(\delta=h\), and width at least \(3h\) afterwards. The lower pre-shift band is disjoint from the physical top, giving \(e\ge\delta+L\). Consequently \(g+2x<15\), \(P<17.5\) and \(s>39\). Its first two copies therefore miss all top copies and each other. If \(s\ge54\), its third full copy is also disjoint and the candidate budget fails. Otherwise the third copy adds \((s+L-54)_+\). Using \(s\ge64-\delta-P\) gives both \(e\ge3\delta+2L\) and \(e\ge2\delta+3L+10-P\). Substitution gives \(\delta<7.5-2x-2g\) and then \(P>2.5+4x+5g\), a contradiction. The cliff construction approaches the deficit as both heights tend to zero. Any improvement here for the determinant-scale ensemble must save at least this much over the posting or support charges in (3).

## 4. A joint coefficient can remove an entire upper ray

Given an upper ray with coefficient \(I2^{s+b}C\) and signed variable \(|t|\le V_0\), choose \(Q\ge1,D\in\mathbb Z\), and compute the centered \(E=I(QBC-D)\bmod B^2\). Write \(t=Qz+j\) by division toward zero. In (1) keep the same upper coefficient with radius \(\min(Q-1,V_0)\), increase the main digit radius by \(|D|\lfloor V_0/Q\rfloor\), and increase \(W\) by \(2^s|E|\lfloor V_0/Q\rfloor\). This follows from
\[
 I2^{s+b}Ct=I2^{s+b}Cj+I2^sDz+2^sEz \pmod {2^{s+2b}}.
\]
The proof for false labels in §2 uses only fixed translations and additions of constant multiples of the same box. It applies verbatim to these three new radii. The compiler performs the division using integer radii, including for even \(Q\). This uses an actual joint congruence anchored on a physical ray.

For \(J=r(1+B)\), the unmerged upper variable is the difference of \(u+v\) on the two sides, so its rate width is \(\ell\). At \(Q=D=1\) and \(s+\log|E|+\ell\le n-a\) the upper ray disappears at no exponent cost in the other two radii. The candidate exponent becomes \(34+L+j_*+2\delta\), \(L=g+\ell\) near the endpoint. At the unary boundary \(\ell=(7.5-\delta)/2\) its extra charge above 34 is \(\max(3.75+g+1.5\delta,\,2g-9.5)\). This yields exactly \(g<16\) for this charge. In particular \(g=15.5,\ell=4,\delta=0\) gives exponent **56**, including all construction. The odd \(r,E\) and the upper \(h\) bits of both multipliers vary independently. At log-heights \(15.5T,19T\) this is \(\Theta(2^{54.5T})\) ordered multiplier pairs or a fraction \(\Theta(2^{-73.5T})\) of all odd pairs.

For \(J=A+BC\) with independent digits, remove only the \(Cu\) ray this way, retaining \(Av\). At digit heights \(g=14\), take \(\delta=4/7,\ell=25/7\). The spill vanishes, and both list and candidate exponents are \(394/7\). Here \(I(BC-1)=E\) is equivalently \(1-(A+1)K_2=EK_1K_2\bmod B^2\). There are \(\Theta(2^{(28+19+20)T})\) such pairs at the heights in the summary. Injectivity follows by reading \(A,C\) from \(J\), then \(E\) from \(I\). Both examples have arbitrary high suffixes.

**Distance to a guaranteed joint relation.** For the single retained ray let \(q=\log Q/T, d_0=\log\max(1,|D|)/T, e_0=\log\max(1,|E|)/T\). Without widening the main digit or physical noise at exponential scale one may use \(d_0\le g+q,\ e_0\le24+\delta-\ell+q\). The upper variable then costs \(q\le\ell\). At the \(56.5\) boundary the remaining conditions are
\[
 g+q+1.5\delta\le18.75,\qquad 2g+q\le32 .
\]
For the new range \(g\ge14.3\) the supremum of the certified joint entropy \(q+d_0+e_0\) is **45.8**, leaving **8.2 bits per 64** below the determinant threshold 54. In fact even paying for larger noise or a wider main digit bounds the sum by \(39+2q-j_*\) after subtracting their two excess widths from the candidate budget \(22.5-L-j_*-2\delta-q\). Now \(q\le32-2g\le3.4\). Equality is approached at \(g=14.3,\delta=0.7,\ell=q=3.4, j_*=0\), with the two requested width allowances saturated. Smaller \(q\) leaves a genuine saving on the ray. A useful universal construction would need to recover these \(8.2T\) missing bits, for example by indexing the remainder \(j\) together with the main digit. It would also need a nonzero useful \(Q\).

**Separation from previous single-stage promises.** Consider \(r\) and \(E\) odd in the upper halves of their \(15.5T,19T\) height intervals, \(J=r(1+B), I=-E(1+Br)\bmod B^2\). The low limb of \((B-H)J\) alone exceeds \(2^{14.3T}\) for every odd polynomial-value \(H\), since \(|Hr|<B/2\). Sparse-rational multipliers or residuals have only \(2^{o(n)}\) descriptions at the relevant precision. The low limb varies over exponentially many \(r\). A polynomial-rational low-prefix promise at precision above \(2.5T\) occupies only \(2^{o(n)}\) residues already on the first \(\lfloor2.5T\rfloor\) bits. The signed sparse correction examples with a prescribed growing low prefix are excluded by the same counting. The first-inverse low limb is \(-E\), excluding the bounded-denominator \(12.4037T\) two-band promise and its \(u<16.5T\) strictly improving raw-tag cuts. The latter follows by substituting \(d=24-k-u\) in Wave 11C's \(34+3k-d<56.5\).

One can also exclude the exact independent-window volume test on \(I\), including arbitrary generator merges priced by that volume. At the baseline top cut \(k=7.5T\), an integral collision in a constant enlargement of its three-coordinate box implies
\[
 v+I(Bu_1+u_2)=0\pmod{B^2},\quad
 |v|\lesssim2^{31.5T},\quad |u_i|\lesssim2^{7.5T}.
\]
Divide the physical noise by \(2^{h-k}\) to get these coordinates. Substitution gives \(\|E(u_1+ru_2)\|_B\lesssim2^{4.5T}\), since \(|Eu_2|<B/2\). For \(u_2=0\), only \(u_1=0\) can pass. If \(u_2\ne0\), \(d'=u_1+ru_2\ne0\) and \(|d'|\lesssim2^{23T}\). Write \(Ed'=jB+z\) with \(|j|\lesssim2^{15T},|z|\lesssim2^{4.5T}\). Each nonzero integer so obtained has \(2^{o(n)}\) factorizations. For primes below a fixed bound \(L\), the exponents contribute a polynomial. All other primes contribute at most \(2^{O(n)/\log L}\). Let \(L\) grow. For fixed \(d'\), at most \(O(2^{7.5T}\log N)\) values of \(r\) occur by summing \(1+O(2^{7.5T}/|u_2|)\) over \(u_2\). The exceptional \((E,r)\) therefore number at most \(2^{27T+o(n)}\) among \(\Theta(2^{34.5T})\). For all others, the baseline independent digit box is injective on a constant shrink and its full physical image (including the free top group) has size \(\Omega(2^{56.5T})\). Larger top cuts have nested downward-closed bit masks and contain this physical image even after the bottom window clips. Smaller cuts already pay the unary bound. This also excludes the one- and two-ray absorption certificates whose charged predicates contain that image.

For the separate Wave 7B scalar companion, let \(P'I=Q'\bmod 2^{n-k}\). A strict gain requires \(k>7.5,\ x'=\log|P'|/T<22.5-k,\ \log|Q'|/T<19.5-k\). Reduction modulo \(B\) gives \(P'E+Q'=tB\) with nonzero \(t\) and \(|t|\lesssim2^{(x'-8)T}\), so \(x'\ge8-o(1)\). Factoring \(tB-Q'\) bounds the possible triples by \(2^{19T+o(n)}\). Modulo the remaining \(\min(27,37-k)T\) high bits, \(P'Er\equiv-t\). Each triple allows at most \(O(1+2^{(15.5+x'-\min(27,37-k))T})=O(2^{3.5T})\) choices of \(r\), including even \(P'\). Union over cuts. These bounds establish separation from the published scalar, sparse, thick, two-band and independent-window certificates. An arbitrary-constant algorithm using more physical information can of course apply to the same inputs. [Wave 7B](../xsetseed_astra_w7_primal/REPORT.md) · [Wave 11C](../xsetseed_astra_w11_highoverlap/REPORT.md) · [Wave 12C](../xsetseed_astra_w12_twosided/REPORT.md)

## 5. Multi-shift phase cuts and adaptive carry hulls

Let \(H=\sum_i h_i2^{s_i},\ s_0=0,\ HJ=r\bmod2^p\), with odd \(h_0,r\). Choose the same raw and pre-shift hole mask \(S\), including a full top \(\delta\). Let its lowest hole start at \(s\), and impose \(D_0=n-\delta-s\le p\). In the relative suffix of length \(D_0\) let \(U\) be the hole positions and let \(w_j\) be the lengths of the complementary runs. Put
\[
 z=\left|U\cap\bigcup_{h_i\ne0}\big((\overline U)-s_i\big)\right|,\quad
 C=2+|r|+\sum_i|h_i|,\quad
 f=\min\left(|U|,\ z+\sum_j\min(w_j,\log_2(2C+1))\right).
 \tag{4}
\]
Here complements and translates are clipped to the suffix. Use \(k=|S|\) and \(e=|\bigcup_{j=0}^2(S-jb)\cap[0,n)|\). The exponent is at most \(\max(n-k+f,n-a+e+2f)+O_m(\log n)\) for a fixed number of runs and taps. This gives a computable region for arbitrary specified offsets. Integer ceilings, or the product of the exact alphabet sizes, give the finite version.

**Protocol.** Write \(x=x_{\rm lo}+2^s X\) with \(x_{\rm lo}<2^s\). The pre-shift word has the known low bits of \(Jx_{\rm lo}\) and a suffix \(w\) satisfying \(H w=rX+C_0\bmod 2^{D_0}\), where \(C_0=H\lfloor(Jx_{\rm lo}\bmod N)/2^s\rfloor\bmod 2^{D_0}\). Send the \(z\) hidden \(w\)-bits that feed exterior equations. At the start of each exterior run guess the incoming signed carry. The bit recurrence subtracts the delayed \(h_i w_{j-s_i}\), the current \(h_0 w_j\), and adds \(rX_j\), the constant bit and the incoming carry before division by two. Induction bounds its magnitude by \(C\). A run only uses the carry modulo \(2^{w_j}\). One odd modular division solves for the entire run. The reverse scan knows \(x_{\rm lo}\) from the low \(w\) bits and uses the same crossing bits and carries to solve for \(X_j\) using odd \(r\). Thus both degrees are bounded by the product in (4). Listing actual lower-hole completions gives the alternative \(2^{|U|}\) in both directions. Top completions disappear in the cleared downward closure. The proof of (3) now applies. This argument charges growing coefficient values once per exterior carry, irrespective of how many binary taps a large coefficient contains. [Sparse-coefficient phase protocol](../xsetseed_astra_w17_multilimb/REPORT.md)

**An adaptive first-hole improvement.** For an initial hole of width \(l\) at most the first nonzero delayed offset, propagate its signed carry in radix eight, with a shorter final digit if necessary. For each entering carry, enumerate the eight input digits, obtain the unique output digit by odd modular division, group the pairs by outgoing carry, and compute their binary affine hull by eliminating their at most seven differences. Retain an exit precisely if projecting that hull onto the pinned crossing bits contains the requested value. Each true path survives, and the exterior equations still fix a unique opposite projection given the crossing bits and exits in either direction. If \(A\) is the maximum number of surviving end carries modulo the next run length (i.e. modulo \(2^{w_1}\)), replace the first carry term of (4) by \(\log_2 A\). Add setup \(O^*(2^{n-k+z}T_0)\), where \(T_0\) is the maximum number of intermediate carries for a local scan. Both integers are computed by this finite recurrence over constants and crossing assignments, and one may always use (4). This prices the actual coefficient-dependent hulls, including the enlarged carry alphabet. The \(0.31157\) translation exponent from Wave 17A used a different two-state transition table.

There is a useful local equality. If \(h_0,r\) are coprime and \(\max(|h_0|,|r|)\ge2^l\), all \(2^l\) full exiting carries are distinct before reducing modulo the next exterior run or pinning bits. Equal exits imply \(r(x-x')=h_0(w-w')\), forcing equality of both digits. Thus any gain on such an initial digit must come from pinned bits, a later modular collision, or reusing an exit across records. The four-shift production example below has 64 distinct full exits on six bits and only 38 distinct residues after the next seven-bit run.

**An exact equal-spacing comparison.** At \(p=2b\), take \(m\) equally spaced taps \(0,d,\ldots,(m-1)d\), \(d=54/m\) in rate units. Free one width-\(l\) hole at each of these offsets above \(10-\delta\), and the top \(\delta\). At rational rates a divisible subsequence realizes the cuts exactly. Rounding all tap positions and cuts changes only \(O_m(1)\) crossing bits. There are no leading-order crossing bits. A strict improvement forces \(e<22.5\), \(ml<22.5\), hence \(l<d/2\). If the common log-height is \(h_c\ge l\), (4) charges the whole lower input, leaving only the top saving. Otherwise the cost has \(f=mh_c\). Its exact height supremum is therefore
\[
 \max_{\delta,l}\min\big((ml+\delta-7.5)/m,\ (22.5-e(\delta,l))/(2m)\big).
\]
Compute \(e\) as the union length of the intervals just specified and their two downward copies. The open feasibility region is obtained by the strict version of this maximum. The finite rational certificate partitions \(0\le\delta\le7.5,\ 0\le l\le22.5/m\) by every equality of clipped interval endpoints. On each cell the union length is affine. The maximum of the lower of the two affine functions is attained at a cell vertex or at their crossing with an edge. The script exhausts those points with exact fractions.

| \(m\) | Maximizing \((\delta,l)\) | Height cutoff | Balanced Minkowski height | Positive height gap |
|---:|---:|---:|---:|---:|
| 2 | \((25/6,25/6)\) | \(5/2\) | 18 | \(31/2\) |
| 3 | \((73/28,73/28)\) | \(41/42\) | \(27/2\) | **\(263/21\)** |
| 4 | \((5/2,5/2)\) | \(5/4\) | \(54/5\) | **\(191/20\)** |
| 6 | \((73/42,73/42)\) | \(7/9\) | \(54/7\) | \(437/63\) |
| 8 | \((75/56,75/56)\) | \(255/448\) | 6 | \(2433/448\) |

The table optimizes the specified symmetric phase certificate. Coefficient-specific hull collisions, different masks, and dependent reporting of multiple exit states can change its charge. A complete optimal region across unrestricted multi-shift algorithms, or a universal sub-\(113/128\) solver, remains open. [Exact endpoint optimizer](geometry.py) · [Results for every dimension](geometry.csv)

## 6. Production constants and verification

The audit uses \(K_1=\mathtt{bf58476d1ce4e5b9},K_2=\mathtt{94d049bb133111eb},I=\mathtt{96de1b173f119089},J=\mathtt{319642b2d24d8ec3},G=\mathtt{9e3779b97f4a7c15}\). At each integer precision **16 through 64**, it builds evenly spaced and physically aligned shift lattices for all five words, with one through eight shifts (lattice ranks 2 through 9). The aligned layout preferentially includes 27 and 30 when they fit, then splits the largest holes in the offset set. Joint coordinates are prefixes of \((K_1,K_2,K_1K_2,G,2^{30}K_1,2^{27}K_2,I,J)\), with a free residual. Each matched control draws two independent odd multipliers and an odd stride and derives both inverses. Twelve control triples plus production give **50,986** lattice instances. Of the 3,922 production rows, 1,581 selected vectors have zero combined multiplier and residual, or a manifest zero coefficient column in a joint row.

The integer reducer uses GMP, exact fraction-free Gram determinants, \(\delta_{\rm LLL}=99/100\), and **certified full-block shortest-vector enumeration**. It independently recomputes the Gram matrix, determinant and all LLL inequalities. For row coefficients \(z_i\), Gram prefix determinants \(D_i\) and fraction-free numerators \(\lambda_{ji}\), each term of the squared norm is \((D_{i+1}z_i+\sum_{j>i}\lambda_{ji}z_j)^2/(D_iD_{i+1})\). Exact integer square roots therefore bound every enumerated coefficient. For an infinity-norm incumbent \(H\), the Euclidean squared radius \((m+1)H^2\) covers every improving vector. The odd-pivot search initializes from an odd-first-coordinate LLL row and tests parity at leaves. All rows certify the Euclidean minimum. The one- and two-shift and focused rows also certify the shortest infinity norm. Ties are deterministic. [All production vectors, squared lengths and control statistics](lattice.csv) · [Reduction and enumeration](lattice.cpp)

| \(J\) at \(p=54\), offsets | Shortest maximum coordinate | Matched-control median | Shortest odd-pivot height | One shortest odd-pivot \((h_i;r)\) |
|---|---:|---:|---:|---|
| \(0,27\) | 54,998 | 158,442 | **332,487** | \((101459,329897;-332487)\) |
| \(0,14,27\) | 8,192 | 7,715 | 8,833 | \((661,-8301,1499;-8833)\) |
| \(0,18,36\) | 7,615 | 6,875.5 | 7,615 | \((683,2007,-4924;-7615)\) |
| \(0,27,30\) | 8 | 8 | **87,411** | \((87411,-87411,-52972;57497)\) |
| \(0,13,27,40\) | **609** | 892.5 | **609** | \((11,-547,277,-154;609)\) |

Halving the height-54,998 vector \((37774,-36258;-54998)\) yields a unit pivot at precision 53. At full precision, \(1633227091J=-630506439\bmod2^{64}\) has optimal height 1,633,227,091. At \(p=54\), \(5138K_1+4988K_2+38K_1K_2=-4312\) is a shortest Euclidean joint relation. Using this last relation in a physical displacement remains open. [Odd-pivot certificates and exact carry counts](odd.csv)

For offsets \(0,18,36\), the production versus median-control infinity heights are 3,722 vs 6,744.5 for \(K_1\), 4,982 vs 6,156 for \(K_2\), 5,309 vs 6,361 for \(I\), 7,615 vs 6,875.5 for \(J\), and 8,708 vs 6,585.5 for \(G\).

**Finite effect.** At precision 14, \(13J=-25\). With seven free raw bits and an eight-bit cleared pre-shift block, the exact number of possible high-block labels averages **24.2305**, ranges from 23 to 26 across every initial within-block phase, and has matched random-control median **64** (96 controls). At precision 27, the short scalar relation with coefficients 1,723 and −9,615 has **128** labels on the same cut for production and every one of those controls. On eight held-out, identically chosen native affine sections (16,384 pairs total), the eight-hole top-only grid passed 11,238 pairs with one unary posting per exterior. The six-bit-precision chart passed 691 with 16 postings. Choosing a top-only cut by calibration gave six holes, 254 passing pairs, and the lowest tested unit-work score, **0.04675**, versus **0.15887** for the best tested rational variant. The score counts proposals plus mean unary postings times \(2^{1-k}\). A hardware or full-domain production speedup remains unestablished. [Exact local counts](local.csv) · [Matched-section scores](sections.csv) · [Native experiment](native.py)

**Answer lists.** All **190** independent comparisons matched, covering **414,015,488** reference points. The supplied-input checks include a zero-stride observation returning all 4,096 seeds and its empty sibling target. Each new reporting path ran at every width \(12,13,\ldots,24\) and on native sections. The reference scans all physical seeds through width 24. Native references exhaust the specified affine output section using the opposite branch for inversion. The comparisons check sorted lists including multiplicity. Extra component checks exercise the explicit coefficient projection and the true retained limb even when enumerating the few actual raw completions is cheaper. Separate periodic-mask runs exercise the phase and hull message protocols directly. The four production-native checks include the original actual constants on both stages and the stride. [Core comparisons](verify.csv) · [Independent joint digits](jointdigits.csv) · [Growing joint-quotient paths](quotient.csv) · [Direct phase and hull paths](direct.csv) · [Production sections](production.csv)

Reproduce the results from this directory with C++20, GMP, Python 3 and NumPy.

~~~sh
set -o pipefail
make
python -B audit.py --test
python -B audit.py
python -B geometry.py | diff - geometry.csv
python -B native.py odd | diff - odd.csv
python -B native.py local | diff - local.csv
python -B native.py sections | diff - sections.csv
python -B verify.py | diff - verify.csv
python -B verify.py --kinds jointdigits | diff - jointdigits.csv
python -B verify.py --kinds jointquot jointdigitsquot | diff - quotient.csv
python -B verify.py --kinds phase-direct hull-direct | diff - direct.csv
python -B verify.py --widths 64 --kinds baseline prod-rational prod-three prod-four | diff - production.csv
python -B supplied.py
~~~

The small-lattice oracle independently checks 180 Euclidean and infinity-norm instances, including exact odd-pivot minima. For a production discovery example, `python -B discover.py scalar 64 0x319642b2d24d8ec3 14 13 0 25` returns `[13, -25]`.

The streaming entry point is `python -B solve.py < request.json`. Supply integers `n,K1,K2,G,target`, one pair of binary row masks in `rows` per target bit (least significant first), and a `chart` object. A scalar chart takes `kind="scalar",delta,s,ell,L,d,r`. A retained chart takes `kind="retained",delta,ell,d,c,r`. Independent digits use `kind="independent",delta,ell,r=A,c=C`. Either upper-ray chart accepts `merge=[Q,D]`. A phase chart takes `kind="phase",delta,s,holes,taps,r`, where `holes` is a word mask and `taps` a list of offset/coefficient pairs starting at offset zero. The option `hull=true` enables the adaptive first-digit projection. Native coefficients use at most 60 magnitude bits. The compiler verifies the congruences at the precision actually needed. The supplied-input verifier constructs working requests in every form. [Streaming solver](solve.py) · [Chart compiler](verify.py) · [Reporting engine](reporter.cpp) · [Supplied-input checks](supplied.py)
