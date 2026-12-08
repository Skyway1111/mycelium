# Wave 23B · Coupled inverse digits and whole carry traces

| Domain or interface | Result |
|---|---|
| Whole seed domain, every odd multiplier pair and every full-rank observation | **\(2^{51.5T+o(T)}\)** for every stride with \(o(n)\) bit transitions. A second explicit criterion is **\(2^{54.8T+o(T)}C(G)\)**, where the exact number \(C(G)\) of carry traces takes \(O(n)\) arithmetic operations to compute. |
| Entire original paired parent at the Wave 22 saddle | **\(2^{21.20792935T+o(T)}\)** on **\(2^{40.18988393T+O(1)}\)** seeds. One fixed stride and base work for **every** odd \(K_1,K_2\). The preceding per-pin bound on this parent was \(2^{31.11795T+o(T)}\). |
| Larger paired domains, every odd multiplier pair | A tuned original \(24T\)-bit XOR-pinned child costs **\(2^{10.04418457T+o(T)}=H^{0.418508+o(1)}\)**. One multiplier-independent stride and affine \(32T\)-bit child cost **\(2^{10.88179794T+o(T)}=H^{0.340057+o(1)}\)**. The same bound covers its entire \(58T\)-bit raw carry cube. |
| Original folded coordinate cube, equal independent upper multiplier bands | **\(36.08T+36.08T\)** at **\(H^{0.55461429+o(1)}\)**. The equal-band total approaches **\(72.2048997980T\)**. |
| First multiplier, exact two-copy mask rectangles | **\(7.5T\)** remains the sharp limiting deficit even for **arbitrarily many multiplier-adaptive covers, cells and pair-dependent scalar translations**. A short-vector argument charges all supports of a multiplier simultaneously. |
| Final multiplier, arbitrary first multiplier, stride and matrix | **\(2.535T\)** distinct deficit at **\(56.495T\)** with a unit scalar, or **\(2.5351T\)** with a positive-length seam crossing. The **joint three-coordinate** support has sharp fixed-width deficit **\(2.5+u+3\eta\)** for the normalized unit band. |

The unrestricted \(K_2\) deficit below \(2.5T\), a whole-domain improvement for the named periodic holdouts, and \(45T+45T\) on the original folded cube remain open. The high-difference method covers **zero seeds** on explicit whole-word periodic representatives of all four holdouts at the native ten-bit top cut. A fixed stride solving a large physical cube has a different quantifier from a whole-domain stride result.

## Model

Let \(N=2^n,T=n/64\), with \(a,b\) given by nearest-integer rounding of \(30T,27T\). Write \(v=A_a(u),\ y=K_1v,\ w=A_b(y),\ x=K_2w=F(u)\), where \(A_j(z)=z\oplus(z\gg j)\). The right branch uses \(u+G\). Enumerate all seeds with \(M_Lx_L\oplus M_Hx_H=\tau\). All arithmetic words wrap modulo \(N\). All running times include construction and average only over the uniform target. Each full ambient output pair has exactly one target, including for singular matrix halves. Cut rounding costs \(O(1)\) bits. The decimal exponents denote asymptotic rates, not native timings.

## 1. Whole-domain reconstruction by the actual raw carries

Let \(c_i\) be the carry entering bit \(i\) of \(u+G\) and \(B_i=G_i\oplus c_i\). When \(B_i=0\), the raw bit is free and \(c_{i+1}=G_i\). When \(B_i=1\), the next carry pins \(u_i=c_{i+1}\). Include the outgoing top carry. Each trace therefore gives a disjoint cube with base \(z\), flip mask \(B=u\oplus(u+G)\), and \(n-t\) free bits, where \(t=|B|\).

Put \(P=A_a(B)\). On the cube the first-word difference is
\[
 D_v=P-2(A_a(u)\mathbin{\&}P)=D_0+\sum_{i\in S}c'_i u_i\pmod N .
\]
At each set bit of \(P\) exactly one of the two raw taps can vary. Thus the coefficients of the free bits are obtained by toggling each one once at the base. Only free neighbors of a flipped bit in the graph with edges \((i,i+a)\) contribute. Each flipped site has at most one neighbor except on \([a,n-a)\), of length \(n-2a\). In particular
\[
                h=|S|\le \min(2t,t+n-2a,n-t).
\]
The actual middle difference is \(K_1D_v\), including dense, multi-run differences. Pinning the \(h\) bits that select it is equivalent to pinning the changed first-word XOR bits on this raw trace. Both reporters below join many such pins in one pass.

**Two lists of pins.** At output prefix length \(p\), invert \(K_2\) modulo \(2^p\). The known sites of \(A_b^{-1}(K_2^{-1}x)\) form a fixed number of runs. For \(37T\le p\le54T\) their total length is \(k_p=2p-74T+O(1)\). The runs are \([n-2b,p-b)\) and \([n-b,p)\). Split the \(h\) free pins in halves, with displacement contributions \(d_L,d_R\). Post the run digits of \(y_L+K_1d_L\) and \(y_R-K_1(D_0+d_R)\). Guess one incoming carry per run. Also post the prefix syndrome modulo the span of both high output column sets. Equal digits and complementary quotient syndromes trigger Gaussian lifting of all compatible high words.

The two unary lists cost \(O^*(2^{p+\lceil h/2\rceil})\). For each fixed pair of labels the ambient middle words have independent uniform run digits. Including guessed carries, the expected number of lifts is \(O^*(2^{n-k_p+h})\). Each quotient-syndrome hit has a lift. Check the raw cube, both halves of the pin, the *actual common shifted digit*, and the forward right branch. These checks give one emission per solution even when different guessed carries or pin sums coincide. At \(p=46T+h/6+O(1)\) the exponent is \(46T+2h/3+O(1)\). Scan a short cube directly. If \(t\ge 46T/5\) this scan costs at most \(274T/5\). Below the cut, \(h\le t+4T+O(1)\) gives the same bound from the join. All cases in which the join is needed lie inside the indicated prefix range.

**Packing a whole run of pins.** Coalesce consecutive free sites for which \(c'_{i+1}=2c'_i\bmod N\). With \(R\) resulting runs, the displacement parameters are independent integers \(z_j\in[0,2^{h_j}-1]\), with \(\sum h_j=h\). A stride with \(r\) constant runs has \(R=O(r)\) on each trace. Within each constant stride run the incoming carry switches at most once. Hence \(B,c_i\), and the pinned bits \(u_i=c_{i+1}\) each have \(O(r)\) boundaries. Away from these and their shifts by \(\pm a\), the signs and presence of both contributions to \(c'_i/2^{i-a}\) are constant.

Use the product of the cyclic visible run digits as the tag group. Let \(\pi\) extract the actual digits and \(\phi\) round at each run start to nearest with even ties. For \(j\ge1\), form \(P_j\) from \(\phi(K_1\sum c'_s z_s)\) with each parameter in \([-j(2^{h_s}-1),j(2^{h_s}-1)]\). Add coordinate errors up to \(3j-1\) at each positive start and zero at start zero. Then \(P_i=-P_i,\ P_i+P_j\subset P_{i+j}\), and every true tag difference after recentering by \(\pi(K_1D_0)\) lies in \(P_1\). Each \(P_j\) for fixed \(j\) fits in \((j+1)^R O_j(1)\) translates of \(P_1\) by separately partitioning its parameter intervals and absorbing rounding.

Greedily assign occupied tags to centers within \(P_2\). Distinct centers have disjoint \(P_1\) neighborhoods, and centers of a true match differ by \(P_5\). Each center has at most \(|P_6|/|P_1|\) neighbors. Proposed pairs lie within \(P_9\). Materializing the small palettes and generating center neighbors costs \(O^*(2^{k_p+8R}+2^{h+8R})\). The unary and expected lift charges are at most \(O^*(2^{p+8R}+2^{n-k_p+h+8R})\). The coefficient 8 suffices since a ninefold box has at most \(18^R2^h\) parameter tuples and the tag dimension is at most three. Every prefix has one owner. The original word and physical cube are verified on each lift. For small literal offset sets the code also tries exact digit addition on each run.

Balancing at \(p=46T+h/3+O(1)\) or scanning gives **\(51.5T+O(R+\log n)\)** per trace. At \(t=12.5T\), \(64-t/T=46+(t/T+4)/3=51.5\). Smaller \(t\) uses the join and larger \(t\) uses the scan. If \(r=o(n)\), the number of traces is at most \(\prod_j(1+\mathrm{length}_j)=2^{o(n)}\) by concavity. This proves the whole-domain \(51.5T\) result. For an arbitrary supplied stride, compute \(C(G)\) starting at \((x,y)=(1,0)\), updating to \((x+y,y)\) at a zero and \((x,x+y)\) at a one. Sum the final entries. In particular \(\log_2 C(G)\le(1.7-\epsilon)T\) suffices from the two-list reporter. Summing the smaller scan, literal, two-list and packing charges over the actual traces gives a more precise instance bound. [Reporter](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w23_universal_bridge/trace.py) · [Visible-run packing precedent](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w17_3listcarry/REPORT.md)

An explicit polynomial-time test is stronger than multiplying the worst cube by \(C(G)\). Keep the two carry weights as polynomials, starting at \((1,0)\). At a zero update to \((x+zy,zy)\), and at a one to \((zx,zx+y)\). Write \(C_t=[z^t](x+y)\) at the end and \(h_t=\min(2t,t+n-2a,n-t)\). The integer charge
\[
 \sum_t C_t\,2^{\min\{n-t,\,\min_p\max(p+\lceil h_t/2\rceil,\ n-k_p+h_t)\}}
\]
certifies a whole-domain saving whenever its binary logarithm is below \((56.5-\epsilon)T\). The function `stride_bound(n,G)` evaluates all finite cuts, including smaller widths with rounded shifts. Packing gives the additional low-transition guarantee above.

**Periodic limitation of this implementation.** A linear fraction of the seeds on each full-word holdout representative reaches the direct scan. If \(p_i=\Pr(c_i=1)\), then \(p_{i+1}=(p_i+G_i)/2\). In a long lane the mean flip fractions for periods \(01,001,0001\) are respectively \(2/3,4/7,7/15\), with \(O(1)\) total boundary error. Even the zero-below, alternating-above representative has \(\mathbb E[t]=(34\cdot2/3)T+O(1)>18T\). Since \(t\le64T\), a constant fraction has \(t>18T+O(1)\). The available prefix joins carry at least \(46T+O(1)\) in their planning charge, so these cubes are scanned. This explains the full-word cost of this complete-trace policy on those representatives.

## 2. All high middle differences at once

Choose \(s=n-m\), \(m\le\min(a,b)\), and \(q=s-b\). Consider every seed for which \(v_H\equiv v_L\pmod{2^s}\). The high first-shift bits equal the high raw bits, hence
\[
 y_H-y_L=2^s d_0,\qquad
 d_0\in K_1\{\lfloor G/2^s\rfloor,\lfloor G/2^s\rfloor+1\}\pmod {2^m}.
\]
This includes arbitrary odd or even top offsets and arbitrary carry patterns in them. Put \(Z=y_L\gg s\), \(C=(y_L\gg q)\bmod2^m\), and \(Z'=(Z+d_0)\bmod2^m\). The top digit and its downward image are disjoint, giving the exact signed identity
\[
             w_H-w_L=2^s d_0+2^q\big[(Z'\oplus C)-(Z\oplus C)\big]\pmod N.
\]
For nonzero \(d_0\) write \(t=2^{\nu_2(d_0)}\). As \(Z,C\) range freely, the bracket is **exactly** the odd multiples of \(t\) between \(-2^m+t\) and \(2^m-t\). The low bits below \(t\) agree and the bit at \(t\) flips. Conversely choose the high parts of \(Z,Z'\) complementary by solving \(2z=-1-d_0/t\bmod 2^m/t\); the high bits of \(C\) then realize every stated difference. Zero offset gives zero.

Deduplicate the resulting final translations after multiplying by \(K_2\), run the exact prescribed-translation reporter on each, invert the left output, and check the stratum and actual right branch. There are \(O(2^m)\) translations, all divisible by \(2^q\). The carry-hull algorithm for a prescribed translation on \(w\) active bits costs \(O^*(2^{\alpha w})\), where \(v^5=v^3+1,\ v>1,\ \alpha=\log_2 v=0.306268894185\ldots\). It uses binary affine elimination on disjoint carry cells and averages full output pairs over the target. This gives **\(m+\alpha(b+m)+O(\log n)\)** on the entire stratum for every stride and both unrestricted multipliers. [Exact reporter](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w23_universal_bridge/paired.py) · [Carry-hull theorem and construction](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w19_coupled_scale/REPORT.md)

For a fixed high XOR mask \(P\) supported in \([s,n)\), let \(B=A_a^{-1}P\), choose any base \(z\), and set \(G=B-2(z\mathbin{\&}B)\). All seeds in the raw cube fixing the bits of \(B\) to the base have \(u_H=u_L\oplus B\). An affine child can free any first-word sites whose **entire** inverse-shift chains avoid \(B\). The other first-word bits give the XOR pins. This includes three-tap chains near the top of the word.

* On the original parent take \(D=32(1-(2\cdot2^{113/128}-1)^{-1})=20.0949419654\ldots\), \(d=DT+O(1),\ m=a-d\), and \(P=[n-m,n)\) all ones. The raw dimension is \(2d+O(1)\). The bound is \(21.20792935T\), or the **0.52769323** power of parent size. The base and stride can be chosen before either multiplier. At \(d=24T\) the entire \(48T\)-bit parent costs \(16.10687351T\).
* On the original tuned \(24T\)-bit child, set the fixed top first-word digit to \((2^m-1-K_1^{-1}\bmod 2^m)/2\), interpreting the inverse as its least nonnegative residue before subtraction. Then \(d_0=1\). A carry run of length \(L\) has top digit \(2^{L-1}-1\), or also \(2^L-1\) at wrap. With the low \(j=n-a\) first-word bits fixed, \(k=(q+L-j)_+\le a-b=3T+O(1)\) more bits determine the affected mid-digit and the absolute low \(r=j-b+k\) output bits. The translation is \(K_2[2^s+2^q(2^L-1-2W)]\), with \(W\) the left pre-final digit at \(q\). The prescribed-translation exponent with this absolute prefix is at most \(\alpha(b+m-r)\) at these interior cuts. The second stopping potential is smaller since its width coefficient is below \(\alpha\) and its prefix credit is larger. Thus \(k+\alpha(b+m-r)\le(3+23\alpha)T+O(1)\). This calculation needs no averaged-hull saving. The fixed stride here depends on the low \(m\) bits of \(K_1\).
* For a multiplier-independent \(32T\)-bit child set \(m=2T\), \(P=[62T,64T)\), base zero, \(G=B=A_a^{-1}P\). The raw flip sites are \([2,4),[32,34),[62,64)\) in \(T\)-units. Free the first-word sites in \([28,62)\setminus[32,34)\). Their inverse chains avoid \(B\), including the sites with three raw taps. The same exponent \((2+29\alpha)T\) covers this affine child **and** all \(58T\) raw free bits of this chosen carry cube. The native oracle scanned all \(2^{32}\) child seeds.

**Exact coverage for arbitrary strides.** For each of the \(2^m\) choices of \(P\) compute \(B=A_a^{-1}P\). If \(B-G\) is even and its halved residue modulo \(2^{n-1}\) is supported on \(B\), that mask contributes exactly \(2^{n-|B\bmod2^{n-1}|_1}\) seeds. Otherwise it contributes zero. This follows from \(G=B-2(u\mathbin{\&}B)\); the top raw sign is immaterial modulo \(N\). Distinct masks give disjoint sets. A nonzero stride cannot cover the entire domain through this condition for \(s\ge n-a\). The periods of \(u\mapsto A_a(u)\bmod2^s\) form a subgroup of the cyclic word group. Every nontrivial subgroup contains \(2^{n-1}\), which toggles first-word bit \(n-a-1\). On \([n-a,s)\), every allowed \(B\) vanishes, forcing the stride bits to be constant there because the carry matches each successive bit. A periodic upper lane with a transition on this gap therefore gives **an empty stratum**. The native count is exactly zero for the indicated period pairs in both alternating-above phases at \(m=10\).

## 3. A partially traced blind strip on the original folded cube

Keep the Wave 22 original raw mask \(U=[0,c)\cup[n-a-b,b+c)\), base zero, \(G=N-1-U\), where \(c/T=C=(D-20)/2\) asymptotically. Both multipliers are \(1\bmod 2^p\). Write \(e=n-p,\ P=p+z,\ h=n-P,\ j=n-p-b\). The low first-word left branch is the raw seed and the two first words have constant sum \(C_v\). Consequently \(\bar y_H=y_L-1-K_1 C_v\). All cuts below have \(p\ge b+c,\ P>n-b,\ P<p+b\).

Project the two sets of output columns at positions \(P\) and above out of the target, leaving quotient dimension at least \(n-2h\). The first list enumerates the raw sites below \(z\) and their \(b\)-translates within \(U\), altogether \(f=2c+z-(n-a-b)+O(1)\) sites. They determine both first products through \(P\) up to the direct inner raw flips, since the first-multiplier correction reads only the low \(z\) input bits. They also determine the two final addends \((K_2-1)w\bmod2^P\). Above \(n-b\) the underlying \(w=y\) is known through \(P\), so the first list applies the true XOR corrections there after guessing the incoming carries.

Trace only the **lowest \(l\) of the \(j\) top middle-product bits** beginning at \(p+b\). The second list enumerates these \(l\) left bits, obtains the right ones by the constant complement translation with a seam carry, and attaches the early raw bits needed to compute both low \(l\)-bit pre-final words. Their number is \(f_l=2c+l-(n-a-b)+O(1)\) at these cuts. This determines the final words at \([p,p+l)\), including the addend and incoming carry. On \([p+l,n-b)\), use **two actual output directions per site** in the affine lift. Suppress the other contributions at these sites. On a hit compare these output directions and the guessed carry into \(n-b\) against the decoded physical seed. This permits \(l<j\).

The second list can also hold \(t=\max(0,f-f_l-l)\) low bits of the middle \(y\)-strip, with one seam. The untraced strip \([P+t,p+b)\) has two directions per site. Where a shared inner raw bit at \(i-b\) occupies the same physical columns as the shifted \(y_i\), absorb it into this pair. The overlap is \(o=b+c-(P+t-b)+O(1)\). The merged left bit gives \(y_{L,i}\oplus u_{i-b}\); the varying part of \(y_{L,i}\) reads raw bits only through \(i-p<i-b\). Thus ascending decoding uniquely determines every absorbed raw bit. Check the decoded right word, carries, middle strip, blind gap and full target. An incorrect affine representation of the same raw seed is rejected by these comparisons.

There are \(2^{f+l+t}\) compatible record pairs before imposing the projected observation. The free directions have dimension at most \(d-f-o+2(h-j-t)+2(j-l)\). The expected time exponent is at most
\[
             \max\{f,\ f_l+l+t,\ d+4h-l-t-o-n\}+O(\log n).
\]
For the displayed rate calculations express all quantities in \(T\)-units. The three charges with the spare \(t\) left unused are \(2C+z-7,\ 2C+2l-7,\ D+3e-3z-l-54-C\). Using the spare bits equalizes the list lengths and gives the same last charge. Set \((e,z,l)=(902/25,361/20,451/50)=(36.08,18.05,9.02)\). With \(t=0\) the charges are \(11.1449419654,11.1349419654,11.1174709827\). Dividing the largest by \(D\) gives \(0.5546142897\ldots\).

For the endpoint put \(A=111D/200,\ z_*=A+7-2C,\ l_*=z_*/2\). Equalizing the lift gives
\[
           e_*=(A+54+C-D+3z_*+l_*)/3
                =36.102449898990\ldots .
\]
Taking slightly smaller \(z,l,e\) with the lift slack adjusted attains rates below \(H^{0.555}\) with joint width approaching \(72.204899797980T\). This is the endpoint of these list and lift charges in their stated cut regime. [Folded reporter](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w23_universal_bridge/folded.py) · [Original cube and triangular decoding](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w22_saddle_bridge/REPORT.md)

## 4. The first-multiplier wall with unlimited adaptive mask menus

Put \(I=K_1^{-1},\ J=K_2^{-1},\ c=n-k,\ m=2^c,\ B=2^b,\ w=\Theta(2^{n-a})\), and let \(V\) be a length-\(w\) noise interval. The scope here is the Wave 22 two-downward-digit **modular support charge**. Each cell is a mask rectangle \(A\times H\) with side densities \(p,q\) and nonnegative cover weight \(e\). Every mask pair must have coverage at least one. Let
\[
 L=\max\{\log_2\textstyle\sum ep,\log_2\sum eq\},\qquad
 \beta_I=\sum epq\,|S_I(A,H)|/m .
\]
The two time charges are \(n-k+L\) and \(n+\log_2\beta_I\). Both the entire cover and each pair's scalar translation inside its cell may depend arbitrarily on \(I,J\). Set \(h_0=2^{-(7.5+\eta)T}\) for a fixed positive time saving \(\eta T\). Success requires \(L\le k-(7.5+\eta)T\) and \(\beta_I\le h_0\).

**An individual multiplier bounds every adaptive cell simultaneously.** Initially \(k\le n-2b\), \(s=c-2b\ge0\), and \(K=2^k\). For fixed masks \(l,h\), the integer difference points are
\[
 E_{lh}=\{(v-u,(v\oplus h)-(u\oplus l)):0\le u,v<K\}.
\]
Define \(\pi(x,y,z)=I2^s(x+By)+z\bmod m\). The cell contains the union of \(t_{lh}+\pi(E_{lh}\times V)\) for all its mask pairs. Set \(Q_I\) to the number of kernel points in a centered box of radii \((8K,8K,8w)\). Absolute constant changes in these radii are harmless. Then
\[
                  |S_I(A,H)|\ \gg\ wK^2\max(p,q)/Q_I .                 \tag{1}
\]

Here is a proof allowing the scalar translations to lie anywhere on the circle. Fix \(l\in A\). For any subset \(H'\) of the right masks, arbitrary *integer pair* translates of \(E_{lh}\) together occupy \(\gg K|H'|\) distinct digit pairs. To see this, use the separated sign coordinates \(z\mathbin{\&}\bar h,z\mathbin{\&}h\) on each word. Up to a translation, the difference includes a binary coordinate face with free plus sites \(\overline{l\land h}\) and free minus sites \(l\lor h\). At a common sign keep one generator, and at a disagreement keep both. Compress each bit toward zero on the two digit tori, from high to low. This preserves inclusion and cardinality of the union. Each translated face compresses to its zero-based face. Conditional on the lower bits, its next free coordinate has both bit values and a fixed coordinate has a single carried value; previously compressed higher-bit fibers are identical. For fixed \(l\), its \(k\) axes are free throughout, while the opposite axes can carry the distinct patterns \(l\oplus h\). This gives \(K|H'|\) points. Returning to original coordinates via \((u,v)\mapsto(u+v,u-v)\) loses at most a constant by its kernel of order two, splitting translations by the two image cosets if necessary. [Translated face lemma](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w22_corr_mask/REPORT.md)

Take \(D\) to be the centered integer box of radii \((K,K,w)\). For each circular center \(g\), select the \(h\)'s with \(t_{lh}\in g+\pi(D)\), and lift their translations into \(D\) after removing \(g\). The face argument gives \(\gg K|H'|\) integer digit pairs. Above each there is a whole translated interval of \(w\) noise values. All these triples fit in \(3D\) after choosing a common origin for \(V\), so at most \(Q_I\) can project to one scalar. Sum the resulting lower bound on \(|S_I\cap(g+\pi(3D))|\) over \(g\). Each \(h\) occurs \(|\pi(D)|\) times and \(|\pi(3D)|=O(|\pi(D)|)\), since finitely many translates of \(D\) cover \(3D\). This proves (1) using the right density. Exchange the shores for the left density.

Completeness and Hölder give \(\sum epq\max(p,q)\ge2^{-L}\): apply weights \(1/4,1/4,1/2\) to \(ep,eq,epq\max(p,q)\). With \(\mu=wK^2/m\), a successful multiplier must satisfy
\[
     Q_I\gg \mu 2^{-L}/h_0\gg 2^{2k-(15-2\eta)T}.
\]
This is exponentially larger than both one and \(\mu\). The kernel has determinant \(m\) because the noise coefficient is one. If three independent kernel points occurred in the enlarged box, the fundamental parallelepiped of their sublattice would fit in a constant enlargement. Counting points separately in its cosets would give \(Q_I=O(\mathrm{vol}(D)/m)=O(\mu)\). Hence the short points span at most a plane. In the box rescaled to unit radii, grid the plane at spacing \(C/\sqrt{Q_I}\). Projection onto the two coordinates perpendicular to the largest normal component has inverse Lipschitz constant at most three on this plane. For a sufficiently large constant, two points have the same grid cell. Their nonzero difference has coordinates bounded by
\[
 |x|,|y|\ll 2^{(7.5-\eta)T},\qquad
 |z|\ll w\,2^{-k+(7.5-\eta)T}.
\]
The digit pair is nonzero, and \(2^s(x+By)\ne0\bmod m\) because these widths are below \(B\). For uniform odd \(I\), this residue times \(I\) is uniform on its dyadic valuation class. Its chance to lie within radius \(Z\) of zero is \(O(Z/m)\), including zero chance if the valuation step exceeds \(Z\). The union bound over BOTH short digit coordinates gives **\(O(2^{-(7.5+3\eta)T})\)**. This union is over traces of the multiplier's single arithmetic relation, independently of the number of covers or scalar shifts.

**Clipped cuts and sharpness.** For \(n-2b\le k\le b\), let \(r=n-2b=10T+O(1)\). On the \(r\) common sites the same coordinate face has at least \(2^{2r-a_0}\) integer points for \(a_0\) mask agreements. The additional \(k-r\) single-copy digits give an independent interval of size \(2^{k-r}\). Packing the two disjoint digit slots loses at most a constant at their carry seam, including the modulus endpoint. All but an exponentially small fraction of mask pairs have \(a_0\le0.6r\), so their *individual* scalar digit set \(E\) has \(|E|\gg2^{k+0.4r}\), giving \(w|E|/m\gg2^{2k-26T}\gg h_0\).

For any fixed \(E\) with \(w|E|\ge2H\), odd-multiplier averaging gives \(\Pr(|IE+V|\le H)=O(H/m)\). Indeed distinct digit pairs have a uniform difference on their valuation class, so the expected number of off-diagonal representation collisions is \(O(w^2|E|^2/m)\). Cauchy–Schwarz gives at least \((w|E|)^2/H-w|E|\) collisions on the small-support event. Every adaptive complete cover costs at least the uniform mask-pair mean of its *individual* normalized supports, even after separate translations. If the cover succeeds, a constant mass of typical mask pairs has support \(\le4h_0m\). Average the fixed-pair bound over those masks before choosing the cover. This gives **\(O(h_0)\)**. At \(k\ge b\) with \(c>n-a\), varying the \(b\) top-input bits starting at \(c\) varies all \(b\) recovered positions starting at \(c-b\) bijectively with the other high bits fixed, already sufficient for the same energy test. At smaller \(c\) the noise covers the circle. These endpoint statements concern masks of the exposed exterior; splitting the missing digit values themselves uses a different posting charge.

There are only \(n+1\) cuts. The resulting fraction of distinct odd first multipliers is at most \(2^{-(7.5+\eta)T+o(T)}\). Wave 21's retained two-limb construction at \(k=(7.5+\eta)T\) attains time \(56.5-\eta\) at deficit \(7.5+9\eta\), for arbitrary \(J,G,M\). This establishes the sharp limiting **\(7.5T\)** for the stated interface. A reporter computing the coupled join under a different posting or physical phase law remains outside this theorem. [Attaining family and multiplier count](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w21_measure_bridge/REPORT.md)

## 5. An exact obstruction for three coupled copies of a product digit

Here the upper unshifted digit and **both** downward digits may be retained jointly. The scope is a single raw quotient band at \(s\ge n-b\), cap \(c=n-k\), and \(dJ=r\bmod2^{c-s}\) with positive odd \(d\), odd \(r\). Write the quotient, numerator and denominator heights as \(u,g,x\), using \(T\)-units throughout this section. Assume the chart allows a complete \(uT\)-bit quotient interval and \(s+u\le c\). A full interval after dividing a raw digit gives this up to bounded rounding. The charged digit set is the distinct integer three-coordinate difference support. The separated legacy top-hole and false-remainder charges remain \(3k\) and \(2x\), respectively. Each shore may classify its two downward masks by arbitrary rectangles. It normalizes the low \(uT\) product bits to a common fixed value within the cell, equivalently zero after choosing the reference. Variable phase-dependent recenterings or a modular support index for the whole three-coordinate error are additional freedoms.

Put \(h_0=\min(u,(s+u-54)_+)\). In the first \(u\) positions of the product, oddness makes its low digit traverse every value, including the normalized zero and the all-ones endpoint. For the latter endpoint, a downward XOR mask \(m_1\) gives signed difference \(2^{uT}-1-2m_1\). The clipped second downward digit recovers its other absolute mask on \(h_0T\) bits in the same way. The change between the two actual relative masks and these two absolute masks is an invertible XOR. Reducing either projected signed difference modulo its power of two loses at most its highest mask bit. This also handles the upper, uncontrolled product bits for a general numerator. Lower product phase zero is attainable even with an exterior addend \(C_0\), by choosing \(z_0=-C_0r^{-1}\bmod2^{uT}\). The complementary endpoint has \(z_1-z_0=-r^{-1}\bmod2^{uT}\).

Fix a left mask, let its low product digit vary freely, and on the right choose the all-ones endpoint for every allowed mask. The **unshifted** difference modulo \(2^{uT}\) distinguishes all left choices. For each one, the downward differences recover the right mask projection up to a bounded factor and fixed digit translations. If the right cell density is \(q\), its projection on these \((u+h_0)T\) mask bits occupies at least \(q2^{(u+h_0)T}\) values. Exchanging shores yields the fully coupled lower bound
\[
           |E_{\text{cell}}|\gg 2^{(2u+h_0)T}\max(p,q).
\]
This argument makes no independence assumption between the variable product and either downward copy. The known exterior phases on the normalized digits are fixed per mask cell as specified above. For the unit numerator with a literal full product digit the integer endpoint map is injective before reducing the coordinates. For a one-dimensional signed ray indexed by the full digit, the finite differences under toggling one digit site are proportional to \((1,\pm1,\pm1)\). A common integer line requires one sign type; any three of the four types span three dimensions. A modular short relation is extra information.

For cover cost \(L\) in \(T\)-units, the same Hölder inequality used in §4 makes the effective saving \(D'\le L+o(1)\). Even if \(I,J\) choose the rectangles, time \(56.5-\eta\) requires
\[
   k+u\ge7.5+\eta+L,\qquad
   3k+2u+h_0+2x-D'\le22.5-\eta.
\]
Here \(k\le10\) is the unclipped three-copy top cut. If \(s\ge54\), then \(h_0=u\), contradicting these inequalities. Otherwise \(s\le54-u+h_0\). The modulus precision is \(64-k-s\) and at most \(g+x\) independent bits select the numerator and denominator. For this chart with fixed positions, or a subexponential menu of positions, the distinct final-multiplier deficit consequently obeys
\[
 d_J\ge10-k+u-h_0-g-x
      \ge \boxed{2.5+u-g+x+3\eta+2L-D'}
      \ge2.5+u-g+x+3\eta-o(1).
\]
In particular coupling all three coordinates this way still leaves a positive \(2.5T\) wall whenever \(g\le u+x\). Extra numerator entropy above this range, independently recentered three-coordinate supports, coupling to the top hole, nonrectangular posting schemes and multiple interacting bands remain open.

**Sharp unit-numerator bound at fixed width.** For \(r=d=1\), take \(0<\eta\le u/4\), \(k=7.5+\eta-u\), \(s=54-4\eta\), and a sufficiently small positive \(u\) so the band fits. Its upper portion \(h_0=u-4\eta\) is strictly positive in the interior. The ordinary reciprocal grid on this band has unary charge \(64-k-u\) and candidate charge \(34+3k+2u+h_0\), both exactly \(56.5-\eta\). The condition \(J=1\bmod2^{(64-k-s)T}\) has distinct deficit exactly **\((2.5+u+3\eta)T+O(1)\)**. Thus even the fixed-width obstruction above is attained. Every more significant bit of \(J\) is free; inversion preserves the count of distinct odd multipliers.

| Time | \(u\) | \(k\) | \(s\) | Width above \(2b\) | Distinct deficit |
|---:|---:|---:|---:|---:|---:|
| 56.495 | .0200 | 7.4850 | 53.9800 | 0 | **2.5350** |
| 56.495 | .0201 | 7.4849 | 53.9800 | .0001 | **2.5351** |
| 56.475 | .1000 | 7.4250 | 53.9000 | 0 | **2.6750** |
| 56.475 | .1001 | 7.4249 | 53.9000 | .0001 | **2.6751** |

The previous reported fixed deficits were \(2.54224\) and \(2.7112\) at these two times. These concrete improvements use a literal numerator. The executable uses the existing fixed-dimensional lattice code for this attaining specialization. The lower bound permits the more powerful three-coordinate support price. [Attaining reporter](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w23_universal_bridge/unit_band.py) · [Reciprocal-grid construction and false-carry accounting](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w19_jointbridge/REPORT.md)

## Reproduction and verification

Run from this directory with Python 3.10+, NumPy, a C++20 compiler, and GMP development libraries. The code imports earlier campaign arithmetic read-only. Compilation and generated binaries use temporary directories inside this wave.

~~~sh
cd /home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w23_universal_bridge
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
python -B verify.py --widths 12
python -B certify.py | diff - certificates.txt
python -B verify.py --cli | diff - cli.csv
python -B unit_band.py | diff - unit_band.csv
python -B verify.py --full32 | diff - verification.csv
~~~

The last command scans all \(2^{32}\) native affine-child seeds. Omitting `--full32` selects a \(2^{20}\)-point section for that row. The executable reporters expose a JSON entry point:

~~~sh
python -B solve.py instance.json
~~~

Supply `n,K1,K2,target,rows,kind`. The \(n\) observation rows each contain a left and right integer bit mask, starting with target bit zero. `whole` takes `G` and searches the entire seed domain. `high` takes `G,m` and searches the high-difference stratum. `unit` takes `d,pin`, with a fixed first-word prefix below \(n-a\), and derives the tuned stride. `folded` takes integer cuts `p,z,l` and derives the original folded stride. `unit-band` takes `G,k,s,u` with the unit-numerator congruence and searches the entire seed domain. All output lists are increasing. [JSON entry point](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w23_universal_bridge/solve.py)

| End-to-end suite | Sorted lists | Oracle points |
|---|---:|---:|
| Whole-domain carry planner | 14 | 33,812,480 |
| Forced packed and split-pin joins | 28 | 9,436,160 |
| High-difference strata, including the native \(32\)-bit child | 28 | 4,362,592,256 |
| Nonconstant top XOR masks and dense middle offsets | 14 | 33,812,480 |
| Tuned \(24T\) child and original folded cube | 28 | 17,829,088 |
| Unit-numerator upper band | 14 | 34,074,624 |
| Public JSON and whole-word periodic controls | 9 | 28,704 |
| **Total** | **135** | **4,491,585,792** |

The C++ oracle evaluates both branches forward from each raw seed in its affine section. The reduced-width whole and high-stratum controls scan every seed at every width \(12,\ldots,24\). The native \(32\)-bit zero-base child uses the literal Minecraft multipliers. The unit-numerator grid separately scans the entire reduced word and the native \(2^{19}\)-point left-output section, inverting each left value and verifying both forward branches. Sorting preserves duplicate emissions. The two dedicated join suites force the distinct joining policies; the native whole-planner section chose the raw scan. Double-answer targets exercise decoding on every width in both saddle suites. The periodic public controls check correctness at width 12. Finite rounded cuts exercise the reporters; the exponents are established by the proofs.

The independent arithmetic checks include 3,496 full-stratum counts, 29,511 trace-displacement support identities, 126 complete signed-digit spectra, 840 three-coordinate endpoint tests, 1,364 odd product-phase normalizations, 360 translated face unions, and 1,176 valuation-class counts. The trace histogram also agrees with explicit carry partitions for all strides at widths 3 through 9. [Forward scanner](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w23_universal_bridge/oracle.cpp) · [Reproducible instances](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w23_universal_bridge/verify.py) · [Full-width verification rows](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w23_universal_bridge/verification.csv) · [Exact cuts and controls](/home/Matthew/claude-code/mycelium/xsetseed/waves/xsetseed_astra_w23_universal_bridge/certificates.txt)
