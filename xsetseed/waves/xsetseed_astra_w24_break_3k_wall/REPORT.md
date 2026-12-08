# Track 24B · Dissection, coupled bands and modular roots

**No universal speedup below \(56.5T\) was established.**

| Interface | Result |
|---|---|
| Three or four disjoint-support lists inside the exact target fiber | On some full-rank matrices, even building the lists costs \(2^{n-O(\sqrt n)}\) occurrences. This permits nonlinear lists, signed recentering and redundant covers. |
| Middle-word join on the digits that both output prefixes reveal | The optimal time exponent is exactly \(56.5T+O(\log n)\) for a pooled displacement list. Explicitly splitting the entire displacement across two sorted lists gives \(68\tfrac23T\). An odd first multiplier realizes the candidate lower bounds simultaneously at all cuts. |
| Top hole and a fixed number of interacting upper quotient bands | With a common **zero-pivot reference per record**, the distinct final-multiplier deficit at time \((56.5-\eta)T\) is at least \((2.5+3\eta)T-o(n)\). Numerator heights are unrestricted. The proof allows different denominators, direct top-hole coupling and arbitrary edge sets. It also covers arbitrary per-edge translations when the aggregate difference-set expansion is subexponential. |
| Independently translated three-coordinate supports | An explicit one-sided cell has exactly \(3^{u-1}(5\cdot2^u-2)\) difference triples, below the proposed \(\Omega(8^u)\) extension. A balanced four-vertex construction instead occupies \((6\cdot8^u+1)/7\) residues in its natural digit torus. |
| Arbitrary-degree polynomial identities on the packed error digits | For typical downward XOR masks, their common modular zeros fill \(2^{3k-O(\log n)}\) triples inside the ordinary box. At an appropriate odd first multiplier, reporting this relaxation still costs \(2^{56.5T-O(\log n)}\). An exact quadratic formulation with auxiliary bit variables gives a separate, unrestricted problem. |

The open cases include independently recentered **complete** posting schemes, joint arithmetic keys that prune before charging a cell's whole support, and residual-specific polynomial systems with extra variables.

## Model

Use \(N=2^n,\ T=n/64,\ a=\lfloor(30n+32)/64\rfloor,\ b=\lfloor(27n+32)/64\rfloor\), and \(A_j(z)=z\oplus(z\gg j)\). Write
\[
  v=A_a(u),\qquad y=K_1v,\qquad w=A_b(y),\qquad x=K_2w.
\]
The two inputs are \(u,u+G\) modulo \(N\). A full-rank binary observation gives \(M_Lx_L\oplus M_Hx_H=t\). Write \(I=K_1^{-1},J=K_2^{-1}\bmod N\). The final binary-linear shift can be absorbed into \(M\). All solvers list every seed for their supplied target. The time exponents charge construction and average only over a uniform target. In particular, the mean number of full lifts passing a target-independent predicate equals its ambient pair count divided by \(N\).

Since \(A_a\) changes only the low \(n-a\) bits, \(v_H-v_L\) belongs to \(G+[-W,W]\), where \(W=2(2^{n-a}-1)\). The historical balance is \(n-k=n-a+3k\), or \(4k=a\). At the optimum \(3k=22.5T\). The \(27T\) is the shift \(b\).

## 1. When disjoint physical supports actually exist

Suppose a Cartesian product of lists lies in the target fiber, with physical words obtained by XORing the lists' contributions with an affine base. The elements of a list can be arbitrary. For either physical word, fix all but two lists and pick any two differences \(u,v\) from them. The mixed integer difference at a base \(x\) is
\[
  (x\oplus u\oplus v)-(x\oplus u)-(x\oplus v)+x
     =\sum_{j\in\operatorname{supp}(u\land v)}\pm2^{j+1}.
\]
If the support is nonempty its lowest bit gives the exact dyadic valuation. Consequently the word, multiplied by any odd \(J\), has a representation as a sum of unary arithmetic functions modulo \(N\) **if and only if** each position below the MSB varies on at most one list. Sufficiency follows by adding the unary changes from the base. The top bit has order two. This test allows separate signed arithmetic keys and arbitrary recentering on each word. It quantifies why exact integer addition on a disjoint split of the left word alone is insufficient.

For disjoint physical column sets \(S_i\), the largest localized binary direction space has dimension
\[
       d_i=|S_i|-\operatorname{rank} M_{S_i}.
\]
It is obtained by eliminating the columns in that block. Eliminate once more on the block images. For a full partition this gives exactly \(2^{n-\sum_i d_i}\) common cosets, each a Cartesian product of the local kernels. The literal construction costs \(2^{n-\sum_i d_i}\sum_i2^{d_i}\) list entries, has \(2^n\) leaves, and uses \(O^*(\sum_i2^{d_i})\) space. Our three- and four-block implementations compute the actual \(Jx_L,Jx_H\) by adding the separate changes on these supports.

**Dense obstruction.** For an iid binary \(n\times 2n\) matrix, the probability that a fixed \(n\times s\) column submatrix loses \(d\) ranks below \(\min(s,n)\) is at most \(C2^{-d(|n-s|+d)}\). Count \(d\)-dimensional null spaces on the shorter side and use the probability that a fixed space is annihilated. A union bound over all \(2^{2n}\) supports gives simultaneous losses \(O(\sqrt n)\) with probability \(1-2^{-\Omega(n)}\). Conditioning on both halves being invertible costs only a constant factor.

For any fixed number of lists, at most one disjoint support can exceed \(n\) physical coordinates. Sharing the two MSBs adds at most two dimensions on each list. Thus, for the same matrix, *every* additive product of this kind has all but at most one list of size \(2^{O(\sqrt n)}\). Its number of covered points is at most its longest list size times \(2^{O(\sqrt n)}\). Summing across a cover of the \(2^n\) points proves the occurrence lower bound, even if the supports change with the target or product and points have several representations. Streaming the pair sums saves storage. A Wagner restriction on an internal partial sum may discard a uniquely represented point. Restoring complete coverage pays the same occurrence bound in this model. Shared preprocessing of an implicit nonlinear product has a different cost measure.

## 2. Middle-word dissection and its exact exponents

A literal full-state meeting from both ends already has an exact count. The \(n\)-dimensional observation fiber maps bijectively onto \(2^n\) distinct middle pairs under the two branch permutations. The bottom raw-seed list also has exactly \(2^n\) distinct middle pairs because its first coordinate is a permutation. Materializing either list costs \(2^n\). Hashing both sides uses \(O^*(2^n)\) time and space. Streaming the physical side and directly testing the observation uses \(O^*(2^n)\) time and polynomial working space, as in the independent oracle. The partial meeting analyzed below removes entries by using projected middle digits.

For an ordinary dissection hash with \(2^\lambda\) internal values, \(\rho\) representations of a given witness can occupy at most \(\rho\) internal buckets. With one uniformly selected bucket its success probability on that witness is at most \(\min(1,\rho\,2^{-\lambda})\). The same count applies to overlapping representations of signed displacement digits. A target-conditioned internal key or a proof of redundant coverage can change that analysis. Any design that still materializes every full lift of the visible-tag difference predicate has the candidate floor below irrespective of its representation count.

Fix \(p\) low output bits on each branch. These determine \(Jx\bmod2^p\). A bit \(i\) of \(y=A_b^{-1}(Jx)\) is known exactly when every source \(i+jb<n\) is below \(p\). Odd multiplication makes every missing source available as a true completion. Let \(\pi\) pack the resulting runs in low-to-high order. In units of \(T\) their total width is
\[
 r(p)=
 \begin{cases}
 0&p\le37,\\
 2p-74&37\le p\le54,\\
 3p-128&54\le p\le64.
 \end{cases}
\]
At unequal prefix widths the common tag uses the smaller width. All its \(2^r\) values have equal ambient multiplicity on a full word.

Pad the first-word displacement interval to \(D+[0,2^h)\), \(h=n-a+O(1)\). Split its variable digit into \(h_0\) pooled low bits, \(h_L\) left-list bits and \(h_R\) right-list bits. Compare the tags of the left and right prefixes shifted by the known middle-word head contributions. The remaining offset tags come from the *one* progression \(K_1[0,2^{h_0})\). Modulo the span of the high columns on both shores, equality of complementary binary syndromes is mandatory. A compatible pair is lifted by Gaussian elimination. On a lift, invert both branches and require the actual displacement heads as well as the stride. Each physical seed has unique heads.

**Index.** For the starts \(s_j\) and packed offsets \(d_j\) of the visible runs, let \(E\) be the sums of \(\{-1,0,1\}2^{d_j}\) over positive starts. Then
\(\pi(x+y)-\pi(x)-\pi(y)\in E\bmod2^r\). These are the incoming carry and the preceding outgoing carry at each seam. At \(h_0=0\), sorted Cartesian sums suffice, probing a constant number of offsets. A Schroeppel–Shamir heap merges translated sorted rows of the shorter operand. Rotate each other operand past its cyclic wrap. An equal-key group needs only a contiguous range per row. Their Cartesian products stream every matching pair, including multiplicities. The pure three-list version binary-searches the unshifted list.

For \(h_0>0\), use the odd version \(\rho(x)\) of \(\pi(x)\), defined to be \(-\pi(-x)\) on negative centered words. It differs from \(\pi\) by at most one unit per seam and has additivity error at most four. For \(j\ge1\) let
\[
 P_j=\{\rho(K_1z)+\textstyle\sum e_i2^{d_i}:
       |z|\le j2^{h_0},\ |e_i|\le12j-4\}.
\]
These sets are symmetric, \(P_i+P_j\subset P_{i+j}\), and each fixed \(P_j\) fits in a bounded number of translates of \(P_1\). For the last claim cover the \(z\) interval by units, then cover the seam boxes while absorbing \(\rho\)'s four-unit translation error. Greedily assign unowned tags to a center within \(P_2\). Center \(P_1\) neighborhoods are disjoint. A true pair has centers differing by \(P_5\), and a joined pair differs by \(P_9\). The number of neighbors per center is bounded by \(|P_6|/|P_1|=O(1)\). Generating all tags and neighborhoods costs \(O^*(2^r+2^{h_0})\). The program uses cyclic sliding sums to dilate a palette by each seam. It enumerates only jointly compatible quotient labels.

**Time.** Write \(s=\max(h_L,h_R)\). The explicit unary charge is \(p+s\). The full-lift exponent, including spurious head assignments, is
\[
           h_L+h_R+n-(r-h_0)_+ + O(\log n)
\]
in the worst case over the first multiplier. The upper bound follows from \(|P_9|=O(\min(2^r,2^{h_0}))\) and independent uniform ambient tags. For the lower bound take \(K_1\) uniform odd. A collision of two exact tags from the length-\(2^{h_0}\) progression puts their scaled difference into a bounded number of seam tags. If the index difference has valuation \(v\), its scaled value is uniform on that valuation class. At most \(2^{n-r}\) full words have a specified tag. The collision probability is \(O(2^{v-r})\), and there are \(O(2^{2h_0-v})\) ordered pairs of that valuation. Expected collision energy is \(O(2^{h_0}+n2^{2h_0-r})\). Cauchy–Schwarz and Markov give a single odd multiplier with at least \(2^{\min(h_0,r)}/\mathrm{poly}(n)\) distinct tags at every one of the polynomially many cuts and splits. The same proof works for a translated progression. The lower exponent prices each instance-selected cut over uniform targets. It does not assert concentration on individual targets or analyze a cut selected after comparing target-specific populations. Every possible displacement tag must occur in a complete difference-only acceptance set. For each tag, a fraction \(2^{-r}\) of all ambient pairs passes. This last step concerns a join charging **all full lifts of the accepted tag differences**.

At the minimizing cuts the setup terms are smaller. The following rates are bits per \(T\). Entries above 64 can of course be replaced by a raw scan.

| Explicit head charge \(s\) | Best \(p\) | Time | Example |
|---:|---:|---:|---|
| \(0\) | \(56.5\) | **56.5** | Entire displacement pooled as the third list |
| \(0\le s\le10\) | \((226-s)/4\) | \(56.5+3s/4\) | A materialized head and a pooled tail on either shore |
| \(10\le s\le34\) | \((172-s)/3\) | \((172+2s)/3\) | Remaining cuts use two common middle runs |
| \(17\) | \(155/3\) | **\(206/3\)** | Four lists with both \(17T\)-bit heads explicit |
| \(34\) | \(46\) | **80** | Three lists with all \(34T\) bits on one shore |

For \(r<h_0\) the saturated lift charge is \(n+h_L+h_R\), which cannot improve these optima. At the balanced cut, pooling reaches the old exponent through a different index.

**Space.** If the two prefix projections to the high-column quotient have ranks \(q_L,q_R\), a common quotient label contains \(2^{p-q_i}\) prefixes on shore \(i\). The heap implementation has space exponent
\(\max(p-q_L,p-q_R,h_L,h_R)\). The pooled implementation, storing left head postings, has exponent
\(\max(r,p-q_L+h_L,p-q_R,h_L,h_R)\). Either shore may be stored. Palette elements are deduplicated directly in the \(2^r\)-tag universe. On a transverse invertible-halves cut \(q_L=q_R=n-2(n-p)\), so the fully explicit four- and three-list spaces are **\(17T\)** and **\(34T\)** at the displayed optima. The pooled space there is **\(41.5T\)**. Arbitrary singular halves obey the rank formulas. These are working spaces, in addition to any returned answer list.

## 3. Coupled upper bands with unrestricted numerator entropy

The result here is about the **integer support charge**, including the cost of false remainders in the earlier reporter. A modular collision after applying \(I\), or a key depending jointly on the two arithmetic phases, can change that charge.

Use actual bit counts in this section. The upper pre-shift limb comprises positions \([n-b,n)\). Its current value is \(Q\). The three pieces of \(y\), up to their fixed placements, are
\[
              Q,\qquad Q\oplus m,\qquad Q_{\ge2b}\oplus m'.
\]
Here \(Q_{\ge2b}\) is the upper part at absolute positions \([2b,n)\). The two downward masks \(m,m'\) are independent uniform digits under uniform exterior words. Indeed the middle and bottom pre-shift limbs determine them by an invertible triangular XOR. Both are below all the variable upper positions.

Let the top \(k\) raw output bits vary. Below their start \(c=n-k\), allow a fixed number of disjoint raw bands starting at \(s_j\ge n-b\). At fixed posted remainder, raw band \(j\) takes the values \(i_j+d_j z_j\), with positive odd \(d_j\le2^{x_j}\) and a complete quotient interval \(0\le z_j<2^{u_j}\). Its full raw width is \(u_j+x_j\) up to bounded rounding. Set \(r_j=d_jJ\). **Every** numerator residue is allowed. Top bits and all quotients on each shore range jointly. Define the pivot sites
\[
 P=[c,n)\ \cup\ \bigcup_j[s_j,s_j+u_j),\qquad d=|P|,\qquad
 f=|P\cap[n-b,2b)|,\qquad X=\sum_j x_j .
\]
Odd triangularity means all \(2^d\) pivot patterns of \(Q\) are available on every record. Use the unique completion \(Q^0\) with zero pivot bits as the common reference for the three arithmetic differences. Within one posting cell, charge its **single joint set of signed difference triples** \(S_C\). This includes overlap or cancellation of any of the bands with the top hole. It suffices to keep the three limb differences modulo their respective limb widths, losing at most a constant for the endpoint sign recovery below.

A cell may contain any edges of a bipartite graph on the records. Write \(w_C\) for its fractional cover weight, \(e_C\) for its edge density under independent records, and \(p_C,q_C\) for its vertex projection densities. Complete coverage implies \(\sum w_Ce_C\ge1\). Define
\[
 2^L=\max\{\textstyle\sum w_Cp_C,\ \sum w_Cq_C\}.
\]
The charged exponents are \(n-d+L\) for construction and \(n-a+2X+\log_2\sum w_Ce_C|S_C|\) for candidates. This even grants free recognition of each allowed edge. Both layouts are the same on the two shores. Inputs can select from \(2^{o(n)}\) layouts, and all the cells may depend on the multipliers. Arbitrary changes to the three reference coordinates are addressed in §4.

**Theorem.** At time \((56.5-\eta)T\) for fixed \(\eta>0\), the fraction of distinct odd \(K_2\) admitted by this interface is at most
\[
             2^{-(2.5+3\eta)T-L+o(n)}
\]
for a prescribed lower bound \(L\) on the successful load exponent. In particular, setting that lower bound to zero gives the unconditional interface deficit. This includes \(g>u+x\), different denominators and joint top-hole coupling. The earlier unit band attains limiting deficit \(2.5T\) as the saving approaches zero. Equality at fixed positive \(\eta\) is open. [Earlier attaining family](../xsetseed_astra_w23_universal_bridge/REPORT.md)

**First endpoint count.** Fix a left vertex with right neighborhood density at least \(e_C/p_C\). Give the right record every pivot bit equal to one. For fixed reference and endpoint upper words, the two downward differences recover the right mask bits at all changed positions. For example,
\[
  (Q\oplus m)-(Q^0\oplus m)
       =(Q-Q^0)-2\big((Q\mathbin{\&}m)-(Q^0\mathbin{\&}m)\big).
\]
Distinct masks on the changed sites have a unique lowest differing site and hence different integer results. Reducing modulo the limb loses at most its top mask bit. This works even when changed sites are scattered. The first coordinate distinguishes all \(2^d\) left choices. The all-ones endpoint exposes \(d+(d-f)\) downward mask bits before using any gaps.

For the conditioning in this argument, the reference bits outside the full raw bands and top hole are uniform independently of the two lower masks. Given the lower pre-shift words, solve the upper bits in increasing order. On each quotient band its zero pivot determines the quotient. At a free exterior site the raw bit maps bijectively to that pre-shift bit. Condition first on exterior reference bits retaining the neighborhood density, then on at most \(X+O(1)\) extra nonpivot reference bits inside the raw bands. The second step can cost \(X+O(1)\) bits of mask density. Given \(Q^0\), requiring all pivot bits to be one determines each raw quotient change modulo \(2^{u_j}\), in ascending order. Its representative has at most two choices. Set the top pre-shift bits directly. Thus there are only constantly many possible endpoint upper words after conditioning. All of this is valid for a fixed left neighbor set. Exchanging shores supplies the larger conditional degree
\[
           \delta_C=\max(e_C/p_C,e_C/q_C).
\]
Zero-density cells can be omitted. Cauchy–Schwarz gives the useful price for a genuinely non-product cell,
\[
 \sum_C w_C e_C\delta_C
 \ \ge\ \frac{(\sum_C w_Ce_C)^2}{\sum_C w_C\min(p_C,q_C)}
 \ \ge\ 2^{-L}.
\]
Already this excludes a saving if all pivots are at or above \(2b\). If the top hole covers the whole \([2b,n)\) limb, then \(d-f=n-2b\), and the same two charges exclude a saving as well.

**Why multiple gaps constrain one multiplier.** For an improving chart there is a quotient band below \(2b\). Freeze bands of quotient width less than \(2\ell\), where \(\ell=\lfloor n^{1/3}\rfloor\). This changes counts by \(o(n)\), including the cost of conditioning on their pivot bits. Let the lowest remaining band have start \(s\), width \(u\), and numerator \(r_1=d_1J\). The endpoint count above rules out the case where all remaining bands start above the seam. Put \(q=u-\ell,\ H=2^\ell\). Start at an all-ones pivot endpoint and cycle through the \(H\) possible values of the high \(\ell\) quotient bits of this lowest band. Its raw quotient change has the form
\[
                 2^q(t-b_0 H),\qquad 0\le t<H,\quad b_0\in\{0,1\}.
\]
The wrap \(b_0\) is a threshold in \(t\). All but at most \(\ell\) of the lowest band's pivot bits stay one. Set every higher pivot band back to ones by choosing its actual quotient. Each higher compensator can change later gaps. The following calculation includes these compensators.

Consider a nonpivot bit \(i\in[2b,c)\). Discard \(O(\ell)\) sites following each pivot-band end. Write \(A=i+1-s-q\). Conditional on the low \(A-\ell\) bits \(r_0\) of \(r_1\), let the next \(\ell\) bits be \(h\in[0,H)\), so \(r_1=r_0+2^{A-\ell}h\bmod2^A\). For every reference, the phase of the word at this bit, divided by \(2^{i+1}\) modulo one, has the form
\[
           \theta+\phi_\beta(t)+ht/H
\]
on the portion of the parameter set with carry and wrap decisions \(\beta\). There are constantly many possible decision transcripts. For a fixed transcript, that portion is an intersection of a fixed number of thresholds in orderings of \(t\) determined by \(r_0\), the denominators and the transcript. The thresholds and common phase \(\theta\) may depend on the exterior. The function \(\phi_\beta\) is independent of \(h\) and the exterior.

Here are the arithmetic details. Let \(Q^1\) denote the all-ones pivot endpoint and \(\Delta(t)\) the accumulated scaled integer change before band \(j\). Writing all positions in their physical word, its required quotient change is
\[
 z_j=\left[-r_j^{-1}
  \left(\left\lfloor\Delta(t)/2^{s_j}\right\rfloor+\epsilon_j\right)
      \right]_{2^{u_j}}-b_j2^{u_j}.
\]
The incoming carry \(\epsilon_j\) compares the lower residue of \(\Delta(t)\) with the lower residue threshold from \(Q^1\). The wrap \(b_j\) compares the canonical quotient change with the reference quotient's remaining room. Both are single thresholds in known functions of \(t\) once earlier decisions are fixed. Update \(\Delta\) by \(2^{s_j}r_jz_j\). Earlier pivot ends satisfy \(s_j+u_j\le i+1-\ell\). Computing their incoming change through those ends requires at most \(A-\ell\) bits of the driver slope. Also \(s_j\ge s+u=s+q+\ell\), so even their *final* contributions at bit \(i\) need at most \(A-\ell\) bits of \(r_j\). These are determined from \(r_j=d_jd_1^{-1}r_1\). In the driver term the unknown contribution from \(b_0H\) is integral. This proves the phase formula, including unequal denominators.

For all but \(\mathrm{poly}(n)\) choices of \(h\) given \(r_0\), the tested bit is one on a fraction \(1/2+o(1)\) of the \(t\)'s, **uniformly over all exterior thresholds and phases**. To prove this, fix a transcript and a positive integer Fourier harmonic \(v\le n\). Rank the \(H\) parameter values in each of its \(D=O(1)\) threshold orderings, breaking ties consistently. A threshold box is a disjoint union of at most \((\ell+1)^D\) dyadic boxes. A point belongs to at most \((\ell+1)^D\) dyadic boxes across all choices of scales. For any fixed such box \(B\), orthogonality in \(h\) gives
\[
 \sum_{h=0}^{H-1}\left|\sum_{t\in B}
   \exp(2\pi\mathrm i v(\phi_\beta(t)+ht/H))\right|^2
 \le H\,\gcd(v,H)\,|B|.
\]
Apply Cauchy to a threshold box's dyadic decomposition and sum over all dyadic boxes. The sum over \(h\) of the squared **maximum normalized threshold sum** is at most \(v(\ell+1)^{2D}\). Hence only polynomially many \(h\)'s allow any such sum to exceed \(n^{-3}\), even after unioning transcripts and harmonics. For the other \(h\), sum across transcripts. To turn this Fourier bound into a half-circle count, shrink the half circle by \(\delta=n^{-1/4}\) on each end and convolve its indicator with the order-\(n\) Fejér kernel. The kernel has unit mass and tail \(O(1/(n\delta^2))\), by its squared-sine formula. Its nonconstant Fourier coefficients have magnitude at most one. This gives the lower half-circle estimate, and applying it to the complement gives the upper estimate.

Call an exceptional position *bad* for this multiplier. Every other above-seam gap position changes from its zero-reference bit on a fraction \(1/2-o(1)\) of the probes, regardless of that bit's value. Some *single* probe therefore changes at least half the number of good positions, up to \(o(n)\). Each changed high gap bit exposes **two** independent downward mask bits. There are
\[
                      H_{\rm gap}=n-2b-d+f
\]
above-seam nonpivot positions. For fixed \(Q^0\), a selected probe has at most \(2^{\ell+O(1)}\) possible upper-word differences. Its index \(t\), all raw wrap choices and the top endpoint suffice by triangularity. Fix one retaining the corresponding fraction of the right neighborhood. This loses \(o(n)\) bits. With \(B\) bad positions (allowing the discarded seams), the complete cell lower bound is
\[
        |S_C|\ \ge\ \delta_C\,
           2^{\,3d-f+H_{\rm gap}-B-X-o(n)} .
\]

Each bad site specifies an \(\ell\)-bit window of \(r_1\) with only \(\mathrm{poly}(n)\) possibilities **conditional on its lower prefix**. The positions in the multiplier word are distinct across all physical gaps because the driver is always the same. The union of the windows has length at least \(B-o(n)\). A subfamily of \(O(n/\ell)\) windows covers that union. Greedily cover its first uncovered position with the interval reaching farthest right. Every other selected interval is disjoint. Encode their positions and polynomial-list indices in \(o(n)\) bits and the uncovered multiplier bits literally. Decoding in increasing order supplies the required lower prefix. Thus the possible driver numerators lose at least \(B-o(n)\) bits of entropy. This is where a single endpoint or a separate argument per gap would lose the distinct-multiplier bound.

Finally \(d\ge(7.5+\eta)T+L+O(1)\). The candidate budget and the edge-density inequality require
\[
 3d-f+H_{\rm gap}-B+X-L\ \le\ (22.5-\eta)T+o(n).
\]
Substitution gives \(B\ge(2.5+3\eta)T+X+L-o(n)\). Counting the possible denominators costs at most \(X+O(1)\) bits. Multiplication by a fixed odd denominator and inversion are bijections on odd residues, including all unconstrained high bits. This proves the theorem.

**Independent and joint translations with small difference sets.** There is a reference-free consequence. Allow *every edge* to translate its entire physical difference support by an arbitrary three-coordinate vector, chosen jointly from its records and the multipliers. Write \(\widehat S_C\) for the charged union. The canonical reference difference is itself attained on each edge. Subtract its translated copy from every other translated point of that edge. Therefore \(S_C\subseteq\widehat S_C-\widehat S_C\) for the canonical \(S_C\) just analyzed. Define the actual aggregate expansion
\[
 \Lambda=\log_2\frac{\sum w_Ce_C|\widehat S_C-\widehat S_C|}
                          {\sum w_Ce_C|\widehat S_C|}.
\]
If \(\Lambda=o(n)\), the entire theorem survives with arbitrary per-edge recentering. In particular this covers bounded-doubling lattice or progression supports and non-product posting graphs together. More generally, when a positive-width pivot band begins below the seam, the proof with these recenterings gives deficit at least \((2.5+3\eta)T+L-\Lambda-o(n)\) for uniform bounds on the indicated charges. With all pivots above the seam the basic endpoint and list charges already require \(\Lambda\ge4\eta T+2L+X-o(n)\) for any improvement. These calculations count the full translated support. Keys extracting a nonlinear pair-dependent predicate need not pay that cost.

## 4. What independent recentering can do

Take a full \(u\)-bit digit with two full downward copies and \(K=2^u\). One unshifted record has word triples \((z,z\oplus m,z\oplus t)\). Subtracting its zero-reference offsets and changing coordinates gives \((z,z\mathbin{\&}m,z\mathbin{\&}t)\). The change divides the two parity-constrained differences by two. Integer translations in the new coordinates correspond to legitimate integer translations in the original coordinates.

Let the left masks be \((0,0)\) and let the right masks be arbitrary. On the right add \(t\mathbin{\&}\neg m\) to the second coordinate. At each site the two projected bits now belong to
\[
                            \{(0,0),(1,0),(1,1)\}.
\]
All \(3^u\) patterns occur. For a fixed pattern, its last-coordinate word \(v\) must be contained in \(z_R\), and every such \(z_R\) occurs. As \(z_L\) varies freely, the first difference \(z_R-z_L\) fills exactly \([v-(K-1),K-1]\). Summing \(2K-1-v\) over patterns gives exactly
\[
                         3^{u-1}(5K-2).
\]
The full right neighborhood has density one. This contradicts a direct \(K^3\max(p_C,q_C)\) lower bound for independently recentered cells. Its difference-set expansion is at least \(u\log_2(4/3)-O(1)\), by the preceding reference subtraction. The left masks here have density \(4^{-u}\). Using this cell as an all-mask solver would require accounting for the other left masks.

There is also a balanced design with an exact calculation. The four possible direction vectors in normalized coordinates are \(v_{ab}=(1,a,b)\). Since \(v_{00}+v_{11}=v_{10}+v_{01}\), translate their unit segments onto the four edges with vertices \(0,v_{00},v_{01},v_{00}+v_{11}\). Those last three vectors have determinant of magnitude one. In their basis every digit of either shore is one of \(0,e_1,e_2,e_3\). The union of the two-shore differences modulo \(K\) has size \((6\cdot8^u+1)/7\). The integer support differs by a bounded factor.

For an exact finite-state proof, the signed digit alphabet is all differences of those four points. An incoming integer carry lies in \(\{0,-1\}^3\). For a requested parity triple retain each matching digit and divide the adjusted triple by two, rounding down. Determinize this eight-state carry automaton by taking subsets. From the initial singleton, 000 keeps it, 111 rejects, and each other letter enters a set of 31 nonempty subsets closed under *every* letter. The complete transition construction and closure check are in the certificate. Thus the first nonzero triple can be any of six letters and the rest are unconstrained. The count is \(1+6\sum_{j=0}^{u-1}8^j\). Independent single-record recentering helps the first cell exponentially and gives only a constant factor in this balanced construction. A complete, cheaply searchable scheme with the first behavior remains open. [Finite-state and integer supports](certify.py)

## 5. Polynomial small roots on packed XOR digits

A polynomial in a packed word with integer coefficients preserves every dyadic congruence. For example, \(0\) and \(2^b\) agree modulo \(2^b\), whereas \(A_b(0)\) and \(A_b(2^b)\) differ at bit zero. A stronger result applies to **implicit multivariate polynomial equations of arbitrary degree**, including equations with coefficients chosen separately for each mask.

**A dyadic interpolation lemma.** Choose bit positions \(e_0<\cdots<e_{l-1}\), let \(m=2^l\), let \(E=e_{l-1}+1\), and put \(s_i=\sum_{j<l}2^{e_j}i_j\) for \(0\le i<m\). If an integer polynomial vanishes on these points modulo \(2^{b'}\) and \(m-1\ge b'\), it vanishes on every integer congruent to any \(s_i\bmod2^E\).

To prove it, put \(e_l=E,\ F_j(X)=\prod_{i<j}(X-s_i)\). For \(j<m\), the minimum valuation of \(F_j\) on the nodes is attained at \(s_j\) and equals
\[
             w_j=je_0+\sum_{t=1}^l(e_t-e_{t-1})\lfloor j/2^t\rfloor .
\]
Indeed \(\nu_2(s_i-s_h)=e_{\nu_2(i-h)}\) for different indices. In every \(j\) consecutive indices a specified residue mod \(2^t\) occurs at least \(\lfloor j/2^t\rfloor\) times, with equality simultaneously for the distances from \(j\) to \(0,\ldots,j-1\). The same lower bound applies at **any** \(X\equiv s_h\bmod2^E\), including \(w_m\ge m-1\). Expand the polynomial by successive monic division in the Newton basis, leaving a multiple of \(F_m\). Evaluation successively at \(s_j\) forces its \(F_j\) coefficient to be divisible by \(2^{(b'-w_j)_+}\). Every term therefore vanishes at the indicated \(X\). Fixing all but one variable and repeating the lemma extends it to Cartesian products. Substituting integer affine coordinates into an arbitrary multivariate polynomial preserves the conclusion.

**Application to one actual record.** For a top hole \(k\le n-2b\), the three freely affected windows have the form
\[
                       (z,\ z\oplus m,\ z\oplus t).
\]
The four signed bit directions are \(v_{\sigma\tau}=(1,\sigma,\tau)\), \(\sigma,\tau\in\{-1,1\}\). Fix three distinct types. They have determinant of magnitude four. Under uniform ambient output words the two masks are independent uniform digits. With probability \(1-o(1)\), each chosen type occurs at least \(2\lceil\log_2(b'+1)\rceil+2\) times in the first \(D=O(\log n)\) positions, for any fixed polynomial bound on \(b'\). This follows from the binomial tail, taking the constant in \(D\) large enough. The cut of interest has \(k=\Theta(n)\).

Start at any actual completion \(z_*\). Within each selected type, at least half those sites have the same starting bit. Toggle only those sites, independently. The resulting triples are the actual triple plus a signed integer linear image of three independent sparse counters of the interpolation lemma. Zero belongs to every counter. It follows that **every** modular polynomial identity valid on all these completions also vanishes after perturbations
\[
               \sum_{j=1}^3 2^D h_j v_j,\qquad h_j\in\mathbb Z .
\]
Both signs are included regardless of the starting orientations. This conclusion even permits independent translations of the record. On a constant fraction of full left words all three actual digits lie in the interior \([2^k/8,7\cdot2^k/8]\). Their unconditional joint distribution is uniform. Intersect with the preceding high-probability mask event. Taking \(|2^D h_j|<2^k/32\) keeps every digit in its literal box and gives \(2^{3k-O(\log n)}\) distinct triples.

The analogous obstruction for **integer equalities** has an exact degree in a useful example. Give each of three independent directions \(t_j\) bit sites, with no fourth type. In their rational basis the actual graph is a product of three sets of sizes \(2^{t_j}\). Its least total degree of a nonzero polynomial vanishing on the graph is \(\min_j 2^{t_j}\). The univariate product over the shortest coordinate attains this. Univariate root counting in each coordinate rules out every smaller degree. This is a statement about a common equality for unconditioned completions.

**Consequence for the linear lattice relaxation.** Consider a reporter that accepts a small-error witness when it satisfies the unit-noise interval, the three packed digit ranges, the scalar residue equation, and any collection of word-polynomial identities valid for all completions of those fixed records. Joint identities may include the noise and a *symbolic* residual provided they are valid for each noise value and every residue induced by the completion. Substitute the scalar linear expression before applying the lemma. At ordinary word precision reduction of a residue is automatic. At a lifted precision the same argument applies to identities valid on all integer lifts of the scalar congruence, by substituting its linear expression plus an arbitrary multiple of \(N\). Polynomially many modulus bits \(b'\) suffice for the same \(D=O(\log n)\).

Fix the actual right completion. On the constant-density left event, the fake perturbations above supply a **common**, mask-independent set \(B_k\) of \(2^{3k-O(\log n)}\) packed signed changes to \(y_L\). They are distinct modulo \(N\) because the three digit slots are spaced by \(b\ge k\) and the chosen perturbations stay strictly within their widths. Thus the scalar acceptance set around the *actual* displacement includes \(I B_k+V\), where \(V\) is the unit-noise interval of length \(\Theta(2^{n-a})\).

For distinct \(s,t\in B_k\), the chance over odd \(I\) that \(I(s-t)\) has circular magnitude less than \(|V|\) is \(O(|V|/N)\). A valuation class with step larger than the interval gives probability zero. Each intersecting pair of translates adds at most \(|V|\) representation collisions. The expected energy is
\[
               O\big(|B_k||V|+(|B_k||V|)^2/N\big).
\]
Choose one odd \(I\) satisfying this bound up to a polynomial factor for every \(k\) using Markov and a union bound. Cauchy–Schwarz gives
\[
       |I B_k+V|\ge \min(N,2^{n-a+3k})/\mathrm{poly}(n).
\]
Given the actual left word, \(I(y_H-y_L)-G\) is uniform on independent ambient right words, for **every** fixed \(G,J\). The right completion can always be its actual value. Multiplying this fraction by the target-mean \(N\) full lifts proves the matching candidate lower bound. A prefix reporter pays \(2^{n-k}\) unary entries on an invertible-halves instance, giving the minimum \(2^{56.5T-O(\log n)}\). For larger cuts one can freeze the extra missing sites at their actual values and vary the top \(n-2b\) sites alone. Their changes embed affinely into the same three physical limbs and already give \(2^{n-O(\log n)}\) candidates. Reading extra bit variables or changing the acceptance rule goes beyond this proof.

Powers and polynomial multiples of a scalar congruence alone vanish on every witness of that congruence. The interpolation argument additionally covers nonlinear identities on the actual packed XOR support. Guessing carries may change the available sparse counters. The lemma still applies when enough same-type sites survive sufficiently early, with the actual \(E\) from their positions.

**Coupling the real first-round equations.** The interval argument also has a hard growing-stride family when the reporter imposes *every* modular polynomial identity on the joint packed graph
\[
           (u,u+G,A_a(u),A_a(u+G)).
\]
This result allows the exact stride, the true high digits of the two first words, and independent full polynomial systems on the two stages. It still uses free top completions in the prefix test. It concerns identities valid across the raw graph or across the subcubes below.

Take \(D_0=C\lceil\log_2(b'+1)\rceil\) for a sufficiently large constant. Set the low \(D_0\) stride bits alternating, with bit zero one, and set the stride to zero on \([a-D_0,a+D_0)\) and \([2a-D_0,2a+D_0)\). All other bits can be chosen freely. The intervals are disjoint at growing widths. For uniform \(u\), an incoming carry survives either guard of \(D_0\) zeros with probability at most \(2^{-D_0}\). Thus in the test windows at \(a,2a\) the two raw words agree except on a set of probability \(o(1)\).

Take \(i=4j+2<D_0\). Prescribe \(u_i=u_{a+i}=u_{2a+i}=0\). Making the two raw bits just before \(i\) both zero or both one forces the carry into \(i\) to zero or one, respectively. The two preceding alternating stride bits contain both values. The two alternatives give opposite \(u_{H,i}\). These patterns use disjoint raw bits across the selected \(i\)'s. With probability \(1-o(1)\) each occurs at least \(\lceil\log_2(b'+1)\rceil\) times. On the guard event, toggling any subset of their \(u_{a+i}\) sites toggles exactly those sites in \(u_H\) as well. Each toggle contributes \(2^i\) times one of the two vectors
\[
             (2^a,\,2^a,\,2^a+1,\,2^a+1),\qquad
             (2^a,\,2^a,\,2^a+1,\,2^a-1).
\]
The sparse-counter lemma now allows subtracting equal multiples of these two vectors. Holding the raw pair and \(v_L\) fixed, **any multiple of \(2^{D_0+1}\) can be added to \(v_H\)** in the polynomial closure. A constant interior restriction and an interval of small such multiples retain the true high digit of \(v_H\), and hence also the original noise bound. The number of usable first-stage noises is \(2^{n-a-O(\log n)}\).

For the joint candidate lower bound, choose that fixed progression \(V'\) of noises symmetric about zero with radius at most \(2^{n-a}/128\). For a true seed and fixed \(e\in V',s\in B_k\), define an observed right middle word \(y_H^{\rm obs}=y_H^{\rm true}+K_1e+s\bmod N\). It is uniform as the true seed ranges uniformly, for each fixed \(e,s\). On the right-digit interior and typical-mask event, its packed completion hull contains \(y_H^{\rm obs}-s\). On the first-stage event just proved and with \(v_H^{\rm true}\)'s low digit away from its ends, the first-stage hull supplies \(v_H^{\rm true}+e\). These two witnesses meet exactly. A union bound gives a constant fraction of seeds satisfying both events. For example the three right digits have interior probability \((3/4)^3\), and the first low digit loses at most \(1/64\) at its two ends. No independence between the rounds is needed.

For the earlier energy calculation with \(V'\), the off-diagonal upper bound is \(O(|B_k|^2|V'||V|/N)\), since an intersecting translate overlaps in at most \(|V'|\) points. The polynomial ratio \(|V|/|V'|\) preserves the exponent. Select one odd first multiplier good at all cuts, and one representing pair \(e,s\) per distinct offset \(K_1e+s\). For each seed, distinct offsets give distinct observed right outputs, while the actual left output identifies the seed. Charging full lifts over the target gives the same \(56.5T-O(\log n)\) wall. This argument imposes the actual first-step graph's packed polynomial consequences, without assuming independent physical values of its two errors.

**Plain word equations can do still worse.** If the second shift is represented solely by all word-polynomial congruences in \((y,w)\), even a completely exact first round leaves at least \(2^{n-O(\log n)}\) target-mean full pairs. At low sites \(i<b\), toggling \(y_i\) toggles only \(w_i\). The two directions for \((y,w)\) are \((1,1)\) and \((1,-1)\), with orientations from the starting bits. For uniform physical \(y\), both directions occur often in the first \(O(\log n)\) sites. The interpolation lemma lets their arbitrary signed multiples cancel the change to \(y\) and add any multiple of \(2^{O(\log n)}\) to \(w\). At each good true seed hold its actual \(y_H\) fixed and use those distinct \(w_H\)'s. Multiplication by odd \(K_2\) preserves their count. This statement prices a pure packed-gate relaxation. An explicit high-digit equality or extra per-bit variables supply information outside it.

**Exact quadratic encoding with auxiliary bits.** Introduce the bits of the six words \(u_L,u_H,y_L,y_H,x_L,x_H\). Each satisfies \(b_i(b_i-1)=0\bmod N\), which forces exactly 0 or 1 since one of two consecutive integers is odd. Each shifted XOR bit is \(b_i+b_j-2b_i b_j\) with an out-of-word tap set to zero. Weighted sums encode the four multiplication equations and the stride. For a binary observation row multiply its integer parity equation by \(2^{n-1}\) modulo \(N\). This is an exact quadratic system with \(O(n)\) variables and equations. Its solutions correspond exactly to seeds. A low-degree algebraic description therefore exists with auxiliaries. No beneficial time bound for solving it, or universal determinant obstruction for arbitrary carry guesses or polynomials specialized after inspecting a particular residual, was established.

## 6. Reproduction and verification

From this directory, with a C++20 compiler, Python 3.10+ and NumPy, run

~~~sh
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD"
c++ -std=c++20 -O3 -Wall -Wextra -Werror middle.cpp -o .middle
python -B verify.py --widths 12
python -B certify.py | diff - certificates.txt
python -B verify.py | diff - verification.csv
~~~

For example, this runs the four-list solver on the full native displacement interval of a reproducible \(2^{16}\)-point left-output section.

~~~sh
python -B verify.py --emit 64 ss4-full | ./.middle
~~~

The public input is decimal whitespace-separated integers. Start with \(n,p,h_0,h_L,h_R,K_1,K_2,G,t,D\). Then for each of the two branches give its active output mask, fixed word outside the mask, and \(n\) binary syndrome columns in order from bit zero. The displacement must belong to \(D+[0,2^{h_0+h_L+h_R})\bmod N\). For whole-domain runs use \(D=G-2^{n-a+1}\bmod N\), total width \(n-a+2\), and all output bits active. The heap path uses \(h_0=0\). Passing 3 or 4 as the executable's argument selects the corresponding physical-support solver. The first output line gives prefix visits, full lifts and answer count. The remaining lines are sorted seeds. The finite implementation caps explicitly allocated palette universes at \(2^{28}\) tags. Heap joins avoid that universe. [Solver](middle.cpp) · [Instances and independent oracle](verify.py)

**All 92 sorted-list comparisons passed**, preserving multiplicity across 219,791,360 oracle point-comparisons.

| Suite | Comparisons | Domain |
|---|---:|---|
| Physical three/four lists, pooled displacement, mixed heads, direct three-list and four-list streams | 84 | All raw seeds at each \(n=12,\ldots,24\), plus a native \(2^{16}\)-point left-output section for each method |
| Native full displacement interval | 3 | \(2^{16}\) left outputs each, production multipliers and stride |
| Selective pooled controls | 3 | Complete \(n=20,24\) scans and a native \(2^{16}\)-point section, unit first multiplier and a three-bit middle-offset class |
| Empty and exhaustive answer targets | 2 | Width 12, zero stride, including all 4,096 seeds |

The six basic native rows also restrict the displacement to a nine-bit class. The separate native full-interval rows exercise \(18+18\) explicit bits, all 36 pooled bits, and \(34+1+1\) mixed bits. The four-list full-interval row produced 16 lifts from a 1,024-point affine fiber within its output section. The selective pooled controls produced 828,772 lifts at width 24 and 2,124 on the native section. The ordinary reduced-width pooled grids saturate at these small dimensions. None of these measurements estimates the asymptotic exponent. [Exact verification rows](verification.csv)

The oracle scans raw inputs forward on reduced widths. On native sections it scans every allowed left output, inverts it independently with an XOR sum over all shift multiples, then recomputes both branches forward. It applies the same output section and displacement predicate. Identical oracle instances are reused across methods. The algebraic checks include 37,440 mixed word rectangles, all degree-reduced polynomial functions modulo 8 on eight sparse counter sets, 95,584 extension checks, 11,808 compensated multiplier-window identities, 2,604 exact joint first-round cube tuples, and 3,584 evaluations of the auxiliary-bit system. The interpolation obstruction is asymptotic in the number of available digit sites. Its separate native word-precision example certifies an actual nonphysical polynomial root. [Certificate generator](certify.py) · [Exact certificate output](certificates.txt)

The comparison baseline and earlier fixed-width and mask-cell hypotheses come from the campaign synthesis and the two preceding reports. [Campaign synthesis](../../MATH_AND_WAVES.md) · [Wave 23A](../xsetseed_astra_w23_xor_cancel/REPORT.md) · [Wave 23B](../xsetseed_astra_w23_universal_bridge/REPORT.md)
