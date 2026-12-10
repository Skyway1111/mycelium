# Wave 9C — Solving on physical common-seed fibers

**The uniform classical running-time frontier remains \(2^{113n/128}\) in this investigation.** Three concrete obstructions are stronger than the earlier results. An explicit stride forces per-fiber two-list materialization to spend \(2^{56.85998025n/64+O(1)}\) in aggregate. At the \(47+17\) cut, independent inverse charts using the canonical relaxed box cost at least \(2^{59n/64-O(1)}\) for every multiplier pair at a fixed width on the bit-reversal graph, and **\(2^n\) on a hard growing family even with a width selected per bucket and target**. On the complete 16,202-seed native fiber, the least possible degree of an extension of a specified dense syndrome to the 17 raw variables is exactly **13**. These results leave a solver that conditions its nonlinear search on the target open. The aggregate multi-flat threshold also remains open.

All asymptotic results use odd multipliers that may grow, an arbitrary word stride, and a uniform target for mean charges. Hard instances are existential within that regime. Write \(A_s(u)=u\oplus(u\gg s)\), \(v=A_a(u),\ y=K_1v,\ w=A_b(y),\ x=K_2w=F(u)\), with word operations modulo \(2^n\). The other path starts at \(u+G\). The observation is \(M_Lx_L\oplus M_Hx_H=t\), with joint rank \(n\). The shifts are \(a=\lfloor(30n+32)/64\rfloor, b=\lfloor(27n+32)/64\rfloor\). The balanced cut is \(q=\lfloor(n-a)/2\rfloor,p=n-q\). Its physical label fixes the low \(p,q\) raw bits on the two paths. For asymptotic constructions set \(n=64m\). Units such as \(47m\) denote bit counts. The earlier label-count upper exponent is \(49.8826m\), so \(2^{14.1174m}\) is a lower bound at exponential precision on the arithmetic mean bin size. An individual bin can have any substantially different size permitted by the carry equations. [Wave synthesis](../../MATH_AND_WAVES.md) · [Wave 7 product covers](../xsetseed_astra_w7_affine/REPORT.md) · [Wave 8 physical fibers](../xsetseed_astra_w8_circuit/REPORT.md)

## 1. What the common seed buys before the target is used

Fix a long raw prefix \(l\), and write \(v=l+2^{47m}z\). Its inverse is \(u=v\oplus(v\gg30m)\oplus(v\gg60m)\). Fix the top \(4m\) bits of \(z\). The other \(13m\) bits can affect \(u\) only in \([17m,30m)\) and \([47m,60m)\). The short label observes \(u+G\) in \([0,17m)\) and \([30m,47m)\). Its only remaining dependency is the single addition carry entering position \(30m\). In the first variable band the input is the low part of \(z\) XOR a known mask. The carry is an integer threshold on that masked word, with the entering carry already determined. Either side of a threshold is a disjoint union of at most \(13m+1\) binary prefix cubes, and XOR with a constant preserves such cubes. Consequently **all physical bins together** have an explicit partition into \(O(n)2^{51m}\) input cubes of dimension at most \(13m\). Enumerate \(l\), the top \(4m\) bits and the threshold intervals. No enumeration of all \(2^{17m}\) extensions per long label is needed to construct this partition. Solving separately at this granularity leaves only \(5.5m\) bits per \(51m\)-bit outer budget.

### An exact aggregate moment law for a growing stride

Put \(r=4m\) and choose \(G\) with top bit set, alternating bits \(1,0,1,0,\ldots\) in \([a,a+r)\), and zeros elsewhere. Oddness is required of the multipliers only. The following construction works with **every** odd multiplier pair. For a fixed \(l\), the bits \(u_{a+i}\), \(0\le i<r\), are distinct top bits of \(z\) XOR known constants. The carry into position \(a\) is zero. The low \(q\) bits of \(u\) are unaffected by addition, and the short label bit at \(i\) is \(l_i\oplus G_{a+i}\oplus c_{a+i}\). The label therefore records the entire carry trajectory including the carry leaving position \(a+r-1\), since \(q>r\). Beyond the band all \(u_{a+i}\) used by this label are fixed. Distinct feasible trajectories give distinct labels.

At step \(i\) call the carry active when it differs from that stride bit. An active carry makes the next carry the input bit, so each of its two successors fixes that bit. An inactive carry has a single successor and leaves the input free. The next stride bit is the opposite. Thus each trajectory with \(s\) active steps gives **exactly one physical cube** of \(H=2^{17m-s}\) points. For \(0\le\theta\le1\), give a free bit weight \(2^\theta\). In the order inactive, active the one-step weighted matrix and Perron root are

\[
 T_\theta=\begin{pmatrix}0&2^\theta\\1&1\end{pmatrix},\qquad
 \lambda_\theta=(1+\sqrt{1+4\,2^\theta})/2.
\]

The initial state is active. The state after the last step can use the hypothetical next alternating stride bit to name its two possible values. Both are counted. The other \(13m\) bits are free. Summing over all \(2^{47m}\) long labels gives the exact expression \(2^{(47+13\theta)m}(0,1)T_\theta^{4m}(1,1)^\top\). Thus the exponent of \(\sum H^\theta\), per \(m\), is \(47+13\theta+4\log_2\lambda_\theta\). It equals 49.77696765 at zero, 56.41485504 at 0.4687, **56.85998025 at one half**, and 64 at one. The critical \(\theta\) on this family is 0.47468838. For every stride, Cauchy–Schwarz and the earlier label bound give \(\sum\sqrt H\le2^{56.9413m+o(n)}\). The lower construction is within 0.082 bits per \(m\) of that universal upper exponent.

In a label-local two-list procedure that represents every physical seed before target pruning, each list pair encoding at most one seed, \(AB\ge H\) and \(A+B\ge2\sqrt H\). Redundant representations can increase \(AB\). This proves the aggregate lower bound even if a generator knows the entire short-label restriction for free. It covers four-list implementations that materialize or stream **both complete joined halves** before applying the target. It leaves target-filtered intermediate lists and exponentially shared lists across labels outside the bound. [Exact trajectory checks](certificates.py)

### How much multi-flat work can the small bins absorb?

For a physical point set \(P\), charge \(C=r+V/2^n\) for visiting \(r\) target-independent flats of total volume \(V\) and listing their target intersections with multiplicity. This expectation follows by averaging each point over uniform \(t\). For \(h\) points of affine dimension \(d\), let \(U(s,j)\) be the sum of \(2^{b-1}\) over \(j\) positive integers \(b\) summing to \(s\), balanced to differ by at most one. A simplex of \(d+1\) points belongs to \(P\). A flat receiving \(b\) of these points needs dimension at least \(b-1\). Assign each point to one covering flat and discard unused flats to get the lower bound below. The upper bound groups arbitrary points into balanced pieces or takes their full hull:

\[
 \min_{1\le j\le d+1}(j2^n+U(d+1,j))\ \le\ 2^n C_{\min}\ \le\
 \min\{2^n+2^d,\min_{1\le j\le h}(j2^n+U(h,j))\}.
\]

Applied to **every attained bin** in the Wave 8C census, these give the following integers for the production multipliers. Divide the two numerical bounds by \(2^n\) to obtain aggregate charge. A coincident bound is exact. The last column counts bins of provably exact optimum under this test. Both multiplier families are in the data file. [Aggregate certificate](aggregate.csv) · [Input histograms](../xsetseed_astra_w8_circuit/census.csv)

| n | Labels | Lower numerator | Upper numerator | Exact bins |
|---:|---:|---:|---:|---:|
|12|1,024|4,207,168|4,207,168|1,024|
|13|3,584|29,370,304|29,370,304|3,584|
|14|4,096|67,220,288|67,220,288|4,096|
|15|7,424|243,496,540|243,496,540|7,424|
|16|8,192|591,230,208|591,230,208|8,192|
|17|25,216|3,306,530,400|3,306,530,400|25,216|
|18|37,632|10,005,219,040|10,005,219,040|37,632|
|19|50,688|27,295,863,808|27,295,863,808|50,688|
|20|144,896|152,239,287,520|152,239,287,520|144,896|
|21|151,552|368,478,484,480|368,658,409,472|142,054|
|22|223,232|1,291,414,634,496|1,375,792,312,320|184,250|
|23|480,256|4,416,634,380,896|4,416,635,158,528|479,924|
|24|1,417,216|24,482,479,458,304|24,482,508,240,896|1,415,412|

At width 24 even the upper bound lies below \(2^{20.477}\), versus \(2^{21.1875}\) at the asymptotic frontier's slope. This accounts only for the covers and their visits. Building them from a census read all seeds. The small-width comparison reverses at width 13, where the labels alone exceed the reference slope.

**All uncentered even XOR moments have a joint aggregate limitation.** Let \(E_j\) count ordered zero-XOR \(2j\)-tuples in a physical set of size \(H\), allowing repetitions. For an assigned piece of size \(h_i\) in a flat of volume \(v_i\), the \(j\)-fold XOR sum takes at most \(v_i\) values. Thus \(h_i^{2j}\le E_{j,i}v_i\). Hölder and disjoint assignments give \(H^{2j}\le E_j V r^{2j-2}\) for \(j\ge2\). This includes the earlier energy test at \(j=2\). Always \(E_j\ge H^j\) by pairing terms, and \(E_j\ge H^{2j}/2^{108m}\) by the containing affine space at the balanced cut. Put \(h=\log_2 H/m\le17\). The largest lower exponent on the scale \(\log_2\max(r,V/2^n)/m\) that any such inequality could force is at most

\[
 g_j(h)=\max(0,\min(jh-64,44)/(2j-1)).
\]

For \(j\le6\), \(g_j(h)/h\) is maximized at \(h=17\), with maximum at \(j=6\). For \(j\ge7\) it peaks at \(h=108/j\), giving \(44j/[108(2j-1)]\), decreasing in \(j\). The uniform maximum is \(\alpha=308/1404\). In **every** bin, numerical budgets \(r=\lceil H^\alpha\rceil,V=2^nr\) satisfy all these inequalities simultaneously, even if all the moments are known exactly. Summing and using concavity gives \(O(L^{1-\alpha}2^{n\alpha})\) for \(L\) labels, at most \(2^{52.980m+o(n)}\). Consequently no combination of those per-bin necessary inequalities and their sums can prove \(56.5m\). This argument supplies feasible numerical budgets, not geometric covers. At any other cut the same proof uses \(\dim\le 2n-(p-b)_+-(q-b)_+\) and \(H\le 2^{n-\max(p,q)}\).

**Exponentially many labels can be genuinely expensive.** Keep the Wave 8C dilated four-tap and 30-tap multipliers. Take \(m=30k\). In each of the 64 limbs put \(k\) of its 24-bit guarded pulse tiles in the bottom \(24k\) positions. The remaining \(6k\) positions form a label block with zero stride. Its bottom \(6k-8\) bits in each of the first 47 raw limbs can be arbitrary. Other label digits are zero. There are \(2^{47(6k-8)}=2^{9.4m-O(1)}\) distinct long labels. All raw inputs are recovered by vertical XORs. Addition increases the occupied digit length by at most one, the first multiplier by two more, and the second by five more. The eight guards contain these carries, so there are no interactions between blocks or across limb boundaries. For each label, hold its digits fixed while independently varying the pulse inputs. The second short label stays fixed. Each resulting physical fiber contains a copy of \(S^k\) where \(S\) is the certified 2,080-point simplex. The rank checker is re-run and direct whole-word computations also verify the combined construction. [Product check](guarded.py) · [Single-tile certificate](../xsetseed_astra_w8_circuit/growing.py)

A dimension-\(d\) flat meets at most \((1+d/k)^k\) points of this product. Project in block order, letting the successive dimension increments be \(e_i\). Conditional fibers can meet at most \(1+e_i\) simplex vertices and \(\sum e_i\le d\). If \(C<2^{0.0038m}\), every covering flat has \(d\le(64+0.0038)m\), so \(\log_2 r/m\ge\log_2(2080/(1+30(64+0.0038)))/30>0.0038\), a contradiction. This upgrades one hard label to exponentially many hard labels on one instance. The aggregate exponent from those labels still falls well short of 56.5. More generally, if a product certificate guards eight bits in **every** width-\(w\) block of all 64 raw limbs, even using every permitted low digit yields at most \(2^{64(1-8/w)m}\) witness points. Covering those witnesses by singletons proves that any lower bound based only on that restricted point set needs \(w\ge69\) to reach 56.5. This limitation explains why multiplying the existing width-24 certificate across all its possible labels cannot decide the aggregate question.

## 2. Target equations on a physical fiber

On the full long-prefix cube, the raw-coordinate ANF is unique. On a physical short fiber, specify an extension or ask for the minimum extension degree. A zero extension multiplies by the membership indicator and can increase the degree. Here the target shift only changes the constant on the physical fiber. We measured the syndrome before subtracting the target.

For one reproducible pair of invertible dense observation halves, the **16,202-point native fiber has no nonzero syndrome row combination admitting degree 11 or less**. A 58-dimensional subspace of the 64 row combinations admits degree at most 12, and all 64 dimensions admit degree 13. Gaussian row operations cannot produce a quadratic or even a degree-11 equation from these observations in the original 17 variables. For the 91-point native fiber, the corresponding subspace dimensions at degrees 0 through 6 are \(0,0,2,31,55,63,64\). Both use the same observation matrix and long raw label. These are exact punctured-code calculations in **seed coordinates**, distinct from the prior quadratic evaluation ranks in paired-output coordinates. [All exact row-space dimensions](degrees.csv)

For the degree test let \(S\subseteq\{0,1\}^q\) be the short fiber. A row extends to degree at most \(d\) exactly when it annihilates all dual Reed–Muller words supported in \(S\). The dual is \(RM(q-d-1,q)\): a product of a degree-\(d\) monomial and a degree-\((q-d-1)\) monomial has even cube sum, and their code dimensions add to \(2^q\). For each dual monomial, pack its evaluations on \(S^c\) and its 64 inner products on \(S\). Eliminating the former and retaining all residuals in the latter gives the exact obstruction rank. Its nullity is the low-degree row-combination dimension. An independent primal elimination on the point evaluations checks small fibers. On a full physical subcube, a high-degree ANF coefficient gives an immediate obstruction. Finally every function on \(H\) points extends to degree \(\lfloor\log_2H\rfloor\): the minimum weight in \(RM(e,q)\) is \(2^{q-e}\), by induction splitting a polynomial into \((f,f+g)\) with \(\deg g\le e-1\). Thus the dual has no nonzero word supported on fewer than \(2^{d+1}\) points. Both native bins attain this general upper bound for the vector syndrome. [Dual and primal elimination](rowdegree.py) · [Independent checks](certificates.py)

The table gives exact data at every width, using truncated production constants, seed `0x61b984c9b31eec45`, and matrix seed \(944+n\). The two 64-bit rows are the large and small native bins in that order. “Terms” sums nonzero ANF terms over all \(n\) rows on the **whole long cube**. “XOR/AND/live” counts a particular fan-in-two circuit for the syndrome and membership bit, with constant propagation, common gate reuse, dead gates removed, and values freed on their last scheduled use. The live count excludes the two constants and reuses dying inputs at a gate. It is an implementation width. “Carry states/degree” is the largest count of distinct five-tuples of incoming or outgoing column carries at a layer, and the maximum number of distinct next tuples for one tuple, across physical completions. The tuples track addition and both schoolbook multiplications on both branches. Earlier input taps are needed to make these projected transitions a complete transducer. [Circuit, ANF and carry measurements](fibers.csv)

| n | q | H | Min physical degree | Long-cube degree | Terms | XOR/AND/live | Carry states/degree |
|---:|---:|---:|---:|---:|---:|---:|---:|
|12|3|5|2|3|48|381/146/32|5/2|
|13|3|3|1|3|60|431/168/37|3/2|
|14|3|7|2|3|50|480/184/37|6/3|
|15|4|7|2|4|118|614/237/42|7/3|
|16|4|15|3|4|119|704/273/43|15/5|
|17|4|8|3|4|136|737/303/47|8/4|
|18|5|8|3|5|271|908/368/52|8/4|
|19|5|16|4|5|289|972/384/52|15/5|
|20|5|16|4|5|313|1126/433/55|16/4|
|21|5|32|5|5|334|1054/384/52|29/5|
|22|6|32|5|6|731|1356/536/62|27/7|
|23|6|16|4|6|718|1495/599/65|16/4|
|24|6|8|3|6|757|1585/628/67|8/4|
|64|17|16,202|13|17|4,193,918|11,090/4,913/178|4,956/96|
|64|17|91|6|17|4,193,918|11,091/4,913/178|88/7|

On the large native bin the whole-long-cube vector ANF uses every one of the 131,072 monomials in at least one equation. Its zero-extended physical syndrome uses 65,536 distinct monomials, 2,095,676 scalar terms and degree 17. Alternatively, the maximal complete cubes of the high-bit-first trie partition the true fiber into **18 cubes**, the largest of size 4,096. Their local ANFs use 518,982 scalar terms in total and reach degree 12. This gives three distinct, precisely defined sparsity measurements. A minimum-term extension is a separate optimization problem.

**Branch and bound.** Precompute the exact affine syndrome hull at every nonempty raw-prefix trie node. Visit a child only if its parent's hull contains the target. The exact uniform-target expected number of node tests is \(1+\sum_v \deg^+(v)2^{\dim\operatorname{aff}(v)-n}\) over internal nodes, since containment implies containment at all ancestors. The high-first and low-first native large-bin trees have mean visits about 707.75 and 657.75, respectively, and the planted search takes 749 and 652 visits. Both means exceed \(2^{6.6174}\) (about 98). On the 91-point bin the corresponding means are about 13.5 and 3. The data include exact integer numerators and both branching profiles. These are optimistic query costs after constructing the hulls by traversing the physical points. They concern these two ordered trees and the specified matrix. [Trie counts and query verification](fiber.py)

**Circuit SAT.** Direct Tseitin CNF constrains the output bits, requires membership, blocks each recovered raw assignment, and continues through UNSAT or a 5,000-conflict budget per target. CaDiCaL 1.9.5 completed all 26 planted/unplanted small-width queries and matched independently enumerated answer lists, using at most 1,090 conflicts. On native key 37462 both queries reached the cap before finding a model or establishing emptiness. On 37453 the planted query found its one solution and proved exhaustion in 1,561 conflicts. The unplanted query reached the cap. These are censored finite measurements, with no extrapolation to an asymptotic CDCL lower bound. [All CNFs' counts and outcomes](sat.csv) · [Encoder](sat.py)

**A full-degree witness on a true fiber.** Choose \(K_1=1+2^{n-1},G=2^{n-1},l=0\). All \(2^q\) long completions share the short label since \(A_a\) is binary-linear and the change is above that label. Write \(g=p-b\). On this fiber \(y_L=2^pz\) and \(w_L=2^gz+2^pz\), since the two windows are disjoint. For \(K_2=2^n-1\), bit \(g+q<p\) of \(x_L\) equals \([z\ne0]\). It has degree \(q\) and exactly \(2^q-1\) nonconstant ANF terms. A full-rank observation can include this bit. The bit has a linear-size OR circuit. More generally the ordinary word circuit remains polynomial-size for growing multipliers. High ANF degree or ANF length does not imply an exponential general circuit size or a SAT time lower bound.

The cited Lokshtanov–Paturi–Tamaki–Williams–Yu, Björklund–Kaski–Williams and Dinur polynomial-system algorithms price the number of Boolean variables and the equation representation. For example Dinur gives time \(O(2^{0.6943s})\) for quadratic systems in \(s\) variables and \(O(2^{(1-1/(2d))s})\) for degree \(d>2\). Even granting a quadratic encoding in only \(14.1174m\) independent variables, that stated quadratic guarantee gives \(9.80m\), above \(6.6174m\). On \(17m\) variables it gives \(11.80m\). Introducing a variable per nonlinear gate expands \(s\), and an arbitrary physical subset of cardinality \(H\) has no supplied degree-preserving \(\log_2 H\)-bit parametrization. These numerical substitutions are comparisons to published upper guarantees. They do not exclude faster specialized algorithms for these circuits. A probabilistic decision routine would also need a completeness argument for exact enumeration. [LPTWY](https://doi.org/10.1137/1.9781611974782.143) · [Björklund–Kaski–Williams](https://doi.org/10.4230/LIPIcs.ICALP.2019.26) · [Dinur](https://arxiv.org/abs/2005.04800)

## 3. Conditioning the inverse chart on output prefixes

For any raw cut set \(h_L=(p-b)_+,h_H=(q-b)_+\). A raw prefix fixes that many low output bits because multiplying by an odd constant preserves low congruences, and each low bit of \(A_b(y)\) uses bits at positions \(i,i+b\). Let \(P\) project the two output prefixes and \(B\) count **distinct physical buckets**. The dimension of a compatible target slice is

\[
 n-\rho,\qquad \rho=\operatorname{rank}(P|_{\ker M}).
\]

For a prescribed bucket, compatibility under uniform \(t\) has probability \(2^{\rho-h_L-h_H}\). Indeed fixing the bucket leaves \(2^{2n-h_L-h_H}\) full output pairs, and every compatible target has \(2^{n-\rho}\) completions. A rank-\(n\) matrix can observe some fixed bits directly. Subtracting their number unconditionally from \(n\) would then give the wrong dimension. The exact mean total remaining population is \(B2^{n-h_L-h_H}\).

For an adversarial full-rank observation take \(x_H=\operatorname{rev}_n(x_L)\oplus t\). The free positions of \(x_L\) in a compatible bucket are \(J=[h_L,n-h_H)\), empty if reversed. For a chart omitting the top \(k\le n/2\) bits on each side, the two private dimensions are exactly

\[
 d_L=|J\cap[n-k,n)|,\qquad d_H=|J\cap[0,k)|.
\]

No changes of basis can enlarge these coordinate-preserving subspaces. They are disjoint. Tiling a compatible bucket by their cosets gives the exact mean number of single-side anchors across all buckets, counting both lists:

\[
 B\,2^{n-h_L-h_H}(2^{-d_L}+2^{-d_H}). \tag{1}
\]

This is the accounting for independent per-bucket charts. Sharing an index can avoid rebuilding it but must then enforce the bucket predicate in the shared query. For every fixed, target-independent test \(T(x_L,x_H)\) the exact mean number of reported graph points is

\[
 2^{-n}\,\#\{(x_L,x_H):P(x_L,x_H)\text{ is physical and }T(x_L,x_H)\}. \tag{2}
\]

These two identities apply to every cut. Combining the marginal passing probability with \(B/2^{h_L+h_H}\) by multiplication requires a conditional argument.

**One-sided buckets.** With widths \((h,0)\) every bucket occurs because \(F\) is a permutation. For a fixed second-stage predicate their union covers the whole output space, so (2) exactly preserves the original number of leaves in aggregate. The canonical Wave 3 anchor zeros the high \(k\) bits of \(w=K_2^{-1}x\), applies \(A_b^{-1}\), and forms \(v^0=K_1^{-1}(Y_H^0-Y_L^0)-G\pmod{2^{n-k}}\). The map to \(Y^0\) permutes the retained bits. The necessary box contains the entire zero-digit noise interval of radius \(W=2(2^{n-a}-1)\); canonical interval reporting must include it. Its target-mean population is \(\Omega(2^n\min(1,2^{k-a}))\). The smaller private dimension is at most \((k-h)_+\). Hence (1) and the noise alone imply the all-\(k\) lower bound

\[
 \Omega\big(2^{\,n-(a-h)_+/2-O(1)}\big).
\]

For \(h\le a\) balance \(n-(k-h)_+\) against \(n+\min(0,k-a)\); for \(h\ge a\) one term is always \(n\). At \(47+17\), \(h=20m\) and this is **\(59m\)** for every odd multiplier pair and stride on the reversal graph. At the old \(k\approx7.5m\), one private subspace is zero and the anchor count alone is at least \(2^n\). For smaller one-sided cuts, the original hard-family wrapped-interval lower bound also applies to the unchanged common predicate: the whole output space is still visited. For \(k<b\) use the Wave 5 hard family, and for \(k\ge b\) the canonical first copied digit alone sweeps one full residue class modulo \(2^{n-k-b}\), with \(W\) larger than the spacing. [Wave 3 canonical construction](../xsetseed_astra_w3_lll/REPORT.md) · [Wave 5 hard family](../xsetseed_astra_w5_omegak/REPORT.md)

In particular the lower copy at positions approximately \([2.5m,10m)\) at the old balance is a copy in **\(y\)**. The low \(20m\) output bits fix the low \(20m\) bits of **\(w\)**. Even at a fixed low \(w_i\), \(y_i=w_i\oplus w_{i+b}\oplus w_{i+2b}\) can vary with omitted high bits. Keeping the *entire* raw label also fixes low \(y\) and is a stronger conditioned predicate. Equations (1)–(2) do not charge a nonlinear join against those additional constraints.

**Two-sided buckets.** Write \(s=\min(h_L,h_H), h=\max(h_L,h_H)\), and \(D=h+s-\log_2 B\). Always \(0\le D\le s\). For \(h+s\le n\), the larger anchor term is at least \(2^{n-D-(k-h)_+}\). If \(h+s>n\), merely listing raw labels costs at least \(2^{b+n/2}\), since the longer raw prefix occurs in every possible value. Raw label materialization also excludes a wider region on the single periodic Wave 7A stride. If \(s\ge12m\), both raw lengths are at least \(39m\). Monotonicity and the Wave 7A count at \(39m,39m\) give \(39+0.7(64-39)=56.5\) in units of \(m\). The bound holds with arbitrary \(K_1\). Skipping raw-label generation changes this last accounting. [Periodic raw-label bound, §4](../xsetseed_astra_w7_affine/REPORT.md)

There is a conditional-density lower bound for the remaining cuts **without assuming independence of buckets and the lattice**. Here the second-stage predicate uses the canonical independent signed-digit box and its containing unwrapped-axis intervals with fixed top-window width \(k\). Use the Wave 5A family with \(L=\lfloor a/4\rfloor\), an odd prime \(Q=2^{2L-o(n)}\), \(I=K_1^{-1}\), and modulus \(m_0=2^{n-k}\). For \(L\le k<b\) every canonical axis test accepts the common tube

\[
 \|Qv^0/m_0\|\le QW/(4m_0).
\]

For completeness, the hard-family lemma supplies rational approximations to \(I/2^b,I/2^{2b}\). For each nonresonant axis \(Q\nmid j\) with \(|j|W/m_0<1/2\), there are a growing number of aligned bit positions at which one signed sum of the two digit phases has circular distance at least \(1/8\). In the independent box *both* signs are present. Its unwrapped radius dominates the sum of the chosen distances: each bit contributes at most the sum of the magnitudes of its two unwrapped coefficients, and their binary place weights sum to the digit half-widths. Such an axis saturates. For \(Q\mid j\) the tube is within normalized distance \(W/(4m_0)\) of a \(1/Q\) grid point, and the zero-digit noise suffices. This uses the aligned clipped second window of length \(n-2b\ge L\) when necessary. The conclusion holds pointwise for canonical **intervals**. An exact-box membership test can reject points inside the intervals. [Rational-line and phase proof, §§1–3](../xsetseed_astra_w5_omegak/REPORT.md)

Condition on any exact bucket and consider the shorter side with width \(s\). Its low \(w_i=Y_i^0\oplus Y_{i+b}^0\) are fixed when these indices are below \(n-k\). All \(Y^0\) bits at positions \(s+b\) and above are then free of these constraints. Conditional on the remaining bits, that chunk makes \(Qv^0/m_0\) uniform on a translated grid of \(2^{n-k-s-b}\) points, since \(QI\) is odd. Before the tube fills the circle, the grid population times its width has order \(2^{n-s-b+2L-a-o(n)}=2^{22m-s-o(n)}\). For \(s\le(22-\epsilon)m\) this is exponentially large, proving the conditional passing fraction in **each physical bucket** is \(\Omega(\min(1,2^{k+2L-a-o(n)}))\). If the tube fills the circle the bound is immediate. For \(k\ge b\) the canonical box fills the circle by the first-digit argument above.

Thus whenever \(D\le\min(L,h/2)+o(n)\) and \(s\le(22-\epsilon)m\), independent bucket charts on this family cannot improve the frontier. For \(k<L\) the anchor exponent suffices. For \(k\ge L\), take the larger of the anchor and conditional leaf exponents. If \(k<h\) or the tube fills, it is at least \(n-D-o(n)\); in the intervening linear range it is at least the mean of \(n-D-k+h\) and \(n-D+k+2L-a\), namely \(n-L+h/2-D-O(1)\) before the sublinear loss. This includes \(s=0\) and, purely from \(D\le s\), the two-sided region \(s\le\min(L,h/2)\). To close the other shallow two-sided cuts by this argument would require a stronger physical \(B\) lower bound for the *same* stride and hard multiplier, or a more selective conditional charging argument. The two independent marginal counts alone give neither. The argument prices canonical interval queries. It does not bound an exact joint tester using short raw keys inside a bucket, or different nonlinear charts or carry constraints selected separately for each bucket.

**Sharp result for the proposed \(47+17\) hybrid, even with exact box membership.** There is an elementary multiplier for which the independent bucket charts pay \(2^n\) for **every target**, with arbitrary growing \(K_2,G\) and a separate top width selected in each bucket after seeing the target. Let \(e=a/2=15m\) and choose \(K_1^{-1}\equiv1+2^{b-e}\pmod{2^b}\). A growing odd \(K_1\) satisfying this congruence exists at every width in the subsequence. With \(k\le n/2\), the first copied digit has normalized step
\[
 \alpha=(K_1^{-1}\bmod 2^b)/2^b=2^{-e}+2^{-b}.
\]
For \(k\ge e\) the first digit alone allows every integer from 0 through \(2^e-1\), even before the factor of two for signed differences. This many multiples of \(\alpha\) have maximum circular gap at most \(\alpha\): keep the initial increasing sequence up to the last multiple strictly below one. It fits since \(2^e\alpha>1\). The noise intervals fill every gap because \(2W/m_0\ge\alpha\) for \(k\ge e\) at all sufficiently large widths. Thus **every residue has an integer first-digit and bounded-noise witness**, with second digit zero. This defeats even an oracle that tests the independent signed box exactly. No lattice reduction, alias-count heuristic, or phase independence enters the proof.

Now every one of the \(2^{20m}\) physical buckets contains exactly \(2^{44m}\) reversal-graph points. If \(k\le20m\), one private dimension vanishes and at least \(2^{44m}\) unary anchors are needed. If \(k>20m\), the exact relaxed box accepts the whole bucket. Summing gives the full scan exponent, attained by visiting every graph point. More generally on this **same** multiplier, whenever \(h=\max(h_L,h_H)\ge a/2\), the charge is at least the entire occupied-bucket graph population for every target and bucket-wise choice of \(k\). On the Wave 7 periodic stride, all such cuts also reach the frontier if raw labels are visited: for \(s\le7.5m\), \(D\le s\) bounds the loss to 7.5 bits per \(m\) when the total width is at most \(n\); larger total widths already cost too many raw labels. For \(s>7.5m\), the raw lengths are at least \(42m,34.5m\), and the Wave 7 count at this cut gives \(42+0.7(64-42)=57.4\) per \(m\). The full-scan conclusion at the flagship cut also covers unequal top-window sizes with the usual common modulus \(2^{n-\max(k_L,k_H)}\). Gaining a nonzero right-private dimension requires \(k_H>20m\). The branch with the longer window then supplies the saturating first digit; if its sign is negative the reflected set has the same gaps. Coarsening that modulus preserves all witnesses. Raising precision while allowing an independent omitted top digit also preserves saturation, since its odd multiple of \(2^{n-\max(k_L,k_H)}\) supplies every omitted high lift. Coupling that digit to the lower copy is a stronger test. The simple multiplier need not be the Wave 5A rational-line multiplier above. The bucket proof does not price a lattice/noise box *tightened using more of the raw prefix* before it reports.

**Finite all-cut experiment.** For each \(n=12,\ldots,24\) we enumerated all \(2^n\) physical seeds, computed the exact occupied-bucket bitmap, then folded it to **every pair** \(0\le h_L,h_H\le n-b\). Multiple raw cuts that map to the same widths have identical bucket tests. We separately enumerated the reversal graph at target `0x67b28fc3 mod 2^n`, using the canonical **exact relaxed box** (stronger than its containing LLL intervals). The two copied digits range over signed half-widths twice their ordinary maxima, since both anchors use zero high bits. A union of circular integer intervals implements the exact test. Complete seed lists from inverse verification agree with full forward enumeration at every width. Any true solution belongs to every one of its physical projections by construction. The table shows one nontrivial two-sided cut and the one-sided invariance. All 1,767 ordered width pairs and their exact populations and counts are in the CSV. [Full counts](buckets.csv) · [Verifier](buckets.cpp)

| n | Largest equal h with every pair attained | Buckets at h=⌊n/2⌋ on both sides | Box leaves there | Box leaves with zero or one side bucketed | Solutions |
|---:|---:|---:|---:|---:|---:|
|12|4|2,227|2,227|4,096|1|
|13|4|3,388|6,776|8,192|2|
|14|4|7,740|5,894|12,478|0|
|15|4|12,063|18,310|24,823|0|
|16|5|27,866|27,866|65,536|1|
|17|6|53,927|107,854|131,072|1|
|18|7|136,696|136,696|262,144|1|
|19|7|217,408|434,816|524,288|2|
|20|8|655,727|655,727|1,048,576|1|
|21|8|854,097|1,655,320|2,032,455|0|
|22|8|2,208,169|2,140,584|4,065,811|0|
|23|9|3,603,105|5,939,897|6,914,675|2|
|24|9|8,688,176|7,159,258|13,826,684|1|

For a cut and width specified before seeing the target, the reversal-graph counts above already suffice. There is also an averaging extension for target-selected widths in the shallow regime. For example, at \(47+17\) an independent second-stage \(k\) may be chosen **per bucket after seeing the target**, and a hard graph still pays \(2^{59m-o(n)}\) in target mean. Choose a uniform invertible binary graph \(x_H=Ax_L\oplus t\), with uniform translation. For a fixed subset of output pairs, its graph population \(X\) has mean \(\mu=|S|/2^n\) and variance \(\le\mu+\mu^2/(2^n-1)\). This follows by counting pairs of distinct compatible inputs and outputs, whose joint probabilities are \(1/[2^n(2^n-1)]\). At \(47+17\) condition on one fixed left bucket. The right canonical anchor is still uniform on the entire residue group. Every \(k\) thus has a noise population of mean \(\Omega(2^{44m}\min(1,2^{k-a}))\), exponentially large even at \(k=0\). Chebyshev and a union bound over \(k\) imply that the probability this bucket falls below half this lower bound at any width is exponentially small. By averaging, the fraction of such bad buckets is exponentially small in expectation; no union bound over exponentially many individual buckets is needed.

A compatible bucket has exactly \(2^{44m}\) graph points here. The private dimension for changing only the top \(k\) bits on the right is at most \((k-20m)_++o(n)\) simultaneously for all \(k\) with probability tending to one over \(A\). Indeed the low-left projection restricted to \(A^{-1}\) of the top-right subspace is a \(20m\)-by-\(k\) submatrix of a uniform invertible matrix. Conditioning a random binary matrix on invertibility costs a bounded factor, and the probability of a deficiency \(u\) below maximum rank is at most \(4\,2^{-u(|k-20m|+u)}\) before conditioning, by counting nullspaces. Every occurrence of the corresponding unary anchor accounts for at most this private subspace's cardinality in graph points. Thus each typical bucket pays \(\Omega(2^{44m}\max(2^{-(k-20m)_+-o(n)},\min(1,2^{k-a})))\) whichever width it chooses. Summation and averaging fix one graph with the stated target-mean lower bound. This extension still requires independent bucket chart construction and reporting of the canonical predicate.

## 4. What an additive representation can carry across the cycle

**Exact fixed-weight exchange theorem.** Take a ground set of size \(v\), positive part sizes \(s_1,\ldots,s_k\) for \(k\ge2\), and \(w=\sum s_i<v\). Use every ordered decomposition of a size-\(w\) word \(U\) as the disjoint union of parts of those sizes. Let \(f_i\) be arbitrary unary functions into an abelian group. An identity

\[
 g(U)=\sum_i f_i(U_i)
\]

on every valid representation holds **exactly** for functions \(g(U)=c+\sum_{j\in U}\lambda_j\). In particular for XOR syndrome keys there are exactly \(v\) binary dimensions, including constants. This theorem allows arbitrary list functions and arbitrary arity.

To prove necessity, exchange two distinct elements \(j,l\) assigned to different parts. Let \(A,B\) be their remaining sets, of sizes \(s_i-1,s_h-1\), avoiding \(j,l\). Equality on the two representations of the same union makes \(f_i(A+j)-f_i(A+l)=f_h(B+j)-f_h(B+l)\) whenever \(A,B\) are disjoint. The remaining parts can always be filled because \(w<v\). The bipartite disjointness graph of these two layers on \(v-2\) elements is connected. Adjacent left sets differing in one element have a common disjoint right neighbor, as \((s_i-1)+(s_h-1)\le v-3\), and every right set has a neighbor. The argument includes empty remaining sets. Each exchange increment is therefore independent of the background and the part. On three elements, a common background gives the cocycle identity for the increments, so they are differences \(\lambda_j-\lambda_l\). The exchange graph within each fixed-size layer is connected; subtracting the coordinate sums leaves one constant per part. Sufficiency follows by summing those coordinate weights. Over \(\mathbb F_2\), a linear-plus-constant representation has only the one redundancy from the fixed total weight, by the same exchanges. The checker eliminates all unary-list variables directly for two- and three-list instances at ground sizes 5–9. [Finite incidence ranks](certificates.py)

**Signed cancellations.** The same conclusion holds on the entire weight-\(w\) output slice for a two-list fixed-composition signed representation with coordinate types \((+,0),(0,+),(+,-),(-,+),(0,0)\), provided both uncancelled positive types occur and at least two coordinates have type \((0,0)\). Let \(c\) count cancelled positions. Freeze any chosen \(c\)-set and assign it the prescribed cancellation orientations. On its complement the positive decomposition theorem applies, so the key is affine there. For distinct \(i,j\), compare the change in the key when replacing \(j\) by \(i\) on two backgrounds of size \(w-1\) differing in one element. Their union together with \(i,j\) contains at most \(w+2\) elements. A cancellation set avoiding all of them exists by the two idle coordinates. The local affine representation makes the two changes equal. Connectivity of these backgrounds and the cocycle identity give a single affine expression on the entire slice. The argument also applies to more list parts when one can freeze all cancellation roles outside any such \(w+2\) positions and retain a full disjoint positive decomposition on the remaining labels. Direct elimination for signed two-list alphabets, including both cancellation orientations, checks the conclusion at ground sizes 6–9. This is a constraint on keys valid for all representations; a filter designed to select some of them has a different specification.

This restriction applies to the disjoint positive part of representation methods when a partial key must be correct **on every representation**. It has a concrete mixer obstruction. Use the full physical cube of §2 and take \(K_2=3+2^{n-1}\). In the observed low variable window the output is \(3z\pmod{2^q}\). On the middle Hamming slice \(\mathrm{wt}(z)=\lfloor q/2\rfloor\), at least \(q-4\) of these \(q\) coordinate functions are independent modulo affine functions, for \(q\ge10\). For \(j=2,\ldots,q-3\), form a rectangle of four slice words by choosing one bit from \(\{j-2,q-2\}\) and one from \(\{j-1,q-1\}\), with a common filler of weight \(\lfloor q/2\rfloor-2\). Exclude the displayed positions and positions \(j-3,j-4\) from the filler. The two zero bits below the varying pair (or the word boundary) clear the incoming carry in \(z+2z\). The rectangle XOR vanishes below \(j\) and equals one at \(j\), from the product of the two varying bits. Padding changes only higher positions. The \(q-4\) derivative vectors have distinct first set bits. Every affine function has zero rectangle XOR. Thus at most four independent parities **from these coordinates** can serve as exact additive keys for all the fixed-weight representations. Any full-rank observation including this window is legal. It can also contain other easier coordinates.

**Exact unary rank in a genuine two-limb physical split.** On the same full cube use \(d=\lfloor q/2\rfloor\), \(B=2^d\), \(K_2=1+B\), and \(z=i+Bj\), with \(0\le i,j<B\) and any unused top bit zero. The two summands have disjoint input positions. The output bit \(g+2d\), with \(g=p-b\), is

\[
 (j\bmod2)\oplus[i+j\ge B].
\]

This follows by expanding \((1+B)(i+Bj)\) inside the lower window; the upper window starts at \(p>g+2d\). The threshold matrix has rank \(B-1\) over any field by successive row differences. Removing or adding the unary column parity changes binary rank by at most one. Thus dense linear factor expansions over \(\mathbb F_2\) can require \(2^{\lfloor q/2\rfloor}-2\) features even for one bit. All \(256^2\) native limb pairs are tested. Comparison itself admits ordered search, illustrating precisely why this rank certificate cannot price arbitrary dissection or comparison-based reporting. [Gadget checks](certificates.py)

For unrestricted modular summands, multiplication distributes exactly on both sides. The interface difficulty is converting sums into XOR-shifted bits and syndrome parities. If a method enumerates all carry transcripts of an addition of two arbitrary \(n\)-bit summands, **all** \(2^{n-1}\) observable internal carry strings can occur: choose both summand bits at position \(i\) equal to the desired next carry. This counts possible transcripts across pairs. A target-aware method may choose only selected representations; for example every word has a representation with a zero summand and zero carries. It would be incorrect to multiply the two multipliers' carry counts, or to equate available transcripts with the number a complete algorithm must visit. The square-root aggregate bound in §1 covers unfiltered materialization. The exchange theorem covers identities required on an entire disjoint slice. Other BCJ digit distributions, signed filters using selected representations, HGJ filters retaining a target-dependent subset of representations, Wagner collisions with a certified exact fallback, and implicit dissection with symbolic side conditions are all stronger. No general obstruction at \(113/128\) follows for those models. [HGJ](https://eprint.iacr.org/2010/189) · [BCJ](https://doi.org/10.1007/978-3-642-20465-4_21) · [Prior overlapping-limb theorem](../xsetseed_astra_w2_mitm/REPORT.md)

## 5. Odd moduli, Hensel lifting and decomposition width

**An exact odd-modulus counterexample.** For even \(n\), put \(B=2^{n/2}, N=B^2,K=B+1\). On \(v=i+Bj\) with \(0\le i,j<P\) and \(2P-2<B\), direct expansion gives \(\lfloor Kv/N\rfloor=j\). At each fixed \(j\), the \(P\) choices of \(i\) realize every \(v\bmod P\). Therefore the input residue and wrap residue jointly fill all \(P^2\) possibilities. For every odd \(P\) in that range, the identity \(y=Kv-N\lfloor Kv/N\rfloor\) makes \((v\bmod P,y\bmod P)\) fill **all** \(P^2\) pairs, because \(N\) is a unit modulo \(P\). This holds for a composite CRT product just as for one prime. Either stage individually sees a full-domain input as the seed traverses a permutation. If a product of residue filters projects away that stage's quotient without cross-stage information, it has no selectivity on this family. [Exhaustive rectangle checks](certificates.py)

The same phenomenon occurs with an \(n\)-bit multiplier \(K'=N-B-1\). Use \(1\le i\le P,0\le j<P,2P-1<B\); then the original remainder is positive and the new quotient is \(v-j-1\). At each fixed \(v\bmod P\), all quotient residues still occur. For general \(1\le K<N\), consecutive quotient bins under uniform \(v\) have sizes \(\lfloor N/K\rfloor\) or \(\lceil N/K\rceil\), so entropy is between \(\log_2 K-\log_2(1+K/N)\) and \(\log_2K\). Yet for \(K=N-1\), the quotient equals \(v-[v>0]\). Entropy near \(n\) is compatible with an elementary symbolic formula. All four quotients on a true seed jointly have entropy at most \(n\). This defeats independent enumeration as a general justification and leaves joint CRT elimination open. There is also no nonzero additive homomorphism from \(\mathbb Z_{2^n}\) to an odd-order cyclic group, since the image order divides both orders.

A low-seed Hensel procedure needs an actual quotient map. For every \(0<j<n\) and \(0<s<n\), the congruent inputs \(0,2^{\max(j,s)}\bmod 2^j\) can have different low \(j\) bits after \(A_s\), from the copied bit at \(\max(j,s)-s<j\). There is no stepwise evaluation of this word map on that quotient. Even for a completely binary-linear admissible mixer \(K_1=K_2=1+2^{n-1}\), the observation may legally be chosen with \(M_L=\operatorname{rev}_n\circ F^{-1}, M_H=0\). In that instance the syndrome is the reversed seed. At every depth \(j\le n/2\), every low seed prefix can satisfy every low syndrome prefix. Auxiliary states or a different variable order are essential for that lifting rule; the example itself has an easy direct solution.

**All orders for an explicit syndrome trellis model.** For a partition of output coordinates \(S,\bar S\), let \(r_S,r_{\bar S}\) be the ranks of those observation columns. The number of distinct extendible partial syndromes is exactly \(2^{r_S+r_{\bar S}-n}\) for each target. They form the intersection of one image with a translate of the other, whose direction has the stated dimension. Distinct partial syndromes require disjoint sets of successful completions, hence are distinct residual states in any exact ordered diagram for the observation predicate alone.

Some full-rank \(n\)-by-\(2n\) matrices have \(r_S\ge\min(n,|S|)-O(\sqrt n)\) **simultaneously for all subsets**. For a random binary submatrix with smaller dimension \(b'\), the probability of deficiency \(u\) is at most \(4\,2^{-u(|n-|S||+u)}\) by counting \(u\)-dimensional nullspaces on its smaller side. The Gaussian binomial coefficient is bounded by \(4\,2^{u(b'-u)}\) by counting ordered bases. Union bound over \(4^n\) subsets with \(u=\lceil\sqrt{2n}\rceil+2\). Joint full rank also holds with probability tending to one. Hence **every coordinate order** has \(2^{n-O(\sqrt n)}\) distinct states at its balanced midpoint. On any binary decomposition tree of coordinates, a centroid separates at most three arms of size at most \(n\) each (attach leaf weight one and walk toward any side heavier than half). A conventional explicit join of the arms' attainable syndrome values must handle \(2^{\sum r_i-n}=2^{n-O(\sqrt n)}\) compatible tuples for every target. The equality follows from the kernel size of the sum map on the three images. On 256 sampled coordinate orders at native width, one dense matrix gave midpoint state exponents 59 through 64 and exponent 64 for every sampled three-arm join. [Finite ranks](trellis.csv)

This lower bound applies when the observation is contracted as explicit partial-syndrome tables. A tree interleaving the arithmetic constraints can remove partial values and an implicit linear-algebraic contraction can avoid listing tuples. Treewidth depends on how additions, multipliers, parities and auxiliary variables are encoded. A universal lower bound for every such encoding or its target-dependent contraction has not been proved here.

## Reproduction

Run from this directory with Python 3, NumPy and a C++20 compiler. SAT used the optional `python-sat==1.9.dev26` package and solver `cadical195`. The aggregate and guarded checks read the adjacent Wave 8C data and its single-tile rank routine. All primary physical ANFs, SAT instances and bucket counts are regenerated independently of those inputs. The native work enumerates complete fibers for the selected long label (131,072 possible extensions), never a full native word scan.

```sh
set -eo pipefail
python -B certificates.py
python -B guarded.py
python -B certificates.py aggregate | diff - aggregate.csv
python -B fiber.py 12
python -B fiber.py | diff - fibers.csv
python -B rowdegree.py 12
python -B rowdegree.py | diff - degrees.csv
python -B trellis.py | diff - trellis.csv
python -B sat.py 12
python -B sat.py | diff - sat.csv
g++ -std=c++20 -O3 -Wall -Wextra -pedantic buckets.cpp -o buckets
./buckets 12 > /dev/null
{
  echo 'n,hL,hH,buckets,graph_points,box_pass,solutions'
  for n in {12..24}; do ./buckets "$n" || exit 1; done
} | diff - buckets.csv
```

No uniform sub-\(113/128\) solver or unrestricted four-paradigm impossibility theorem was established. The undetermined quantities are the aggregate geometric flat cost at growing widths, the cost of target-dependent solving inside the seed cubes, and the cost of exploiting physical bucket sparsity or selected representations without paying for all independent charts or list halves.
