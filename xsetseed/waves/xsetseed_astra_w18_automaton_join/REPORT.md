# Wave 18B · Reporting from short stride runs

**For a uniform growing stride, with probability tending to one, every pair of odd multipliers and every full-rank observation matrix admit a whole-domain reporter strictly below $2^{113n/128}$.** A deterministic test on the stride identifies the qualifying instances. It uses joint constant blocks just **13 bits** long in the low visible prefix. All seeds participate, including long carries. For aligned joint runs of length 24 the uniform-target exponent is **56.413346** per 64 bits. The explicit random-stride improvement is much smaller, over **$1.7775\times10^{-9}$** per 64 bits. These are growing-width results.

The arithmetic difference alone has full entropy on alternating and typical random strides. For the alternating stride on $n=64T$, its support has density $13/16+O(2^{-26T})$ and its exact modular doubling ratio tends to $16/13$. Matching the three visible runs against this difference language has sharp worst-multiplier balanced exponent **56.5**. Adding the true paired low-word predicate gives **56.293152** for alternating, **[56.299734, 56.300087]** for iid strides, and **56.336803** in the worst case. These last three numbers price witnesses and prefix construction. Actual all-multiplier reporting for the fully alternating stride remains open.

Write $T=n/64, N=2^n, m=n-a, A_s(u)=u\oplus(u\gg s)$. Set $v=A_a(u), y=K_1v, x=K_2 A_b(y)$. The two inputs are $u,u+G$. All output pairs satisfying the binary observation have one target, so uniform-target accounting weights *every* full output pair by $2^{-n}$, including when the observation halves are singular. Independent uniform words remain independent uniform under either branch permutation. Rates use $a=30T,b=27T$. Shift and cut rounding costs $O(1)$ bits. Logs are binary.

## 1. A constructive whole-domain join

With $p=n-g$ low output bits fixed, the low $p$ bits of $K_2^{-1}x$ are known. Apply $A_b^{-1}=1+\mathrm{shr}_b+\mathrm{shr}_{2b}$ after zero extension. Near $g=7.5T$ the known runs of $y$ are
$$
 [0,\ell),\quad [n-2b,p-b),\quad [n-b,p),\qquad \ell=p-2b,\quad k=n-3g .
$$
Here $k$ is the total observed length. The first run gives **the actual low $\ell$ bits of $v=K_1^{-1}y$**, separately on each posting.

Choose $d$ disjoint length-$L$ intervals within this first run. On each interval, the stride is constant in each raw lane $0,a$, allowing independent values. Pick an integer $1\le s\le L-2$ and define
$$
 \theta=\frac{(L-s)(L-s-1)}{L(L-1)},\qquad
 D(L,s)=\frac{s}{4}+\log\theta .
$$

**Theorem 1.** Take $g=a/4+sd/4+O(1)$, with every chosen interval ending at or below the resulting $\ell$. For arbitrary odd $K_1,K_2$ and every full-rank $M$, exact all-solutions listing has uniform-target mean time
$$
                     O^*(2^{n-a/4-dD(L,s)}).
$$
All other stride digits are free. A positive $D$ and linearly many qualifying blocks give a strict exponent improvement. $D(13,1)=1/4-\log(13/11)>0.008991900$. Positivity follows from $2\cdot 11^4>13^4$.

*Proof.* On a run with stride bit $g_0$, the additive flip flag is $g_0\oplus c_i$, where $c_i$ is the raw incoming carry. Once $c_i=g_0$ it stays there, so the flipped sites form an initial segment, possibly empty or full. In $v_L\oplus v_H$, the two lane prefixes cancel on their overlap. Each block's discrepancy is the indicator of one interval. Its **cyclic adjacent XORs**, including the last-to-first edge, therefore have at most two ones. Compute the cyclic adjacent XORs of each visible raw block on each posting. Some set of $s$ edge coordinates agrees exactly between the two postings in each block.

A selector chooses $s$ coordinates independently in each block. For any prescribed two forbidden coordinates per block the fraction of selectors avoiding them all is $\theta^d$. Pad smaller error sets arbitrarily to two. Greedily take the selector covering the most still-uncovered forbidden tuples. Some selector removes at least $\theta^d$ of the remainder, by averaging. Hence
$$
 C\le 1+\theta^{-d}(1+d\ln\tbinom L2)
$$
selectors cover all tuples. The construction is deterministic. The two enumerated families and the number of greedy steps are each at most $2^{Ld}$, so a direct construction costs $O^*(2^{3Ld})$, with $Ld\le\ell\le2.5T+O(1)$. At $d=0$ use one empty selector. For a fixed selector, its $sd$ edge forms are independent over the binary field because a proper subset of the edges of a cycle is a forest, and the blocks are disjoint.

For the arithmetic join, $|v_H-v_L-G|_{\rm circ}\le W=2(2^m-1)$. In the product of the three digit groups, use the Wave 17A packing for this **one interval**. For clarity, let $P_j$ consist of the coordinatewise nearest-grid rounding of $K_1 z$, $|z|\le jW$, plus errors of magnitude $3j-1$ on the two positive-start runs and zero on the low run. Nearest-even rounding is odd and gives $P_i+P_j\subseteq P_{i+j}$. For each fixed $j$, $P_j$ is covered by $O_j(1)$ translates of $P_1$, by partitioning the parameter interval and allowing bounded rounding errors in two coordinates. Greedily assign unowned tags to each new center's $P_2$ translate. The center $P_1$ translates are disjoint. Join centers differing by $P_5$, after translating the left tag by the digit projection of $K_1G$. Every true pair joins, and every proposal is in the enlarged centered $P_9$. Disjointness inside a $P_6$ translate gives constant degree. Constructing the translates and owners costs $O^*(2^m+2^k)$ by enumeration and the same covering bound.

Index the left and right prefixes by center, selector, selected edge bits, and syndrome modulo the span of both sets of high output columns. Query adjacent centers and complementary syndromes. Every matched prefix pair has at least one affine lift. Gaussian elimination enumerates all lifts. Invert the left branch, check the right branch, and deduplicate seeds. Each genuine seed has a matching selector. Per-selector list work is $O^*(2^p)$.

Condition on *both* true low $\ell$-bit raw words in the uniform pair count. Membership in the enlarged geometric difference fixes $z\bmod 2^\ell$, since $K_1$ is odd and the low coordinate has zero grid error. This leaves $O(2^{m-\ell})$ integer parameters and $O(1)$ grid errors per parameter. The higher digit tags of the right word are still uniform on $2^{k-\ell}$ possibilities even after fixing the whole left word. Hence the conditional pass probability is $O(2^{m-k})$, uniformly in the low pair. The additional edge equality has unconditional probability $2^{-sd}$. Thus the mean cost, including repetitions of the same pair under distinct selectors, is
$$
 O^*(2^{3Ld}+2^m+2^k+C\,2^{n-g}+C\,2^{m+3g-sd}).
$$
The stated cut balances the last two terms. The preceding terms fit since $k=n-3g\le p$, $m<p$, and $3Ld\le7.5T+O(1)$. This proves the theorem. The same proof permits unequal block lengths and selector sizes, replacing $sd$ by $\sum s_i$ and $\theta^d$ by $\prod\theta_i$. [Original packing lemma](../xsetseed_astra_w17_3listcarry/REPORT.md)

| Aligned joint block length $L$ | Edges selected $s$ | Saving per inspected block | Mean time per 64 bits, rounded up |
|---:|---:|---:|---:|
| 13 | 1 | 0.008991900 | 56.498304 |
| 16 | 4 | 0.137503523 | 56.479779 |
| 20 | 8 | 0.474538511 | 56.446076 |
| 24 | 12 | 0.935869662 | 56.413346 |
| 32 | 19 | 2.081205908 | 56.358422 |
| 48 | 35 | 4.895850866 | 56.284324 |
| 64 | 51 | 8.058122295 | 56.237521 |

The table uses $d/T=2.5/(L+s/4)+O(1/T)$ contiguous blocks at the bottom. Both lanes can change at every block boundary. Joint transition density $1/13$ is possible. For arbitrary phase between the lanes, the single periodic stride $0^{25}1^{25}0^{25}1^{25}\cdots$ qualifies because the two joint lengths in each 25-site cell are $j,25-j$, of which at least one is 13 or longer. Use disjoint 13-site subblocks. The fully alternating stride has no such blocks. [Rate certificates](rates.txt)

**Uniform random strides.** Divide $[0,2T)$ into $B=\lfloor2T/13\rfloor$ aligned 13-site blocks. Their success indicators are independent because the two inspected raw lanes are disjoint. Each succeeds with probability $q=4^{-12}$. Select every success. The cut is valid even at $d=B$. With probability $1-o(1)$, $d\ge qB/2$, by the binomial variance. This gives an explicit saving of at least $qD(13,1)T/13+O(1)>4.1227\times10^{-11}T+O(1)$. Using the same deterministic solver over *both* random stride and target, its expected bound is $O^*(2^{n-a/4}(1-q+q2^{-D(13,1)})^B)$. The constants describe an asymptotic family. An ordinary 64-bit sample has too short a low visible prefix at the balanced cut.

A stronger iid bound uses every maximal joint run of exact length $L=13,\ldots,20$ in $[0,2T)$, with $s_L=L-12$. Each has $\theta_L=132/(L(L-1))$. A given site starts such an interior run with probability $(3/4)^2 4^{1-L}$, since the preceding and following joint symbols differ from the repeated symbol. Counts of these starts have variance $O(T)$ because sufficiently separated windows are independent. Consequently their counts divided by $T$ converge in probability to $(9/8)4^{1-L}$. The runs are disjoint, and $\sum s_i\le 2T$ guarantees $g\le8T$ and $\ell\ge2T$ up to rounding. The unequal-block theorem gives limiting saving per $T$
$$
 \eta=\frac98\sum_{L=13}^{20}4^{1-L}
       \left(\frac{L-12}{4}+\log\frac{132}{L(L-1)}\right)
       \ \in (1.7775701,1.7775703)\times 10^{-9}.
$$
Any fixed saving below $\eta$ holds with probability tending to one. The solver tests this mixed family as well as the equal-length families. [Rational iid and aligned rate checks](rates.txt)

## 2. The physical difference language

Write $r_0=n-2a$ and $S=\{A_a(u+G)-A_a(u)\bmod 2^m\}$. A local independent two-limb difference needs two addition carries and one arithmetic borrow, hence an eight-state transducer. Four carry states suffice for the *paired* output symbols before arithmetic subtraction.

**Exact physical automaton.** Split $u$ into limbs of lengths $a,a,r_0$. In column $i$ read independent bits $x,y,z$, omitting $z$ at $i\ge r_0$. Add the corresponding stride digits and three carries to get sums $X,Y,Z$. Emit the low bit of
$$
 ((X\oplus Y)\bmod2)-(x\oplus y)-b_0,\qquad
 ((Y\oplus Z)\bmod2)-(y\oplus z)-b_1 .
$$
The second symbol exists only for $i<r_0$. The next carries are the sum quotients, and the next borrows are the negativity indicators. Guess the carries into raw limbs 1 and 2 and the borrow into difference limb 1. Initially the lower carry and borrow are zero. At the end require the actual lower and middle raw carry exits and the lower borrow exit to equal the three guesses. This enforces the physical seams. There are $8\cdot32=256$ labeled NFA states, with at most $2^{256}$ determinized subsets, independent of $n$. A run emits the bits in positions $i,a+i$. For a projection $[h,r)$, union transitions over the unobserved output bits before determinizing. Propagate an integer count per reachable subset for each distinct visible symbol, accepting subsets containing a legal final state. This counts distinct words even when several raw inputs or seams produce them. Backward merging of identical child-language tuples computes the exact minimal width in this column order, including a reachable dead state. At native width the peak full-language widths are 8 for alternating, 8 for period three, 6 for the seeded random stride below and 2 for the progression. On $[3,21)$ and $[10,30)$ all four examples have width one and attain every digit string. [Exact transfer](language.py)

**Entropy theorem.** Set $g_0=G\bmod 2^a, e=1-G_a$, and let $f=g_0/2^a$ if $e=1$, $f=1-g_0/2^a$ if $e=0$. Then
$$
                  f\,2^m/4 \le |S| \le 2^m.
$$
For any residue $d_0\bmod 2^j$, $1\le j<a$, of parity $G_0\oplus1$, the same construction supplies $\Omega(f2^{m-j})$ distinct extensions if $f2^{a-j}\ge2$.

*Proof.* Choose the middle raw limb so its addition flips every bit. With entering carry $e$, this prescribes its first $a-1$ bits and leaves its final bit free. Fix one of the two choices. The lower raw limb $x$ ranges through the interval of $f2^a$ inputs giving precisely that entry, and the upper limb $z$ is free. For adjacent lanes with current flip flags $\alpha,\beta$ and raw digits $x_i,y_i$, the *next* difference digit, modulo two, is a function of the entering state and stride digits plus $\beta x_i\oplus\alpha y_i$. Indeed an active raw carry exits as its raw bit, and an inactive one is fixed. The subtraction borrow persists when $\alpha=\beta$ and otherwise exits as $x_i\oplus y_i$. Thus the low difference sequentially determines the first $a-1$ bits of $x$. After choosing its final bit, the borrow into the upper difference is determined. That difference determines the first $r_0-1$ bits of $z$. Each emitted word has at most four preimages. Prescribing $j$ low digits of the stated parity merely fixes the first $j-1$ bits of $x$, and interval counting gives the extension bound. The arguments with an empty top limb only improve the upper multiplicity.

Consequently the support exponent is **$m+O(1)$** for every fixed nonconstant binary period, including alternating and period three. The most significant period in the low limb keeps $f$ bounded away from zero. It is **$m-O(\log n)$** or larger with probability $1-O(n^{-2})$ for uniform $G$, since $\Pr(f<n^{-2})\le2n^{-2}+O(2^{-a})$. The worst exponent is exactly **$34T+O(1)$**, including odd choices. The zero stride has one word. An arbitrary growing sequence can alternate these cases and have no limiting exponent. A high-entropy support also has projected size at least $|S|/2^{m-r+h}$ on $[h,r)$, yielding full per-site entropy on every linear-length projected interval in the periodic and typical cases.

**Alternating local digits with carry exceptions removed.** Consider a segment of two independent raw limbs, and prohibit *three consecutive raw sites opposite the corresponding stride bits in either lane*. This prohibits even a length-three carry propagation without synchronization. With arbitrary entering carries, **every residue is still achievable for every length**, in either relative alternating phase. For fixed entries and incoming subtraction borrow zero, put $\alpha=G_h\oplus c, \beta=G_{a+h}\oplus e$. If either flag is one, the exact set is the complete parity class $\alpha\oplus\beta$. If both are zero, it is the complete class $0\bmod4$, truncated at widths below two. An incoming borrow of one translates the set by $-1$. Any weaker prohibition of longer propagation has the same language, since the specified low congruences hold even without exclusions.

For a finite all-length proof, augment the eight states by two counters in $0,1,2$, incrementing when the raw bit opposes its stride and resetting otherwise. Drop exits reaching three. Determinize including the next alternating phase. In the free-entry closures there are **23 and 21** reachable states for equal and opposite phases, respectively, and the empty subset is unreachable. For each of eight fixed-entry/phase cases, backwards mark every determinized state that can reach empty. After the one or two displayed mandatory bits, every live state is outside this backwards closure. This verifies completeness at every length. Simultaneously complementing both raw words, stride words and incoming carries covers the other starting phase. The two physical limbs may overlap on a longer projected interval. The 256-state transfer handles that case. [Finite certificate and direct counts](alternating.py)

On the complete physical alternating word the same entropy survives a rare-event exclusion. In the fully active middle-limb construction choose the last middle bit to match its stride bit. Alternation makes every earlier middle raw bit match its stride bit as well, since that raw bit must equal one minus the *next* stride bit. A run of $z$ opposite sites must now lie inside one of the two free outer limbs. Deleting all such words costs at most $n2^{-z}2^m$ raw assignments. The restricted physical support has size at least $(f-n2^{-z})2^m/4$, still a constant fraction of the residue group at $z\ge\lceil\log n\rceil+3$.

**Modular doubling.** If $G_{a-1}\ne G_a$, $S$ contains the entire coset of parity $G_0\oplus1$. To see this, keep the middle lane fully active as above. All low difference digits can be prescribed through position $a-1$ before choosing the last lower and middle raw bits $x_*,y_*$. The top raw carry is $y_*$. If the last lower flip is active, set $x_*=e$ to close the lower seam. The lower borrow then persists, so $y_*$ selects the first upper difference digit. If the last lower flip is inactive, the lower seam already equals $G_{a-1}=e$. Its borrow exits as $x_*\oplus y_*$, so $x_*$ selects that upper digit. The remaining upper output digits are freely selectable via the top raw bits. In particular, every alternating physical projection $[h,r)$ with $h>0$ is exactly the entire digit group before exclusions, even when the raw lanes overlap. When $0<g_0<2^a$ the other entering carry is attainable as well, providing the opposite parity. Therefore $S+S=\mathbb Z/2^m$ in these cases. More generally $|S|>2^{m-1}$ alone implies the same result by intersecting $S$ with $z-S$.

On $n=64T$ let $A,B$ be the distinct-word subset transfers for two consecutive alternating columns, with and without the top limb. Their row sums are 16 and 4 when the empty state is retained. The closures used below contain 1,195 and 1,347 states. Let $F$ be the terminal acceptance indicator for $B$. The integer certificate gives $B^3F=5B^2F-4BF$. Thus $B^jF/4^j=H+O(4^{-j})$ uniformly for $j\ge1$, $H=(B^2-B)F/12$. Restrict $H$ to the $A$ states. The exact identities $A^2H=16AH$, $(AH)_{\rm start}=13$ then give
$$
 |S|/2^m=(13/16)+O(4^{-13T})
$$
by applying $2T$ copies of $A$ and $13T$ copies of $B$. The exact finite doubling ratio is $2^m/|S|$, with limit **$16/13$**. [Integer vector certificate](periodic.py)

| $n=64, m=34$ | $\lvert S\rvert$ | $\lvert S+S\rvert$ |
|---|---:|---:|
| Alternating | 13,958,643,708 | 17,179,869,184 |
| Period three, low bit one | 13,421,772,796 | 17,179,869,184 |
| Seeded uniform stride 0x2bdd14c32bce29fb | 13,690,208,252 | 17,179,869,184 |
| $(2^a-1)2^a$ | 8,589,934,592 | 8,589,934,592 |

In the progression row the middle lane flips under inputs whose middle limb is zero. Free low and top bits give every odd low-$m$ difference, and the physical parity is always odd. The general doubling exponent for iid strides is zero with high probability by the entropy theorem. The **ratio itself has no deterministic limit in probability**. For example, force the bottom eight bits of both stride lanes to zero and $G_{a-1}=1$. Below bit eight an entry-zero middle carry gives only zero, and an entry-one middle carry gives odd parity. Thus density is at most $1/2+1/256$, and the seam result gives doubling ratio at least $256/129$. Conversely force $G_{a-1}\ne G_a, G_{a+1}\ne G_a$, and unequal top two low-limb bits, making both carry fractions at least $1/4$. In the opposite parity class, choose the opposite middle entry, so its first flip flag is zero. The next is one, and we can keep it one thereafter by fixing the middle word. In the preceding sequential inversion argument at most one additional bit in each of $x,z$ is free. Hence at least $2^m/64$ more words occur, giving doubling ratio at most $64/33$. Each event has fixed positive probability at large widths, and their ratio ranges are disjoint. [Exact samples and small-width sumset checks](languages.txt)

## 3. What three-run witnesses actually count

Let $\pi$ extract all three runs into their product group. For each $s\in S$, allow the full-word translates $d\equiv s\bmod 2^m$ in $[G-W,G+W]$. Denote this set by $\mathcal D$. It has at most five representatives per residue. The same exponent conclusions hold if only physically attained full differences are kept. For a fixed visible left tag $z$, let $R(z,d)$ be the right tags attainable by adding $K_1d$ to *some* word with tag $z$. The exact expected number of full target-fiber lifts passing the visible test is
$$
             2^{n-2k}\sum_z\left|\bigcup_{d\in\mathcal D}R(z,d)\right|.
$$
A gap of length $j$ with addend digit $b$ and entering carry $c$ allows both endpoint quotients $\lfloor(b+c)/2^j\rfloor,\lfloor(2^j-1+b+c)/2^j\rfloor$. A visible run fixes its input digit and hence its output and exit carry. This gives exact $R$ including carries across consecutive runs. With the paired low predicate, also restrict each right tag to an admissible raw low pair. The formula depends on $K_1$ and $G$. Averaging cancels $K_2$ and $M$ from the count. The earlier 53.919 figure uses additional correlated, hidden output-completion information. [Exact tag counter and checkpoint joins](primitive.py)

**Difference-only witness theorem.** Near the balanced cut, the worst over odd $K_1$ has exponent
$$
                  n-k+\log |S|+O(1).
$$
The upper bound uses at most four possible entering-carry combinations on the higher runs per displacement. For the lower bound, select one representative per residue. For a fixed complete left word, count distinct right tags obtained by these displacements. If two collide, their multiplied difference must have digit $0$ or $-1$ on each visible run, because subtraction of two words with equal digits has this property. Its least differing bit cannot itself be visible. For a uniform odd multiplier, a difference of valuation $j$ is uniform in its valuation class. There are $O(2^{m-j})$ possible partners at that valuation for each chosen displacement, and $j<m$. In the first gap $[\ell,n-2b)$ the upper two visible digits cost $O(2^{-(k-\ell)})$ in collision probability. In the second gap $[p-b,n-b)$ the top digit costs $O(2^{-(p-(n-b))})$. Summing the resulting geometric series bounds the mean collisions *per displacement* by
$$
                       O(2^{m-k}+2^{m+n-2p})=o(1).
$$
This uses only a condition on the multiplied displacement, so the bound is uniform even if the left word depends on the multiplier. Count distinct tags by subtracting collision pairs. Averaging fixes an odd multiplier attaining the lower bound, and a $1-o(1)$ fraction retain the same exponent. The monotonicity of visibility as $p$ increases extends the local balancing conclusion to the choice of cut. A smaller $p$ has at least the witnesses at the balanced cut and a larger $p$ pays for its prefix lists. Thus for alternating, nonconstant periodic, typical iid and worst-case strides, this interface gives **56.5**, including when an output-sensitive oracle reports all its witnesses. Small doubling of an almost-full raw difference support supplies no exponential volume saving here. Individual multipliers can do better. At $K_1=1$ the top visible digit changes, after recentering by $G$, by only $O(1)$ grid steps since its start $n-b$ exceeds $m$ by $3T$. At $p=56.5T$ this digit alone leaves at most $2^{44.5T+O(1)}$ mean lifts.

**Adding the paired low language.** Suppose the attainable raw pair count at length $\ell$ is $2^{\gamma\ell+o(n)}$, $\delta=2-\gamma$. Its fraction of independent pairs is $2^{-\delta\ell+o(n)}$. Given the two low words, at most $O(2^{m-\ell})$ allowed displacements have the required low difference. The remaining right tags are uniform among $2^{k-\ell}$ possibilities. Thus the mean surviving lifts are at most $2^{m+3g-\delta\ell+o(n)}$. Balancing with $2^{n-g}$ gives, in units of $T$,
$$
                         64-\frac{30+10\delta}{4+\delta}.                 \tag{1}
$$

Here this upper bound is sharp in worst-multiplier exponent in the following three cases. Restrict to pairs attainable from lower carry zero and *active* middle entry. These pairs all have the parity from the entropy theorem. If $f=2^{-o(n)}$, each of their required low differences admits $\Omega(f2^{m-\ell})$ different physical full displacements. The fixed low raw digits can be extended to achieve the prescribed incoming middle carry, since the allowed lower raw limb is an interval of length $f2^a\gg2^\ell$. Apply the same uniform multiplier collision estimate *within each residue class*, average over the allowed low pairs, and divide by the $2^{k-\ell}$ possible upper tags. The predicate tests membership in $S$ independently of the paired low-word witness. Requiring a single seed realizing both would define a stronger predicate.

| Stride family | Paired entropy $\gamma$ per position | Balanced three runs plus paired predicate, per $T$ |
|---|---:|---:|
| Worst choice | $\log\lambda$, $\lambda^4=3\lambda^3+2\lambda+4$ | 56.336802703–56.336802704 |
| Alternating | $\frac12\log\mu$, $\mu^3-11\mu^2+13\mu-4=0$, $9<\mu<10$ | 56.293151613–56.293151614 |
| Uniform iid | 1.651671674–1.652338301 | 56.299734346–56.300086965 |

For the worst case, prepend one column $(G_0,G_a)=(1,0)$ to a maximizing Wave 4B string. From the fixed initial carries $(0,1)$ both raw carries are active, so any desired next carry pair is reachable. The full-entry count differs from the largest single-entry count by at most four. Set the two most significant lower-limb stride bits unequal, giving $f\ge1/4$. These bits are outside the inspected prefix. For alternating stride, a two-column prefix containing both stride digits in each lane connects any entering carry to any chosen exit, independently between lanes. Deleting this constant-length prefix yields the same growth as an unrestricted start. Complementing one lane's raw, stride and carry bits preserves the paired cardinalities for the opposite relative phase. These give the fixed-entry exponents used in the lower bound. [Worst-stride transfer, §2](../xsetseed_astra_w4_ylang/REPORT.md) · [Alternating transfer](../xsetseed_astra_w16_extremal/REPORT.md)

For iid stride digits, an exact real-number specification of $\gamma$ is
$$
 \gamma=\lim_{B\to\infty}\frac{\mathbb E\log R_B}{B}
       =\inf_{B\ge1}\frac{\mathbb E\log R_B}{B},
$$
where $R_B$ is the all-entry paired count obtained from the four 16-subset transfers on a uniform $B$-column block. The numerator is subadditive. To justify the same exponent for a typical single stride and a prescribed first carry, split into iid $B$-column blocks. Their all-entry counts multiply to an upper bound. Reserve the first $j$ columns per block. With probability $(1-2^{1-j})^2$ each lane sees both digits there, so every carry can reach every exit. This follows because a column opposite the entering carry permits either exit and both exits jointly can still reach both exits through any later digit. Concatenate arbitrary words on the remaining $B-j$ columns of good blocks, bridging their selected endpoints in the reserved columns. Bad blocks can emit any one consistent continuation. Restriction to the retained columns proves injectivity. The block law of large numbers gives lower exponent $(1-2^{1-j})^2\mathbb E\log R_{B-j}/B$. The gap tends to zero for $j=\lceil2\log B\rceil$, since the discarded word part has at most $4^j$ possibilities. This proves convergence in probability in the growing independent-stride model.

For the sharper numerical bracket, append one digit after each observed suffix of 12 columns. If $T_w$ is that suffix transfer and $T_e$ the new digit transfer, the conditional growth for any earlier prefix is between the minimum and maximum of $(T_wT_e\mathbf1)_s/(T_w\mathbf1)_s$ over nonempty carry subsets. Here the terminal vector has zero in the empty subset. The prefix contributes a nonnegative mixture of rows. Average the log bounds over all $4^{13}$ equally likely windows, using the law of large numbers for finite overlapping windows. The checker rounds the ratios outward to multiples of $2^{-16}$ and bounds logarithms by the rational atanh series. It also isolates the two algebraic roots by rational bisection. [Integer histograms](paired.cpp) · [Rational certificates](rates.py)

## 4. Checkpoint convolution and the remaining primitive

At a column seam $i$, let $L_q$ be the projected partial output words reaching NFA state $q$, and $H_q$ the remaining output words taking $q$ to a legal final state. Place bits in their original positions. Then
$$
                   S=\bigcup_q (L_q+H_q).
$$
A compatible path splits and concatenates exactly at $q$. The disjoint digit positions give a unique decomposition for a fixed difference and state, with at most 256 state witnesses overall. A seam in the overlapping portion separates two interleaved intervals, so the upper part generally has *two* independent place-value shifts. On a one-lane interval it reduces to the familiar single $2^i$ shift.

The implementation builds left postings at tag $x+\pi(K_1 l)$ and right postings at $y-\pi(K_1(h+j2^m))$ for the $O(1)$ global lift indices $j$. Match equal colors and product-group addresses, allowing grid errors $0,1,2$ per positive-start run from the two additions. Check the lift interval and the exact digit carry recurrence before emitting a pair. Explicit postings on the individual streams satisfy $\sum_q |L_q||H_q|\ge |S|$, so at least one of the two explicitly expanded sides has $2^{m/2-o(n)}$ entries per anchor on full-entropy strides. Carry checkpoints make the Cartesian factorization exact, and the measured joins are executable. Their explicit expansion gives no universal speedup. A full width-$m$ cyclic convolution is also implemented by integer polynomial squaring without coefficient carries on small supports. The physical envelope is an **intersection** with $[G-W,G+W]$ when lifting raw residues. Adding another full radius $W$ to the residues before applying $K_1$ would lose the entire low-residue condition.

A sufficient remaining primitive uses two prefix streams of length $O(2^{n-g})$. Postings carry a quotient syndrome, a packed geometric cell, and the $\ell$ low raw bits. Report all pairs with complementary syndrome, neighboring cells, and membership of the raw-bit pair in the stride-specified four-carry relation, with polynomial delay per affine lift. Suppose the total input and setup cost is $O^*(2^{n-g+h\ell})$ and the remaining charge is linear in the admissible lifts, including repeated reports. The universal sufficient threshold is
$$
                3h<2-\log\lambda,\qquad h<0.0931171449\ldots .
$$
Indeed put $g=a/4+\epsilon$. Then $h\ell<\epsilon<(2-\log\lambda)\ell/3$ makes both terms strictly smaller than the frontier with linear slack. The two strict cut inequalities are compatible exactly at this threshold for the stated cost model. A near-linear index reaches (1). Theorem 1 supplies an explicit complete family of equality keys with the required input/output tradeoff on its qualifying strides. An all-stride implementation and a fully alternating all-multiplier reporter remain open. The value 53.919 per 64 from the fuller completion relation asks for a different, finer oracle. [Full-completion predicate](../xsetseed_astra_w4_setjoin/REPORT.md)

## Reproduction

Run from this directory in the campaign checkout. Python uses the standard library. Both C++ programs require C++20.

~~~sh
g++ -O3 -std=c++20 -march=native reporter.cpp -o reporter
g++ -O3 -std=c++20 -march=native paired.cpp -o paired
python -B check_reporter.py --smoke
python -B solve.py --selfcheck
python -B check_reporter.py
python -B check_reporter.py --product
python -B alternating.py
python -B periodic.py
python -B doubling.py
python -B primitive.py
python -B rates.py --fast 12
~~~

For a supplied instance, run `python -B solve.py instance.json`. Provide integer fields `n`, `K1`, `K2`, `G` and `rows`, with each row `[left_mask, right_mask, target_bit]`. The program selects disjoint qualifying stride blocks and a cut, then prints the complete seed list as JSON. `--product` uses the three-coordinate packing directly with arbitrary-precision integers. The C++ entry uses reciprocal cells at widths through 64. Five small cases cross-check those two implementations, including unequal block sizes. [Solver entry point](solve.py)

The **45/45** sorted answer lists agreed over **105,385,984** oracle points and **56,843,966** indexed lifts. The direct product-group runner and reciprocal-grid runner both cover every integer width 12–24. The checks include a guaranteed empty target and five native-width affine slices spanning **4,718,592** graph points. The native rows include the production multipliers, growing random odd multipliers, a fully alternating baseline control, and two 13-bit blocks in the full-output slice. At small widths the balanced cut exposes too few low bits for a 13-bit signature. Full-output cuts, shorter three-run cuts, and smaller block lengths exercise the same algorithm. These finite tests establish exact answer-list behavior. The driver builds arbitrary-odd-multiplier reciprocal-grid axes for the three visible runs using integer/rational LLL. Clearing the two hidden digits leaves the raw center error in $[-W,W]+K_1^{-1}(2^\ell[-2^g,2^g]+2^{\ell+b}[-2^g,2^g])$ modulo $2^p$. The existing fixed-dimensional reciprocal-grid proof gives bounded-degree neighboring cells with a constant enlargement of this same box. Conditional on both low words, its $O(2^{2g})$ translated intervals each cost $O(W/2^p)$, the same conditional bound used in §1. At $p=n$ the implementation uses a single ordinary circular coordinate. The same edge keys and physical checks run with both geometries. [Direct product-group results](product.csv) · [Reciprocal-grid results](verification.csv) · [Grid construction and solver driver](check_reporter.py) · [Listing implementation](reporter.cpp) · [Reciprocal-grid proof](../xsetseed_astra_w3_lll/REPORT.md)

The reduced decision diagrams also compute exact cyclic doubling for an arbitrary supplied stride. Synchronize two physical diagrams, guess the carry entering the higher output limb, merge equal outgoing-digit branches by Boolean union, and check the guessed carry against the lower exit. Memoization shares equal suffix relations. The verifier checks 50 complete sumsets and 968 physical entropy and parity claims by brute force. At $n=64,G=1$ it gives $|S|=5{,}368{,}709{,}120$ and $|S+S|=17{,}179{,}869{,}184$. [Sumset diagram](doubling.py) · [Integer checks](doubling.txt)

The support audit compares complete physical images, subinterval projections and checkpoint products on **108** cases, and checks modular doubling against explicit sums. Three small-width exact visibility counters and colored sumset joins include all rounding errors and match independent enumeration. All published count, entropy and rate decisions use integer or certified rational arithmetic. [Language and join results](languages.txt) · [Rate enclosures](rates.txt)
