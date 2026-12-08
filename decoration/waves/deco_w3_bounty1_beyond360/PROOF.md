# Carry joins for a single fixed chunk

Let all seed arithmetic be modulo $2^n$, $H=n/2$, and $J=2^r$. The growing-width model rounds each of Minecraft's six shifts and rotations to the nearest multiple of $n/64$, with half-integers rounded up, and keeps the block shift at four. The main time results allow arbitrary growing odd mixer multipliers and stride. Expectations condition on the compatible five-bit suffix and then choose the remaining target bits uniformly. They place no independence assumption on the two mixer states.

## The exact tile

Put $u=s\mathbin{\rm xor}\mathrm{silver}$, $m=\alpha-b$, $j=2\alpha-b$, $h=n-j$, $S=j-\beta$. The $b$-bit raw digits $p,q$ start at $m,j$. Fix every other bit. In the lower $j$ bits of the first XOR the only varying digit is $k=p\oplus q$. On the translated branch fix both outgoing carries of the stride addition and its folded key $l=p'\oplus q'$. These labels partition the tile. Within a group $p=k\oplus q$, and $q'=q+\delta$ with a constant signed offset. All widths used below have disjoint windows and $m\ge5$, $h\le\beta$, $j\ge n-\alpha$.

Let $Y$ be the low $j$ bits of the first product and $d=(Y\gg S)\bmod2^h$. If $t=(t_0+K_1q)\bmod2^h$, the second mixer product is exactly

$$
 C+F_{d,t_0}(q),\qquad F=K_2\left(t2^j+(d\oplus t)2^S\right)\pmod {2^n}.
$$

Indeed the missing top digit of the first product is $t$. In its right XOR, that digit replaces exactly the $h$-bit window at $S$ with $d\oplus t$. Clearing that window in $Y\oplus(Y\gg\beta)$ before multiplying by $K_2$ gives $C$. On the translated side absorb $K_1\delta$ in $t_0$. The native full-word implementation preserves all $2h$ signature bits. The axis torus modulo $2^{n-4}$ permits simultaneous inversion of the top bits of $t_0,d$, since this alters only bit $n-1$ of the product. [Wave 2 derivation](../deco_w2_axis_sub59_attack/REPORT.md)

## An every-target native group bound

At $n=64,b=6$ each tile contains 4,096 admissible seeds. Each mask bit represents one $q$. Store the 37 varying bit planes of $F$ for each of $2^{20}$ full-word signatures. For each anchor, add its scalar $C$ across all columns with full-adder bit masks, then compute the final mixer right XOR. Thus the group receives exact arrays for both seeded state words. Rotations and XORs act by permuting and combining planes. Word addition uses a carry plane with $c'=(a\land b)\lor((a\oplus b)\land c)$. A fixed number of these operations evaluates the necessary high words in $O(n)$ operations on masks of 64 columns. Target digit planes follow from $p=k\oplus q$.

Write $H_D=(D\oplus s)\gg36$, $A=r_0\gg32$, $B=r_2\gg32$. The signed odd low words range from $-2^{31}+1$ to $2^{31}-1$. At $(5,7)$ the high-word carry of their weighted sum is consequently in **$[-6,5]$**. At $(1,0)$ it is in $[-1,0]$. The first query tests the modular difference of the exact high words against the appropriate interval, giving a 64-column mask. An empty mask finishes the group. A singleton gets one scalar forward call. A denser mask gets one grouped continuation, which evaluates the remaining output words, Java sign extension, odd forcing and the full decoration equality in planes. Enumerate its set bits to return the seeds. All tests are necessary or exact, and the group partition is disjoint. [Implemented join](verify_join.cpp) · [Independent native continuation replays](dense_check.cpp)

Wave 2's exact carry integration gives at most $G=103642815010922336$ groups on any suffix. There are $2^{47}$ tiles, at most $5\cdot64$ prepared anchors per tile, $2^{26}$ unary values and $4\cdot64^2$ chart entries scanned at initialization. Counting one first query per group and at most one exact continuation or individual check gives

$$
2G+5\cdot64\cdot2^{47}+2^{26}+4\cdot64^2
=252321626362674880 < 2^{57.808042}.
$$

This count ends at exact answer masks. Expanding the masks costs $O(1)$ per returned seed. A group query can execute hundreds of scalar Boolean instructions. The constant for this query is substantially larger than the packed Wave 2 torus query. The inequality proves a grouped-item bound for every target. Scalar time below $2^{59}$ at native width remains open. Even charging an additional item for each tile would add only $2^{47}$.

For any one seed, the 28 high target bits are uniform. At most 12 labels pass at $(5,7)$, and two pass on the axis. Linearity of expectation bounds the entire mean candidate mask population by $12\cdot2^{31}$ and $2^{32}$ respectively. These bounds also cover the individual forward checks. There is no averaging in the grouped-item bound above. [Integer certificate](certificate.py)

## Uniform growth of carry charts

A digit bit has incoming carries $c=(c_p,c_q)$. For fixed offset bits $a,d$ and raw bits $p,q$ it emits the observed pair $(p\oplus q,(p+a+c_p)\oplus(q+d+c_q)\bmod2)$, with the second component taken at its low bit. The next carries are the high bits of the two sums. Determinize this transducer. A state is the subset $T$ of the four carry pairs consistent with one emitted prefix. For each emitted pair, the union of reachable next carry pairs is a unique new subset. The four nonnegative integer matrices $M_{ad}$ count these transitions, omitting empty destinations. A terminal subset contributes its cardinality when outgoing carries are included in the chart label.

For all 4,096 ordered length-six products $P$ of the matrices, the supplied positive integer vector $v$ on nonempty subsets satisfies

$$
 Pv\le \lambda v,\qquad \lambda=110329957/84549.
$$

The certificate verifies every entry with integer arithmetic. The terminal cardinalities are bounded by a constant times $v$. Concatenation and a bounded leftover suffix give $O(\lambda^{b/6})$ output labels for any two $b$-bit offsets. The constant number of incoming-carry profiles changes only the leading constant. Thus the tile schedule costs $O^*(2^{n-\gamma b})$ group visits, where $\gamma=2-\log_2(\lambda)/6=0.2750417907\ldots$. The same transition enumeration reproduces the earlier one-block maximum of 1,918. [Matrices and potential](certificate.py) · [Integer output](logs/certificate.txt)

## An axis index shared across every folded key

For the axis let $M=2^{n-4}$ and $A(s)=(D\oplus s)\gg4$. Write $x,y$ for the second products before the final right XOR. The rotation identity gives $r_0=(J+1)L+JH_0+e\pmod{2^n}$ with $0\le e<J$. Each final mixer XOR moves its input by at most $2^{n-c}-1$ as an ordinary integer. Replacing the low half and applying the Java sign borrow moves an output representative by at most $2^{H+1}$. These facts give the Wave 2 radius $E=(2J+1)(2^{n-c}-1)+J-1+2^{H+1}$ for the linear combination $(J+1)x+Jy$ modulo $M$.

Split $A(s)-A(s_0)$ into the changes from the two disjoint seed digits. Omit the lower-digit change and enlarge the radius by $(2^b-1)2^{m-4}$. The remaining target change $\Delta_Q(q)$ depends only on $q$ and target-global digit bits. Store **one ordered list of all $q$ for each pair of rebased mixer signatures**. Its key is $(J+1)F_L(q)+JF_R(q)-\Delta_Q(q)\bmod M$. Binary search the enlarged circular interval about $A(s_0)-(J+1)C_L-JC_R$, intersect returned columns with the group's membership mask, then verify. The radius guarantees completeness. Checking membership after the lookup removes the folded key and carry chart from the index. At native $b=6$ this takes $2^{44}$ one-byte postings, 16 TiB, versus the previous $2^{52}$. Native $b=2$ actually built and searched its entire 16 MiB posting array.

The setup costs $O^*(2^{4h+b})$ with $h=n/16+b+O(1)$. A group may return nonmembers. For a fixed group and fixed hypothetical $q$, the target with only its $q$ digit varied still has a uniform odd axis label. Thus the expected raw postings are at most $GB\,(E'+1)/2^{n-5}$, where here $B=2^b$ and $E'$ is the enlarged radius. The time exponent for those postings is at most $50/64+(1-\gamma)b/n+o(1)$. The lower-digit allowance has smaller exponent. Balancing $n/4+5b$ with $n-\gamma b$ at $b/n=(3/4)/(5+\gamma)$ gives expected time **$O^*(2^{0.960895n})$**. Raw posting enumeration has smaller exponent at this choice. At native width the uniform mean raw posting upper bound is $2^{54.524409}$ and the mean member-check upper bound is $2^{51.000012}$. [Search implementation](axis_index.cpp) · [Complete-list checks](logs/axis-index.csv)

If the finite integer stride is held fixed while $n$ grows, both digit offsets eventually belong to $\{0,1\}$. Adding one XORs a mask of consecutive low ones. Hence for a given $k$, the translated folded key differs from $k$ by the XOR of two such masks. There are $O(b^2)$ possibilities including the carry labels. This yields $\gamma=1$ up to polynomial factors, $b=n/8$, and **$O^*(2^{7n/8})$** on a uniform compatible target. This beats $2^{59n/64}$ in this narrower stride family. For arbitrary growing odd strides the proved axis exponent above remains larger than $59/64$.

## A growing-width index for the general chunk

Use the low $w$ bits of each true high Java word. For either output state $(L,H_0)$, let $V$ be the sum of the $w$-bit windows of $L,H_0$ starting at $H-r$ and of $L$ starting at $H$. From $r_i=J L+J H_0+L+e\pmod{2^n}$, $0\le e<J$, the true high word equals $V+c_i\pmod{2^w}$ with $c_i\in\{0,1,2\}$. Indeed the three remainders below bit $H$, plus $e$, sum to less than $3\cdot2^H$. For $(5,7)$ the required target window differs from $5V_0+7V_2$ by an integer in $[-6,29]$ modulo $2^w$.

Before the output additions the mixer right XOR and both state transitions are binary linear. Trace each of the six windows back to raw-product windows. A path through rotations or logical shifts is a translated cyclic window with a known zero mask. Split it at wrap if necessary. For an ordinary product window beginning at $i$, its bits in $C+F(q)$ equal the sum of its bits in $C$, its bits in $F(q)$, and one binary carry, modulo the window width. Guess each incoming carry. The path count, hence the number of carry guesses, is an absolute constant independent of $n$. An incorrect guess can only add postings for final verification.

The normalized starting offsets (in units of $n/64$) are given by tracing backwards through rotations 49 and 28, subtracting 21 at a left shift, and adding 31 at a mixer right shift. The six roots start at 15 or 32. Rounding changes each path's position by $O(1)$. The exact set union has 30 positions on $x$ and 24 on $y$ before zero masks. Positions below 30 lie wholly below $S$ at the width choice below, because $29/64+w/n<33/64-b/n$. In those positions $F$ vanishes identically. All their anchor contributions can be XORed in advance into six $w$-bit words, one per root. The remaining 31 distinct branch/position pairs require $31w+O(1)$ anchor bits. Nearby rounded paths use the same $w+O(1)$ source region, with separate constant carry guesses allowed. Consequently **$37w+O(1)$** bits specify the query's anchor windows and six low contributions. [Offset enumeration and independent wire replay](windows.py)

For each profile, signature pair, assignment of these bits, and carry guess, enumerate the profile's $2^{2b}$ group/column postings. Compute the six projected windows from the unary $F$ values and insert the column into a bucket for each of the 36 compatible target labels. At the selected widths the observed seed bits $[H+4,H+4+w)$ lie strictly between the two raw digits, so the target window is constant on the whole tile. Looking up every carry guess for the actual group and anchor assignment includes every genuine solution. Verify postings and deduplicate by their group column. One can enforce the true carries on returned columns before final verification. No distribution of mixer outputs is required.

Setup costs $O^*(2^{n/4+6b+37w})$. Group visits cost $O^*(2^{n-\gamma b})$. For a fixed seed and guess the target window is uniform, giving expected posting cost $O^*(2^{n-w})$, with the fixed cost of the carry guesses absorbed into the constant. Taking $w=\gamma b$ and $b/n=(3/4)/(6+38\gamma)$ gives **$O^*(2^{0.987462n})$**. These widths satisfy the position and tile inequalities above. This is a scalar, uniform-target asymptotic algorithm. Its large constant table of carry guesses makes it an unsuitable native implementation. The native solver uses actual carries in machine-word planes. The wire replay checks the projected windows and signed Java bands on all six tested widths. [Parameters](logs/certificate.txt) · [Wire checks](logs/windows.txt)
