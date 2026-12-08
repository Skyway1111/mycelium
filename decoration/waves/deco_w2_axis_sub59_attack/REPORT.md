# A carry-aware range join for one decoration seed at (1,0)

**The native axis admits a complete search with fewer than $2^{59}$ grouped search items on every target.** The implementation makes at most 103,642,815,010,922,336 group queries and checks at most 402,158,069,283,067,904 individual seeds. A uniform decoration target conditional on its low five bits needs at most $2^{51.045}$ individual checks on average with the runnable packed implementation. Its two main lookup tables occupy 128 MiB in total. The worst-case counts follow from a weighted bipartite flow certificate over the native mixer differences. The same construction handles **any two fixed chunks with odd coordinate determinant**, including negative coordinates and pairs with neither chunk on an axis. [Solver](axis.cpp) · [Integer certificates](bounds.py) · [Counts](bounds.txt)

| Native packed search | Group queries, worst | Individual checks, worst | Individual checks, uniform mean upper bound | Total grouped items, worst |
|---|---:|---:|---:|---:|
| One (1,0) observation | $2^{56.525}$ | $2^{58.481}$ | $2^{51.045}$ | $2^{58.935}$ |
| Two odd-determinant observations | $2^{56.525}$ | $2^{58.552}$ | $2^{51.045}$ | $2^{58.987}$ |

Exponents in the table are rounded **up**. The total adds one item per 64-column group query, one per candidate sent to exact verification, one per anchor computation, and one per unary table value. A group query includes vector loads, additions, modular comparisons, and a mask intersection. These counts establish a reduction in the search, while a scalar-instruction bound below $2^{59}$ remains open. On one Ryzen 7 7800X3D core, a vectorized forward loop specialized to the axis was faster. On four sections of $2^{25}$ seeds it took 24.3–24.6 ms against 84.2–105.9 ms for the warm search. The packed tables took another 53.4–55.3 ms to prepare for each axis target. The complete lists agreed with direct enumeration, and the specialized timing loop counted the same hits. [Timings](packed.txt)

Under Wave 1A's word-width scaling with the block shift fixed at four, the sorted algorithm has uniform-compatible-target expected time $O^*(2^{0.977869n})$ for arbitrary growing odd multipliers and stride. This improves on $2^{n-5}$ for sufficiently large $n$. A time exponent below $59n/64=0.921875n$ in that growing-width model remains open. The expressions $n-5$ and $59n/64$ coincide at 64 only. [Scaled counts and optimization](bounds.py)

## The filter that makes a join possible

Let $n=64$, $H=32$, $r=17$, $c=31$, $M=2^{60}$, $J=2^r$, and $u=s\oplus\mathrm{silver}$. Write $x,y$ for the two second-multiplier products **before** the final right XOR shift. For $L=x\oplus(x\gg c)$, the signed ordinary difference $L-x$ has magnitude at most $2^{n-c}-1$. Use the same bound for the high word. The rotation has the exact unsigned identity

$$
 r_0=(J+1)L+JH_0+((L+H_0\bmod 2^n)\gg(n-r))\pmod {2^n}.
$$

Here $H_0=y\oplus(y\gg c)$ is the high **state word**. Replacing the lower half of $r_0$ by the odd upper half of $r_1$ and subtracting the Java sign borrow changes an ordinary representative by at most $2^{H+1}$, allowing wrap. Consequently every solution satisfies

$$
 \|A(s)-[(J+1)x+Jy]\|_M\le E,\qquad
 E=(2J+1)(2^{n-c}-1)+J-1+2^{H+1}=2,251,816,993,423,358 .
$$

The norm is distance to zero on the modular circle. On the axis $A(s)=(D\oplus s)\gg4$. This bound includes the final XOR shift, both output additions, signed Java packing and odd forcing. An exact forward call checks each reported candidate. For a fixed compatible seed and a uniform target, $A(s)$ is uniform over odd residues modulo $M$. The interval contains at most $E+1$ odd residues. Across $2^{59}$ seeds this gives at most $E+1<2^{51.001}$ mean individual checks for the exact sorted range query. [Derivation checks against the native generator](axis.cpp) · [Reference](../../ref/worldtodecoration.cpp)

## Enumerating groups without walking their members

Let $\alpha=30,\ \beta=27$ be the first two mixer shifts. Use digit width $b=6$, $B=2^b$, $j=2\alpha-b=54$, $m=\alpha-b=24$, $h=n-j=10$. A tile fixes all raw $u$ bits outside $P$ at $m$ and $Q$ at $j$. Both digits range independently over 0 through 63. The forced raw suffix is constant. There are $2^{47}$ tiles of 4,096 seeds each.

In the low $j$ bits of $u\oplus(u\gg\alpha)$, the only variable digit is $k=P\oplus Q$ at $m$. Adding the golden stride translates the digits to $P'=(P+p_0)\bmod B$ and $Q'=(Q+q_0)\bmod B$. The two outgoing carry bits fix the translated outside word, and $q_0$ can depend on the carry out of $P$. Group by these two carries, $k$, and $\ell=P'\oplus Q'$. For each fixed group, $Q$ determines $P=k\oplus Q$. Each digit offset has at most two possible values across the whole native lane. Four small profile tables enumerate the occupied groups and their $Q$ masks. A tile iterates its precomputed groups. The exact integer integration over incoming carries gives 103,642,807,873,442,816 to 103,642,815,010,922,336 group visits as the raw suffix varies. Each tile has at most 1,000 groups. [Group counts](bounds.py) · [Profiles and enumerator](axis.cpp)

For one fixed low key, multiply the fixed low $j$ bits of the first XOR by $K_1$. Let $Y$ be the low $j$ product bits, $d$ its $h$-bit digit at $j-\beta$, and $t=(t_0+K_1Q)\bmod 2^h$ the missing top digit, including the fixed outside contribution. The second product has the exact form

$$
 x=C+f_{d,t_0}(Q),\qquad f_{d,t_0}(Q)=K_2\big(t2^j+(d\oplus t)2^{j-\beta}\big)\pmod M.
$$

The base $C$ is $K_2$ times $Y\oplus(Y\gg\beta)$ after clearing the digit at $j-\beta$. The two variable windows are disjoint. The translated side has the same formula with $Q'$. Toggling the high bit of both $d,t_0$ preserves $f\bmod M$, reducing each side to $2^{2h-1}$ signatures. Inside a carry group $Q'=Q+q_0-B\cdot\mathrm{carry}_Q$, so the packed implementation absorbs this offset into the right signature once per anchor. This extends Wave 1A's shared mixer preparation with a query over all columns in a group. [Original mixer tile](../deco_w1_cryptanalysis/tile.hpp) · [Group query](axis.cpp)

Set $A_0=A(s)$ at the cleared tile base and $\Delta A_k(Q)=A(s)-A_0$. Changes in $A(s)$ come only from its two XOR digits and depend only on $k,Q$ and target-global constants. The row center is $C_0=A_0-(J+1)C_L-JC_H$. The exact index stores the group's $Q$ values ordered by

$$
 (J+1)f_L(Q)+Jf_H(Q')-\Delta A_k(Q)\pmod M.
$$

Two binary searches per ordinary interval report all entries within $E$ of $C_0$, splitting a wrapping interval if needed. Constructing the complete native six-bit sorted index would store $2^{52}$ one-byte postings, 4 PiB before additional storage. Smaller complete sorted indices were run, including a native one-bit index and complete reduced-width lanes. [Sorted index](axis.cpp) · [Native slices](native.txt)

The packed search splits the score into three summands as displayed above. It stores the upper 16 bits of each summand modulo $M$, with unit $T=M/2^{16}$. Write $g=\lceil E/T\rceil$. For a genuine match, the row-center bin minus the three floor bins belongs to the circular interval $[-g,g+2]$. The implementation checks all 64 columns in two AVX-512BW vectors each holding 32 unsigned 16-bit lanes. Every reported candidate then has true residual of magnitude at most $R=(g+3)T=2,322,168,557,862,912$. This second inclusion supplies the worst-case certificate below. Packed preparation uses 67,112,960 values, and the native tile schedule uses $5B\,2^{47}$ anchors. The portable bit-sliced version implements the analogous 14-bit calculation. [Packed and portable implementations](axis.cpp)

## A bound for every native target

The worst-case certificate counts disjoint seed pairs for which both members cannot pass the filter. It uses both mixer branches and the actual native constants. All capacities below are integers or rational numbers. The program independently checks every maximum-flow result against its residual cut. [Certificate](bounds.py) · [Exact output](bounds.txt)

1. Pair each raw $u$ with $u\oplus 2^{29}\oplus2^{59}$, anchoring at bit 59 zero. If adding $G$ carries into bits 29 and 59, both those input bits pass through unchanged and both outgoing carries are one. The translated pair has precisely the same flips and orientation. On any compatible low-five residue, the fraction of anchored pairs with this property is at least $106942081174125/140737488355328=0.7598691893\ldots$. The code counts the possible low 29 bits in the residue and the independent 29 bits at positions 30 through 58. [Reference replay of 152,001 eligible pairs](quick.txt)
2. In either branch the flips cancel in the lower XOR position. The first multiplier input increments by $2^{59}$. Put $t=y_1[59..63]$, $d=y_1[32..36]$ in the first multiplier product, and $t'=(t+K_1)\bmod32$. The second product difference is exactly
   $$
   F(t,d)=K_2((t'-t)2^{59}+((d\oplus t')-(d\oplus t))2^{32})\bmod M .
   $$
   There are 32 difference labels among the 1,024 possible $t,d$ register pairs. Give a label weight equal to its multiplicity.
3. Both branch marginals obey the same capacity bound. Condition on the raw low five bits and the two anchor bits 29 and 59 in that branch. With $v=w\oplus(w\gg30)$, the inverse $w=v\oplus(v\gg30)\oplus(v\gg60)$ leaves $v[5..23]$ and $v[37..53]$ independently free. For any setting of the other bits, the first digit puts at most 16,389 of its $2^{19}$ choices in any particular $d$ bin. For each such choice, the second digit puts at most 4,117 of its $2^{17}$ choices in any $t$ bin. The certificate sorts $K_1 i\bmod 2^{32}$ and $K_1 i\bmod2^{27}$, respectively, and sweeps every cyclic interval of length one thirty-second of the period. Thus a label of weight $w_f$ occupies at most $w_f C$ of the anchored population, $C=16389\cdot4117/2^{36}$. Applying this bound to the eligible subset is valid on each side since translation is injective and preserves the two anchor bits there.
4. For a fixed bit 29, the target change $\tau=A(s')-A(s)$ is constant across anchored pairs. If both endpoints pass, their labels $i,j$ satisfy $\|(J+1)i+Jj-\tau\|_M\le2R$. Give the left and right vertices their multiplicity capacities. A joint population of ambiguous eligible pairs, normalized by $C$, is a feasible flow. For the axis $\tau=\pm2^{55}\pm2^{25}$, and both high signs give a maximum flow of 158. For arbitrary odd-determinant coordinates, sweep **every** circular interval of length $4R$ across all 1,024 pair atoms. The maximum flow is 230 for the sorted or packed-16 radius. This allows arbitrary dependence between the two branches. Endpoint pinning at raw bit 29 also handles both signs of the low target change.
5. With $P=2^{59}$, eligibility fraction $e$, and maximum flow $f$, at least $(P/2)(e-Cf)$ disjoint pairs have a guaranteed rejection. Subtracting from $P$ yields the individual-check bounds in the opening table. These inequalities hold for empty, adversarial and planted targets. The uniform-target mean uses the stronger interval count in the preceding sections.

## Scaled work and communication

For a growing digit width $b$, the sorted search builds and sorts $O(2^{4h+2b})$ postings up to polynomial factors. It handles the worst possible stride by processing the two digit additions in six-bit blocks. Including both outgoing carries, at most 1,918 of 4,096 local input pairs give distinct group labels for any pair of block offsets and incoming carries. Exhausting all $65^2$ offset pairs certifies this maximum. Consequently the group count is $O(2^{n-5-\gamma b})$ with $\gamma=2-\log_2(1918)/6$. For proportional shifts $h=n/16+b+O(1)$. Taking $b/n=(3/4)/(6+\gamma)$ balances posting construction and queries at exponent $0.977868491407\ldots n$. Each sorted query costs polynomial work plus its outputs, and the expected verified list has exponent at most $50n/64+O(1)$ from the error bound. The expectation permits arbitrary fixed odd multipliers and stride. The all-target native flow certificate uses Minecraft's specific constants. [Block enumeration and optimization](bounds.py)

The scaled code uses the truncated constants, rounding, half-word Java sign and literal block shift from Wave 1A. Each row below compares the **complete solution list** to direct enumeration of the entire compatible lane. The same experiment passed for the independent signed pair $(-81,40)$ and $(16,-23)$. [Scaled packed-column runs](scaled-batch.txt) · [Independent sorted queries](scaled.txt) · [Wave 1 scaling](../deco_w1_cryptanalysis/cuts.cpp)

| Bits | Digit | Compatible seeds | Axis group queries | Axis individual checks |
|---:|---:|---:|---:|---:|
| 16 | 3 | 2,048 | 608 | 2,048 |
| 20 | 3 | 32,768 | 18,616 | 32,768 |
| 24 | 4 | 524,288 | 275,240 | 524,288 |
| 28 | 5 | 8,388,608 | 2,847,520 | 4,267,232 |
| 32 | 6 | 134,217,728 | 20,382,932 | 67,760,477 |

At 16–24 bits the error interval covers the ring. At 28 bits the large verification fraction and table costs consume the group savings. At 32 bits the displayed axis instance used 102,827,569 grouped items including 10,485,760 anchors and 4,198,400 precomputed values, below $2^{27}$. The measured query remained slower than direct traversal. The native error radius is far smaller as a fraction of the ring.

For raw low/high cuts, give the decoder both wrap bits $e_0,e_1$, both ternary incoming window carries at $r_0[H]$ and $r_1[H+1]$, and the Java sign **for free**. Two low words need different one-way messages whenever some identical high assignment yields the same five labels and opposite first acceptance bits. Exact fixed-length one-way costs at the balanced cuts of widths 16, 20, 24, 28 and 32 are respectively **3, 5, 7, 9 and 11 bits** on the tested suffix 8. Sending the raw low index gives the upper bounds. The certified cliques have sizes 7, 32, 128, 512 and 2,048. Native cut 16 needs exactly 11 bits, and native cut 32 needs at least 11 even on the restricted row panel. This pointwise communication bound coexists with the grouped inversion algorithm. [Witness search](axis.cpp) · [Clique counts](communication.txt)

## Two-step inversion, the torus solver and extra observations

* A full $r_0$ gives $H_0=\operatorname{ror}_{17}(r_0-L)-L$ for each $L$. Its 28 observed bits leave exactly $2^{100}$ unconstrained state pairs for a fixed label, since for each $L$ the map from $H_0$ to $r_0$ is bijective. The two axis windows together label the 128-bit state space with 59 bits. Explicitly listing the relaxed state fiber for a fixed seed costs **$2^{69}$ records on average over labels**, including empty labels in the mean. The code checks recovery from a full $r_0$ on native states and exhausts all $2^{24}$ states at $n=12$, where the 128 fiber sizes range from 130,694 to 131,364 around the exact mean 131,072. Guessing a partial seed and listing the corresponding unconstrained fibers before intersecting the seeded curve partitions those $2^{128}$ states. The new join intersects the seeded curve during setup. [Identity and fiber checks](quick.txt)
* The archived $2^{56.5n/64}$ three-dimensional torus result requires a supplied full-rank binary-linear observation and averages over its target. For a decoration observation, the raw seed enters the label, and the output addition has carries. The present range query uses a one-dimensional necessary condition on **forward** second products and carries the raw target digits into its column score. An independent reduction of the original axis problem to the archived solver, or an optimum across all nonlinear joins, remains open. [Archive theorem](../../../xsetseed/MATH_AND_WAVES.md) · [Earlier two-output inversion](../deco_w1_xoro_bridge/REPORT.md)
* For two chunks form $W_i=(D_i\oplus s)\gg4$. The common low-five seed residue is required. With odd determinant $\delta=x_1z_2-x_2z_1$, use $A(s)=\delta^{-1}(z_2 W_1-z_1 W_2)\bmod M$. This is the true effective $a$ at every solution. Within a group, each $W_i$'s change depends only on $k,Q$, so arbitrary coefficient sizes and negative coordinates require the same search. For fixed seed under independent uniform compatible targets, the $W_i$ independently range over their parity classes. At least one coefficient of $W_i$ is odd, giving a uniform odd $A(s)$. Final verification evaluates both original chunk equations. The theorem covers every odd-determinant pair. A general result for even-determinant pairs beyond the known special families remains open. [Paired implementation and original-CLI checks](cli_check.py)
* On the axis, any $t$ disclosed seed bits outside its low five leave exactly $2^{59-t}$ seed assignments. The same count holds for any $t$ distinct disclosed positions in $r_1[33..63]$, since they directly give seed bits 5 through 35. For $r_0[32..59]$, first take the Java sign from seed bit 35 and $D$. Process disclosed positions low to high, calculating the incoming carry for adding the sign to the upper part of $A$. Each disclosed bit uniquely fixes the corresponding seed bit 36 through 63 given lower choices. These disjoint disclosed positions can be combined. An unrelated bit of $r_2$, or a slime observation, would need a separate relation to raw seed coordinates to give an enumeration bound. [Leak identities checked against the reference](axis.cpp)

## Reproduction

Run from this directory on a CPU. The standalone solver takes an unsigned or signed decimal decoration word, a starting tile and a tile count. All native tiles have indices $0\ldots2^{47}-1$. An odd-determinant pair adds the first coordinates, the second decoration word and the second coordinates. Each result line is an unsigned world seed. Count zero runs an empty interval. AVX-512BW enables the packed path. The ordinary build falls back to portable bit planes when the compiler omits that instruction set.

```sh
TMPDIR="$PWD" c++ -std=c++20 -O3 -march=native -fwrapv axis.cpp -o axis
./axis quick
./axis communication
./axis scaled
./axis scaled-batch
./axis native
./axis packed             # AVX-512BW measurements
python bounds.py
python cli_check.py
./axis solve 12345 0 1024
```

The native mathematical identities were checked on 100,000 seeds against the directly included original generator. The standalone command was also tested by compiling the unchanged reference executable, planting targets at 16 native seeds, and replaying every returned solution through that executable. Full native coverage is proved by the partition and interval bounds. The actual full-lane searches ran through 32 bits, and the native experiments used sections. [Reference checks](quick.txt) · [CLI results](cli.txt)
