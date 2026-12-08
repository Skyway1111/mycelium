# Wave 5A · A worst-case barrier for independently wrapped directions

**Explicit reporting from a linear or polynomial-size palette has worst-case expected time exponent $113/128$.** At the proposed balance, some growing odd first multipliers leave a target-mean passing fraction of at least $\min(1,4^kW/m)\,2^{-o(k)}$, even with $D=2^{o(k)}$ independently wrapped directions. The construction works for every stride and every odd second multiplier. One hard first multiplier per word width also prevents a target-dependent choice of window size from improving the exponent.

At the supplied 64-bit constants and $k=7$, the exact full-domain target-mean passing fractions are $0.05767938401947$ for three coherent axes and $0.006834354277708$ for seventeen axes. The improvement is $8.43962$-fold. These fractions average both masks with their actual cleared-anchor distribution at the specified stride.

## Model and theorem

Write $a=30n/64+O(1)$, $b=27n/64+O(1)$, $B=2^b$, $m=2^{n-k}$, $W=2(2^{n-a}-1)$. First consider $k\le n-2b$, with $k<b$, so that both lower windows have length $k$. Let $I=K_1^{-1}$. After division by $m$, the two window coefficients on the circle are
$$
 \alpha_1=I/B\bmod1,\qquad \alpha_2=I/B^2\bmod1.
$$
A branch mask $\gamma$ selects one color $+$ or $-$ independently at each bit $r$ under the uniform-output experiment. Its selectable edge at that bit has phase $q2^r(\alpha_1\pm\alpha_2)$. Taking minima and maxima with individually chosen integer lifts gives a branch interval of width at least the sum of the circular distances of the selected edges, in normalized units. The two widths add along with $2|q|W/m$. Width at least one makes that axis accept every residue. Every actual branch completion lies in the projected interval modulo one. These properties cover coherent lifts, ties, even multipliers and nonminimal lifts.

Let $L=\Theta(n)$ satisfy $L-(a-b)=\Omega(n)$ and $L\le\min(k,n-2b)$. For every budget $D=2^{o(L)}$ there is a growing odd $K_1$, and an odd prime $Q=2^{2L-o(L)}$, such that the target-mean passing fraction for any common palette of at most $D$ directions is
$$
 \Omega\!\left(\min\{1,QW/m\}\right). \tag{1}
$$
A common palette may depend on the instance and stride. Section 5 also allows selection after seeing the target. One choice of $K_1$ works for all such $k$ with this $L$. For polynomial $D$ of fixed degree, the denominator loss in $Q$ is at most $2^{O(\log^2 n)}$. A single family for every fixed polynomial degree follows by taking $\tau=\lceil(\log_2 L)^2\rceil$ below, at a loss $2^{O(\log^3 n)}$. For general subexponential budgets the family may depend on the budget.

Taking $L=k$ gives the density barrier at each proposed full-window balance. Taking $L=\lfloor a/4\rfloor$ gives the runtime barrier simultaneously for the full windows and their usual clipped continuation $k<b$. The result concerns an index required to report pairs passing its wrapped intervals. A join that prunes additional pairs using exact digit compatibility has a different output specification. [Wave 4A model and ideal-witness bound](../xsetseed_astra_w4_setjoin/REPORT.md)

## 1. A rational line avoiding sparse binary prefixes

Let $\tau=o(L)$ grow sufficiently to make $D\,2^{-\tau}\sum_{j=0}^7\binom{\tau}{j}=o(1)$. For example, take $\tau=\lceil4\log_2(D+2)+4\log_2(L+2)\rceil$ at large widths. Call an $L$-bit prefix sparse if it has fewer than $\tau$ transitions between adjacent bits. There are
$$
 S=2\sum_{j=0}^{\tau-1}\binom{L-1}{j}=2^{o(L)}
$$
such prefixes, by the binomial bound $\log S=O(1+\tau\log(eL/\tau))$. Let $X=\lfloor 4^L/(4096 S^2)\rfloor$. Choose a prime $X<Q<2X$, possible for all sufficiently large $L$ by Bertrand's postulate. Then $Q\gg 2^L$. Each prefix interval contains at most $\lceil Q/2^L\rceil\le2Q/2^L$ residues divided by $Q$. The number of points in $\mathbf F_Q^2$ with both prefixes sparse is at most
$$
 4S^2Q^2/4^L \le Q/512.
$$
Each nonzero point spoils just one line through the origin. We exclude the origin in counting spoiled lines. [Bertrand's postulate](https://mathworld.wolfram.com/BertrandsPostulate.html)

The line must arise from the same odd word multiplier in the two radix windows. Put $R=\lfloor\sqrt Q\rfloor$. Take $1\le r_1,r_2\le R$, with $r_1$ odd and $\gcd(r_1,r_2)=1$. There are at least $R^2/4$ such pairs. Of the at least $R^2/2$ pairs with $r_1$ odd, at most $R^2\sum_{j\ge1}(2j+1)^{-2}<R^2/4$ have a common odd divisor. The last inequality follows by telescoping $1/(4j(j+1))$. Different primitive pairs give distinct projective lines mod $Q$, since their cross determinant has absolute value less than $Q$.

Choose $0\le u,v<B$ by exact congruences and divisions,
$$
 u=Q^{-1}r_1\bmod B,\quad p_1=(Qu-r_1)/B,\quad
 v=Q^{-1}(r_2-p_1)\bmod B,\quad I=u+Bv,\quad
 p_2=(QI-Br_2-r_1)/B^2.
$$
Then $I$ is odd. Modulo $Q$, $p_1=-r_1/B$ and $p_2=(p_1-r_2)/B$. The map $(r_1,r_2)\mapsto(p_1+p_2,p_1-p_2)$ is invertible over $\mathbf F_Q$. Its images still give at least $R^2/4$ lines. Some line avoids all nonzero points with both prefixes sparse. Fix its $I$. The lexicographically first passing pair defines a deterministic family if desired. An odd $K_1$ inverse to $I$ mod $B^2$ can always be chosen with its $n$-bit high bit set. All subsequent phase estimates use only $I\bmod B^2$.

The approximation errors are exact,
$$
 \alpha_1=p_1/Q+\epsilon_1\bmod1,\quad
 \alpha_2=p_2/Q+\epsilon_2\bmod1,\qquad
 \epsilon_1=\frac{r_1}{BQ},\quad
 \epsilon_2=\frac{Br_2+r_1}{B^2Q}.
$$
With $\epsilon=\epsilon_1+\epsilon_2$, define
$$
 \eta=\frac{m\,2^k}{W}\epsilon
      =O(2^{a-b}/\sqrt Q)=2^{-\Omega(n)}. \tag{2}
$$
The identity $m2^k=2^n$ makes the bound uniform in $k$.

## 2. Directions outside the denominator saturate

Only $|q|<m/(2W)$ needs analysis. On any bit $r<k$, replacing the actual diagonal phase by $q2^r(p_1\pm p_2)/Q$ incurs circular error at most $\eta/2$, by (2). For $Q\nmid q$, the pair of rational phases at the start of any aligned run is a nonzero point on the chosen line. Multiplication by $2^s$ for a run starting at bit $s$ preserves this property.

At least one of its two $L$-bit prefixes has $\tau$ transitions. Each transition puts the correspondingly doubled phase in the arc from $1/4$ through $3/4$, since its leading digits are $01$ or $10$. At each of these distinct positions, the actual edge of that color has circular distance at least $1/8$ for large widths. A uniform mask chooses that color with probability $1/2$, independently across positions. Choosing it eight times suffices to saturate the branch. The exceptional fraction for one direction satisfies
$$
 p\le 2^{-\tau}\sum_{j=0}^7\binom{\tau}{j}. \tag{3}
$$
This estimate uses the marginal law of one mask. A union bound discards at most $Dp=o(1)$ of mask pairs for a fixed palette, regardless of dependence among projections.

## 3. Every resonant direction admits a common set

Consider the fixed tube
$$
 T_k=\{v\bmod m:\ \|Qv/m\|_{\mathbb R/\mathbb Z}\le QW/(4m)\}.
$$
For every $v$ in this set, $v/m$ is within $W/(4m)$, in normalized units, of some grid point $j/Q$, including when the tube fills the circle. Each actual branch correction is also within $2^k\epsilon=\eta W/m$ of a grid point, since both lower digits have magnitude less than $2^k$. For $q$ a multiple of $Q$, all these grid points project to zero. Take any actual completion on each branch. For this difference and $v$, the residual on axis $q$ has circular distance at most $|q|(1/4+2\eta)W/m\le |q|W/m$. The projected interval with its allowed noise accepts $v$, for every mask and every simultaneous multiple of $Q$.

Under the target average, a uniformly sampled graph point has independent uniform output words on the two branches, because the full-rank affine fibers partition the product space. The zero-high inverse-shift coordinate permutes the low $n-k$ bits. Consequently the mask and the cleared bits are independent. The top $b-k$ cleared bits, starting at position $n-b$, are a uniform chunk independent of all other bits. Conditional on the masks and all remaining bits except that chunk on one branch, multiplication by the odd $QI$ makes $Qv/m$ uniform on a translate of the equally spaced $H=2^{b-k}$ point grid, for **every stride**. Thus
$$
 \Pr(T_k\mid\text{masks})\ge
 \min\!\left(1,\ \frac{\lfloor H QW/(2m)\rfloor}{H}\right).
$$
Here $HQW/m=QW/2^{n-b}=\Theta(Q2^{b-a})$ grows exponentially. The displayed lower bound is $\Omega(\min(1,QW/m))$. The tube event itself depends only on cleared words and hence is independent of both masks. Combining this with (3) proves (1). For an independently uniform test residue, counting the integer points of the tube gives the same lower order, since $Q$ permutes the residues mod $m$.

When the second window is clipped, its $\ell=n-2b$ surviving digits align with top positions $r=k-\ell,\ldots,k-1$. Their normalized coefficients are still $2^r I/B^2$, since $2^{r-k+\ell}/m=2^r/B^2$. The first window has coefficients $2^r I/B$. The line argument can start at $r=k-\ell$ whenever $\ell\ge L$. The singly occurring bits only increase a width. Both integer coefficients in the approximation of a branch correction remain bounded by $2^k$. The same free high chunk exists for $k<b$.

## 4. Consequence for reporting indexes

Set $L=\lfloor a/4\rfloor$ once per $n$. If $k<L$, the Wave 3 block decomposition builds $2^{n-k}$ single-side anchors up to an absolute factor. If $k\ge L$, then $QW/m=2^{2L+k-a-o(n)}$, so (1) gives at least $2^{n-L-o(n)}$ expected passing graph points. A graph of bit reversal has disjoint private high subspaces for $k<n/2$. Each such graph point corresponds to one reported pair. For a fixed target-independent palette this graph suffices. Section 5 handles selection of the window size or palette using the target.

A deterministic covering hash, a randomized torus partition, an adaptive tree choosing directions from the palette, and a secondary index inside a three-axis cell all owe one report per surviving pair. Their total work is at least their output size, even with free construction and queries. If each required pair is returned with probability at least a fixed positive constant, linearity of expectation gives the same exponent. A simultaneous high-probability guarantee on each input is stronger. Section 5 covers high-probability success averaged over the targets as well.

There is a matching upper exponent. Build the existing three-axis LLL grid at $k=L$, retrieve its candidates, and check every extra axis. Anchor construction and grid queries cost $O^*(2^{n-L})$. The expected number of coarse candidate graph points is $O^*(2^{n+3L-a})$, including the constant-factor cell enlargement. Direct evaluation of the bit lifts costs a polynomial per direction and point. For polynomial $D$, the bound including the leaves is $O^*(2^{n-a/4})$. For $D=2^{o(n)}$ the extra factor is subexponential. This upper bound takes the three coherent axes as the first three palette members, or equivalently as a necessary screen before the wrapped join. [Grid theorem, including construction, queries and output](../xsetseed_astra_w3_lll/REPORT.md)

At $k=a/3+O(1)$ in the two-full-window regime, use the stronger width-specific choice $L=\min(k,n-2b)$. Then $QW/m\ge2^{-o(n)}$, so the expected output alone is $2^{n-o(n)}$ on that family. Even a hypothetical $O^*(N^{1+\delta}+\mathrm{output})$ reporter with **$\delta=0$** pays this bill. Consequently beating the input-side threshold $\delta<1/4$ cannot improve the uniform runtime for this predicate.

## 5. A target-dependent global palette

The lower bound holds simultaneously for almost all targets of a single matrix. The palette may be selected from the entire multiplier universe after seeing the target, provided the total number of directions used for the fiber is at most $D$. A union of $J^2$ mask-class palettes is covered by taking budget $J^2D=2^{o(L)}$. A tree may use a direction at as many nodes as it likes.

Draw a uniform invertible binary linear map $A$ and a uniform translate $t$. Use the graph $(x,Ax+t)$, with observation matrix $[A\mid \mathrm{Id}]$ in this coordinate order. Put $N=2^n$. For any fixed subset $S$ of the product space, its graph population $X_S$ has mean $\mu_S=|S|/N$ and
$$
 \operatorname{Var}(X_S)\le \mu_S+\mu_S^2/(N-1).
$$
Two specified graph points with different inputs and different outputs occur with probability $1/(N(N-1))$, from the uniform image of their nonzero input difference and the independent translation. Incompatible pairs have probability zero.

Let $S$ contain the graph points whose cleared difference belongs to $T_k$. Its mean $\mu$ is at least $2^{n-L-o(n)}$ for every covered $k\ge L$. For a fixed useful nonresonant $q$, the subset $S_q$ where the first branch fails the sufficient saturation test has mean at most $p\mu$ by independence of that mask and the tube. For large widths, $p<1/(16D)$. Chebyshev's inequality puts $X_S\ge\mu/2$ except with probability $O(1/\mu+1/N)$, and puts $X_{S_q}\le\mu/(8D)$ except with probability $O(D^2/\mu+D^2/N)$. There are at most $O(2^{a-k})$ signed useful multipliers per window size, and at most $n$ window sizes. Since $a+L<n-\Omega(n)$, a union bound succeeds with probability $1-2^{-\Omega(n)}$. Any $D$ choices on that fiber then leave at least $3\mu/8$ points. Randomized data-dependent selection of that palette satisfies the same statement.

For the $b$-dimensional high-bit subspace $V$, the probability that $AV\cap V$ contains a nonzero vector is at most $(2^b-1)^2/(2^n-1)=2^{-\Omega(n)}$. Zero intersection at dimension $b$ implies zero intersection at smaller dimensions. Averaging fixes one full-rank graph with zero shared dimension for which a $1-2^{-\Omega(n)}$ fraction of targets satisfy all the population statements. This also handles selection of one global $k$ per target.

A tree allowed to invent exponentially many unrelated directions over one fiber, or to reject pairs by arithmetic predicates beyond the wrapped intervals, can have a smaller required output. The ideal digit-witness reporting problem remains open.

## 6. Exact finite counts

The finite experiment uses the supplied odd multipliers and stride reduced to each width, the original rounding of $a,b$, and $k=\min(\max(1,\lfloor a/4\rfloor),n-2b)$. The first three axes come from exact weighted LLL. For each bit and each diagonal, an exact rational nearest-plane calculation targets a dyadic phase. Duplicate and zero additional directions are skipped. The table averages over all target graph points and both masks. All count arithmetic is integral. Decimal entries are rounded. [Explicit palettes](palettes.txt) · [Generator](palettes.py) · [Integer numerators and denominators](densities.jsonl)

| $n$ | $k$ | Axes | Target fraction, 3 axes | Target fraction, all | Ratio |
|---:|---:|---:|---:|---:|---:|
| 16 | 2 | 6 | 1.000000 | 0.694128 | 1.441 |
| 20 | 2 | 5 | 0.799034 | 0.771676 | 1.035 |
| 24 | 2 | 7 | 0.516529 | 0.147734 | 3.496 |
| 28 | 3 | 9 | 0.456749 | 0.330957 | 1.380 |
| 32 | 3 | 9 | 0.251282 | 0.089547 | 2.806 |
| 48 | 5 | 13 | 0.104441 | 0.018743 | 5.572 |
| 64 | 7 | 17 | 0.057679 | 0.006834 | 8.440 |

At 64 bits the exact all-axis target fraction is $2065556836678604126627/302231454903657293676544$. Independent uniform test residues give $0.0068343542777880$. The small difference is resolved by the exact integers. The target fraction gives $2^{56.80702}$ mean passing graph points. The finite statistic $(p_{\rm all}m/W)^{1/k}$ gives $4.33277$ at 64 bits. These finite measurements do not establish a common extrapolated per-bit base.

A second sweep constructs a different growing odd first multiplier at each requested width from the two radix congruences in Section 1, retaining the supplied stride. Its independently fitted nearest-plane palettes had the following exact target-mean results. These finite denominators were chosen for direct checks. [Multipliers, axes and integer counts](growing.jsonl) · [Reproduction](growing.py)

| $n$ | $Q$ | Axes | Target fraction, 3 axes | Target fraction, all |
|---:|---:|---:|---:|---:|
| 16 | 3 | 5 | 0.23413086 | 0.23413086 |
| 20 | 5 | 4 | 0.17968750 | 0.17890646 |
| 24 | 7 | 7 | 0.05350042 | 0.03768774 |
| 28 | 11 | 9 | 0.04980433 | 0.04968333 |
| 32 | 13 | 9 | 0.01525869 | 0.01500581 |
| 48 | 53 | 13 | 0.00098610 | 0.00098610 |
| 64 | 193 | 17 | 0.00009771 | 0.00009771 |

![Reduction in target-mean passing pairs when adding the wrapped axes](palette-gain.png)

The counter uses $3^k$ bitwise mask-sum profiles. Swapping the two mask colors between the branches at a single bit preserves the total width. Its midpoint displacement changes by twice the difference of the branch midpoints at that bit, which is an integer multiple of the circle length. Twice either midpoint equals $q2^r(c_1+c_2)\bmod m$. Hence every mask pair in a profile gives identical membership and its multiplicity is $2^{\#\text{singleton positions}}$. Intersect the exact preimages of the circular intervals and integrate each resulting inclusive integer span. The highest cleared chunk gives period $2^{n-b}$. Inside one period, signed low and middle digits have triangular masses. Prefix sums of their sorted residues give the target mass of a span. [Counter](density.cpp)

An independent enumerator expanded the branch choices literally, represented every ordered mask pair by a bit, and traversed every residue at **each width 12 through 28**. It built its target weights by enumerating pairs of original low and middle chunks. The three-axis and all-axis uniform-residue and target numerators matched all 68 corresponding totals. A fresh 64-bit affine-slice audit checked $2^{20}$ graph points at $k=7$, with 60,297 three-axis survivors, 7,214 full-palette survivors and one solution confirmed by the independent inverse branch scan. Two further regular and singular slice comparisons brought the fresh total to 6,291,456 graph-point visits. [Independent enumerator](direct.cpp) · [All-width direct counts](direct.txt) · [Native audits](native_slices.jsonl)

A separate finite certificate constructs actual odd multipliers and checks all $Q-1$ nonzero rational residues. For each residue it sums, over bit positions, the smaller of the two rational circular distances. Denote the minimum of that sum over residues by $s/Q$. Every mask then has rational width at least $s/Q$. Rounding both branch widths can lose at most $2|q|2^k\epsilon$, already covered by the noise $2|q|W/m$ when $\eta<1$. Thus $2s\ge Q$ certifies that **every nonresonant axis accepts every mask pair and residue** at that particular width. This holds at $(n,k,Q,s)=(160,18,32749,18375),(192,22,65521,46791),(224,26,262139,133191)$. These enumerable denominators are smaller than those in the asymptotic proof. The projective counting argument establishes the near-$4^k$ density. [Finite constructor and exact checker](finite_lines.py) · [Certificates](finite_lines.jsonl)

All computations use CPU. Run the following in this scratch directory with the earlier wave directories alongside it. The native aggregate can be computed in one call or by summing contiguous profile batches.

~~~sh
python -B palettes.py
g++ -std=c++20 -O3 -march=native density.cpp -o density
g++ -std=c++20 -O3 -march=native direct.cpp -o direct
./density 12 1 palettes.txt
./direct palettes.txt
./density 64 7 palettes.txt
python finite_lines.py
python -B growing.py
../xsetseed_astra_w4_setjoin/audit 64 7 20 singular 812 palettes.txt
~~~
