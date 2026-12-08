# Wave 17C · Alternating-stride packing, signed carry and four-polytopes

Let $n=64h$, $a=30h$, $b=27h$, $A_su=u\oplus(u\gg s)$ and $F=K_2A_bK_1A_a$ modulo $2^n$. The listing problem asks for every $u$ with $M_LF(u)\oplus M_HF(u+G)=t$. Stride exponents below multiply $h$. A chart is fixed before the uniform target is drawn.

| Question | Certified result |
|---|---|
| One explicit invertible-half chart, alternating $G$ | The exact mixed LP equals the unweighted triangle count on every target. Its mean exponent is at most **55.354905**. An actual listing algorithm has mean exponent below **55.680742**. |
| Growing low residues of $K_2^{-1}$ on explicit charts | A residue of size $2^{0.4h}$ on the low $q$ bits, or $2^{0.8h}$ on the low $b$ bits, permits listing with mean exponent below **56.480742**. Higher multiplier bits are arbitrary. |
| Maximum over charts at the original cut | The lower exponent improves to **53.134113**. The upper exponent is **58.957777**. The maximum's position relative to **56.5** is open. |
| Common records on hard charts | Two prescribed windows give **57.837645**. A prescribed three-unit window tolerates **$0.20h$** adaptive extra nonbottom bits at exponent **56.507339**. A shorter window tolerates **$0.30h$** at **56.503475**. |
| Unrestricted signed carry | **Four names per endpoint are impossible at every width $r\ge15$.** At widths 14 and 13 the smaller side of some complementary coordinate-pair rectangle must lie in **92–254** or **26–190**, respectively. Width nine needs at least **1,076** false positive-product memberships and **359** distinct canceling pairs per component. |
| Additive error and nonlinear measurements | Every error **$\epsilon<1/2$** retains the stretched-exponential load barrier for $j\le\alpha\log_2 r$, $\alpha<c_*=1.78449223\ldots$. The endpoint $\epsilon=1/2$ admits one name. Across **292** quadratic-containing mask/parity cases tested, only the predicate that ignores the quadratic attains $c_*$. |
| Convex four-polytopes | Uniform hereditary degeneracy bounds **10** for transverse sums of polygons, **40** for transverse sums of polygons and arbitrary three-polytopes, and **66** for transverse sums of simple four-polytopes. The bounds allow arbitrarily many summands. |

## 1. An easy chart and the maximum over charts

Write $\lambda^4=3\lambda^3+2\lambda+4$, $\lambda>3$, $\gamma=\log_2(\lambda/2)$, $k_0=(64-8\gamma)/7$, $q_0=(4+5k_0)/2$. Set $k=\lfloor k_0h\rfloor$, $q=\lfloor q_0h\rfloor$, $p=a+q$, $s=n-k$, $\ell=10h-k$, $W=[10h,q)$, $G=(2^n-1)/3$. The long key is the length-$p$ middle prefix modulo simultaneous XOR in the two windows $[\ell,10h)$ and $[\ell+b,10h+b)$. The short key retains $[0,\ell)\cup W$. A cell consists of a left grid address and a matched block. Its long keys belong to that address and its short keys belong to neighboring right addresses. A triangle also requires the long/short pair in the all-seed relation. An edge's capacity is the minimum of its endpoints' degrees into the third part. [Wave 16C, §§3–4](../xsetseed_astra_w16_extremal/REPORT.md)

**Theorem 1.** Set $I=K_1^{-1}=1+2^{10h}+2^{54h-k}$ and take any $K_2\equiv1\bmod 2^s$. There are explicit invertible observation halves for which every cell has at most one short neighbor.

For a low output word $x$, let $y=A_b^{-1}x$ after zero extension. Invertibility on the low $s$-bit input is triangular, since shifts go downward. Split $y$ into its $k$ bits $d(x)$ in $[q,q+k)$ and all remaining bits $H(x)$. For a full word also write $e(x)$ for its high $k$ bits. Observe
$$
\big(H(x_L)\oplus H(x_R),\ d(x_L)\oplus e(x_R),\ e(x_L)\oplus d(x_R)\big),
$$
where $H,d$ use the low word. Each observation half is invertible by these coordinates. A matched right block fixes $H(x_R)$, hence the entire short key. Give weight one to each triangle. This always satisfies edge capacities, since its load is the intersection size of the two third-part neighborhoods. Conversely put unit cover weight on each active cell–long edge. Its capacity is one, and it covers exactly one triangle. The two integer objectives agree target by target.

Here are the enumeration and verification costs. Put $g=\tfrac12\log_2\mu-1$, where $\mu\in(9,10)$ solves $\mu^3-11\mu^2+13\mu-4=0$. On $d_0=n-2a=4h$ positions the two-limb alternating addition has $O(2^{(1+g)d_0})$ distinct pairs of left and right raw XOR outputs. Wave 16C proves this with a determinized four-carry transfer. The same finite automaton lists these words with polynomial delay by prefix traversal. Above $d_0$, fixing the remaining left raw prefix fixes both low input limbs needed to compute the right $q$ bits, apart from two entering carries. Indeed $u_{a+i}=(A_au)_{a+i}$ for $i\ge d_0$, and $u_i=(A_au)_i\oplus u_{a+i}$. Enumerate these digits, guess the boundary carries, multiply each prefix by $K_1$ and hash the quotient pair. This builds a covering relation in $O^*(2^{p+g d_0})$ time.

Build the ordinary reciprocal-grid lists in $O^*(2^{n-k})$, with a bounded number of neighboring addresses per bin. Each cell–long request uses one hash lookup. Expand each passing pair of lists and verify by inversion and a forward evaluation. For completeness, under the uniform target each full output pair is charged with probability $2^{-n}$. Conditional on the left word and the right middle $q$-prefix, the right-minus-left raw difference modulo $2^s$ is uniform on a class modulo $2^q$. A neighboring-bin difference restores into $O(2^{2k})$ arcs of length $O(2^{34h})$, so its conditional probability is $O(\rho)$, $\rho=2^{3k-30h}$. The long and short keys of independent words are uniform of lengths $p-k,q-k$. Thus the mean number of expansions is
$$
O\!\left(2^n\rho\,2^{2k-q+4gh}\right)
=2^{(64-k_0+4(g-\gamma))h+O(1)} .
$$
The same bound applies to triangles, since each has a physical pair. The enumeration exponent $p/h+4g$ agrees up to rounding. Both are below 55.354905. Building the lists gives overall exponent $64-k_0<55.680742$. This is a solver for the displayed observation family. The chart construction requires the indicated low residue of $K_2$. [Reciprocal grid and alternating transfer](../xsetseed_astra_w16_extremal/REPORT.md)

| $(n,k,q)$ | Exact / enumerable relation size | LP optimum, zero / planted target | Solutions, zero / planted target |
|---|---:|---:|---:|
| $(12,2,4)$ | 896 / 1,014 | 912 / 848 | 0 / 3 |
| $(15,2,5)$ | 6,996 / 8,192 | 5,120 / 7,408 | 0 / 2 |
| $(17,2,6)$ | 41,522 / 61,276 | 18,288 / 15,072 | 1 / 5 |

The verifier checks both observation ranks, every seed's relation membership, equality of the primal and dual objectives, duplicate-free reporting and the full brute-force answer sets. Small widths use rounded shifts and the alternating word starting with a low one.

**Growing inverse residues.** There are also explicit charts with an unbounded odd low residue $j$ of $J=K_2^{-1}$. Keep the same $I$, stride and cut. The parameter $d$ below counts free intervals. Their coordinates are in the low output word before multiplication by $J$.

| Precision $P$ with $J\equiv j\pmod{2^P}$ | Free intervals in the right block | $d$ | Example $\limsup \log_2(|j|+1)/h$ |
|---|---|---:|---:|
| $q$ | $[s-q,n-b)$ and $[b+q,2b)$ | 2 | $2/5$ |
| $b$ | $[s-b,n-b)$ | 1 | $4/5$ |

The intervals have total length $k$. In either chart take the $d(x)$ coordinates of Theorem 1 directly from these raw intervals, and $H(x)$ from the other low coordinates. The same three observation blocks give invertible halves. For every interval $[u,v)$, its downward copies by $b$ miss the short-key coordinates. Explicitly, the first intervals lie in $b+[\ell,10h)$ and the second interval, when present, is $b+[q,b)$. All end at or below $2b$.

Write a word of a fixed right block as $x_0+\sum_i2^{u_i}t_i$ with $0\le t_i<2^{v_i-u_i}$. Because $u_i\ge s-P$, its low multiplied word equals $Jx_0+\sum_i2^{u_i}j t_i\pmod{2^s}$. For a fixed incoming word, changing a digit leaves positions below $u_i$ fixed. The part above $v_i$ takes at most $|j|+1$ values by dividing a signed integer interval of length $|j|2^{u_i}(2^{v_i-u_i}-1)$ by $2^{v_i}$. Process intervals in increasing order. For each possible outside pattern so far, the bits at and above the start of the next interval are fixed. Consequently there are at most $R=(|j|+1)^d$ patterns outside all intervals. Applying the zero-top inverse $A_b^{-1}$ preserves the short key within each pattern, by the downward-copy condition. The bound holds for every right block and hence every cell.

The active cell–long edges give a cover of cost at most $R$ per edge. There are at most as many active edges as triangles, giving a target-mean LP upper exponent $55.354905+d\tau$ when $\tau=\limsup \log_2(|j|+1)/h$. For listing, query each local long key against at most $R$ short keys. There are at most $O^*(2^s)$ cell–long incidences. Only matched physical lists expand, and the earlier uniform-target bound $O^*(2^{55.354905h})$ for the enumerated relation applies to every such chart. Thus the listing upper exponent is at most $64-k_0+d\tau$. Both displayed examples lie strictly below **56.480742**. For $j=1$ the first chart requires only $q$ prescribed low bits. For the original stronger congruence $K_2\equiv1\bmod 2^s$, the earlier short-rational method also lists in $O^*(2^{49h})$ for every observation matrix. [Wave 13B precision curve](../xsetseed_astra_w13_fullcube/REPORT.md)

The checker compares each interval construction with brute force, including negative $j$. At native width it checks every word in 640 blocks across ten precision/residue choices, with independently sampled high multiplier bits. [Raw block and listing checks](stride.py)

**The maximum has a different quantifier.** Theorem 1 disproves a lower bound above 56.5 on *every* invertible-half chart. An upper bound on one chart does not bound the *maximum*. For that maximum, Wave 16C's aligned lower bound with block length 384 gives 53.134113. In its notation the five-carry paired-lane and four-carry bottom collision rates are $\eta=5-\log_2 A_{384}/384>0.658187$ and $\theta=3-\log_2 B_{384}/384>0.491772$. These are exact integer transfer counts with the maximum over the entering states used there. Conditioning at each fixed block boundary and applying the same histogram Cauchy–Schwarz inequality gives the complete short-key collision exponent
$$H=\eta(k_0-3)+\theta(10-k_0)>4.327612.$$
It satisfies $H<q_0-10-k_0$, as required by the capacity audit. Substituting in $34+4k_0-q_0+2H$ proves the bound. The two-window common-record exponent $64-k_0+\eta(4k_0-30)$ exceeds 57.837645. The chart-uniform coarse upper remains $34+3k_0<58.957777$. [Aligned lower-bound theorem, window locations and its capacity proof](../xsetseed_astra_w16_extremal/REPORT.md)

### Adaptive extra positions

Let $m_0=4k_0-30$, $w=q_0-10$ and let $Lh$ be a prescribed contiguous subwindow of the first three-unit destination in Wave 16C, starting at $\ell+10h$. All lengths below have $O(1)$ rounding. Its conditional collision bound $2^{-\eta Lh+O(1)}$ implies a positive fraction of long keys have $\Omega(2^{\eta Lh})$ distinct extendible marks. Indeed the conditional collision is at least reciprocal support size, and Markov bounds the fraction with large collision. The full-prefix smoothing lemma for this $I$ gives a coarse-good fraction $\Theta(\rho)$ for every left word and fixed right $q$-prefix, including a constant shrink of the grid box. All targets are uniform.

For arbitrary prescribed odd $K_2$, use independent uniform surjective block maps. Pick one complete short extension per mark. For any additional prescribed $vh$ positions, the mean matching right count is $\Omega(2^{(m_0-L-v)h})$, by summing full-prefix lifts. Its variance is at most its mean, since a random affine block contains distinct words with nonpositive covariance. A union bound over position sets suffices when
$$v+(w-L)H_2\big(v/(w-L)\big)<m_0-L.$$
Here $H_2$ is binary entropy. Along the chosen extension the branch survives any adaptive order completing the window with at most $vh$ extra nonbottom queries and all bottom queries postponed. It costs a distinct node for every surviving mark. Repeated left keys in a block have probability $O(2^{2k-p})$ per word. The expectation fixes a chart. Taking $L=5/4$, $v=0.255$ gives exponent **56.503475** for every prescribed odd $K_2$.

For $K_2\equiv1\bmod2^s$, there is a stronger code construction. Choose $L\le m<k_0$ satisfying
$$ (w-L)H_2\big(v/(w-L)\big)<m-L,\qquad v/(w-L)<1/2 .$$
In the right low word's $y$ coordinates take a subspace $U$ supported in $W$. Use the full $Lh$ digit coordinates and a random $(m-L)h$-space on the rest. A fixed nonzero vector on the rest is in its dual with probability at most $2^{-(m-L)h+O(1)}$. Summing over all weights through $vh$ gives a code whose projections onto the chosen digit and *every* such extra set are simultaneously onto. Complete $U$ to the right $k$-kernel by a random subspace in the quotient. Use an independent uniform left kernel and block matching.

For a fixed left word, a fraction $\Omega(\rho)$ of all right $U$-cosets are wholly coarse-good. Indeed changing the entire $W$ varies the cleared anchor by at most $(1+2^{10h})2^q=o(2^{34h})$, since the high tap vanishes there. The shrunken-box smoothing bound therefore includes whole $W$ groups. In the quotient the matching affine block has $2^{k-mh}$ cosets. Pairwise nonpositive covariance and the second-moment inequality give probability $\Omega(\min(1,2^{(m_0-m)h}))$ of a good coset. Its projection supplies every queried pattern simultaneously. Each mark follows its own true extension, even when the two lists choose the queries. The duplicate left-key bound is exponentially smaller than the survival probability in the cases below. Summing and averaging fixes the chart with record exponent at least
$$64-k_0+\eta L-(m-m_0)_+.$$

| Specified length $L$ | Free code dimension $m$ per $h$ | Extra positions per $h$ | Lower exponent |
|---:|---:|---:|---:|
| 3 | $m_0$ | 0.028 | 57.655304 |
| 3 | $177/40$ | **0.20** | **56.507339** |
| $5/4$ | $m_0$ | **0.30** | **56.503475** |

These are common-record charges at a specified milestone. The packing objective charges actual triangles. All decimal inequalities in this section are checked with rational root and logarithm bounds. [Certificates](stride.py)

## 2. Four named signed features

In one opposite-parity component $N=2^{r-1}$ and $S=\{z<N:z\mathbin{\&}(z\gg1)=0\}$. The numerical dot is nonnegative, strictly positive exactly on $x\oplus y\in S$. Each endpoint writes at most four nonzero real coefficients. Remove invisible subcombinations at an endpoint until support-minimal. In that model Wave 16C proves that four-dimensional numerical subspaces contain at most five columns, three-dimensional ones at most four, every three distinct columns are independent, and a four-circuit is a low- or high-end square. Distinct such squares meet in at most one column. The row bounds for three-term zeros at $r=14,15$ are 124 and 123. The same statements hold for rows. [Wave 16C, Theorems 3–4](../xsetseed_astra_w16_extremal/REPORT.md)

**Theorem 2.** Unrestricted signed four-sparse carry is impossible at width 15, and hence at every larger width. Coefficients can be arbitrary reals and true entries can have arbitrary positive magnitudes.

We use two finite inputs from the preceding waves. In a support-minimal factorization, take a group of columns whose nonzero projections onto fixed coordinates lie in a line or plane, with at most one other name per column. Its size is at most 19 or 63, respectively, including repeated extra names. The same bounds hold for rows. In numerical dimension two there are at most two columns. At width 15 each row also has at most 123 exactly-three-term zeros. [Projected line and plane lemmas](../xsetseed_astra_w14_stridecarry/REPORT.md) · [Numerical dimensions and three-term bound](../xsetseed_astra_w16_extremal/REPORT.md)

The mean number of four-term zeros is at most $13/4$. Partition the columns by their support quadruple. Each such block has at most five columns, since it is in numerical dimension at most four. Four zeros on the same row span a three-space in the factor coordinates. Indeed their numerical columns have rank at least three and the nonzero row annihilates their four-coordinate projections. They therefore give a numerical four-circuit, an end square. Two distinct squares meet in at most one column, so a block of five contains at most one square. Its annihilator in the four coordinates is one-dimensional and contains at most one numerical row on this support. No row has five four-term zeros since numerical dimension three allows at most four columns. At most $N/4$ rows have four such zeros, charging four different block columns to each. This proves the mean bound.

**Complementary coordinate pairs.** Fix two names $i,j$ and a line in their coordinate plane with both coordinates nonzero. Let $X$ be the rows whose projections are nonzero on that line and $Y$ the columns whose projections are nonzero on its orthogonal line. Retain the type only if both sets are nonempty. All exactly-two-term zeros belong to their unique type. Each endpoint belongs to at most six types because its projection on each name pair determines the line. A row *separates* $Y$ if its projection evaluates nontrivially on the column line, so its base prediction is nonzero on every column of $Y$. At least one row separates it by support minimality of any of these columns.

A separating row misses at most **63** columns of $Y$. It uses at least one of the two names and has at most three others. A miss must use at least one shared extra. With exactly one such extra $f$, the coefficients on $i,j,f$ satisfy the base line constraint and the row's zero equation. They lie on a line, with at most one further name, giving at most 19 misses per $f$. With two shared extras the column is in the kernel of a nontrivial functional on a three-space (the base line and two extra axes). Numerical dimension two gives at most two misses per pair. Thus the total is at most $3\cdot19+2\binom32=63$. For a row whose base prediction vanishes, hits require one of at most four extra names. Columns of $Y$ using a given $f$ project to a plane on $i,j,f$, with at most one further name. There are at most 63 per $f$. Such a row has at most **252** hits.

Write $z=|Y|$, $D=|S|=987$, and $c(v)=|S\cap(S+v)|$, with addition by XOR. Along a single-bit change in the query, its number of hits on $Y$ changes by at most $D-c(2^k)$, since the two equal-sized neighborhoods each lose that many elements. The maximum over the fourteen coordinates is **521**. If $z>836$, the high range $[z-63,z]$ and the low range $[0,252]$ are separated by more than 521. The query cube is connected and contains a separating row, so every row would be in the high range. The mean is only $zD/N<z-63$. This gives $|X|,|Y|\le836$, by transposition.

**Large types use disjoint names.** Call a type large if $|X|,|Y|\ge255$. Any two rows separating its $Y$ have at least $255-2\cdot63=129$ common neighbors. Translate one of these queries to zero. Their labels form a clique in the graph on $\{v:c(v)\ge129\}$ where distinct $a,b$ are adjacent if $c(a+b)\ge129$. The integer verifier computes all **1,203** vertices and constructs a proper **106-coloring**. It checks every pair within every color directly against its original codegree. Thus at most 106 rows separate $Y$, and at most 106 columns separate $X$.

Two large types on the same pair with different ratios cannot coexist, since the at least 255 rows of either would separate the other's columns. If two large types share just $i$, every row using $i$ outside their at most $2\cdot106$ separating rows must use both other names in fixed ratios to $i$. These rows project onto a single line on three coordinates and have at most one extra. There are at most 19. The total $231$ contradicts the 255 rows in either type. Thus the large types are a matching on the dictionary names.

**Change of coordinates.** For each of the $m$ large types choose orthonormal axes along its two perpendicular lines. Apply this same rotation to the row and column factors. All numerical dots are preserved, and disjointness allows all rotations at once. Each axis pair saves one name at each of its at least 255 aligned row endpoints. A row whose two coordinates were zero stays zero there, and only a separating row can gain a name. Consequently each side's total number of names after rotation is at most $4N-149m$. The argument now uses the mean load, allowing individual endpoints to grow past four.

Let $p'(x,y)$ count positive products after rotation. On a large $X\times Y$ the rotated coordinate pair contributes zero positive products, eliminating the original one. On $X$ against any column, or any row against $Y$, the one remaining product equals the original two-term sum and the positive count can only decrease. Elsewhere the count can increase only when both endpoints separate, on at most $106^2$ pairs per rotation. There it increases by at most one, since two positive terms have a positive sum and two nonpositive terms have a nonpositive sum. Let $e(x,y)$ count these exceptional rectangles with multiplicity, so $\sum e\le106^2m$.

For a type outside the matching, its smaller side has at most 254 members and its larger at most 836. Its product size is at most $254\cdot836/(254+836)$ times its sum of side sizes, by monotonicity of $ab/(a+b)$. Summing the side sizes costs at most $12N$. On false pairs, $p'$ is bounded by the sum of the nonlarge two-term cancellations, twice the three-term zeros, three times the four-term zeros, and $e$. After omitting $e$ this gives a mean false-mass budget per row of
$$
 U=12\frac{254\cdot836}{254+836}+2\cdot123+3\frac{13}{4}
 =\frac{5653791}{2180}.
$$
On true pairs $1\le p'\le4+e$, since the preserved dot is positive.

**Strict Walsh contradiction.** Write $P'(d)=N^{-1}\sum_x p'(x,x+d)$ and $H$ for the unnormalized Walsh transform. Tag each rotated coefficient by its name and sign. The incidence-vector dot of the two endpoint tags is $p'$, and their squared norms are the endpoint loads. The Frobenius product bound for the nuclear norm followed by simultaneous XOR averaging gives $\|HP'\|_1/N\le4-149m/N$. In detail, averaging the translated matrices cannot increase the nuclear norm, and the eigenvalues of the averaged XOR matrix are $HP'$. Take the integer witness $z$ named `pos15`, $l=\|z\|_\infty=65536$, $h=Hz$. Its exact values are
$$
 W=\max_d(-h(d))_+=1017246,\qquad
 G=\sum_{d\in S}h(d)-3\sum_{d\in S}(-h(d))_+-4Nl=2695401000.
$$
The nuclear bound gives $\sum hP'\le4Nl-149lm$. The true lower bound and false upper budget give $\sum hP'\ge4Nl+G-W(U+106^2m/N)$, counting each exceptional occurrence once across the two regions. Their difference requires
$$
 0\ge (G-WU)+m(149l-W106^2/N)
 =\frac{62338950207}{1090}+m\frac{18569719465}{2048}>0 .
$$
This contradiction proves width 15. The same integer inequality stays strict even with a mean of 149 three-term zeros and four four-term zeros per row, so the earlier width-15 cap of 135 already suffices. Fixing all new high bits to zero embeds its component in every larger width. [Exact codegrees, proper coloring and rational contradiction](pairs.py) · [Integer Walsh witness](signed_witness.npz)

### Positive memberships at widths nine through fourteen

Before any rotation let $p(d)$ be the translation-average positive-product count. Sign tags give $\|Hp\|_1/N\le4$, $1\le p|_S\le4$ and $0\le p|_{S^c}\le3$. At width nine an integer dual with $\|z\|_\infty=3$, $h=Hz$, has $\min_S h=4$, $\min_{S^c}h=-60$ and $\sum_S h=3324$. Thus the false mass per row is at least $(3324-4\cdot3\cdot256)/60=21/5$. The verifier gives a primal attaining this optimum with $p=1$ on $S$ and just six nonzero false displacements. Rounding the component total gives at least **1,076** positive-product memberships on false pairs and hence **359** distinct canceling pairs. [Exact matching witnesses](width9.py)

For widths 10–15 subtract $3\sum_S(-h)_+$ for adverse true values. Distribute each unit of false mass to the most negative $h$ on $S^c$, up to capacity three per displacement, until its loss covers $\sum_S h-3\sum_S(-h)_+-4N\|z\|_\infty$. This gives the following necessary integer membership totals per component. The width-15 column gives the unrotated lower bound under the feasibility assumption.

| Width | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---:|---:|---:|---:|---:|---:|---:|
| False positive-product memberships | 1,076 | 13,359 | 87,333 | 459,855 | 2,196,812 | 9,940,469 | 43,439,238 |

At width 15 the unrotated mean is at least $134753373/50825$. Subtracting the three- and four-term allowances forces at least $487019517/203300$ exactly-two-term zeros per row on average. At widths 13 and 14 the same calculation forces means above **284.58** and **955.68**. The group-size argument above gives respective side caps 440 and 637, taking the smaller of $D+63$ and $315+\max_i(D-c(2^i))$. If every type has smaller side at most $a$ and both sides at most $b$, the two-term mean is at most $12ab/(a+b)$. Substitution forces one complementary-pair rectangle of size at least **$26\times26$** at width 13 and **$92\times92$** at width 14.

These rectangles have a stronger size restriction. Repeat the rotation argument with the following parameters. The coloring threshold is $b-126$ in codegree for a large-type cutoff $b$, and $a$ denotes the small-type cutoff.

| Width | $b$ | Graph vertices / colors $q$ | Required smaller side in some type | $a$ | Two-term zeros per row from types of smaller side $a+1$ through $b-1$ |
|---|---:|---:|---:|---:|---:|
| 13 | 191 | 385 / 48 | **26–190** | 16 | $>99.21$ |
| 14 | 255 | 284 / 38 | **92–254** | 64 | $>257.57$ |

In each case $19+2q<b$, so all types of smaller side at least $b$ can be rotated simultaneously. For the corresponding integer witness the gain $(b-q)l-Wq^2/N$ is positive. On false pairs, before charging the exceptional rectangles, the surviving count is bounded by the original positive count with large-type two-term cancellations removed. This baseline is at most three per entry. If the intermediate types in the required interval supplied no two-term zeros, the bound $12ac_0/(a+c_0)$ with $a=25$ or $91$ and side cap $c_0=440$ or $637$, plus the three- and four-term allowances, would fall below the sorted-weight membership requirement above. The exceptional loss is covered by the positive gain per rotation, giving a contradiction. For the last column, bound each remaining adverse membership by $W$ and subtract the small-type allowance at the displayed $a$. The resulting lower means are $7648278719/77084748$ and $743702807951/2887376940$. At widths 14 and 15 the cutoff 255 is the smallest possible for the pairwise-codegree coloring criterion $19+2q<b$. The 128 words supported on even bit positions form a subspace contained in $S$. Translating by any member preserves the subspace, giving codegree at least 128. For $b\le254$ these words form a clique, forcing $19+2q\ge275$. [Membership witnesses](memberships.py) · [Group and dimension calculations](pairs.py)

**Auxiliary joint-pattern certificate.** Under the width-15 feasibility assumption let $P$ count three-term zeros with two positive terms and $D$ count those with the like-signed terms equal, as means per row. Then **$P+D>159$**. In particular more than **36** entries per row on average have terms $(t,t,-2t)$ with $t>0$. More than **85.7%** of the endpoints overall and **72.2%** on each individual side carry four names. At width 14 the combined fraction exceeds **18.9%**.

For each magnitude $v$, let $b_v$ be the positive minus negative count and set $K=\sum_v b_v(b_v+1)/2$. It gives one term per positive product plus the sign product for each equal-absolute-value pair. The singleton factors match the two endpoint signs. The pair factors match the endpoint absolute ratios in opposite order, with the product of the two local signs as coefficient. Thus an endpoint with $s$ names has squared norm $s+\binom{s}{2}$. With side fractions $f_L,f_R$ of four-name endpoints, the normalized nuclear norm is at most $\sqrt{(6+4f_L)(6+4f_R)}\le6+2(f_L+f_R)$.

The support-block argument above bounds full four-name matches by five per row and four-term zeros by $13/4$ on average. A four-positive equal-magnitude match gives at most one column per row, by its fixed factor ray. Three equal positive terms on an exactly-three-shared pair give at most $4\cdot19$ columns per row, using the projected-line cap for each choice of triple. [Projected-line lemma](../xsetseed_astra_w14_stridecarry/REPORT.md)

Here is the exact separation problem. For each support size $0\le s\le4$, enumerate signs and all ordered partitions of the terms into absolute magnitudes. If the signed counts in increasing magnitude are $b_1,\ldots,b_j$, set $c_i=\sum_{a\ge i}b_a$. The numerical dot is $\sum_i c_i(v_i-v_{i-1})$, $v_0=0$. Strictly positive gaps permit a positive dot exactly when a $c_i>0$. They permit zero exactly when all $c_i=0$ or both signs occur. This handles arbitrary real coefficients and the empty sum.

Each pattern records $K$ and six charges. In order these are a three-term zero, its $P+D$ contribution, any four-term match, a four-term zero, a three-term true entry with $K=6$, and a four-term true entry with $K=10$. On a three-term zero the second charge equals $K-1$ by the two possible signs and the equal-summand test. Let $b=(m,p,5,13/4,76,1)$ bound the six mean charges. For an integer Walsh multiplier $\|z\|_\infty\le l=65536$ put $h=Hz$ with $H$ the unnormalized Walsh transform. Since $h(x\oplus y)/(Nl)$ has operator norm at most one, any nonnegative integer prices $u$ give the lower numerator
$$
\sum_d\min_{\text{patterns for }1_S(d)}(h(d)K+u\cdot\mathrm{charges})-u\cdot b
$$
over denominator $Nl$. This follows by summing the pointwise inequality, averaging over rows, then spending at most $u\cdot b$. In particular no sign assumption on an individual coefficient enters the certificate.

| Width | $m,p$ | Four times numerator | Four times denominator |
|---|---:|---:|---:|
| 15 | 123, 159 | **42,953,800,825** | 4,294,967,296 |
| 15 | 123, 246 | 40,497,129,829 | 4,294,967,296 |
| 14 | 124, 248 | 14,510,116,604 | 2,147,483,648 |

$42{,}953{,}800{,}825>10(4{,}294{,}967{,}296)$, hence $|P\cap D|\ge P+D-m$. The other two bounds against the Frobenius factor estimate give the endpoint fractions. In particular either width-15 fraction is at least $(9.42897^2/10-6)/4$. [Integer witness checker](signed.py) · [Witness arrays](signed_witness.npz)

**Theorem 3.** The following particular relaxation has an **exact integer decision**. Fix all true scalar proxy entries at one. On false differences allow a mixture of zero and a doubled-positive leak of proxy value three. Permit at most $m$ leaks per row and column in expectation and test the norm of the translation average against ten. The first feasible integer $m$ is **101 at width 15** and **18 at width 14**. At widths 9–13 the indicator itself already passes this scalar norm bound.

Indeed the averaged XOR kernel is a function $x$ with $x|_S=1$, $0\le x|_{S^c}\le3$, $\sum_{S^c}x\le3m$. Conversely $x/3$ on the false differences is in the convex hull of size-at-most-$m$ subset indicators. A vertex of this capped cube cannot have two fractional coordinates, by shifting mass between them, or a single fractional coordinate, by the integral budget. Choosing one such global subset of displacements per draw gives at most $m$ leaks on **both** sides in every draw. The averaged norm is $\|Hx\|_1/N$ by Walsh diagonalization. For any bounded multiplier as above it is at least
$$\bigg(\sum_S h-3\,\mathrm{TopSum}_m((-h)_+|_{S^c})\bigg)/(Nl).$$
The table gives that dual numerator at the preceding integer and an explicit feasible primal numerator at the threshold, in common units. The width-13 indicator has norm $9.3955078125$, and smaller widths are restrictions. For this last monotonicity one may use the Walsh $\ell_1$ norm, which decreases under restriction to a subgroup by the triangle inequality.

| Width | Budget | Lower, budget minus one | Upper, displayed budget | Unit |
|---|---:|---:|---:|---:|
| 14 | 18 | 5,376,761,691 | 5,352,492,174 | 536,870,912 |
| 15 | 101 | 10,753,695,134 | 10,735,753,608 | 1,073,741,824 |

This supplies a concrete obstruction to closing width 15 using only the scalar norm and mean leak caps. The feasible proxy at 101 also clears the necessary $P+D>159$ inequality if every leak has the indicated doubled-positive type. Realizing these local patterns by a single shared dictionary is an additional constraint. [Exact primal and dual checks](signed.py)

## 3. Uniform additive noise and quadratic measurements

**Theorem 4.** Suppose a real named dot $D$ approximates the Boolean carry matrix entrywise to any $\epsilon<1/2$. Signs, magnitudes and cancellation patterns are unrestricted. If local load is $s$ and overlap is at most $j$, then for each fixed $1<c<c_*$
$$
\log_2 s\ \ge\ \Omega_c\!\left(\frac r{j2^{j/c}}\right)
-O_c\!\left(1+\frac{\log(2r)}j\right),\qquad j\ge2 .
$$
The inequality also holds for any dot whose strict threshold at $1/2$ gives the carry. At error exactly $1/2$ the constant dot $1/2$ uses one name and works at every width.

For a fixed $i$-coordinate dot on at most $L$ rows and columns thresholded at $1/2$, there are at most $(m+1)^i$ distinct column traces on $m$ sampled rows. The parameters form $\mathbb R^i$ cut by $m$ affine hyperplanes. Adding a hyperplane gives at most the old number of cells plus the number cut on that hyperplane, hence at most $\sum_{a=0}^i\binom ma$. Ties count as false and can be made strict on the finite sample by moving the parameter slightly toward zero. The empty partial dot has empty positive set.

On a rectangle with $b$ rows and $d$ columns, normalize its nuclear and Frobenius norms by $\sqrt{bd}$. At each disagreement fraction $\delta$ sample $\lceil4\ln(2L)/\delta\rceil$ uniform rows. A union bound over column pairs gives a sample on which equal traces imply disagreement at most $\delta$. Replacing each column by a trace representative gives normalized Frobenius error at most $\sqrt\delta$ and rank at most $\min(L,(a/\delta)^i)$, $a=10\ln(2L)$. Telescope these approximants on dyadic scales from one to at most $1/L$, starting at zero. Each increment's normalized nuclear norm is at most
$$4\sqrt{\delta\min(L,(a/\delta)^j)}\ \le\ 4\sqrt a\,L^{(j-1)/(2j)}$$
for $i\le j$, by splitting at $\delta=aL^{-1/j}$. The increment rank is at most twice the finer rank bound, and its Frobenius norm is at most $(1+\sqrt2)\sqrt\delta$. The final residual costs at most one by rank at most $L$. Consequently the normalized nuclear norm is at most $200(1+\ln(2L))^{3/2}L^{(j-1)/(2j)}$.

For variable names use Boolean inversion on the common name set at each pair. A subset $T$ contributes on the rectangle of endpoints containing $T$, with coefficient equal to the alternating sum of the threshold indicators of all partial dots on $U\subseteq T$. There are $2^{|T|}$ summands. If $|T|=i$, the sum of $\sqrt{b_Td_T}$ over $T$ is at most $L\binom si$ by Cauchy–Schwarz and endpoint membership counts. Thus the normalized nuclear bound on $L\times L$ grows by at most $(j+1)(2s)^j$.

The two-linear-measurement gadget of Wave 15C supplies, for each such $c$, a carry restriction of width $O_c(2^{j/c})$ on $P$ labels with normalized nuclear norm exceeding $2P^{(j-1)/(2j)}$. Its construction tensors a finite set of Walsh frequency classes of tilted sum greater than one, then hashes a single common-coefficient type into $P$ frequencies. The exponential type gain absorbs the constant hash loss. Concatenating $\lfloor r/O_c(2^{j/c})\rfloor$ copies multiplies these norms, with total label count $L$ satisfying $\log(2L)=O_c(r+1)$. Comparing the preceding upper bound gives the displayed inequality. Constant small $j$ can use the rank-two class in a sufficiently large fixed even alternating dimension, as in the same gadget theorem. Thresholding at $1/2$ recovers the carry identically when $\epsilon<1/2$. [Wave 15C, Theorem 1, gadget and compression proof](../xsetseed_astra_w15_carrypolytope/REPORT.md)

**Theorem 5.** Let $B$ be a uniform alternating binary form on $t$ variables. Let $A_i$ be independent uniform Boolean polynomials without constant term, each linear or quadratic of degree *at most* $e_i$. Test that no nonzero $v\in\ker B$ has $(A_i(v))_i\in T$, where $0\in T$. For the following degree lists the table gives the complete common-zero calculation ($T=\{0\}$). All other zero-containing masks in these lists were also checked. The only quadratic-containing case reaching $c_*$ ignores the quadratic and tests two linear measurements. These conclusions concern the tilted single-type construction of the original benchmark.

| Degree list | Even and odd $t$ root enclosures for $x=2^{1/c}$ (endpoints in units of $10^{-7}$) | Mask/parity cases |
|---|---:|---:|
| $2$ | (14969368,14969369) / (15352662,15352663) | 4 |
| $1,2$ | (15062080,15062081) / same | 16 |
| $2,2$ | (15141320,15141321) / (15183067,15183068) | 16 |
| $1,1,2$ | (15868711,15868712) / same | 256 |
| $1,1$ control | (14746611,14746612) / same | 16 |

For fixed $v$, each polynomial evaluation is linear in its coefficients. Testing forbidden equalities of the letter $(Bv,A_1(v),\ldots)$ on the two XOR inputs therefore costs $O(2^{2t})$ carry bits for fixed measurement count. One three-bit block per letter and forbidden offset uses two hit indicators in consecutive positions and a zero separator. A common hit violates carry. The quadratic is independent of $B$.

Put $D_0=\sum e_i$. On an $s$-dimensional radical, acceptance vanishes for $s>D_0$. Otherwise the absence of a common nonzero zero would give $\prod_i(1+A_i)=1_{\{0\}}$ on that space. The left multilinear polynomial has degree at most $D_0$, while the right is uniquely $\prod_{a=1}^s(1+x_a)$, of degree $s$. For $s\le D_0$ write $a_s(F)$ for the normalized Walsh coefficient of the allowed polynomial assignments on $s$ variables, at measurement frequency $F$.

A linear-measurement frequency is a vector. A quadratic frequency is a symmetric matrix with diagonal indexing linear terms and off-diagonal indexing square-free quadratic terms. Evaluation at $v$ corresponds to $vv^\top$. These span all symmetric matrices, so a basis change acts by congruence. Write $D$ for the sum of the vector spans and matrix column spaces, $d=\dim D$. Character averaging on the kernel of restriction kills the coefficient unless $D\subseteq\ker B$. Indeed, in a basis extending the radical, restriction forgets coefficients having an index outside it. When the radical contains $D$, its measurement contribution at dimension $s$ is $a_s(F)$ with zero padding in that basis.

Set $P_s=\prod_{i=1}^s(1-2^{-i})$, $E_k=\prod_{i=1}^k(1-4^{-i})$, $O=\prod_{i\ge0}(1-2^{-1}4^{-i})$. Requiring $D$ radical costs $2^{-b}$, $b=d(2t-d-1)/2$, and leaves a uniform alternating quotient of dimension $u=t-d$. A quotient bivector of rank $2k$ gives a further coefficient $(-1)^k2^{-uk+k^2}L_{u,k}(H)$ where $H(z)=a_{d+z}(F)$. At $k=0$, $L$ is the mean of $H$ of the nullity. At positive rank,
$$L_{u,k}(H)=L_{u-2,k-1}(H)-2^{1-k}L_{u-1,k-1}(H(\cdot+1)).$$
Expose the first row in a basis beginning with a paired frequency plane. A zero row adds one kernel dimension. A nonzero row splits a hyperbolic plane. Averaging its free extension annihilates the remaining character unless that row kills the other $2k-2$ frequency directions. Summing the signs on the eligible nonzero rows gives $-1$ since the initial pair's second direction is independent of them. The two unnormalized factors are $2^{1-u}$ and $-2^{1-u}$, giving the recurrence after normalization. Choosing the radical and a nonsingular quotient gives limiting nullity mass $O2^{-\binom s2}/P_s$ on the appropriate parity. The rank population of quotient bivectors is $\binom{u}{2k}_{\!2}2^{\binom{2k}2}\prod_{i=1}^k(1-2^{1-2i})$, by choosing the support and a nonsingular alternating form there.

For each $d$-space there are $2^b$ bivector lifts per quotient frequency. Multiplying by the Gaussian coefficient $\binom{t}{d}_{\!2}$ and the squared $D$-constraint gives limiting factor $2^{\binom{d+1}2}/|\mathrm{GL}(d,2)|$. The quotient rank factor tends to $2^{-k}/E_k$. At $t=j/(2c)+O(1)$, taking the power $2j/(j+1)$ instead of two adds $x^{d+k}$ to each nonzero limiting class, by the displayed leading powers of $2^{-t}$. For fixed $d$ the normalized recurrence is bounded by $\prod_{i\ge0}(1+2^{-i})<5$. Expanding the finite populations gives a geometric majorant $C(x'/2)^k$ on $1\le x<x'<2$. Thus summation commutes with the limit, including zero-amplitude classes.

The computation avoids orbit classification. For absolute radical dimensions $a,b'\ge d$, sum $a_a(F)a_{b'}(F)$ over all padded frequencies on the first $d$ variables, then subtract the full-span sums at $i<d$, each times $\binom{d}{i}_{\!2}$. Every smaller joint span occurs in exactly one subspace, and basis invariance gives the same sum for every subspace of a given dimension. This yields the full-span Gram entries. Expanding the commuting shift factors in the recurrence, the coefficient of shift $i$ is
$$
\frac{(-1)^i 2^{-\binom i2}}{P_i}\prod_{\nu=0}^{i-1}(1-2^\nu 2^{-k}).
$$
This is the signed $i$th elementary symmetric sum of $1,1/2,\ldots,2^{1-k}$. Apply each shift to the parity-correct limiting nullity law, divide out $O$, and square using those Gram entries. Each monomial $2^{-bk}$ then sums with weight $(x/2)^k/E_k$ to $\prod_{i\ge0}(1-x2^{-1-b}4^{-i})^{-1}$, by the Euler series or its first-factor recurrence. This gives the entire tilted function. Its coefficients in $x$ are nonnegative before the final polynomial expansion. The tabulated root brackets straddle one strictly. Each remaining mask is strictly below one at $x=1.4746612$, above the linear winner's root, except mask 17 on $(1,1,2)$ and the linear control itself. Mask 17 forbids labels $000,100$ with the quadratic as the high bit, exactly the linear winner. A parity with identically zero acceptance has zero gain.

Walsh and Gram operations use integers or rationals. Products use 34 factors, with the omitted denominator product for argument $y$ between $1-4y/(3\cdot4^{34})$ and one. A direct full-domain Walsh transform and an independent restriction/polarization implementation agree at **70,144** finite coefficients. [Nonlinear spectrum certificates](quadratic.py)

## 4. Nonsymmetric Minkowski sums and lifts

For a convex four-polytope $P$, $\delta(P)$ is the largest minimum degree over nonempty restrictions of its vertex–facet incidence graph. For $P=\sum_i P_i$, call the exposed faces *transverse at facets* when, for every facet normal $u$, $\sum_i\dim P_i(u)=3$. Here $P_i(u)$ is the maximizing face of $P_i$. Since their sum is the facet, this means their direction spaces add directly. It suffices to check actual facet normals. Independently generic linear placements have this property because the sum for each of the finitely many face-direction tuples has dimension $\min(4,\sum\dim)$ away from the vanishing of appropriate minors.

**Theorem 6.** For sums transverse at facets the following bounds hold independently of the number and sizes of the summands.

| Summands | Bound on $\delta(P)$ |
|---|---:|
| Segments and polygons | **10** |
| Segments, polygons and arbitrary three-polytopes | **40** |
| Simple four-polytopes, also allowing segments and polygons | **66** |

Every vertex of $P$ is a unique sum of vertex labels $v=(v_i)_i$. A normal exposing it strictly must expose each $v_i$ strictly. For every such tuple consider the minimum-norm vector $u_v$ subject to $\langle u,v_i-p\rangle\ge1$ for every competing vertex $p\in P_i$. A strict exposing normal scales to feasibility. The unique minimizer is a conic combination of at most **four** active difference vectors. Indeed if it lay outside the cone of the active normals, separation would provide a feasible descent direction for a small step. Eliminate linearly dependent generators from a conic combination until at most four remain. If an index $i$ is absent from these four, dropping all its constraints preserves the minimizer since every remaining feasible $u'$ has $\langle u_v,u'-u_v\rangle\ge0$ by that combination. Predict label $i$ from all other labels by maximizing this reduced minimizer on $P_i$, breaking ties in a fixed order. Each vertex suffers at most four incorrect predictions. In a fiber fixing the other labels at most one selected vertex has a correct prediction.

Consider a restriction with $V$ vertices, $F$ facets, $E$ incidences and minimum degree $d>8$. Three exposed segments give a parallelepiped with eight vertices and cannot be selected. The remaining possibilities are a polygon plus a segment, or a single three-face. The former is a prism with two bases, each in one fiber of its polygon index. Mark an incidence if the prediction at that index was incorrect. A single three-face uses its own index and one fiber. There are at most two unmarked incidences per facet. A fixed base polygon and fixed other labels specify a single translated ridge, in at most two ambient facets. This uses the fact that the prism is the direct sum of its faces, so the whole base is an actual ridge even when some vertices are unselected.

For polygon summands, each marked incidence at a vertex with index $i$ uses the translate of its entire polygon. Thus there are at most two per mistaken index, and $E\le8V+2F$. Since $E\ge dV,dF$, this gives $d\le10$.

For a three-polytope summand, fix a fiber and its $b$ selected vertices with a mistaken prediction there. Keep base groups containing at least six of these. On the three-polytope the ordinary vertex–face radial graph is planar and bipartite, by drawing face centers and joining their boundary vertices. If $f$ distinct kept polygons have $e$ incidences with these vertices, $e\le2(b+f)$ and $f\le e/6$, giving $e\le3b$. Each polygon occurs at most twice, hence at most $6b$ marked incidences in kept groups. A translated whole three-polytope contributes at most another $b$, as its translate in this fiber is unique. Polygon and segment summands obey the same upper bound. An unkept base group contains at most five mistaken and one correctly predicted vertex. Two groups per facet suffice, with the correctly predicted vertices of kept groups also covered by this allowance. Summing $b$ over indices and fibers costs at most $4V$, so $E\le28V+12F$ and $d\le40$.

At a simple four-polytope vertex there are precisely six two-faces and four three-faces through it, from its Boolean vertex figure face lattice (the figure is a tetrahedron). Each polygon can occur as a translated base at most twice for fixed remaining labels, and each three-face at most once. Thus at most 16 incidences per mistaken index and $E\le64V+2F$. This proves 66.

The exact examples below have trivial **combinatorial** automorphism groups. Color each node by its side of the vertex–facet graph, then refine by its old color and the multiset of neighbor colors. Every face-lattice automorphism preserves every such color. Refinement yields 77, 117 and 131 singleton color classes, respectively, fixing all vertices and facets and hence every face. Full dimension then also forces every affine symmetry to be the identity. The face lattices exclude a product decomposition. A segment times a three-polytope would have a facet with half the vertices, and a product of two polygons would be simple. Each example has smaller facets and a vertex in more than four facets.

| Exact Minkowski sum | Vertices | Facets | Degeneracy | Integer slacks |
|---|---:|---:|---:|---:|
| Pentagon, quadrilateral and triangle | 44 | 33 | 4 | 1,980 |
| Pentagon, quadrilateral and quadrilateral pyramid | 62 | 55 | 5 | 5,500 |
| Pentagon, quadrilateral and four-simplex | 66 | 65 | 5 | 6,500 |

All pair differences of summand vertices are available. A facet's exposed differences span its three-space, so normals from triples of independent differences exhaust all candidates. The checker evaluates their slacks on all vertex sums, requires affine dimension three on the zeros, recovers vertices by rank four of the active normals, checks transversality, and peels the resulting graph exactly. [Integer hull and core checks](geometry.py)

**Theorem 7.** Let $S$ consist of every lattice point in a convex three-dimensional lattice polytope $Q$ and lift by any strictly convex function $f$ on $Q$, with a full-dimensional lifted hull. Every lower facet has at most eight sites. The full degeneracy is at most $\max(8,f_0(Q))$. This permits nonseparable lifts and arbitrarily uneven lattice domains.

Two distinct lower contacts in the same class modulo twice the lattice would have a lattice midpoint in $Q$. There strict convexity places the lift below the chord on the supporting plane, a contradiction. There are eight parity classes. Every upper contact projects to an extreme point of $Q$. Expressing a nonextreme site as a convex combination of other sites puts its strictly convex height below the combination of their heights, itself at most the supporting affine height. After peeling lower and upper facets within the claimed bound, each vertical facet projects to a facet of $Q$. A vertical supporting plane over an edge or vertex of $Q$ has lifted contact dimension at most two. Sites in relative interiors of faces, edges, or the interior of $Q$ have at most two vertical neighbors. On the remaining vertices the vertical incidence graph is a subgraph of the planar bipartite radial graph of $Q$, of degeneracy at most three. This proves the full bound. The verifier exhausts supporting planes through four sites for two lattice tetrahedra with a positive-definite quadratic containing all three mixed terms. The lifted hulls have $(10,11)$ and $(20,24)$ vertices/facets and degeneracy four. A generic point–plane incidence configuration needs the one-sided support condition to survive a lift.

A further bounded family allows arbitrary interleavings of stacking on a tetrahedral facet and truncating a simple vertex. Starting at $P_0$, the bound is $\max(4,\delta(P_0))$. A stack introduces one degree-four vertex and four tetrahedral facets. Duality gives the corresponding birth degrees for a simple truncation. A surviving pair of old nodes keeps its incidence. In any restriction remove the newest surviving nodes first. Their degrees to contemporaries and older nodes are bounded by their birth degrees of four. Only the initial graph remains. This includes non-simple, non-simplicial outputs.

**Rank correction.** A four-polytope slack has ordinary rank at most five from homogeneous coordinates. Subtracting slack from a sufficiently small positive constant gives strict incidence signs with the same dimension. Nonnegative rank can grow without bound. In a nonnegative factorization of inner dimension $s$, the support of each factor row determines its zero set, giving at most $2^s$ distinct zero sets. Distinct vertices have distinct sets of incident facets, whose intersections recover the vertex. Convex four-polytopes have arbitrarily many vertices, for example the hulls of moment-curve samples, each exposed by the square of the parameter difference. The ordinary rank and strict sign-rank statements suffice for the earlier spectral restrictions.


## Reproduction and open decisions

Run from this report's directory in the campaign checkout with Python 3 and NumPy. The default commands verify the stored integer witnesses, with rational or certified interval arithmetic for all stated decisions.

```sh
export OPENBLAS_NUM_THREADS=1
python -B pairs.py
python -B memberships.py
python -B signed.py
python -B stride.py
python -B quadratic.py
python -B geometry.py
```

Optional witness search uses SciPy with `python -B signed.py --build`. It writes a fresh local witness archive. Each published decision above has an independent integer verification path using the delivered archive.

Unrestricted signed widths **9–14** remain open. For alternating stride, the explicit charts settle the existential decision for the stated low multiplier residues. The **maximum over fixed charts** at the original cut is still bracketed across 56.5. The benchmark for every multiplier and observation matrix, nonlinear predicates outside the specified degree lists, and the hereditary ceiling for general convex four-polytopes also remain open.
