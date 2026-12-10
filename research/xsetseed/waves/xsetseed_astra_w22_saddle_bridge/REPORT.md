# Wave 22C · Folded product recovery and correlated paired records

| Physical domain | Multiplier quantifier | Certified result |
|---|---|---:|
| Original folded coordinate cube, one stride and base | Independent upper bands of both multipliers | **$36T+36T$** at $H^{0.55212611+o(1)}$. Equal-band total approaches **$72.0577508253T$** |
| Original paired coordinate child, one stride and base | Every odd $K_2$, arbitrary upper $K_1$ | $32.729T$ at $H^{0.55497023+o(1)}$. Joint width approaches $96.7299628873T$ |
| Original paired coordinate refinement, chart chosen for $K_1$ | Every odd $K_1$, arbitrary upper $K_2$ | $43T$ at $H^{0.55324435+o(1)}$. Upper band approaches **$43.1554136703T$** |
| Same paired carry trace, pin the XOR of each pair | Every odd $K_1,K_2$ on the chart chosen for $K_1$ | **$H^{0.54854662+o(1)}$** on each affine child. One fixed stride and affine child admit **$54.0949419654T+64T$** independent width |
| Whole word, dense invertible halves, four invertible quadrants, every cyclic half-word window full | Every odd $K_1,K_2$, every $G$ | **$O^*(2^{55.62286299T})$** at $g=11.5T$, with **zero** deficit on both crossed projections. Optimizing gives $55.57108289T$ |

The $45T$ and $100T$ targets remain open on the original **coordinate-pinned** paired child. The $118.09494T$ result uses a different partition of exactly the same unrefined trace. A positional child intersects each XOR-pinned child in one seed.

Write $N=2^n, T=n/64, A_h(u)=u\mathbin{\rm xor}(u\gg h)$. The branches start at $u,u+G$, pass through $v=A_a(u),y=K_1v,w=A_b(y),x=K_2w$, and obey the binary observation $M_Lx_L\oplus M_Hx_H=\tau$. The shifts round $30T,27T$ to nearest. All saddle claims hold for every full-rank $M$, including singular halves. Each algorithm lists all solutions for each target. Only work averages over uniform $\tau$. Use $H=2^d, D=\lim d/T=32(1-1/(2\cdot2^{113/128}-1))$, and $A=111D/200=11.1526927908\ldots$. Endpoint values are approached with fixed linear slack. A complete odd word counts as $64T$ in the campaign's width convention and has $n-1$ independent bits.

## 1. The averaged carry transfer

Let $v^5=v^3+1, 1<v<2, \alpha=\log_2 v$. A carry endpoint cell with $t>0$ actual inputs has hull dimension $j(t)=2\lfloor\log_2 t\rfloor-\nu_2(t)$. The quantity needed when summing the uniformly enumerated labels is the **mean sum of weights** $v^{\dim}$. Taking the mean of their logarithms would price a different computation.

For the one-or-two-bit policy let $E_b$ be the expected row sum with $b$ iid bits still available. In the matching phase, probability $1/2$, the single child has weight $v$. In the other phase two bits give children with weights $1,v^2$. After either step the unread bits are fresh. Thus
$$
 E_0=1,\quad E_1=(v+2)/2,\quad 2E_b=vE_{b-1}+(1+v^2)E_{b-2}.
$$
The positive root is $\lambda=(v+\sqrt{9v^2+8})/4=1.4753306637\ldots$. The **sharp saving for this policy** is $2\alpha-\log_2\lambda=0.0514994485\ldots$. Lookahead already beats this at 12 bits.

For the optimal recursive endpoint split, a single array indexed by **cell size** suffices. Its graph is equivalent to $(i,t-1-i)$, $0\le i<t$. Splitting at $s$ low bits with $t=2^s q+r$ gives low classes of lengths $r,2^s-r$, with high classes of lengths $q+1,q$. Hence $h(0)=0, h(1)=1$ and
$$
 h(t)=\min\left(v^{j(t)},\ \min_{1\le s<\lceil\log_2t\rceil}
       [h(r)h(q+1)+h(2^s-r)h(q)]\right).
$$
Leading constant bits do not change this minimum. For either incoming carry the exact mean row sum is $C_b=(2\sum_{t=1}^{2^b}h(t)-h(2^b))/2^b$. The algorithm uses $O(b2^b)$ operations and $O(2^b)$ storage.

| Block bits | Certified saving per digit bit, rounded down |
|---:|---:|
| 12 | 0.06945115 |
| 14 | 0.07029322 |
| 16 | 0.07092250 |
| 18 | 0.07141272 |
| 20 | 0.07180465 |
| 24 | **0.07239265** |

The sharp unrestricted-split limit has the exact computable characterization
$$
 \gamma_* =2\alpha-\log_2\inf_{b\ge1} C_b^{1/b}
          =2\alpha-\log_2\sup_{b\ge1}(C_b/2)^{1/b}.
$$
Indeed $C_iC_j/2\le C_{i+j}\le C_iC_j$. The upper bound splits at the seam. For a direct hull, forcing the seam splits it into at most two product hulls, each contained in the original affine hull. For an already split node, only one child crosses the seam. Induction there, then minimization within the two aligned subwords, gives the same factor two for the entire tree. These inequalities hold entrywise before averaging. Independence of the two digits and equality of the two mean row sums give the stated scalar inequalities. They bracket the limit to $1/b$ in log units. At 24 bits **$0.07239265<\gamma_*<0.11405933$**. The displayed infimum and supremum characterize the endpoint-optimized limit to arbitrary precision. The two-state renewal and the optimal-limit formulas refer to different policies. The certificate performs both downward and upward dyadic rounding and encloses all logs by rational series.

## 2. Balanced original folded cube

Put $C=(D-20)/2$ and $c=CT+O(1)$. The original raw mask is $U=[0,c)\cup[n-a-b,b+c)$, base zero, $G=N-1-U$, with endpoints adjusted to contain $d$ sites. Here $v_L=u$ and $v_R+v_L=C_v$ is constant. Take both multipliers $1\bmod 2^p$, $e=n-p$. Put $P=p+z, h=n-P, j=n-p-b$. At the cuts below $p>b+c, b+z\le P, P<p+b$. Project out the final columns at and above $P$ on both sides. The remaining target rank is at least $n-2h$.

* The first record holds the varying raw sites below $z$ and their $b$-translate inside $U$, $f=2c+z-7T+O(1)$ bits. It knows both first products through $P$ up to the direct, shared inner-raw flips below $p$. It knows both final addends $(K_2-1)w\bmod2^P$. On $[n-b,P)$ the underlying $w=y$ is known. Given the incoming carries it contributes the actual XOR corrections there.
* The second record holds the top $j$ left $y$ bits and the $f_0=2c+j-7T+O(1)$ raw bits needed for the low $j$ pre-final bits. The right top digit follows from $\bar y_R=y_L-1-K_1C_v$ and one seam. These data give both underlying words and addends on **all** of $[p,n-b)$, including both outgoing carries. Join the early raw bits and both carries to the first record. Spare list space can trace $t$ more low bits of the middle $y$-strip, with one seam.

The untraced $y$-strip is $[P+t,p+b)$. Its two shifted columns at position $i$ affect the same two physical prefix bits as the direct shared raw column at $i-b$. Absorb every such raw column into the two shifted columns. At these cuts the overlap has length $o=b+c-(P+t-b)+O(1)$. On a hit recover the absorbed raw bits in increasing order. The recorded left bit is $y_{L,i}\oplus u_{i-b}$. Here $y_{L,i}$ reads only raw bits through $i-p<i-b$ in the multiplier correction, and the direct raw bit at $i$ is zero. This gives exactly one decoded raw seed. Check the right digit, all guessed carries, the complete physical records and target. This decoding removes a genuine multiplicity in the affine lift count, independently of $M$.

There are $2^{f+j+t}$ compatible pairs of record assignments before the syndrome. The free directions have dimension at most $d-f-o+2(h-j-t)$. Subtracting the projected target rank gives the time exponent
$$
 \max\{f,\ f_0+j+t,\ d+4h-j-t-o-n\}+O(\log n).
$$
In $T$-units take $e=36, z=18$. Both list charges are $11.09494197T+O(1)$ or less. At the equal-band endpoint $2e=A+61-2C$ take $z=A+7-2C$, $t=0$, with slack in the lift inequality. This gives the balanced $72.0577508253T$ cutoff. The asymmetric all-$K_2$ translation is included as an independent control. Wave 18C already reached $9.7370284461T$ upper $K_1$ there. The new folded gain is the **balanced** rectangle. [Prior asymmetric result](../xsetseed_astra_w18_coupled_elim/REPORT.md)

## 3. Paired refinements and the long-run alternative

Write $i=n-2a, j=n-a, s=j+d, m=n-s, q=s-b$. The paired raw trace has free bands $[i,i+d)$ and $[j,j+d)$, with complement mask $B$. Fixing the top first-shift digit $t_0$ with $-1-2t_0=K_1^{-1}\bmod2^m$ gives $y_R=y_L+2^s$. For a length-$L$ run, its low top digit is $\theta=2^{L-1}-1$, with the additional wrap value $2^L-1$ at $L=m$. For $W=(y_{L,[q,q+L)}\mathbin{\rm xor}\theta)$,
$$
 x_R-x_L=K_2[2^s+2^q(2^L-1-2W)]\pmod N .
$$

**Original positional child, every $K_2$.** The pure first-shift word is $t_0 2^s+2^iR, 0\le R<2^d$. For $K_1=1\bmod2^p$, use the actual valuation $p$, and set $k=(q+L-i-p)_+$. The low $k$ raw bits fix $W$, the low $r=i+k$ final bits, and enumerate a uniform $k$-bit difference digit at $i+p+1$. Put $v_a=n-q$, $\beta=\log_2 v_1, 2v_1(2-v_1)^2=1, \beta_0=(1-\beta)/2$. The carry-strip stopping bound with active width $U$ and excess $X$ uses the larger of $\alpha(U+X)$ and $\beta_0 U+\beta X$ in its interior. Excising the uniform digit in a cell of dimension $J$ gives $U=v_a-k, X=-r-k+J$. Both stopping boundaries hold with slack at the reported cuts. Average the first potential across the 24-bit blocks. The same cells satisfy $v_1^J\le(v_1/v)^{2k}v^J$, giving the two charges
$$
 k+\alpha(v_a-i-k)-\gamma k,qquad k+\beta_0(v_a-k)-\beta i-\gamma k
$$
with $\gamma=0.07239$. These increase with $k$, whose maximum is $(n-b-i-p)_+$. They give the $96.72996T$ positional joint width. Even the upper bound on $\gamma_*$ in §1 caps this first-tilt substitution at **$32.85432012T$** upper $K_1$. Larger positional gains require another constraint. [Carry-strip stopping proof](../xsetseed_astra_w19_coupled_scale/REPORT.md) · [Uniform physical difference digit](../xsetseed_astra_w21_anchor_general/REPORT.md)

**XOR-pinned refinement.** Fix the XOR on each lower/upper raw pair. The first-shift word becomes $t_0 2^s+2^i F+2^jR$ for a fixed $d$-bit pin $F$. Inverting $A_a$ varies **both** members of each pair together. The stride $B-2(\mathrm{base}\mathbin{\&}B)$ is identical for all pins. The low $j$ first-product bits are fixed. Now $k=(q+L-j)_+\le a-b=3T+O(1)$. The low $k$ raw bits fix the changing top $k$ bits of $W$, and the absolute prefix length is $r=j-b+k=7T+k+O(1)$. Odd $K_1$ makes these $k$ middle bits traverse every value. XOR by $\theta$ and odd $K_2$ preserve uniformity of the resulting difference digit at $j+1$. The same two charges with $i$ replaced by $j-b$ give **$11.02301238T$**. This proof uses no multiplier-band promise. Fixing $K_1\bmod 2^m$ fixes stride and base for all $n-m$ upper bits and every $K_2$. All $2^d$ XOR pins partition the original $2^{2d}$-vertex parent, yielding $H^{1.54854662+o(1)}$ for reporting the **entire parent** by this refinement.

**Original positional child, every $K_1$.** Choose an aligned block $Z\le x<Z+H$ and first-shift words $2^i x+t_0 2^s$. This changes only valid base and pin choices on the original paired trace. Set $I=2^{s-i}, Q=I2^l$, with $l\simeq9T$. A run longer than $l$ is exactly
$$
 K_1 x+K_1 t_0 I\bmod Q\in[Q-I,Q).
$$
Two Euclidean floor sums count this rectangle on **any** integer interval of $x$ in polynomial time. If its count on $[0,I)$ is at most $64I/2^l$, repeatedly halve to the lower-density child until its length is $H$. Subdivide nonempty intervals there to list the long-run seeds in $O^*(1+H/2^l)$.

For completeness, a larger count forces a short vector $(r,t)$ in the determinant-$Q$ lattice $y=K_1x\bmod Q$, with $0<r<2^l/8$ and $|t|<2^l/8$. If its Euclidean shortest length is $s_1\ge2^l/8$, parallel lattice lines give at most $(1+\sqrt2 I/s_1)(1+\sqrt2 I s_1/Q)\le64I/2^l$ points in the translated square. Here $s_1\le 2\sqrt Q\le2I$ by the planar lattice bound. In the short-vector case, if $|t|>2r$, the necessary condition on $tx\bmod Q$ has allowed length $rI$ while $tx$ sweeps $|t|I<Q/8$. An empty interval of length at least $I/4$ contains an aligned sixteenth of $[0,I)$. Test the sixteen counts and choose a chart there. If $|t|\le2r$, on the initial chart the bad $y$ digit satisfies $r y=tx+\mathrm{constant}\bmod Q$ in an interval of length $rI$. There are $O(1)$ wraps, each giving a $y$-interval of length at most $2H+1$. Since $2^{q-i}/H=2^{a-b}$, only $O(1)$ middle-digit buckets occur. Enumerate the occupied buckets by exact range counts. The algorithm needs no lattice basis.

On each occupied digit the final translation is prescribed. For $K_2=1+2^pV, E=n-p$, the gap between $q+L$ and $q+p$ is a signed unit carry with polynomially many affine pieces. Concatenate the middle and upper digits, guess the seam, and keep the gap's shared directions. The direct leaf costs at most $(m+E-q)/3$ exponent bits. On $L\le l$ use the three-residue quotient. At $E=43T,l=9T$ its normalized cuts are $z=5, v=4-(q/T-27), u=1.05$. The short, sparse-digit and direct-count charges are respectively $11.11741295T, 8.60337203T, 11.09494197T$. For the endpoint, let $l/T\downarrow D-A$. In $T$-units $F=4-(q-27)$, $g=[11A-5(l+64-2q)+7F]/9, E=64-q+g$, giving $43.1554136703\ldots$. All clipped short-run breakpoints are checked with rational enclosures. At $E=45T$ the short-run prefix and balanced-list inequalities require $z\le4.06518906T$, leaving a lift charge of at least $14.81187106T>A T$. This obstruction is specific to the three-key short-run bound. The tuned block may depend on more than the low $m$ bits of $K_1$. [Three-residue reporter and cut proof](../xsetseed_astra_w20_dense_coupled/REPORT.md)

## 4. A dense family with zero crossed-projection deficit

Take even $n=2w$, $g\simeq11.5T$, $p=n-g$. Normalize $M=[I\mid R]$. A common invertible row operation makes both stored halves dense. Construct $R=\operatorname{diag}(L,I)R_0\operatorname{diag}(I,S)$ where $R_0=\left(\begin{smallmatrix}I&B\\C&I\end{smallmatrix}\right)$. For even $w$, on two equal blocks put
$$
 B=\begin{pmatrix}I&0\\P&I\end{pmatrix},\quad C=\begin{pmatrix}I&Q\\0&I\end{pmatrix},
 \quad (I+CB)^{-1}=\begin{pmatrix}0&P^{-1}\\Q^{-1}&I\end{pmatrix}.
$$
Here $P,Q$ are arbitrary invertibles. Use dense unit lower triangular $L,S$, with $S$ block diagonal across the last $g$ coordinates and identity there. For odd $w$ add a disjoint three-coordinate cell with column encodings $B=(3,6,4), C=(1,3,6)$. Its Schur complement is invertible by direct elimination. The four normalized quadrants can simultaneously have $\Theta(n^2)$ occupied entries. Each is invertible. For a half window, the complementary minor has a zero block from the lower triangular upper-left quadrant, or from the lower triangular bottom-right quadrant for a wrap. The diagonal blocks after reordering are leading or trailing minors of the triangular off-diagonal quadrants. This proves every cyclic window full. Both $R$ and $R^{-1}$ have the **identity** in the top $g$-square minor. Crossing any row subset of these $g$ sites gives full row rank in both orientations. In particular crossing all of them gives two projection ranks $n$, their generic maxima.

Use one record per branch's low $p$ output bits. Decompose the target fiber into their common cosets and two private subspaces. When the right prefix is fixed, the high changes in the two words agree by the displayed minor of $R$. The other private space has the same property by $R^{-1}$. Hence the high XOR mask $Z$ is **constant on the whole private product**. Equal high bits cancel from the signed anchor difference. A mismatched bit contributes $2^j(2x_{L,j}-1)$. Alternate its ownership among the set bits of $Z$, and on each other record freeze the corresponding private binary forms. This makes every signed term unary within the resulting product, costing at most $2^{\lceil |Z|/2\rceil}$ copies per original record. All subproducts are disjoint.

Uniform target and uniform coset together make $Z$ uniform because the equal-size private products partition the full ambient product, where the high-word XOR is uniform. Thus each list costs $2^{n-g}[(1+\sqrt2)/2]^g\operatorname{poly}(n)$. All high differences have been restored in the key. The opposite-record anchor with $I_1=K_1^{-1}, J=K_2^{-1}$ uses the local correction $I_1[A_b^{-1}(Jx\bmod2^p)-(Jx\bmod2^p)]$ alongside $I_1J$ times the signed retained words. The lattice bin and its neighbors cover the unit error of width $n-a$ and both inverse-shift errors of widths $g,\min(g,n-2b)$. Full anchors are permutations, every restored pair has one target, and the disjoint subproducts test each pair once. The mean proposal exponent is therefore at most $n-a+g+\min(g,n-2b)$. At $g>10T$ this is $44T+g+O(1)$. Balancing against the two lists gives $g/T=20/(2-\log_2((1+\sqrt2)/2))=11.5710828899\ldots$. At $g=11.5T$ the gain is at least $0.87713701T$. The untagged law would require at least $3.50854804T$ of deficiency at that gain. Both conventional crossed-projection deficits here are **zero**. [General anchor, lattice-bin guarantee and untagged law](../xsetseed_astra_w21_anchor_general/REPORT.md)

## Reproduction

Run in this directory with Bash, Python 3.10+, NumPy and a C++20 compiler. All prior-wave imports are read-only. The transfer certificate builds its executable in a temporary directory here.

~~~sh
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
python -B certify22.py | diff - rates.txt
python -B audit22.py | diff - audit.txt
python -B controls.py | diff - controls.txt
for suite in balanced folded runs spectrum affine dense; do
    python -B check.py "$suite" | diff - "$suite.csv"
done
~~~

**All 210 sorted lists matched across 54,018,528 oracle points**, including 27 empty lists and 202 seed occurrences.

| Suite | Lists | Oracle points |
|---|---:|---:|
| Balanced folded | 28 | 2,099,104 |
| Asymmetric folded control | 42 | 3,148,656 |
| Positional paired long runs | 56 | 4,198,208 |
| Positional paired spectrum | 28 | 2,099,104 |
| XOR-pinned paired | 28 | 2,099,104 |
| Dense matrix | 18 | 35,131,392 |
| Two-answer controls | 10 | 5,242,960 |

The independent NumPy forward scan covers every width $12,\ldots,24$ and every native $2^{20}$-vertex saddle cube. The dense oracle scans every reduced-width seed and native left-output sections of $2^{19}$ seeds. Equal square quadrants refer to even $n$. The odd-width controls exercise the reporter on an extended fiber. Comparisons sort the complete lists, preserving duplicate emissions. The controls force two distinct answers on every saddle reporter, including at 64 bits. The structural audit checks 4,088 exact endpoint identities, 18 exact renewal identities, 12,096 signed modular rectangle counts, 640 physical chart comparisons, 670 cyclic windows and 262 crossed-minor ranks. The XOR-pin partition also covers all 16,128 tested parent vertices exactly once. Another 720 point checks follow the actual physical paths through 14–24-bit hulls.
