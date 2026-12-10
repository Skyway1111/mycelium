# Wave 21B · Partial inverse anchors and fixed-stride saddle cubes

| Domain | Multiplier and observation quantifiers | Certified uniform-target time |
|---|---|---:|
| Whole word, normalized matrices with four invertible quadrants and every contiguous half-word window of full joint rank | Every odd multiplier pair, every stride | $O^*(2^{54T})$ |
| Whole word, a partial move with two **nonzero** rank-$T$ minors of size $5T\times9T$ | Same quantifiers, full cyclic half-word windows in the construction | $O^*(2^{56T})$ |
| Original paired-chain cube, one fixed stride and base | **Every odd $K_2$**, arbitrary upper **$32.72T$** bits of $K_1$, every full-rank $M$ | **$H^{0.55498211+o(1)}$** |
| Original folded cube, one fixed stride and base | Independent upper **$32.06T+32.06T$** bits, every full-rank $M$ | **$H^{0.55461429+o(1)}$** |

The paired fixed-stride total reaches **$96.72T$**, above the previous $96.7154618246\ldots T$ endpoint, with the entire final multiplier free subject to oddness. The folded fixed-stride total approaches **$64.1471489725\ldots T$**, up from $51.2104436161\ldots T$. These counts use the campaign's width convention. A fully free odd word has $n-1$ independent bits. For **every odd $K_1$ simultaneously**, the established paired guarantee remains $42.6205198592\ldots T$ arbitrary upper $K_2$ bits. The $45T$ target with that quantifier and the fully unrestricted multiplier pair remain open.

All word operations use $N=2^n$, $T=n/64$, $a=\lfloor30T+1/2\rfloor$, $b=\lfloor27T+1/2\rfloor$, and $A_h(u)=u\oplus(u\gg h)$. In each branch $v=A_a(u)$, $y=K_1v$, $w=A_b(y)$, $x=K_2w$. Branch inputs are $u,u+G$. The observation is $M_Lx_L\oplus M_Hx_H=\tau$, with $\operatorname{rank}M=n$. Each reporter lists every solution for each target. Only the time averages over uniform $\tau$. The saddle has $H=2^d$, with $d$ nearest to $n(B-1)/(2B-1)$, $B^{128}=2^{113}$. Here $d/T\to D=20.0949419654\ldots$ and the target exponent per $T$ is $A=111D/200=11.1526927908\ldots$. A bounded number of rounded endpoints costs $O(1)$ bits.

## 1. The two record projections determine the anchor cost

Choose prefix lengths $p_L,p_H$. Assign any retained physical coordinates to two disjoint sets $S_A,S_B$. Put the whole left prefix on $A$ and the whole right prefix on $B$. Each remaining coordinate may go on either record or be omitted. Let $U$ be the **union of bit positions** omitted in either branch. Cover $U$ by a bounded number of intervals of total length $h$. The assignments themselves can have arbitrarily many gaps. Set $g=n-\min(p_L,p_H)$, and let $K=\ker M$. Define

$$
r_S=\operatorname{rank}(\pi_S K)=|S|+\operatorname{rank} M_{\bar S}-n,\qquad
E_{\rm box}=n-a+\sum_{j\ge1,\,jb<n}\min(g,n-jb)+h .
$$

The complete reporter costs $O^*(2^{\max(r_{S_A},r_{S_B},E_{\rm box})})$. Thus the three strict inequalities, with linear slack, give an exact test for improvement **in this rank-and-box certificate**. This works with unequal cuts, interior or split moved digits, arbitrary private linear combinations, and singular observation halves. It also allows different hole sets in the two branches. Using the union charges a common missing interval only once.

**Fiber decomposition.** Project out the directions invisible to both records, of dimension $k_0=\dim(K\cap\ker\pi_{S_A\cup S_B})$. In the resulting fiber of dimension $f=n-k_0$, the two private subspaces have dimensions $f-r_{S_B}$ and $f-r_{S_A}$. They have trivial intersection because the remaining coordinates are precisely the two records. Complete their direct sum to a basis. Within each coset, both private choices vary independently. This emits precisely $2^{r_{S_A}}$ and $2^{r_{S_B}}$ records across all cosets. The invisible directions are lifted only on a hit. The smaller private list can be stored per coset.

**Arithmetic key.** Write $I=K_1^{-1}$, $J=K_2^{-1}$, $P_i=Jx_i\bmod2^{p_i}$, and $C_i=A_b^{-1}(P_i)-P_i$. Let $x_{i,A},x_{i,B}$ retain their assigned coordinates in their original positions. Index the difference of

$$
I[J(x_{L,A}-x_{H,A})+C_L],\qquad
I[J(x_{H,B}-x_{L,B})+C_H].
$$

With the omitted digits restored, the difference is that of the permutations $\mathcal A_i(x_i)=I[Jx_i+C_i]$. In $Jx_i$ coordinates the map permutes the low prefix and preserves the high digit. The unit generator bounds the error in $A_a(u)-u$ on the two branches by $2(2^{n-a}-1)$. For each $j\ge1$ there is a shifted generator $I2^{(n-g-jb)_+}$ of radius $2(2^{\min(g,n-jb)}-1)$. A hole interval $[l,l+k)$ adds the generator $IJ2^l$ of radius $2(2^k-1)$. Lower and upper bits within the same branch need not have opposite owners.

Use scaled LLL rows and adjacent cyclic bins on this constant-dimensional box. Every returned key difference has an error representation with each radius inflated by a dimension-only constant. Restoring omitted coordinates changes only the existing hole coefficients by another bounded factor. Over the ambient product, the two full anchors are independent uniform words. Each restored pair has one target. Dividing by $N$ therefore charges **all affine lifts**, including false proposals, at most $O^*(2^{E_{\rm box}})$ in target mean. Full inversion of the left word and forward evaluation of the physical right word determine each emission. [General reporter](anchors.py) · [Scaled lattice and cofactor proof](../xsetseed_astra_w14_adaptiveflag/REPORT.md)

**Limits of linear re-encoding.** For any proposed private spaces, a retained bit on a coset has the form $c\oplus\phi(u)\oplus\psi(v)$. The mixed finite difference of its signed integer weight, on private directions toggling both forms, is $\pm2^{j+1}$ at position $j$. Flipping just this origin bit changes that derivative by $\pm2^{j+2}$. Requiring separability at *every* ambient origin, as the target and coset vary, forces $\phi=0$ or $\psi=0$ at every retained $j<n-2$. Conversely these are unary terms. At $n-1$ the modular derivative vanishes. At $n-2$ the exact additional condition is that the sum of $\phi\otimes\psi$ over retained branch bits at that position vanish over $\mathbb F_2$. Vanishing mixed derivatives are sufficient by evaluating the function at the two axes and the origin. This characterizes target-independent separability of the retained unshifted term for this interface. The two exceptional top positions cost at most $O(1)$ if omitted. Target-dependent phase covers and other arithmetic keys have wider scope.

## 2. Dense quadrants, random matrices and a stride tag

For even $n=2w$, start with $R=\left(\begin{smallmatrix}I&I\\I&V\end{smallmatrix}\right)$. On coordinate pairs use $V=\left(\begin{smallmatrix}1&1\\1&0\end{smallmatrix}\right)$. Pair selected top coordinates with lower ones, putting the zero diagonal on the selected coordinate. An odd leftover triple can use multiplication by $X$ modulo $X^3+X+1$. Both $V$ and $I+V$ are invertible. On the pairs $(I+V)^{-1}=V$, which is also the bottom-right block of $R^{-1}$ there. All four quadrants of $R$ have full rank. For any cyclic half window its complementary minor has identity diagonal blocks and one zero off-diagonal block, from the identity in the upper-left quadrant. Thus all windows pass, and the terminal one excludes every bottom-prefix equation through half width.

If $g=10T$ selected top coordinates use the zero diagonal, both top $g$-square minors of $R,R^{-1}$ vanish and $r_A=r_B=n-g$. The box costs $34T+10T+10T=54T$. For dense normalized matrices multiply on the left and right by block diagonal invertibles $\operatorname{diag}(L_0,L_1)$ and $\operatorname{diag}(T_0,T_1)$. Choose $L_0,T_0$ unit lower triangular and $L_1,T_1$ unit upper triangular, block diagonal across the selected top cut. The upper-left quadrant stays lower triangular. The upper-right has invertible leading principal minors and the lower-left has invertible trailing principal minors. These facts preserve every **ordinary** half-window complementary minor, and the two selected top zero minors persist. An arbitrary common invertible row change makes both stored observation halves dense.

For partial moving omit both top $h$, and cross the preceding $w'=g-h$ positions. Then

$$
r_A=n-g+\operatorname{rank}(R^{-1})_{[n-g,n-h),[n-g,n)},\qquad
r_B=n-g+\operatorname{rank}R_{[n-g,n-h),[n-g,n)} .
$$

At $(g,h)=(9,4)T$, put $T$ of those $5T$ row coordinates on the **one** diagonal of a pair with partner outside the top $9T$, and the others on the zero diagonal. Both displayed ranks are $T$. All four quadrants and every cyclic half window retain full rank. Both lists and the box cost $56T$. The 64-bit fixture uses a nonzero rank-one $5\times9$ minor in each orientation. [Constructions and rank checks](audit21.py)

**Sharp deficiency for the untagged certificate.** For a requested gain of $\epsilon T$, $0<\epsilon\le2.5$, invertible halves force $g\ge(7.5+\epsilon)T$ from the own prefix ranks. The box then forces $h\le(7.5-3\epsilon)T$ at optimal coverage. For $g\ge10T$ the second shifted width saturates at $10T$ and the same inequality follows. At least $2(n-h)$ coordinates are retained. Some owner therefore has generic projection rank $\min(n,|S|)\ge n-h$ and needs a deficit of at least **$4\epsilon T$** from that rank. Symmetric cuts attaining equality take $g=(7.5+\epsilon)T$, $h=(7.5-3\epsilon)T$ and two null $4\epsilon T$ by $g$ crossed minors. Thus there is no positive gain-independent minimum *fraction*. Each prescribed linear saving has a linear deficiency cost. The smallest possible exponent of this untagged box/list tradeoff is $54T$.

**Exact random test.** Let $a_L,a_H,b_L,b_H$ count the two owners' coordinates. For uniform $R\in\mathrm{GL}(n,2)$ put $X=|S_A|-r_A$, $Y=|S_B|-r_B$. Write $T(k,i)=\prod_{j<i}(2^k-2^j)$. The full joint law follows by upper-triangular inversion of

$$
\mathbb E{X\brack i}_2{Y\brack j}_2=
{a_H\brack i}_2{b_H\brack j}_2
\frac{T(a_L,i)T(b_L,j)}{T(n,i+j)} .
$$

Indeed $X,Y$ are intersections of $R^\top$-images of the left row-coordinate spaces with their respective right row-coordinate spaces. Count test subspaces on the right. Their ordered bases have disjoint images on the left and together form a uniform independent $(i+j)$-frame. At $n=64,g=9,h=4$, the probability both projection ranks are at most 56 lies **strictly above $2^{-63}$ and at most $2^{-62}$**. The small-width audit counts the full joint distribution in $\mathrm{GL}(2,2),\mathrm{GL}(3,2),\mathrm{GL}(4,2)$. Wave 17B's Gaussian-binomial tail and union bound over all coordinate subsets give $2^{-\Omega(n^2)}$ probability of meeting any such fixed linear-gain certificate, even with matrix-selected masks. This is a barrier for the certificate on random halves. [Exact count](certificates.py) · [Wave 17B, §2](../xsetseed_astra_w17_multilimb/REPORT.md)

**A priced stride cover.** For $e\le\min(p_L,p_H)-2b$ each record knows the low $e$ bits of its true $v_i$, which also equal its full anchor modulo $2^e$. Enumerating the two $e$-bit raw digits at $0,a$ and the carry into $a$ builds an exact local feasibility table in $O^*(2^{2e})$. Wave 19C bounds its size by $O(2^{(2-\delta_2)e})$, $\delta_2=-\log_2(15369776/18653515)$. Index right records by tag and lattice bin. Each left query visits at most $2^\rho$ present tags, where $\rho$ is the lesser of $e$ and the rank of the right private variations projected onto the low $2b+e$ right output bits. The time exponent becomes

$$
\max\{2e,\ r_B,\ r_A+\rho,\ E_{\rm box}-\delta_2 e\}+O(\log n).
$$

For fixed nonunit box coefficients, the unit interval supplies $O(2^{n-a-e})$ representatives per low difference residue when $e\le n-a$. Summing over feasible ordered low tag pairs gives the density factor on the **full** restored anchor pair count. No independence of the two physical branches is needed. At $g=h=7.55T$, $e=T$, any normalized $R$ preserving the top $g$-space has full individual record ranks $n-g$ and zero private tag rank. The tagged bound is at most $56.45T$, including tag probes. The untagged box costs $56.65T$ on the same cuts. This example has other matrix structure. A small $\rho$ is an additional requirement for this improvement and the tag does not establish a random-halves speedup. [Carry transfer](../xsetseed_astra_w19_coupled_scale/REPORT.md) · [Tag reporter](anchors.py)

## 3. Every odd final multiplier on the original paired stride

Put $i=n-2a$, $s=n-a+d$, $m=n-s$, $q=s-b$. The original paired trace has free sites $[i,i+d)$ and their $a$-translate before pinning the upper sites. Its raw XOR mask $B_0$ is the complement of those bands. Choose $t_0$ satisfying $2^m-1-2t_0=K_1^{-1}\bmod2^m$. Invert $A_a$ on $t_0\,2^s$, clear its lower free digit to get the base, and choose $G=B_0-2(\mathrm{base}\mathbin{\&}B_0)\bmod N$. The first-shift left word traverses **exactly** $t_0\,2^s+2^i R$, $0\le R<2^d$. Each raw free digit and $R$ differ by a fixed XOR. Both stride and base are fixed when $K_1\bmod2^m$ is fixed. The right middle word is $y_L+2^s$. This is a complete minimally refined carry child. [Physical trace construction](../xsetseed_astra_w18_coupled_elim/REPORT.md)

For a carry run of length $L$, $1\le L\le m$, the toggled digits in $w$ are at $q$ and $s$. The low $L$ bits of $y_L\gg s$ are $2^{L-1}-1$, with the additional all-ones case for $L=m$. Write that digit as $\theta$ and $W=((y_L\gg q)\oplus\theta)\bmod2^L$. The final translation is

$$
D_L=K_2[2^s+2^q(2^L-1-2W)]\pmod N .
$$

Take $K_1=1+2^p V$, with $p$ the actual valuation of $K_1-1$ and $V$ odd, using $p=n$ for $K_1=1$. Here $p\ge b$ and $i+d<\min(q,b)$ asymptotically. Define $k=(q+L-i-p)_+$. On fixing the low $k$ raw digit bits, both $W$ and the **absolute** low $r=i+k$ final bits are known. The varying terms of $y_L$ are $2^iR+2^{i+p}VR$. The first ends before $q,b$. In the second, data above the fixed raw prefix first enter at $i+p+k\ge\max(q+L,b+r)$. These inequalities also show that when $k>0$, the only varying portion of the $L$-bit middle $y$ digit across these labels is its upper $k$ bits. They visit **all $2^k$ values** since $V$ is odd. XOR by $\theta$, the factor $-2$ in $D_L$, and odd $K_2$ imply that the $k$-bit digit of $D_L$ at **$i+p+1$** is uniform over the enumerated labels. This is a bijective count for every fixed choice of the multipliers. At small rounded widths, any single overlapping nominal raw site is included in the labels.

For prescribed $D_L$ the active translation width is $v=n-q$. The absolute low $r$-bit word reduces the excess of word width over target rank to $-r$. With $\alpha=\log_2 v_0$, $v_0^5=v_0^3+1$, and $\beta=\log_2 v_1$, $2v_1(2-v_1)^2=1$ (roots in $(1,2)$), put $\beta_0=(1-\beta)/2$. The two available carry-hull potentials are $2^{\alpha(v-r)}$ and $2^{\beta_0v-\beta r}$. Applying them per label already permits $32.5T$ independent upper $K_1$ bits and **all $K_2$**. At the earlier obstruction $K_1=1+2^{s-i}$ one has $k=0$ for every $L$. There are only $O(n)$ translations across all runs, giving $H^{0.50150908+o(1)}$ for every odd $K_2$, although the difference can vary on the cube. [Translation bound, §1](../xsetseed_astra_w19_coupled_scale/REPORT.md)

**Average the uniformly enumerated digit before charging the remaining hull.** For a block of $B$ bits, additive digit $z$, entering carry $c$ and exit $o$, let $t=z+c$ for $o=1$, and $t=2^B-z-c$ for $o=0$. At $t>0$ the cell has an affine hull of dimension $j(t)=2\lfloor\log_2 t\rfloor-\nu_2(t)$. Define $H_B(z)_{co}$ as a certified upper bound on the sum of $v_0^{\dim}$ over the chosen cover. Start from $v_0^{j(t)}$ and allow any interior split, minimizing separately per endpoint pair against the sum of products for the two seam carries. The empty cell has weight zero. Physical carry traces partition the cell even when their affine supersets overlap.

At $B=12$, rounding weights upward on the $2^{-48}$ grid gives, for **both** entering carries,

$$
2^{-12}\sum_z\sum_o H_{12}(z)_{co}
\ \le\ \frac{105590329495903386929}{1152921504606846976}
\ \le\ v_0^{24}\,2^{-12(69/1000)}.
$$

The code checks the last inequality by raising to the thousandth power against a lower dyadic enclosure of $v_0$. Uniform digits in disjoint blocks are independent over the exhaustive label sum. The average transfer of the concatenation is therefore the product of the averages, with a single bounded factor for an incomplete block.

For a chosen physical cover cell of total dimension $R_c$, remove the $k$-bit digit, concatenate the two remaining intervals, and insert $R_c$ shared affine parameters as inactive coordinates. Adjust the concatenated upper addend by the exit carry minus the entrance carry. The active width is $v-k$, and the excess is $-r-k+R_c$. A lift must pass the true removed-digit translation, all saved carries, the raw cube, the run, the top digit and the full physical stride. These checks give each seed one emission. For the first potential, the exponent per cell is $\alpha(v-r-2k+R_c)$. The averaged transfer above supplies a saving of at least $0.069k$ after summing the labels. For the second potential it suffices to count at most $O(2^k)$ nonempty cells per label and use $R_c\le2k$. The excess remains strictly inside the carry theorem's stopping boundaries at the cuts below. The final exponent is at most

$$
\max\{\,k+\alpha(v-i-k)-0.069k,\quad
             2k+\beta_0(v-k)-\beta i\,\}+O(\log n).
$$

Both terms increase with $k$, so the maximum $k=(n-b-i-p)_+$ covers **all** lengths $L$. In units of $T$, take $p=33-1.72$. This gives $32.72+64$ upper bits with exponent $11.15233324T<11.15269279T$. With the certified $0.069$ saving the joint width approaches $95+(A-\alpha(64-q/T-4))/(1-\alpha-0.069)=96.7205755299\ldots T$ in the limiting units. This proof uses the fixed low first-multiplier residue to certify the digit spectrum. Arbitrary $K_1$ would require another way to control that spectrum or a different use of the observation quotient. [Physical reporter](paired_spectrum.py) · [Integer transfer and digit removal](digit_spectrum.py)

**Which alternative masks can keep this high increment?** Suppose any whole minimally refined child has $y_H=y_L\bmod2^{s'}$ at every vertex. Since $K_1$ is odd, $A_a(B_0)$ vanishes below $s'$. For every terminal site in $[n-a,s')$, its raw XOR bit is zero. Propagating down its $a$-chain shows that the entire chain is raw-free. Each such disjoint path retains at least one site after a minimum vertex cover is pinned. Consequently $s'\le n-a+d$. At equality all $d$ compulsory paths have length two in the canonical regime. Any raw-free site elsewhere would leave another retained vertex. Hence the extremal raw mask is **uniquely the paired mask**, although the pin of each edge may be either member.

The earlier obstruction $K_1=1+2^{s-i}$ extends to **every** choice of these pins and every compatible base giving the unit middle increment. To see this, vary just the lowest $m$ paired paths. Their lower first-shift digit visits all $m$-bit values, each differing from the variable raw code by fixed XORs. A variable upper member can also change position $i+a+j$. In the top digit $T_0=y_L\gg s$, the shifted multiplier copy of the lower digit adds that entire $m$-bit value. The carry from the fixed $v_{<i}2^{s-i}$ is constant here since $m\le d-i$ and the nominal upper variations end by $s-i$. Thus $T_0$ traverses an additive translate of the full digit. In $Y=y_{L,[q,q+m)}$ only the first $h=a-b$ of the upper-member variables can enter, since $q+m=n-b$ and $s-i\ge q+m$. Fix those low path variables to give $T_0\bmod2^h=2^h-1$. Then $Y$ is fixed and the upper $m-h$ bits of $T_0$ traverse their full cycle. The upper digit of the lower-copy change is the difference of consecutive values of $Y_{\rm hi}\oplus (T_0\gg h)$ around that cycle. These differences are odd and sum to zero, so at least two occur. The low part of the change is fixed, and the two values remain distinct modulo the word after multiplication by any odd $K_2$. This excludes a constant final difference on the entire extremal child for all pin orientations. It permits the polynomial run spectrum used above and leaves children with smaller shared prefix open. [Alternative pin and base checks](audit21.py)

## 4. Recovering a final-product digit on the original folded cube

Use the original raw mask $U=[0,c)\cup[n-a-b,b+c)$, $c=(d-20T)/2+O(1)$, base zero and $G=N-1-U$. All sites are below $a$. Write $K_j=1\bmod 2^{p_j}$, $e_j=n-p_j$. Since $v_L+v_H=C_v$ is constant on this cube, $\bar y_H=y_L+D_y$ with $D_y=-1-K_1C_v$. Choose $z$ and $P=p_1+z$. Through $P$ the first products have their direct affine low $p_1$ digits, and the correction digit depends only on input positions below $z$ and any nominal varying sites in $[p_1,P)$. The latter set is empty at our cuts.

Set $r=(P-p_2)_+$. Condition also the varying sites in the bottom $r$ bits of $v$ and their $b$-translate. Because $b+r\le P$, this determines the low $r$ bits of both $w$ words on the exterior. It gives the whole final **addend** through $P$, namely $(K_2-1)w\bmod2^P$. Above $n-b$, $w$ equals $y$. Thus on $[\max(p_2,n-b),P)$ the relevant underlying word and addend are both known on the exterior. If $p_2<n-b$, project away $[p_2,n-b)$ and guess each branch's addition carry out of this interval. Insert the exact XOR correction on the recovered interval into the exterior syndrome. Project away only the remaining high positions $[P,n)$ and the intervening discarded interval. This leaves uniform rank at least $Q=n-2(h+j)$, $h=n-P$, $j=(n-b-p_2)_+$ at the reported cuts.

The exterior has $f=2c+\max(z,r)-7T+O(1)$ bits at these cuts. One occurrence of $c$ comes from the top end of the raw mask overlapping the translated low digit. The residual first-product translation has at most $h$ active bits and word width $d-f+h$. Guess and check its lower carry. For $U'=h-f$, $X=d-f+h-Q$, the direct two-list stopping leaf costs at most

$$
2^{f+\max(0,(U'+X)/3,X)+O(\log n)} .
$$

The exterior records carry their own projected correction. The reporter inverts the exterior and tail codes, checks both actual addition seams and the full output syndrome. At $e_1=e_2=32T$, $z=18T$, the exponent per $T$ is $11.09494197$. At $e_1=e_2=32.06T$, $z=18.05T$, it is $11.14494197$. Along equal bands the boundary has $f=A$, $z=A+7-2c/T$ in normalized units, and $6e=64+2A+4z+54-D$. Reducing $z,e$ together puts the direct leaf strictly below $A$, giving the stated approached joint width. [Folded reporter](recovered_fold.py) · [Integer and rational certificates](certificates.py)

## 5. Reproduction and coverage

From this directory, under Bash with Python 3.10+ and NumPy:

~~~sh
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
python -B certificates.py | diff - rates.txt
python -B audit21.py | diff - audit.txt
for suite in matrix tag spectrum folded
do
    python -B verify.py "$suite" | diff - "$suite.csv"
done
~~~

Every suite runs every width $12,\ldots,24$ and native 64-bit physical sections. The reduced matrix oracles scan the entire seed domain. The native matrix oracles independently invert prescribed left-output sections and recompute both branches. All native saddle oracles scan the entire $2^{20}$-vertex cube. All comparisons use exact **sorted lists**, including duplicates if a reporter emits any. Controls include unequal cuts, an interior hole, invisible lifts, an all-seeds target, singular observation halves, native production multipliers, and the earlier constant-difference obstruction.

| Reporter | Sorted lists matched | Brute-force oracle points |
|---|---:|---:|
| General projections and holes | 21 | 34,152,448 |
| Anchor and stride tag | 14 | 34,074,624 |
| Paired digit spectra | 56 | 4,198,208 |
| Recovered folded digit | 42 | 3,148,656 |
| **Total** | **133** | **75,573,936** |

The structural audit includes 26,448 digit-cover checks, 25,600 physical stride-tag checks, every cyclic half window of the rank-one native fixture, and 139 ordinary half windows on dense normalized matrices. The 12-bit transfer considers every digit and both endpoint carries. All rate cutoffs use integer powers or rational enclosures. The explicit reporters and probabilities establish gains for the stated classes. They leave the unrestricted whole-domain exponent at $113n/128$. [Verification driver](verify.py) · [Matrix](matrix.csv) · [Tags](tag.csv) · [Paired](spectrum.csv) · [Folded](folded.csv) · [Rate output](rates.txt) · [Audit output](audit.txt)
