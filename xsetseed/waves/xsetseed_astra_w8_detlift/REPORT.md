# Wave 8B · Deterministic word lifts and localized charts

The uniform-target exponent for arbitrary growing odd multipliers remains **113/128** in this investigation. The following bounds hold for the specified representations.

* One deterministic word admits an additive rectangle cover of mean load about $2^{h/2}$. Requiring **both** words to split into unary modular summands costs exactly $2^{h-1}$ on independent tags and $2^{h-O(\sqrt{k})}$ on hard physical tiles even at $h=k$. Ordinary modular factorization of one word has width only $\max(2,h)$. These are different cost models.
* A legal, zero-overlap tile contains $d$-bit set disjointness in the **actual** interval predicate, with $d=\lfloor\min(k,b)/3\rfloor$. This gives exact field-rank and polynomial-degree obstructions on a single tile. A second growing multiplier embeds inner product modulo three, giving real sign rank at least $\tfrac12(2/\sqrt3)^d$ for a linear-size $d$ at both proposed large cuts.
* For every inverse second multiplier $I\equiv3\pmod4$, an all-translate XOR chart of projected size $2^k$ has a bit envelope containing all the top chart's copied windows. A separate four-point count applies to **adaptive nonlinear** row and column parameterizations. For a hard multiplier and full-rank graph, a vanishing fraction of graph points can belong to full rectangular tiles localized in a non-top contiguous $k$-bit interval of $w$, when the interval leaves a linear-size gap above it and $k<n/2-\Omega(n)$.

There is no all-model reporting lower bound here. The exact predicate, implicit joint calculations, and localization in a larger or unrestricted nonlinear family remain relevant to a faster solver.

## Counting convention

Use word order $q=2^n$, $A_s(x)=x\oplus(x\gg s)$, $Y(x)=A_b^{-1}(I x)$, $I=K_2^{-1}\bmod q$, and $D=K_1^{-1}(Y(x_H)-Y(x_L))\bmod q$. The chart covers the affine fiber of the $n$ binary observation equations. All circular distances use word order $q$. Put $W=2(2^{n-a}-1)$. The interval is necessary for a seed. A reporter still has to check the two inverse seeds.

For a uniform target and then a uniform point in its fiber, $x_L,x_H$ are independent uniform words. Each branch inverse is a permutation. The **exact mean** number of graph points with $|D-G|_{\rm circ}\le W$ is therefore $\min(q,2W+1)$, for every full-rank observation and every stride. This is an average. For example, the equality graph on target zero and $G=0$ passes all $q$ points. At $n=64$ the mean is $2^{36}-3$. Its exponential order is $2^{34n/64}$. The existential count from the earlier wave is an upper bound with a clipped collision correction, so a factor $4^k$ is not an exact ratio of counts.

With disjoint private spaces, tile size $N=2^k$ and a cost $O^*(N^\alpha+Z)$ for **reporting** $Z$ interval leaves, the input-side threshold is $\alpha<2-a/(4k)$. It is $1.5$ at $k=a/2$ and $113/64=1.765625$ at $k=n/2+O(1)$. An emptiness oracle needs a cost bound for witness recovery too. With shared dimensions the cost must also account for all shared completions. The lower-bound examples below use graphs with both half projections invertible.

## 1. What can be separated in the two deterministic words?

Write $H=2^h$. In one branch, on the bottom $h$ lifted bits, the exact map is
$$
 T(A,B,P)=A+I(B\oplus P)\pmod H.
$$
Here $A,B$ are on one side and $P$ is on the other. The carry $A$ is unary. The other branch exchanges the two parties.

### Exact character spectrum

Set $f(x)=\exp(2\pi i rIx/H)$. The matrix with entries $f(B\oplus P)$ is XOR convolution, diagonalized by Walsh characters. With Walsh coefficients normalized by $1/H$, bitwise factorization gives the exact formula
$$
 \widehat f(s)=\prod_{j=0}^{h-1}\frac{1+(-1)^{s_j}\exp(2\pi i rI2^j/H)}2 .
$$
The singular values are $H|\widehat f(s)|$. An arbitrary row phase from $A$ preserves them. Including every $A,B$ as a row scales all singular values by $\sqrt H$. For $r\ne0$, write $t=h-\nu_2(r)$. Bits $s_j$ above $t-1$ must vanish, $s_{t-1}=1$ is forced and both choices of every lower bit are nonzero. **Exact complex rank is $2^{t-1}$**. The constant character has rank one. Truncating to actual input lists cannot increase rank. A tile realizing all $B,P$ residues attains it, even with a different unary row phase at each $B$.

The normalized squared singular values form a product distribution with bit weights $\cos^2(\pi rI2^j/H)$ and $\sin^2(\pi rI2^j/H)$. The exact Walsh one-norm is
$$
 L_1=\prod_j (|\cos(\pi rI2^j/H)|+|\sin(\pi rI2^j/H)|).
$$
A fixed relative Frobenius error does permit exponentially smaller rank, uniformly in the frequency. Of two successive cosines $u=\cos(2\theta)$ and $2u^2-1$, at least one has magnitude at least $1/4$. Thus the product of their two corresponding one-norm factors is at most $c=\sqrt2(\sqrt{5/8}+\sqrt{3/8})<2$. Pairing positions gives $L_1^2=O(c^h)$. For the decreasingly sorted coefficient magnitudes, the squared tail after $R$ terms is at most $L_1^2/R$. This is a mean-square approximation to a unit-modulus character. It gives neither an exact decoded word nor a certificate that a group contains zero interval leaves.

### The scalar encoding changes the answer

* **Top-bit value over $\mathbb F_2$** has rank $H/2+1$ on all $A,B$ rows. Every row flips under $P\mapsto P\oplus H/2$, hence the row span is contained in the space having a constant derivative in that direction, of dimension $H/2+1$. At $B=0$, permute columns by $IP$. Additive shifts of the length-$H/2$ run of ones have circulant rank $H-(H/2-1)$. Indeed its generating polynomial, up to a monomial, is $(X+1)^{H/2-1}$ modulo $(X+1)^H$.
* **Integer representative over the reals** has rank $H$ already at $B=0$. The additive shifts of $0,1,\ldots,H-1$ have nonzero mean and nonzero Fourier coefficients at every nontrivial root, by differentiating the geometric sum.
* **The word itself over $R=\mathbb Z/H$** has exact inner-product width $\max(2,h)$ on the complete row domain. As an $R$-module the rows generate the constant feature, $P$, and $g_j(P)=2^{j+1}P_j$ for $0\le j<h-1$. This follows by subtracting the $B=0$ row from single-bit $B$ rows and removing constants, since odd $I$ is a unit. For $h\ge2$, eliminate $g_0$ using $2P=\sum_j g_j$. The remaining cyclic modules form a direct sum. Evaluate at $P=0,1,2^j$ to isolate each coefficient modulo its feature's order. Their number is $h$. For $h=1$ the constant and $P$ suffice and are independent. Modding the **row module** by twice itself gives that many binary generators as a lower bound. If a factorization has width $l$, the row module is the image of a submodule of $R^l$, generated by at most $l$ elements, by induction on coordinates using that every ideal is cyclic. This proves minimality even for unrestricted modular factors.

The modular width is the cost of a *pairwise product-and-sum encoding*. A lattice range query needs unary anchor coordinates after copied digits are XORed with branch masks. Small modular width by itself supplies no such query.

### Exact rectangle load for additive unary lifts

On a rectangle $X\times Y$ allow arbitrary tables $u(P),v(B,A)$ and require $T=u+v\pmod H$ there. Additional information on each side is allowed. A function on a rectangle has such a representation exactly when its mixed differences vanish. For residues $P,P',B,B'$ the mixed difference, up to sign, is
$$
 2I\sum_{j<h-1}2^j (P_j-P'_j)(B_j-B'_j).
$$
If the two pairs both vary at some position below $h-1$, the lowest such position has nonzero odd coefficient and determines the valuation. Consequently the sets of *variable positions* of $P$ on $X$ and of $B$ on $Y$ must be disjoint below the top bit. Conversely this condition suffices. This also allows arbitrary signed unary encodings representing the same additive modular value.

For a cover of the complete $N\times N$ domain use mean load $L=\sum_R(|X_R|+|Y_R|)/(2N)$. For one word with one $h$-bit label per side $N=H$, its minimum is
$$
 L_1^{\rm rect}=\tfrac12(2^{\lfloor(h-1)/2\rfloor}+2^{\lceil(h-1)/2\rceil}).
$$
Assign each of the $h-1$ interacting bit positions to a side that fixes it. For $j$ assigned left, the rectangle has at most $H2^{-j}$ rows and $H2^{-(h-1-j)}$ columns. The sum of reciprocal side sizes is minimized by a balanced assignment. Multiply by its area and sum, using total area at least $H^2$. Partitioning by the fixed values attains equality. The one-word replication exponent is **$1/2$**.

For two words there are $r=2(h-1)$ interacting coordinates from the two distinct paired comparisons $P_H(p):B_H(q)$ and $B_L(p):Q_L(q)$. If the $r$ label bits on each side are jointly surjective linear maps of the $k$ index bits, each rectangle fixes a total of at least $r$ bits across the two sides. Area and the same load inequality give $L\ge 2^{r/2}=2^{h-1}$. Partition by the first word's opposite tag on one side and the second word's opposite tag on the other using $h-1$ bits each. This attains equality, for every odd $I$. Surjectivity is possible whenever $k\ge r$ and $h\le k$.

For $k<r$ the independence premise can be removed at subexponential cost. On each side draw an $r\times k$ independent binary matrix. With positive probability every row subset $S$ on both sides has rank at least $\min(|S|,k)-O(\sqrt k)$, and the $h-1$ opposite-tag rows on each side are independent. Indeed a random $s\times k$ matrix loses at least $u$ ranks below its maximum with probability at most $4\,2^{-u(|s-k|+u)}$, by counting $u$-dimensional nullspaces on the smaller side. The count of such subspaces in dimension $m$ is at most $4\,2^{u(m-u)}$, from counting ordered bases. Union-bound over at most $2^{2k+1}$ row subsets. Full row rank of the prescribed sets on both sides has constant probability by the product of successive independence probabilities. In each rectangle some side fixes at least $h-1$ rows and thus has at most $N2^{-(h-1)+O(\sqrt k)}$ entries. Summing area per membership gives **$L\ge2^{h-1-O(\sqrt k)}$**. This matches the upper exponent for $h=\Theta(k)$, including $h=k$.

These labels occur on physical charts. In coordinates $(p,q,z)$ of lengths $k,k,n-2k$, put $p,q$ respectively in the low $k$ bits of $x_L,x_H$, put $z$ in both middle sections, and set the top words to $B_L(p)\oplus Q_L(q)$ and $B_H(q)\oplus P_H(p)$. Extend each independent opposite-tag row set to an invertible $k\times k$ map. Own-tag rows can be the remaining prescribed rows or any completion. Both full word projections are bijective, so this realizes an affine graph with full-rank observation halves. The low-product carries add only unary offsets in the mixed difference. For independent tags use disjoint coordinate rows on each side.

This proves a barrier for explicit exact **simultaneous unary-sum rectangle covers**, including prefix-recursive and carry-conditioned covers satisfying the same output requirement. Prefix labels themselves are distinct since, for any fixed opposite anchor, $P\mapsto T$ is a permutation. Shared transform circuits, partial interval covers, and symbolic comparisons in which only the *combined* difference separates can avoid charging these rectangle memberships.

### Width certificates

$R_{90}$ is the maximum, over odd $rI$, of the minimum rank retaining 90% of the squared singular mass. The displayed one-norm is also maximized over odd $rI$, rounded to six decimal places. The verifier encloses the trigonometric factors by 160-bit integer intervals, certifies each $R_{90}$, and independently checks Walsh support over the field of order 257.

| $h$ | Character rank, odd $r$ | Binary top-bit rank | Modular word width | One-word load | Two-word load, independent tags | Max Walsh one-norm | $R_{90}$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
|1|1|2|2|1|1|1.000000|1|
|2|2|3|2|1.5|2|1.414214|2|
|3|4|5|3|2|4|1.847759|3|
|4|8|9|4|3|8|2.562915|5|
|5|16|17|5|4|16|3.468440|9|
|6|32|33|6|6|32|4.758114|17|
|7|64|65|7|8|64|6.485239|31|
|8|128|129|8|12|128|8.868637|56|

## 2. A disjointness minor inside a deterministic tile

Use $K_1=-1$, $K_2=I=1+2^{n-1}$, $k\le n/2$, $d=\lfloor\min(k,b)/3\rfloor$, and $j_i=n-3d+3i$ for $0\le i<d$. Both units grow in word representation. For active $d$-bit row and column indices $p,q'$, write $x=p_i,\ y=q'_i$. Set the three bits of $w_L,w_H$ starting at $j_i$, least significant first, to
$$
 w_L:(x,y,0),\qquad w_H:(1\oplus x,x\oplus y,0).
$$
Put $p$ and $q'$ respectively in the bottom $d$ positions of $w_L,w_H$ as private tags. All other bits are zero on this submatrix. In signed integer arithmetic the local high-minus-low triple is **$1-4xy$**. This realizes the AND using a carry from adding one to a two-bit word.

The top triples and their first copies under $A_b^{-1}$ occupy disjoint intervals since $3d\le b$. Their total signed difference is
$$
 C-E,\qquad C=\sum_i(2^{j_i}+2^{j_i-b}),\qquad
 E=4\sum_i p_iq'_i(2^{j_i}+2^{j_i-b}).
$$
All further copies, both low tags and their copies change only positions below $n-a-2$ for the stated shifts at $n\ge12$. XOR interactions there change each integer by at most $2^{n-a-2}-1$ relative to the top-plus-first-copy baseline. Write $\eta$ for the signed difference of these changes. Set $G=-C\bmod 2^n$. Then $D-G=E-\eta$. Disjoint inputs pass. For intersecting inputs $4\,2^{n-3d}\le E<(4/7)(1+2^{-b})2^n$, by summing a geometric progression from the highest active triple. Both $E$ and $2^n-E$ exceed $W+|\eta|$ at these widths. This proves the exact circular predicate equals $[p\mathbin{\&}q'=0]$ on the submatrix.

**Legal chart.** Multiplication by $1+2^{n-1}$ is binary-linear and preserves the low $n-1$ bits. In $w$ coordinates, each active cross column changes only top bits and the $d$ such columns are independent separately on each word. Complete each cross map to an invertible map on $k$ upper bits. Extend the low own-tags to $k$ independent bits and put the same $n-2k$ free coordinates in both middle sections. This is an affine graph with bijective word projections. Applying $K_2$ on both sides preserves those properties and the private low-bit constraints. Its $2^k$ by $2^k$ zero-overlap tile contains the displayed $2^d$ by $2^d$ restriction. The affine offset and $G$ are fixed for that instance.

**Consequences for batching.**

* Complementing the column label turns disjointness into subset containment. Ordering subsets by size gives a triangular matrix with unit diagonal. Every field-rank factorization of the bits, or of arbitrary scalars nonzero precisely on the positives, needs width $2^d$ on this tile. An exact deterministic binary communication protocol needs at least $d$ bits because each leaf is a monochromatic rectangle. The unique multilinear bit polynomial over any field is $\prod_i(1-p_iq'_i)$ and has degree $2d$. A random rank-$R$ field matrix with entrywise bit error at most $\epsilon$ satisfies $R\ge j-\epsilon j^2$ for any principal $j$ by $j$ restriction of the triangular matrix, by expected entry-edit distance. These conclusions apply even when the common features were designed for this particular tile.
* Restrict the rows to subsets of size $\lfloor d/2\rfloor$ and the columns to their complements. The resulting matrix is equality on $Q_0=\binom{d}{\lfloor d/2\rfloor}$ labels. An arbitrary group of $s$ such rows has $\binom{Q_0}{s}$ distinguishable summaries if singleton column groups may be queried. A fixed-length exact one-way summary therefore needs at least $\log_2\binom{Q_0}{s}$ bits. This prices retained information. It permits preprocessing or lookup whose cost is close to the number of input labels.
* This gadget gives no OV-conjecture exponent in the requested regime. Its sign score $1/2-\sum_i p_iq'_i$ has width $d+1$. Over $\mathbb F_2$, the product of $l$ independently sampled factors $1+\sum_i z_i p_iq'_i$ has degree at most $2l$, always accepts disjoint pairs and falsely accepts an intersecting pair with probability $2^{-l}$. For arbitrary two groups of gadget labels, the subset zeta transform of the column frequencies counts witnesses against each row complement in $O(d2^d)$ total preprocessing and $O(1)$ per row. Here $d\le k/3$. Thus high exact rank and exact degree coexist with cheap group tests on this restriction. Existing probabilistic-polynomial Hamming algorithms assume a particular input predicate. Embedding disjointness in the tile gives the reverse direction to the reduction such algorithms would require. [Alman and Williams](https://arxiv.org/abs/1507.05106)

### Modular inner product and exponential sign rank on a physical tile

A second construction realizes the exact Boolean matrix $[\sum_i p_iq'_i=0\bmod 3]$. It uses growing $K_1=3(1+2^b)$, the same binary-linear $K_2$, and
$$
 d=\max\left(0,\min\left(\left\lfloor(2b-n+k)/4\right\rfloor,
                          \left\lfloor(n-k-b)/2\right\rfloor\right)\right).
$$
Thus $d=\Theta(n)$ both at $k=a/2+O(1)$ and at $k=n/2+O(1)$. The cut $k=n-4b/3+O(1)$ gives $d=b/6+O(1)$.

Put the same three-bit carry gadgets at $j_i=n-k+4i$, with one blank bit after each. All lie below $2b$, so each has precisely one downward copy, at $u_i=j_i-b$. For an index $p$ define $t_p=\sum_i p_i2^{2i}$. Add the tag $(3t_p)2^b$ in $w_L$ and $(3t_{q'})2^b$ in $w_H$. The bits of $3t_p$ are disjoint two-bit repetitions, so the tag is binary-linear. In $Y$ its value is $3t_p(1+2^b)$. The low tags occupy $[0,2d)$, copied triples lie in $[n-k-b,b)$, high tags occupy $[b,b+2d)$, and original triples lie in $[n-k,2b)$. The four occupied sets are disjoint by the choice of $d$. In $w$ each private tag lies below $n-k$ and has rank $d$. Extend these independent low tags and cross top columns to a full affine chart as in the first construction.

Write $C_0=\sum_i2^{u_i}$ and $U=\sum_i2^{u_i}p_iq'_i$. Exactly, as signed integers,
$$
 Y_H-Y_L=(1+2^b)\bigl(C_0-4U+3(t_{q'}-t_p)\bigr).
$$
Take $G=3^{-1}C_0\bmod Q$, where $Q=2^n$. Then $D-G=t_{q'}-t_p-4U/3\bmod Q$. All $u_i$ have the same parity, so $U\equiv0\bmod3$ precisely on the desired inputs. If divisible, $4U/3$ is an ordinary nonnegative integer smaller than $4\cdot2^b/3$ and the circular interval passes. Otherwise a signed representative $v$ of $-4U/3\bmod Q$ satisfies $3v=-4U+jQ$ for a nonzero integer $j$, whence $|v|\ge(Q-4U)/3$. Since $U,t_p,t_{q'}<2^b$ and $W=2(2^{n-a}-1)$, the separation exceeds $W$ even after the tag difference, whereas the divisible case fits $W$. For $n\ge12$ with $d\ge1$ these inequalities follow from $b\le n-a-1$, $a\ge6$, $b\le n-6$.

**Real sign rank is at least $\tfrac12(2/\sqrt3)^d$.** For $\omega=e^{2\pi i/3}$ and $m=2^d$ set $F_{pq'}=\omega^{p\cdot q'}+\overline{\omega}^{p\cdot q'}$. This is $2$ on the positive pairs and $-1$ elsewhere. Each summand is a $d$-fold tensor power of a two-by-two matrix with rows $(1,1)$ and $(1,\omega)$ or its conjugate. Each base matrix has operator norm $\sqrt3$, since its Gram diagonal is 2 and its off-diagonal has modulus 1. Hence $\|F\|_{\rm op}\le2(\sqrt3)^d$.

For completeness, if $m$ by $m$ signs have a rank-$r$ strict realization, any same-sign real matrix $F$ with $|F_{ij}|\ge1$ satisfies $r\ge m/\|F\|_{\rm op}$. Write the signs as those of $a_i\cdot b_j$. For $r<m$, perturb the row vectors into general position preserving every strict sign. They admit a linear change of basis after which their normalized images $u_i$ satisfy $\sum_i u_i u_i^\top=(m/r)I_r$. To see existence, minimize $\prod_i(a_i^\top H a_i)$ over positive definite $H$ of determinant one. If eigenvalues are $\lambda_1\ge\cdots\ge\lambda_r$, at least $m-r+j$ vectors have projection of length at least $\delta>0$ onto every $j$-space. Otherwise compactness of the Grassmannian would put $r-j+1$ vectors in an $(r-j)$-space. Thus the product is bounded below by $\delta^{2m}\lambda_1^{m-r}\prod_j\lambda_j$, coercive for $m>r$. The first-order equations of the log product at its minimum, followed by multiplication by $H^{1/2}$ on both sides, give the stated identity. Apply the inverse transposed basis change to the columns and normalize them to $v_j$. Then
$$
 m^2/r=\sum_{ij}(u_i\cdot v_j)^2
 \ \le\ \sum_{ij} F_{ij}(u_i\cdot v_j)
 \ \le\ m\|F\|_{\rm op}.
$$
The last bound is matrix Cauchy–Schwarz using the two Frobenius norms $\sqrt m$. The case $r=m$ is immediate. Applying this inequality proves the claimed sign rank. The same $F$ certifies bounded-error randomized communication $\Omega(d)$: under probability weights proportional to $|F_{ij}|$, every rectangle's signed mass is at most $\|F\|_{\rm op}/m$, whereas a fixed protocol correct with probability $2/3$ must attain signed correlation at least $1/3$. Public randomness can be fixed at its mean success under that distribution.

This rules out a polynomial-width exact real threshold score even when its features depend on the tile. The same predicate has the exact degree-four bit polynomial $1-(\sum_i p_iq'_i)^2$ over $\mathbb F_3$. In raw binary coordinates, taking a subset of $m_0=2^{\lfloor\log_2 d\rfloor}$ active positions gives a degree-$2m_0$ monomial in its unique $\mathbb F_2$ polynomial. Its coefficient is $\sum_{j\equiv0\bmod3}\binom{m_0}{j}\bmod2=1$, since the only odd binomial coefficients are at 0 and $m_0$, and $3$ does not divide $m_0$. The monomial in the product bits becomes $\prod_{i\in S}p_iq'_i$. Arbitrary unary feature preprocessing is outside this raw-degree claim.

Allowing different real sign scores for different group pairs changes the sign-rank statement. For a partition into $g_L$ by $g_H$ groups, extending each group score by zero outside its block and summing proves that some block must have sign rank at least $\tfrac12(2/\sqrt3)^d/(g_Lg_H)$. This may be vacuous for small groups. Neither the real obstruction nor the disjointness restriction forces a superlinear running time for arbitrary batches. The two gadgets use specific targets, and establish no typical-target hardness for this step.

## 3. Locality of linear and nonlinear charts

### A multiplier-specific, all-translate bit envelope

Let $f_i(x)$ be bit $i$ of $Ix\bmod 2^n$, for $I\equiv3\pmod4$. For $i\ge2$, its binary algebraic normal form is $x_i$ plus a polynomial in the lower $i$ variables whose unique degree-$i$ monomial is their product. Its coefficient is the parity of
$$
 \sum_{u=0}^{2^i-1}\left\lfloor Iu/2^i\right\rfloor
       =(I-1)(2^i-1)/2 .
$$
Odd multiplication permutes the residues, proving the identity. The right side is odd. For a direction $v$ with lowest nonzero bit $j<i$, the derivative of that monomial has nonzero homogeneous part of degree $i-1$. The distinct omissions of toggled variables cannot cancel, and lower-degree terms have smaller derivative degree. If $j=i$ the derivative is one. For $j>i$ it is zero.

Output bit $r$ of $Y$ XORs $f_r,f_{r+b},\ldots,f_m$ with $m=r+b\lfloor(n-1-r)/b\rfloor$. Here $m\ge2$ throughout the widths of interest. If $j<m$, the leading degree $m-1$ of the last derivative survives. If $j=m$ its constant one survives. Thus
$$
 \exists x:\ Y(x)_r\ne Y(x\oplus v)_r\quad\Longleftrightarrow\quad j\le m .
$$
The fixed coordinate envelope across all bases is **exactly** the suffix $[j,n)$ and all of its downward $b$-copies, clipped to the word. Any projected shape $S$ containing $2^k$ distinct words has two words differing at some lowest bit $j\le n-k$, since a coset with $n-k+1$ frozen low bits has size only $2^{k-1}$. Taking all XOR translates of this pair forces the top-chart envelope. This covers multiplier-adapted linear spaces and nonlinear fixed shapes used through XOR translation. The ordinary suffix attains the envelope. At $k=a/4+O(1)$ the three windows are disjoint and complete. Combined with the independent-window relaxation, changing the all-base shape alone cannot shrink its volume exponent.

The varying output bits need not occur at the same base. A different mask per anchor or a fiber chosen after inversion is a substantive extension.

### Four-point test for genuinely nonlinear rectangular grids

Write $Q=2^n$, $N=2^k$. Use a random invertible binary linear map $L$ and an independent uniform translation $t$ in the graph $x_H=Lx_L\oplus t$. It is a permissible full-rank observation. A row may be **any** $N$ distinct points whose left words are in one allowed localization fiber. A column has the corresponding right-word condition. Fiber membership is the only requirement on how the indices are parameterized. A grid is injective. Each covered point is the root of at least $(N-1)^2$ ordered rectangles obtained by choosing another row and another column.

First fix left and right symmetric adjacency relations on words (different words in the same allowed fiber). Define $p_d=\Pr_x[x\sim x\oplus d]$, $p_0=0$, and let $S=\sum_{d\ne0}p_d^2$ on each side. For a partition into fibers of size $N$, $\sum_dp_d=N-1$. The mean number of ordered rooted four-point rectangles is at most
$$
 O\bigl(N^4+Q S_L S_H\bigr).
$$
To prove it, distinguish the two affine orbits of ordered quadruples of distinct words. There are $Q(Q-1)(Q-2)(Q-4)$ affinely independent tuples. On each side at most $Q^2(N-1)^2$ tuples have the required two edges. A uniform affine bijection maps each independent tuple uniformly onto its orbit, giving the $O(N^4)$ term. The remaining $Q(Q-1)(Q-2)$ tuples are parallelograms. The number $B$ on one side with both row edges present equals
$$
 B=Q^2 S-2Q\sum_d p_d .
$$
Indeed the two parallel directed edges with difference $d$ have $(Qp_d)^2$ choices, of which $2Qp_d$ coincide or reverse. On the opposite side exchange horizontal and vertical positions. Transitivity now gives exactly $B_LB_H/[Q(Q-1)(Q-2)]$. The same proof works for a union of relations, with their maximum degree replacing $N-1$ in the independent term.

For finite exact answers, put $e=Q(N-1)$ and $T=e(e-4(N-1)+2)$. After fixing one directed edge, precisely $4(N-1)-2$ directed edges touch it. Thus $T-B$ counts the independent tuples with both required edges. The exact mean square count is
$$
 \frac{B_L B_H}{Q(Q-1)(Q-2)}
 +\frac{(T-B_L)(T-B_H)}{Q(Q-1)(Q-2)(Q-4)} .
$$
Divide by $Q(N-1)^2$ to bound the mean fraction of graph points covered by **any** such grids. Overlap between grids is harmless because each root counts its distinct four-point tuples once.

### Non-top contiguous windows of the multiplied word

Fix a length-$k$ interval $[s,s+k)$ in $w=Ix$. A fiber fixes every $w$ bit outside this interval. Write $m=n-s$, $g=m-k$ for the gap above the window. For uniform odd $I$,
$$
 \mathbb E_I S\ \le\ O\bigl(N(3/4)^g\bigr).
$$

1. A possible nonzero $x$-difference is $2^s d$ with $m$-bit XOR mask $d$ and $\nu_2(d)<k$. For fixed $x,d$ the *arithmetic* difference of the two $x$ words divided by $2^s$ has that same valuation. Odd multiplication by $I$ makes it uniform in the corresponding valuation class modulo $2^m$. If the fiber matches, the multiplied difference belongs to the signed interval $[-N+1,N-1]$. Counting residues of the given valuation bounds $\mathbb E_I p_{2^s d}=O(N/2^m)$.
2. For each fixed $I$, use coordinates of the high $m$-bit part of $x$. For the arithmetic perturbation before multiplying, the formula is $d-2(x_{\rm hi}\mathbin{\&}d)$. Vary the $x_{\rm hi}$ bits at set positions of $d$ in $[k-1,m-1)$, holding everything else fixed. The resulting $2^w$ residues are distinct, where $w$ is the number of such positions, and agree on their low $k$ bits. These properties survive multiplying by an odd unit. At most two can be in the required signed interval. Thus $p_{2^s d}\le 2^{1-w}$.
3. Multiply the bounds on the first moment and on the pointwise maximum, and sum over $d$. The sum of $2^{-w}$ over all $m$-bit masks is $2^m(3/4)^g$. This proves the estimate. It allows the carry out of the frozen low $s$ bits for every base.

Consequently for one non-top interval on the left and **any fixed** size-$N$ fiber partition on the right, the mean cover fraction over multiplier, graph and target is
$$
 O\bigl(2^{2k-n}+(3/4)^g\bigr).
$$
The right partition can even be selected as a function of the multiplier, since $S_H\le N-1$ pointwise. All polynomially many choices of window on either side may be available simultaneously and chosen after inspecting the graph, target, row or column. For the union of $J$ candidate relations, $\sum_d(\sum_i p_{i,d})^2\le J\sum_i S_i$, and maximum degrees grow by at most $J$. Polynomial factors preserve the exponential bound. More generally this works when the menu sizes are $2^{o(n)}$ and every designated hard window leaves $g=\Omega(n)$. It includes switching which side has the hard window between grids, by adding the two bounds. Averaging fixes a single growing odd multiplier and invertible graph with exponentially small target-mean cover fraction if $k<n/2-\Omega(n)$. Conditioning on $I\equiv3\bmod4$ costs at most a factor of two. Markov's inequality also gives exponentially small coverage on all but an exponentially small fraction of targets, with weaker constants.

In particular, a $k$-bit interval wholly below position $2b$ produces at most one lower inverse-shift copy. Its gap above is at least $n-2b=\Theta(n)$. Even arbitrarily reparameterized full grids using such a window cannot cover a constant fraction at the old balance or at $k=a/2$. A single word is easy to localize nonlinearly: prescribe the word outside the chosen interval in $w$ and map the whole fiber back by $K_2$. The obstruction comes from satisfying the *row and column* conditions on the affine observation graph.

### Sparse positions and fibers with an interior fixed interval

A related estimate needs only a fixed interval of $g$ bits, even with active coordinates above it. Fix a partition of the **pre-multiplier words** $w$ independently of $K_2$, with fibers of size $N$. Within each fiber assume that the bits in $[l,l+g)$ are fixed, $l\ge1$. Let $R_0$ be the maximum number of words in a single fiber with the same low $l$ bits. Then
$$
 \mathbb E_{K_2} S=O\bigl(R_0+N2^{-g/6}\bigr).
$$
For a fixed multiplier and XOR mask $d$ of $x$, use $J=[l-1,l+g-1)$. Varying $x$ on the set positions of $d$ in $J$ yields distinct arithmetic perturbations modulo $2^{l+g}$ with the same low $l$ bits after inverse multiplication, as in the preceding proof. The frozen gap of the two $w$ words allows only two gap values in their arithmetic difference, zero or all ones, owing to a borrow from below. Thus $p_d\le2^{1-\mathrm{wt}(d_J)}$.

Now $S=Q^{-1}\sum_{w}\sum_{w'\sim w}p_{K_2w\oplus K_2 w'}$. At most $R_0$ terms per word are congruent to it modulo $2^l$. For every other fixed pair $\Delta=K_2(w'-w)$ has uniformly random residue of its given valuation, strictly below $l$. Its $g$ bits on $J$ have point masses at most $2/2^g$ (the boundary case has the bottom bit forced). If the XOR mask on $J$ has weight at most $g/6$, those bits of $\Delta$ equal a sum of at most $g/6$ distinct signed powers of two, plus zero or minus one from the low borrow, modulo $2^g$. The event has probability at most
$$
 4\,2^{-g}\sum_{i\le g/6}\binom gi 2^i
 \ \le\ 4\,2^{-g(1-H_2(1/6)-1/6)} .
$$
Here $H_2$ is binary entropy and $1-H_2(1/6)-1/6>1/6$. The binomial sum bound follows by weighting the binomial expansion with success probability $1/6$. Outside that event the pointwise bound is $O(2^{-g/6})$. Summing proves the estimate. In particular it excludes menus of sparse position sets that freeze a linear-length gap and have linearly many independent variable bits below it. For a coordinate mask with $u$ such bits, $R_0=N2^{-u}$. The fibers need not even be affine.

These tests do not cover exponentially chosen sparse masks without a union bound, or arbitrary multiplier-dependent pre-multiplier partitions with no common gap. A chart permitting substantially more than $N$ word values per unary key requires redoing the size calculation. The $N^4$ term alone reaches $Q N^2$ at $k=n/2$, so the four-point proof does not settle that endpoint.

### The one-tile endpoint with fixed window choices

There is a separate obstruction at **even $n$, $k=n/2$** for partitions fixed within a tile. Then $N^2=Q$ and a full grid must use every point. Its rows and columns each exhaust the respective size-$N$ fibers, so any two graph points in the same left **and** right fiber rule it out.

Let $Z$ count ordered such pairs of distinct points. With $d=N-1$ its mean over affine graphs is $\mu=Qd^2/(Q-1)=\Theta(Q)$. To bound $\mathbb E Z^2$, identical or reversed edges contribute $2\mu$. Edges sharing one vertex contribute $4[Qd(d-1)]^2/[Q(Q-1)(Q-2)]=O(Q)$ by transitivity on ordered triples. Distinct affine-independent quadruples contribute at most $(Qd)^4/[Q(Q-1)(Q-2)(Q-4)]=\mu^2(1+O(1/Q))$. Distinct parallelograms contribute $O(Q S_L S_H)$ by the preceding orbit count. Chebyshev gives
$$
 \Pr[Z=0]\ \le\ O\bigl(Q^{-1}+S_L S_H/Q\bigr).
$$
For one non-top hard window and any fixed opposite partition of size-$N$ fibers, averaging over the multiplier bounds the probability of a full grid by $O(Q^{-1}+(3/4)^g)$. A subexponential menu of choices **per tile** preserves exponential decay for $g=\Omega(n)$. This argument needs fixed partitions within the one tile. The earlier sub-half-width result allows a distinct window for every row and column.

## Finite checks and reproduction

The disjointness columns below exhaust the physical gadget **submatrix** at $k=\lfloor n/2\rfloor$, with $K_1=-1$ and binary-linear $K_2$. The window columns use a separate experiment with $k_0=\max(1,\lfloor(a+2)/4\rfloor)$ and the low $n$ bits of the native second multiplier. Each entry is the exact integer $Q^2 S$, computed by enumerating all same-fiber directed pairs on the full word domain. “Middle” starts at $2b-k_0$ and is the highest contiguous window with at most one lower copy. The top-window check gives $Q^2(2^{k_0}-1)$ exactly in every row.

| $n$ | $d$ | Gadget pairs | Accepted | $k_0$ | Low $Q^2S$ | Middle $Q^2S$ |
|---:|---:|---:|---:|---:|---:|---:|
|12|1|4|3|2|1631264|16764192|
|13|1|4|3|2|4999712|43479456|
|14|2|16|9|2|13215520|268633632|
|15|2|16|9|2|36786080|696323744|
|16|2|16|9|2|108275488|4297873440|
|17|2|16|9|2|394233120|11140912800|
|18|2|16|9|2|1010661920|68714239008|
|19|2|16|9|2|2678984352|178240107168|
|20|2|16|9|2|8378219040|485348121376|
|21|3|64|27|3|70699481504|7507821481760|
|22|3|64|27|3|205862083744|22908054866336|
|23|3|64|27|3|555314475296|120121697823776|
|24|3|64|27|3|1480967152544|366515562129056|

At $n=24$ the exact four-point formula consequently bounds target-and-graph-mean coverage by **0.07541%** for low versus top, **18.603%** for middle versus top, and **0.000349%** for low versus low, rounded upward. These are coverage upper bounds for full $8$ by $8$ grids. The Python audit independently enumerates all 1,344 affine bijections at $n=3$, verifies both four-point orbits, and exhausts the derivative envelopes for all $I\equiv3\bmod4$ and every direction at $n=3,\ldots,8$.

The modular-inner-product audit also searches the legal integer cuts for the largest gadget dimension, breaking ties by smallest $k$. At $n=12,13$ only the trivial $d=0$ gadget fits. At each width 14–24, $d=1$ gives 3 of 4 positives. Larger widths distinguish intersection size zero from a positive multiple of three.

| $n$ | $k$ | $d$ | Checked pairs | Accepted |
|---:|---:|---:|---:|---:|
|64|26|4|256|93|
|96|38|6|4096|1270|
|128|56|9|262144|83188|

Run these commands from this directory. The two programs use the Python and C++ standard libraries.

~~~sh
python -B audit.py
g++ -O3 -Wall -Wextra -pedantic -std=c++20 tangents.cpp -o .tangents
./.tangents 24
~~~

The exact costs here apply to simultaneous additive covers, common dense representations of the embedded submatrix, and the specified localization fibers. A general group-specific exact detector, a joint symbolic lift of the final difference, or a localization scheme outside these fiber conditions might have a different cost. No sub-$113/128$ all-solutions algorithm or matching general lower bound was established.

[Width and group checks](audit.py) · [Word-fiber counts](tangents.cpp) · [Wave 4A completion accounting](../xsetseed_astra_w4_setjoin/REPORT.md) · [Wave 4C alternate-window analysis](../xsetseed_astra_w4_klist/REPORT.md) · [Wave 5C batching model](../xsetseed_astra_w5_sparse/REPORT.md)
