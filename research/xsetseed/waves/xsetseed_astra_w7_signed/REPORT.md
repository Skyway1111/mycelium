# Signed sparse factors for carry and quotient reporting

**The binary-tree reporter is exact. The unrestricted signed optimum of $s^3P$ is $1/2$ for the physical alternating carry graph at lengths 2–8 and 1 for the four measured quotient graphs. At growing width, the alternating graph forces mean load $\Omega(\log(1/P))$. The unrestricted exponential barrier and the sub-$113/128$ solver remain open.**

Here $P=|\operatorname{supp}W|/(|B||C|)$, $s=\max(s_U,s_V)$ and $L$ is the larger mean row support of the two factors. Feature count is unrestricted. The finite optima allow arbitrary positive weights on true edges, arbitrary real signed factors, and arbitrary false positives. An additional exact-support bound, $B_U B_V\sqrt{s_U s_V}\ge(3/2)^{\lfloor r/3\rfloor}$, depends on the maximum absolute factor entries $B_U,B_V$. Polynomial bit length allows exponential magnitude.

## Reporter and exponent accounting

Build a balanced binary tree on the $m$ short anchors in each cell, keeping repeated keys as separate leaves. Store the sum of their $V_c$ vectors at each node. Each nonzero leaf entry contributes to at most $1+\lceil\log_2 m\rceil$ dictionaries. Sorted dictionary merges take linear time in their input sizes. For a long anchor $b$, query each visited node by looking up the features of $U_b$. The dot product equals $\sum_{c\text{ in node}}W_{bc}$. Entrywise nonnegativity proves that zero prunes precisely an empty subtree. For $j$ compatible leaves all visited nodes are the root or children of the union of $j$ root-to-leaf paths. This gives $O(1+j\log(2m))$ tests.

With at most $H$ incidences per side and $J$ compatible leaf completions, the bound is

$$
 O^*\big(T_{\rm construct}+H(s_U+s_V)+J s_U\big).
$$

Dictionary lookups, tree heights, and integer word lengths cost polynomial factors at the stated sizes. Expand shared chart directions at each positive leaf, use distinct neighboring cells on small tori, and apply exact mixer verification. The number of positive anchor pairs is at most $J$. Uniform targets average over the affine charts of every full-row-rank $M$. The Wave 5C estimates for its enumerable cover give $\log_2H,\log_2\mathbb E J\le55.680742n/64+o(n)$. The stated $0.819259n/64$ support budget follows from the unrounded balance with a strict exponent margin. An enlarged support needs its own joint grid-leaf estimate. [Wave 5C](../xsetseed_astra_w5_sparse/REPORT.md)

**The low-prefix tree has a different crossover.** Write $t=n-2b-k$, $k=a/4+\delta t$, $P\le2^{-dt+o(t)}$, and $s_i\le2^{h_i t+o(t)}$. For worst-stride exact carry support, $d=2-\log_2\lambda$ with $\lambda^4=3\lambda^3+2\lambda+4$. The $2^{n-k}$ side count and $O^*(2^{n+3k-a}P)$ expected leaf bound give two exponents relative to $n-a/4$,

$$
 (\max(h_U,h_V)-\delta)t,\qquad (3\delta-d+h_U)t .
$$

A strict improvement by these estimates requires $3\max(h_U,h_V)+h_U<d$. With symmetric loads this gives **$4h<d$**, or $h<0.06983786$. The $3h<d$ crossover assumes cheap per-output reporting or a subexponential query-side load. One can exchange the two sides. [Wave 4B conditional lattice bound](../xsetseed_astra_w4_ylang/REPORT.md)

## Arbitrary signed coefficients and false positives

Take a growing stride $G=2^a h$, with alternating low bits of $h$ starting at one. For $r\le\min(a,n-a)$ the two $r$-bit raw limbs $u,v$ are independent. The raw keys are $X=u\oplus v$ and $Y=u\oplus(v+h)$ with $r$-bit addition. Odd $K_1$ permutes each prefix alphabet. A mask $d=X\oplus Y$ is feasible exactly when bit zero is one and there are no adjacent zeros. Indeed $d_i=h_i\oplus c_i$. A zero forces the next carry and hence the next mask bit one. At a one, the raw bit chooses the next carry. This construction permits arbitrary growing odd $K_2$ and uses an even member of the allowed stride family.

**Theorem.** If $W=UV^T$ is nonzero on every feasible pair and has output density $P$, then

$$
 \sum_f\sqrt{x_f y_f}\ \ge\ \lfloor\log_2(1/P)\rfloor/32 ,
$$

where $x_f,y_f$ are the fractions of endpoints using feature $f$. The sum is at most the geometric mean of the two mean row supports by Cauchy–Schwarz. The proof even allows signed final entries. In particular $P=2^{-\Theta(r)}$ forces $L=\Omega(r)$.

**Edge coupling.** Construct a distribution $\mu$ on true pairs with uniform marginals and $\mu(A\times B)\le2(xy)^\alpha$, where $x,y$ are endpoint densities and $\alpha=1/(1+1/\sqrt2)>1/2$. On the suffix after the mandatory first bit, generate independent fair bits $z_i$. Put a zero in the mask exactly at a transition $01$. Adjacent zeros are impossible. Take $X$ uniform independently and set $Y=X\oplus d$. For any selected suffix positions $S$, the corresponding Walsh moment of the mask has absolute value at most $\rho^{|S|}$ with $\rho=1/\sqrt2$. In the two-state transition product an unselected bit contributes the all-ones matrix divided by two. A selected bit contributes, up to sign, $\tfrac12\bigl(\begin{smallmatrix}1&-1\\1&1\end{smallmatrix}\bigr)$. These operators have norms 1 and $\rho$. The Euclidean lengths of the initial row $(1/2,1/2)$ and final all-ones column have product 1.

For suffix indicators $f,g$, Fourier expansion and Cauchy–Schwarz give $|\mathbb E f(X)g(Y)|\le\|T_{\sqrt\rho}f\|_2\|T_{\sqrt\rho}g\|_2$, where $T_z$ multiplies coefficient $S$ by $z^{|S|}$. Boolean-cube hypercontractivity bounds each factor by its $1+\rho$ norm. For completeness the two-point inequality is $(a^2+(p-1)b^2)^{1/2}\le((|a+b|^p+|a-b|^p)/2)^{1/p}$ for $1<p\le2$. Twice differentiating $(\mathbb E|a+t b\varepsilon|^p)^{2/p}$ gives second derivative at least $2(p-1)b^2$ by Jensen on the power $(p-2)/p$ of $|a+tb\varepsilon|^p$ and the nonnegative squared first-derivative term. Integrate across isolated zeros using continuity of the first derivative. Symmetry gives zero first derivative at zero for $a\ne0$, with $a=0$ direct. Tensorize by Minkowski, interchanging $L^2$ and $L^p$ as $p\le2$. Thus the suffix bound is $(xy)^\alpha$. Conditioning on the first endpoint bit gives $\tfrac12\sum_i(x_i y_{1-i})^\alpha\le2^{2\alpha-1}(xy)^\alpha$ by Cauchy–Schwarz and $2\alpha>1$.

**Sampled rank.** Draw $m$ independent pairs $(X_i,Y_i)$ from $\mu$. The matrix $H_{ij}=W_{X_i,Y_j}$ has nonzero diagonal. Each off-diagonal entry is nonzero with probability $P$. Removing one entry changes rank by at most one, so $\mathbb E\operatorname{rank}H\ge m-m(m-1)P$, including repeated endpoints. Each surviving factor column contributes rank at most one. For a feature write $z=\sqrt{x_fy_f}$ and $u=\mu(\operatorname{supp}U_f\times\operatorname{supp}V_f)$. Its rectangle can touch the sampled submatrix through the same sampled pair or through two different sampled pairs. By a union bound its expected rank contribution divided by $m$ is at most

$$
 \min(1/m,u)+\min(1/m,mz^2).
$$

**Summing scales.** For $m=1,2,4,\ldots$, the second term sums to at most $4z$ by splitting at $1/z$. The first term sums to at most $u(\log_2(1/u)+3)$. Uniform marginals give $u\le z$, and the rectangle bound gives $u\le2z^\beta$ with $\beta=2\alpha>1$. Since $1-1/\beta=(1-\rho)/2\ge1/8$, we have $u\log_2(1/u)\le[8/(e\ln2)]u^{1/\beta}\le9z$. Zero-density features contribute zero. Each feature thus pays at most $16z$ across all scales. At each of the first $\lfloor\log_2(1/P)\rfloor$ scales the normalized expected rank is at least $1/2$. Summing proves the theorem. The density in this argument is measured after every signed cancellation.

**How much cancellation can be necessary.** Let $I(x,y)$ count intersecting features and $L_U,L_V$ denote the two mean row supports. Every true edge has $I\ge1$. The sharper alternating-stride coupling of Wave 5B satisfies $\mu(A\times B)\le2^{1/4}(xy)^{5/8}$ for the physical graph. Applied just to feature-support rectangles, Hölder gives
\[
 1\le 2^{1/4}\Big(\sum_f\sqrt{x_fy_f}\Big)^{3/4}
                    \Big(\sum_f x_fy_f\Big)^{1/4}.
\]
Thus $(L_UL_V)^{3/2}\mathbb E I\ge1/2$ under independent uniform endpoints, even with signed coefficients. Since $I\le\min(s_U,s_V)$, the erased intersection mass obeys
\[
 \mathbb E[I\,1_{\{W=0\}}]\ge [2(L_UL_V)^{3/2}]^{-1}-\min(s_U,s_V)P .
\]
In particular, symmetric loads attaining $s^4P=o(1)$ must cancel almost all independent intersection mass. If either side has load at most one, every intersection produces a nonzero dot, $\mathbb E I=P$, and $(L_UL_V)^{3/2}P\ge1/2$. This gives an all-width obstruction in that asymmetric subclass without a coefficient bound. [Wave 5B coupling certificate](../xsetseed_astra_w5_biclique/REPORT.md)

## Exact support, Walsh rank and factor magnitude

The raw multiplicity $D_{xy}=f(x\oplus y)$ is zero off the alternating graph. On each feasible mask,

$$
 f(d)=2^{1+\#\{i<r-1:d_i=0\}}.
$$

Given $x$, each $v$ fixes $u$. Before the last bit a zero permits both choices for $v_i$ and a one prescribes its choice. The last raw bit is free.

For **any odd $h$** and $r\ge2$, this raw multiplicity matrix has **exact rank $2^r-2$**. Its Walsh eigenvalue at $S$ is $\sum_v g(v)g(v+h)$ for $g(v)=(-1)^{S\cdot v}$. For nonempty $S$ with top position $j$, $g(v+2^j)=-g(v)$. The product of $g(v)g(v+h)$ over a half-period is $(-1)^h=-1$, because shifting any half-period product of $g$ by one reverses its sign. Thus the half-period contains an odd number of disagreements. For $j\ge2$ its signed sum is 2 modulo 4, so the full eigenvalue is nonzero. For $j=1$ the sum is zero, accounting for exactly the two null characters. The constant and bit-zero characters have eigenvalues $2^r,-2^r$.

Define $\gamma_2(W)=\inf_{W=UV^T}\max_i\|U_i\|_2\max_j\|V_j\|_2$. For a $B\times C$ matrix this is at least $\|W\|_*/\sqrt{BC}$ by the Frobenius product bound for the nuclear norm. For XOR convolution equality holds. Use normalized Walsh eigenvectors on both sides with magnitude $\sqrt{|\lambda_S|}$, putting the sign on one side. Every squared row norm equals $\sum_S|\lambda_S|/2^r$.

**Magnitude barrier for all exact-support weightings.** Set $m=\lfloor r/3\rfloor$. In successive triples force $d_{3i}=1$ by fixing the two endpoints there to 0 and 1. Fix leftover positions oppositely. Each remaining two-bit letter must differ between endpoints. The induced support is $(J_4-I_4)^{\otimes m}$. Average the restricted $W$ over simultaneous permutations of the four symbols independently in each letter. The group acts transitively on the true pairs. Exact support and the edge lower bound 1 give $c\ge1$ times the indicator. Restriction cannot increase $\gamma_2$. The norm is permutation-invariant and convex, as seen by concatenating scaled factors after balancing their two maximum row norms. The indicator has nuclear norm $6^m$, since $J_4-I_4$ has eigenvalues $3,-1,-1,-1$. Consequently

$$
 B_U B_V\sqrt{s_U s_V}\ge\gamma_2(W)\ge(3/2)^m .
$$

The exponent $\log_2(3/2)/3=0.1949875\ldots$ excludes the proposed carry loads for subexponential factor magnitudes with exact support. For positive real edge weights the right side is multiplied by their minimum. False positives on the restriction can invalidate the group average. A magnitude $2^{\Theta(r)}$ needs only $O(r)$ bits.

**Global feature dimension.** For every nonnegative $B\times C$ matrix whose support contains a coupling with uniform marginals, $\operatorname{rank}W\ge1/P$. Diagonally scale $W$ to approximate row and column sums $1/B,1/C$. To see existence, let

$$
 F(u,v)=\sum_{ij}W_{ij}e^{u_i+v_j}-B^{-1}\sum_i u_i-C^{-1}\sum_j v_j .
$$

A supported coupling $\pi$ rewrites the linear terms as $-\sum\pi_{ij}(u_i+v_j)$, so $F$ is bounded below termwise. Minimizing $F+\epsilon\|(u,v)\|^2$ gives norm $O(1/\sqrt\epsilon)$ by comparison at zero. The gradient of $F$ tends to zero and the scaled margins converge as claimed. The squared operator norm is at most the product of maximum row and column sums, approaching $1/(BC)$ in upper bound. The squared Frobenius norm is at least the squared total mass divided by $PBC$, approaching $1/(PBC)$ in lower bound. Rank dominates the ratio. Physical seeds have uniform marginal quotient keys because the mixer steps are permutations and the linear projections are balanced. Thus a single common list of dense features needs length at least $1/P$ even after reweighting. The identity matrix illustrates how unrestricted feature count permits rank $N$ at local load one.

**Consequence of a power-three barrier.** Put $N=2^r$. Suppose every signed exact-support weighting of the alternating graph obeys $s^3P\ge c>0$. Then any depth-two linear circuit for the explicit raw multiplicity $D$, in the same coefficient model, needs

$$
 \Omega\big(N^{1+(1-\log_2\varphi)/3}/\log N\big)
$$

wires. A circuit is a factorization with wire count $T=\operatorname{nnz}U+\operatorname{nnz}V$. In each factor zero all rows of load exceeding $4T/N$. A uniform common XOR translation places either given endpoint in a dropped row with probability at most $1/4$, hence preserves both with probability at least $1/2$. Common translations preserve $D$. Sum $O(\log N)$ independently translated clipped products with separate feature indices. A union bound over $N^2$ pairs yields a choice preserving every true edge. Each summand is nonnegative with support in the graph. Maximum load is $O((T/N)\log N)$. Since $P=F_{r+1}/2^r=\Theta((\varphi/2)^r)$, the claimed inequality implies the wire bound. Polynomial bit length is preserved. This implication explains the strength of the conjecture without assuming a circuit lower bound. Related results for other explicit transforms depend on the circuit model and additional hypotheses. [Alman and Li](https://arxiv.org/abs/2509.14489)

## Carry census

The midpoint construction uses feature $(y_{\rm low},x_{\rm high},c)$ with $c$ the carry across the cut. The long row assigns the number of low raw witnesses with the specified discrepancy and outgoing carry. The short row assigns the number of high witnesses with the high discrepancy and incoming carry. Their product summed over features counts every raw word once. The distinct low masks alone give $F_{\lfloor r/2\rfloor+1}$ memberships per long row, with exponent $\log_2(\varphi)/2$ per bit.

| $r$ | Masks | Edges | Rank $D$ | Indicator rank | Nuclear norm of $D$ | $\gamma_2(D)$ | Midpoint $s_U,s_V$ |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| 2 | 2 | 8 | 2 | 2 | 8 | 2 | 2, 2 |
| 3 | 3 | 24 | 6 | 8 | 32 | 4 | 2, 3 |
| 4 | 5 | 80 | 14 | 16 | 96 | 6 | 3, 3 |
| 5 | 8 | 256 | 30 | 22 | 320 | 10 | 3, 5 |
| 6 | 13 | 832 | 62 | 64 | 960 | 15 | 5, 5 |
| 7 | 21 | 2,688 | 126 | 128 | 3,008 | 23.5 | 5, 8 |
| 8 | 34 | 8,704 | 254 | 202 | 9,216 | 36 | 8, 8 |

**Exact finite optimum.** At $s=1$, a nonzero output forces the endpoints to share a feature. The label is constant on every true connected component, and its full rectangle is present. The physical alternating graph has exactly two components. The all-ones discrepancy and its modification at any single position $j>0$ are both feasible, giving two-step moves in every suffix direction while preserving parity. Two opposite-first-bit rectangles attain density $1/2$ with load one. At every length in the table true density exceeds $1/8$. Thus $s\ge2$ gives $s^3P>1$. This proves the optimum $1/2$ for integer maximum load with arbitrary signed coefficients. Fractional and mean loads require separate arguments.

The auditor verifies every entry of the midpoint product, every mask multiplicity, the null Walsh characters of every odd stride through length eight, and the parity component generators. [Auditor](toy.py) · [Exact eigenvalue lists](data/toy.json)

## Small output density with a bound on factor magnitude

The coupling gives a second tradeoff that permits false positives. Normalize true weights to at least 1, assume $W\ge0$, and put $A=B_U B_V\sqrt{s_Us_V}$. Then $A$ bounds both $\gamma_2(W)$ and the maximum entry of $W$. Fix the first endpoint bits to 0 and 1. This suffix submatrix has mean at most $4AP$. Average common suffix XOR translations, obtaining a convolution kernel $f\ge0$ still at least 1 on all allowed suffix masks. Its normalized Fourier coefficients satisfy $|\widehat f(S)|\le\mathbb E f\le4AP$ and $\sum_S|\widehat f(S)|=\gamma_2(f(x\oplus y))\le A$. The true-mask distribution above has moments bounded by $\rho^{|S|}$. For $0<\delta<1/2$, splitting its expectation at degree $\lfloor\delta(r-1)\rfloor$ gives

$$
 1\ \le\ \mathbb E_\mu f(d)\ \le\
 A\left[4P\,2^{(r-1)H_2(\delta)}+\rho^{\delta(r-1)}\right],
$$

where $H_2$ is binary entropy. For example, at density $P\le2^{-(0.2793514-o(1))r}$, take $\delta=0.043$. Then $H_2(\delta)<0.25589$ and $\rho^\delta=2^{-0.0215}$. This excludes $A\le2^{(0.021+o(1))r}$ even with false positives. The coefficient dependence prevents applying it to every polynomial-bit integer factorization.

## Quotient multiplicities and signed prefix differences

The finite benchmark uses the historical asymmetric $53+23$ rounding. Here $a=\lfloor(30n+32)/64\rfloor$, $b=\lfloor(27n+32)/64\rfloor$, $q=\lfloor(23n+32)/64\rfloor$, $p=a+q$, $k_L=\max(1,\lfloor a/4\rfloor)$, $k_H=k_L+1$. For a prefix of length $\ell$, quotient the first $\ell$ bits of $y$ by the span of the projections of $A_b^{-1}(2^j)$ for $j\ge n-k_i$. Gaussian reduction gives the key. Multiply raw $v$ prefixes by $K_1$ before quotienting. The finite cases use the low bits of the historical mixer literals. The all-width arguments above use growing families. [Original quotient implementation](../xsetseed_astra_w4_ylang/quotient.cpp) · [Benchmark edge counts](../xsetseed_astra_w5_biclique/REPORT.md)

Three integer matrices are relevant. *Seed* counts physical seeds per quotient pair. *Raw* counts distinct physically attained $(v_L\bmod 2^p,v_H\bmod 2^q)$ pairs before projecting. They have identical support $R$. *Cover* counts the distinct raw pairs in the following Wave 4B relaxation, again deduplicating before projecting. Put $s_0=n-2a$. Enumerate all feasible low $s_0$ paired raw prefixes using the two raw limbs and both possible carries into the shifted limb. Extend each long raw prefix freely. At positions $s_0\le i<q$ the long prefix determines both raw input substrings, since $2a+i\ge n$. Reset both entering carries at this cut, enumerate the four choices and deduplicate the resulting short raw prefixes for this long word. This specified cover contains every physical pair. Other conventions for retaining boundary states define different multiplicities.

For the two physical matrices the census fixes the long prefix, runs over the remaining high bits of the **full** $v_L$, inverts $A_a$ to obtain $u$, and evaluates the short prefix directly at $u+G$. Thus all seeds are visited exactly once. Every seed row and column total was checked against its exact uniform mass. For the cover, the independent low-prefix extension above is compared entrywise against the physical raw counts. The code also bounds the maximum possible counter values before enumeration.

| $n$ | $p,q$ | $k_L,k_H$ | Alphabet $B\times C$ | Matrix | Total witnesses | Nonzero entries | Exact rank |
|---:|:---:|:---:|:---:|:---|---:|---:|---:|
|16|14,6|2,3|4,096 × 16|Seed|65,536|18,372|16|
| | | | |Raw|21,760|18,372|16|
| | | | |Cover|54,592|39,616|16|
|20|16,7|2,3|16,384 × 16|Seed|1,048,576|143,889|16|
| | | | |Raw|266,496|143,889|16|
| | | | |Cover|654,336|242,186|16|
|24|20,9|2,3|262,144 × 64|Seed|16,777,216|4,909,842|64|
| | | | |Raw|5,679,616|4,909,842|64|
| | | | |Cover|10,484,736|8,035,870|64|
|28|23,10|3,4|1,048,576 × 64|Seed|268,435,456|33,243,931|64|
| | | | |Raw|45,016,320|33,243,931|64|
| | | | |Cover|83,884,032|49,397,022|64|

**Exact signed optimum at all four widths.** Every long vertex has positive seed mass. The positive entries of the seed Gram matrix connect two short vertices precisely when they share a long neighbor. A graph search reaches every short vertex at each width. Thus the entire true bipartite graph is connected, and $s=1$ forces one common label and $P=1$. For $s\ge2$ the integer counts above give $8|R|>BC$, so $s^3P>1$. The all-ones matrix attains 1. This proves optimum 1 for arbitrary signed real factors and any nonnegative output covering $R$. Full column rank of the literal multiplicity matrices is a separate observation.

**Spectra and factor norms.** All twelve exact integer Gram matrices are recorded. Their eigenvalues specify the full squared singular spectra exactly. Gram products use nonnegative integers with every product and sum below $2^{53}$, so binary64 arithmetic represents them exactly. Fraction-free integer elimination with divisibility checks certifies the ranks. The table shows the extreme singular values and nuclear norms rounded to two decimals. The $\gamma_2$ column gives numerical primal/dual endpoints rounded outward to two decimals, except for the exact first entry. Simple rigorous enclosures $\max_{ij}D_{ij}\le\gamma_2(D)\le\max_i\|D_i\|_2$ and the squared integer upper endpoints are also recorded. The numerical refinements have no role in the optimum proof.

| $n$ | Matrix | Largest singular | Smallest singular | Nuclear norm | $\gamma_2$ interval, numerical | Signed tree $s_U,s_V$ |
|---:|:---|---:|---:|---:|:---|:---:|
|16|Seed|256.00|88.17|2,171.28|16 exact|15,5|
|16|Raw|86.02|28.91|652.94|4.23–4.24|13,5|
|16|Cover|214.52|7.98|944.76|4.91–5.37|16,5|
|20|Seed|2,048.00|250.24|10,167.07|29.56–29.60|16,5|
|20|Raw|523.24|71.40|2,451.52|7.23–7.25|16,5|
|20|Cover|1,283.67|29.67|3,643.01|9.82–10.20|16,5|
|24|Seed|4,096.00|266.47|61,800.37|28.00–28.01|47,7|
|24|Raw|1,392.39|176.23|19,041.75|6.43–6.44|44,7|
|24|Cover|2,567.43|61.93|23,895.97|7.95–7.97|56,7|
|28|Seed|32,768.00|2,425.89|412,834.32|73.48–73.57|62,7|
|28|Raw|5,504.43|535.68|55,522.23|9.15–9.17|56,7|
|28|Cover|10,284.31|271.32|69,341.27|11.67–11.69|62,7|

For probability vectors $p,q$ on rows and columns, the weighted nuclear norm of $\operatorname{diag}(\sqrt p)D\operatorname{diag}(\sqrt q)$ is a lower bound by the Frobenius product inequality. An upper bound for any positive definite $R$ is $\sqrt{(\max_i D_i R D_i^T)(\max_j(R^{-1})_{jj})}$, using the factors $D R^{1/2}$ and $R^{-1/2}$. The numerical routine reweights $p,q$ on active rows, chooses $R$ from their weighted Gram matrix, and scans **all** rows for the primal upper endpoint. The 24-bit seed lower endpoint also uses the exact maximum entry 28. [Census](census.cpp) · [Exact checks](verify.py) · [Numerical estimator](gamma.py) · [Complete spectra and Gram data](data/)

**Signed construction.** For a row $w$ with columns in numeric order, use the root coefficient $w_0$. For $i>0$ assign $w_i-w_{i\mathbin{\&}(i-1)}$ to the interval beginning at $i$ of length $\operatorname{lowbit}(i)$. Column $c$ has a unit feature for every such interval containing it, plus the root. Following its prefix path telescopes to $w_c$. The table gives actual maximum loads and every reconstruction was checked entrywise. For a version factored before short-side quotienting, apply the same signed differences on raw short keys; sum their feature vectors inside each quotient class, including the odd multiplication. Linearity lets long-side projection sum coefficients first. On the first 128 long quotient rows the cover product reconstructed every short column. The observed maximum long loads there were 22, 44, 50 and 91, with exact full short-side loads 14, 28, 36 and 64. These are tests of the indicated dictionary and ordering.

## Exact enumeration checks and randomized sketches

The end-to-end prototype uses signed prefix differences on the low-prefix carry multiplicities. It computes rows from both raw low limbs and both possible incoming carries at the displaced limb, then verifies every factor dot against the direct counts. It builds actual short-anchor cell trees, queries them with long anchors, expands chart overlap, undoes the low branch, and verifies the high branch. At **every width 12–24**, the sorted solution set equaled independent exhaustive forward enumeration on three full-rank matrix families. The runs cover two regular halves, two singular halves, and full overlap, with unplanted target bits on the singular family. The overlap family uses an alternating growing stride. In total the 39 runs made 86,171,836 tree queries and pruned 11,863,758 zero nodes. The tested untouched prefix lengths were 0–2 bits. These are functional checks; the finite quotient census above is a separate experiment. [Reporter](reporter.cpp) · [All 39 exact comparisons](data/reporter.jsonl)

Replacing positive witnesses by independent Rademacher signs can erase a true subtree: two unit witnesses cancel with probability $1/2$. Similarly a positive count divisible by a chosen prime vanishes modulo that prime. Nonzero residues certify presence. A zero needs an exact fallback or a modulus product larger than a known upper bound on the whole subtree count. For example, a modulus larger than $m\min(s_U,s_V) B_U B_V$ suffices for a node with $m$ leaves. Exact integer arithmetic already fits polynomially many bits under the proposed assumptions. A sketch with false positives and a deterministic guarantee that all true leaves survive is compatible with verification; it still needs a density, load and construction bound.

## Reproduction

Run from this directory with C++20 and Python with NumPy. The census regenerates dense matrices locally; the verifier saves their small Gram certificates and removes the intermediate matrices. Run the two quotient drivers sequentially because they use the same intermediate names.

~~~bash
g++ -O3 -std=c++20 -march=native census.cpp -o census
python -B toy.py
OPENBLAS_NUM_THREADS=2 python -B verify.py 16 20 24 28
OPENBLAS_NUM_THREADS=2 python -B gamma.py 16 20 24 28
g++ -O3 -std=c++20 -march=native reporter.cpp -o reporter
set -e
for n in $(seq 12 24); do
  for family in regular singular overlap; do
    ./reporter "$n" "$family"
  done
done > data/reporter.jsonl
~~~

The remaining case is a growing-width relation with low output density, sparse per-endpoint features drawn from a much larger global feature set, and potentially exponential signed coefficients. The linear mean-load bound and the magnitude-sensitive bounds allow that case. No construction tested here reaches the required load exponent for every full-rank observation matrix.
