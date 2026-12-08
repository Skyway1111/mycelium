# Wave 18C · Adaptive stopping and coupled differences

| Instance | Uniform-target time, up to polynomial factors |
|---|---:|
| Prescribed final difference, $m$ active bits | $2^{0.306743780m}$ |
| All final differences in one cyclic interval of length $2^j$ | $2^j+2^{0.306743780(n-j)+0.386512441j}$ |
| Original saddle, every odd $K_2$, $K_1=1$ | $H^{0.458149+o(1)}$ |
| Original saddle, every odd $K_2$, top $9.5T$ bits of $K_1$ arbitrary | $H^{0.546818+o(1)}$, with cutoff for $H^{.555}$ at $9.7370284461\ldots T$ |
| Original and reflected saddles, top half of $K_1$ and top $5T$ bits of $K_2$ arbitrary | $H^{0.458680+o(1)}$ |
| Paired-chain saddle, every odd $K_1$, top $34T$ or $35.5T$ bits of $K_2$ arbitrary | $H^{0.437218+o(1)}$ or $H^{0.549187+o(1)}$, with cutoff at $35.5778869601\ldots T$ |
| Paired-chain saddle, every odd $K_1$, top $32.25T$ **and** bottom $0.15T$ bits of $K_2$ arbitrary subject to oddness | $H^{0.547654+o(1)}$ |
| Whole domain, constructed invertible-halves family with full joint column rank on **every** contiguous $28.275T$-window, arbitrary $K_1,K_2,G$ | $2^{56.48T}$. Widths below $28.2865790524\ldots T$ are attainable with linear slack |

Here $N=2^n, T=n/64, A_j(u)=u\mathbin{\rm xor}(u\gg j),\ v=A_a(u),\ y=K_1v,\ w=A_b(y),\ x=K_2w$. Arithmetic is modulo $N$. Evaluate both branches at $u,u+G$, with the campaign's rounded $a=30T,b=27T$. Every reporter lists all seeds for each target. A uniformly chosen $n$-bit target charges each ambient pair $1/N$, irrespective of the ranks of the two matrix halves. All exponents include construction. Logarithms are binary. At a saddle $H=2^d, d=\rho n+O(1),\ \rho=(1-(2\cdot2^{113/128}-1)^{-1})/2$, so $d/T=20.0949419654\ldots+O(1/T)$. Constant rounding changes all costs by polynomial factors. [Problem and prior frontier](../../MATH_AND_WAVES.md)

## 1. Exact digit hulls and their worst products

Write $Q=2^B$. For all positive lengths $t$, put $j(t)=2\lfloor\log t\rfloor-\nu_2(t)$, $P(t)=2^{j(t)}$, and $P(0)=0$. Every transition matrix, including all 112 matrices requested at widths 4–6, is

$$
 H_g=\begin{pmatrix}P(Q-g)&P(g)\\P(Q-g-1)&P(g+1)\end{pmatrix}.
$$

For fixed incoming and outgoing carry the pair graph consists, up to word swap and bitwise complement, of $(x,t-1-x)$, $0\le x<t$. Removing $s=\nu_2(t)$ bottom bits splits off $s$ independent complementary directions. At odd $t>1$, the successive point differences, indexed by $1\le i<t$, are $(2^{1+\nu_2(i)}-1,2^{1+\nu_2(t-i)}-1)$. Exactly one argument is even. Each of the $2\lfloor\log t\rfloor$ ordered types occurs by taking a power of two or its complement in $t$. Descending pivots in the two components prove independence. The singleton has dimension zero. [Integer matrix table](matrices.csv)

Replace $P(t)>0$ by $v^{j(t)}$ in these matrices, leaving zero unchanged. For **every** $v\ge1, B\ge3$, their joint spectral radius is exactly

$$
  \lambda_B(v)=v^{2B-2}+v^{2B-5}.
$$

Use the row norm $v\max(x,y)+\min(x,y)$ on nonnegative vectors. For $g<Q/2$, an odd length parameter $d=g+i$ gives the row bound $(v^{2B-2},v^{2B-4})$. An even parameter gives that row divided by $v$. For $0<d<Q/2$ this follows from the common valuation of $d,Q-d$. The endpoints $0,Q/2$ also satisfy the bounds when $B\ge4$. Reversing both coordinates handles $g\ge Q/2$. The two row bounds are proportional. Aligning the larger input with the larger row gives exactly the stated norm multiplier. For $B=3$, the exceptional digit 3 has rows $(v^4,v^2),(v^2,v^2)$, with digit 4 its reflection. It suffices to check the two axis vectors and $(1,1)$ by linearity on each input ordering cone and subadditivity. On the diagonal the slack is $v(v-1)^2(v+1)$. The axis bounds follow from $v\ge1$.

At $B=3$, alternating $5,2,5,2,\ldots$ has alternating positive column weights $(v,1),(1,v)$. Each digit maps the next weight to $\lambda_B(v)$ times the current one. At every $B\ge4$, repeat $g=Q/4+1$. Both entries of each row attain the proportional bounds and $(v,1)$ is its positive right eigenvector. These are simultaneous extremizers for all tilts, starting with carry zero. In particular repeated digits $5,9,17$ work for $B=4,5,6$.

For a **common depth** $k$ on a whole word with $m$ active bits, the three charges are $2^k, 2^{m/3-\gamma k},\ 2^{\mu_B k}$, where $\gamma=5/3-\log3, \mu_B=B-3+\log(9/4)$. The leaf bounds below give both inequalities up to polynomial factors on the extremal words. Thus $\alpha_B^{\rm common}=\mu_B/[3(\mu_B+\gamma)]\to1/3$. Larger fixed digits lose ground.

| Digit width | Sharp common depth | Sharp transcript-dependent depth |
|---:|---:|---:|
| 2 | $1/3$ | $1/3$ |
| 3 | 0.3115739155… | **0.3067437799…** |
| 4 | 0.3212377705… | 0.3198000686… |
| 5 | 0.3249576174… | 0.3242802346… |
| 6 | 0.3269276189… | 0.3265352966… |
| $B\to\infty$ | $1/3$ | $1/3$ |

## 2. Exact stopping on a carry transcript

Suppose the left word has a free interval of width $w$ above bit $s$, $D=x_H-x_L$ is divisible by $2^s$, and there are at most $2^f$ specified exterior assignments. Let $m$ be the number of interval bits from the first nonzero bit of $D$ upwards, clipped to $[0,w]$. Let $r$ be the dimension of the uniform target before restricting the columns to this chart. After $k$ hull digits of total dimension $R$ set

$$
 u=m-Bk,\qquad t=w-r+R-Bk,\qquad U=u-f.
$$

At a leaf trace $l\le u$ further bits exactly, in two raw lists. Guess the constant number of carry bits at list and exterior boundaries. Attach exteriors to the shorter list and balance lengths. Put the $R$ hull directions, the shared inactive bits, and the remaining suffix's shared input bits and independent internal carries into one binary linear system. Reduce both list keys modulo its syndrome span and enumerate every affine lift of a matching key. Check the whole translation and actual boundary carries. The actual exteriors and carries are unique. A polynomial number of operations per item suffices, including for deficient ranks. The list cost is $O^*(2^f+2^{(l+f)/2})$. Counting relaxed pairs before applying the target gives mean lifts $O(2^{u+t+f-l})$. Balancing and clipping $l$ bounds the leaf by

$$
 O^*\big(2^f\max(1,2^{(U+t)/3},2^t)\big).
$$

For the lower bound on a whole word, every raw assignment supplies its true boundaries, and the independent suffix contributes $2^{(u-l-1)_+}$ choices. The mean lift charge is at least $2^{t+(u-l-1)_+}$, and two explicit lists cost at least $2^{l/2}$. Thus the displayed maximum is also a lower bound up to a constant when $f=0$. The lower bound prices the specified pre-target stopping tree, with two explicit lists at every leaf and all target-compatible affine lifts visited.

For $B\ge3$ define $F_B(b)=B^{-1}\log\lambda_B(2^b)-b$. Put $a_-=b_-=\log v_-$, where $v_-^5=v_-^3+1$. Put $b_+=\log v_+$, $a_+=(1-b_+)/2$, where

$$
 v_+^{3B-10}(v_+^3+1)^2=2^B.
$$

These roots in $(1,2)$ satisfy $F_B(b_i)=a_i$. The upper-root equation increases strictly there, including at $B=3$. For $B=3$ the exact isolations give $a_-=0.3062688941\ldots<a_+=0.3067437799\ldots$ and $b_+=0.3865124400\ldots$. For $b\ge1/3$, $F_B(b)=b+B^{-1}\log((2^{3b}+1)/2^{5b})$ increases to $b$. Consequently $b_+\downarrow1/3, a_+\uparrow1/3$ as $B$ increases.

Expand while $U>0,-U<t<U/2$ and $u\ge B$. Stop on reaching either boundary. At the lower boundary the normalized charge is one, within a fixed factor of $2^{a_-U+b_-t}$ because a single digit changes $U,t$ by $O(B)$. At the upper boundary it is $2^t$, within a fixed factor of $2^{a_+U+b_+t}$. At an interior stop for insufficient remaining bits both $U,t=O(B)$. For either tilt, summing its potential over **all** transcripts at a fixed depth costs at most a constant times its initial value because each digit removes a factor of $2^{B(a_i+b_i)}=\lambda_B(2^{b_i})$. This bounds the stopped subfamily as well. Sum over at most $n+1$ depths. Each visited internal node has a descendant leaf. For an initially interior strip the total exponent is at most

$$
 f+\max\{a_-(m-f)+b_-(w-r),\ a_+(m-f)+b_+(w-r)\}.                 \tag{1}
$$

Use the direct leaf if initially outside. In particular $f=0,w\le r$ costs $O^*(2^{a_+(w+m-r)_+})$.

**Optimality.** On the extremal digit sequences the positive phase weights above make each child's $2^{a_+u+b_+t}$ potential sum to its parent's exactly, with the appropriate carry weight. At any stopping leaf, for every real $t$, $\max((u+t)/3,t)\ge a_+u+b_+t$ because the two straight lines meet at $t=u/2$ and $1/3\le b_+\le1$. Bounded carry weights and the leaf lower bound prove $\Omega(2^{a_+m})$ for every such stopping tree. For $B=2$, repeat digit 1 and take $v=2^{1/3}$. Its rows are $(v^2,1),(v,v)$. Both sums are at least $v^4=2v$. The same induction with potential $2^{(u+t)/3}$ gives $1/3$, attained without branching. Incomplete last digits cost $O(1)$ in the exponent.

The executable minimizes the finite Bellman charge over stopping and expanding at each $(k,R,i)$. It checks every integer $l$ at a stop, uses exact integers scaled by $2^r$, and adds one unit for each expansion. The state count and planning time are polynomial for fixed $B$. The boundary policy establishes the guarantee for the optimal plan. [Reporter](adaptive.py) · [Integer and rational certificates](certify.py)

### Four-list dissection inside the quotient

There is a four-list version of the adaptive reporter with the same time exponent. On a single-exterior leaf tracing $l$ raw bits its list space is $O^*(2^{l/4})$. Guess the three internal boundary carries of four equal consecutive digits and reduce each record modulo the **transcript-specific affine span**. The input to the merge consists of the quotient syndrome, the word contribution and its lift code. The mixed modular equation in §4 uses the same construction over the direct product of the binary quotient and a cyclic group. For $V_0$ named binary variables, that join takes $O^*(2^{V_0/2}+Z)$ time for $Z$ compatible record quadruples and $O^*(2^{V_0/4})$ working space before streaming the affine lifts.

To see the space bound, split the variables into four quarters of at most $S=2^{\lceil V_0/4\rceil}$ records each. Sort the sums of the first two quarters lazily. For each first-quarter record traverse a binary trie of second-quarter quotient keys in XOR-translated order, visiting the branch giving zero at the current translated bit first. Within one binary key, cyclically rotate the sorted modular residues at the wrap point. A heap merges the at most $S$ traversals. Their stacks use polynomial space per traversal. Do the same on the other two quarters after negating their modular weights and translating one quarter by the full target. Merge equal-key runs and XOR their lift codes. If the first run has fewer than $S$ records, buffer it. Otherwise process it in packets of $S$. For each packet regenerate the opposite run by probing the fourth-quarter index once per third-quarter record. A run of length $A\ge S$ against length $B>0$ costs $O^*(A+B+AB)$, since each full packet pays for its $S$ probes and the cross product pays for regenerated hits. Thus even a constant syndrome with many repeated keys obeys the space bound. Each matched quadruple has an affine lift, so the previous target-mean work analysis applies. The same time proof now uses quarter-size lists. [Four-list streams](four.py) · [Physical and duplicate-key checks](dissect_verify.py)

## 3. Unknown differences and saddle propagation

**One interval.** Let the final difference range over $D+[0,2^j)$ modulo $N$. Split both words at $j$. The difference of the upper digits is one of at most three translations $(D\gg j)+c, c=0,1,2$, reduced modulo $2^{n-j}$. Project the observation away from the two sets of low $j$ columns. This leaves a uniform target of rank $r\ge n-2j$, so the upper translation has initial $t=n-j-r\le j$ and $m\le n-j$. Formula (1), or the clipped direct leaf at the root, costs $O^*(1+2^j+2^{a_+(n-j)+b_+j})$. Lift the low words by elimination and check the interval and physical stride. All three upper translations together have at most $3N2^j$ full relaxed pairs, hence mean low-lift cost $O(2^j)$. Deduplicating equal upper translations ensures unique emission. At $j\ge n/3$ the bound is $O^*(2^j)$, the exact mean size for reporting the translation relation before the physical stride check. For positive $K_2=q$, an unknown pre-final displacement in $C+[0,L)$ fits a final interval of length $1+q(L-1)$, capped at $N$. Verify membership by multiplying the final difference by $q^{-1}$. This yields a coupled range solver on that class at every short-multiplier height. An arbitrary stride and first multiplier supply no single such short interval for the whole domain. [Range reporter](ranges.py)

**Original saddle.** Write $L=n-a-b, h_0=b+c, U=[0,c)\cup[L,h_0)$ as a mask, $d=20T+2c, C=c/T$, $B=N-1-U, z\subseteq B, G=B-2z$. The two raw words are $z+v,B-z+v$ with $v\subseteq U$. Their XOR is $B$, and the specified top exit carry fixes exactly the exterior bits. For $K_1=1\bmod2^{n-e}$, $e\le n-b-h_0$, pin $P_e=\min(e,c)+(e-L)_+$ free sites below $e$. The upper and lower $e$ bits of both first-shift words are then fixed, so their multiplier corrections occur only in the fixed top $e$ bits. After $A_b$ the corrections stay at or above $h_0$. For the nominal unit first multiplier, $A_bA_a(B)$ vanishes below $h_0$ because $A_bA_a(N-1)$ has ones on $[L,n-a)\cup[n-b,n)$, and $A_bA_a(U)=[L,h_0)$. The bit variation in both branches is the same below $h_0$. After pinning, it is confined to $[0,c)\cup[s,h_0)$, $s=\max(L,e)$. Thus the final translation is prescribed and divisible by $2^{h_0}$. The left output has at most $2^c$ fixed low exteriors and a free interval up to the word top. This gives $f=c,w=n-s,m\le n-h_0,r=n$. Substitution into (1), multiplying by $2^{P_e}$, gives the first two saddle rows. The lower-boundary term dominates for $7\le s/T\le10-C$. It does at 7 by the root isolations, and the competing term decreases faster with $s$. A smaller actual $m$ decreases both bounds, and at a root below the lower boundary the direct leaf suffices. In particular the strict $H^{.555}$ upper endpoint for this formula is

$$
 e/T=[.555(20+2C)+7-2C-a_-(37-2C)]/(1-a_-).
$$

At $e=0$ the numerical exponent is $0.4581481276\ldots$. [Saddle enclosure](../xsetseed_astra_w17_3listcarry/REPORT.md)

**Folded saddle.** On the original cube the two first-shift words have constant sum $C_0$, since their variable sites are all in their XOR mask. The same holds on the reflected low $d$-bit cube $z+[0,2^d)$, $G=N-2^d-2z$, with $z=S+2^aS, S\subset[d,a)$. Hence $\bar y_H=y_L-1-K_1 C_0$. For $K_2=1\bmod2^{n-e_2}$, quotient away both top $e_2$ column blocks and fold $A_b$ and the complement into the linear observation. The remaining rank is at least $n-2e_2$. For $K_1=1\bmod2^{n-e_1}$ the two known low middle digits are affine in the $d$ raw variables. Keep their exact syndrome in $d$ shared columns. Above them put the $e_1$-bit upper middle translation, guessing its one low carry. The compact strip therefore has $w=d+e_1,m\le e_1,f=0$. Check the middle digit, actual carry and full target on each report. At $e_1=32T,e_2=5T$, (1) gives $H^{0.4586798315\ldots+o(1)}$. [Folded reporter](folded.py)

## 4. A modular equation inside the observation quotient

**Paired-chain theorem.** Put $s=n-a+d, m=n-s, q=s-b, v=q+m=n-b$. For every odd $K_1$ take the $d$ length-two raw chains with lower sites $I=[n-2a,n-2a+d)$ and upper sites $I+a$. Set $B=\neg(I\cup(I+a))$ in the word, $G=B-2z, z\subseteq B$, and pin the upper chain sites to any pattern. The carry trace has both chain sites free before refinement. Pinning one per edge gives the entire refined $d$-cube. Indeed the two raw words with the same free pattern have XOR $B$. At an XOR-one bit the outgoing carry pins the left bit, and at an XOR-zero bit the left bit is free. The upper exit is included. There are no other free sites. The canonical saddle satisfies $d\le3a-n$, so the two intervals fit their intended limbs.

The mask $A_a(B)$ is exactly $[s,n)$. The upper $m$-bit left first-shift digit $t_0$ is fixed and freely prescribed by the top bits of $z$. Choose $2^m-1-2t_0=K_1^{-1}\pmod{2^m}$, possible by oddness. This tunes **the middle words** to $y_H=y_L+2^s$. For some $1\le L\le m$ their XOR has ones precisely at $[s,s+L)$, including the wrap case. The pre-final words toggle those bits and $[q,q+L)$. Since the two runs are disjoint, with $W=(w_L\gg q)\bmod2^L$ we have

$$
 D_w=w_H-w_L=2^s+2^q(2^L-1-2W)\pmod N.                         \tag{2}
$$

The difference varies over the cube.

Let $K_2=1+2^p V, e=n-p, H_0=p+q, r=v-p, t=n-H_0, A=p-q$. Assume $q\le p\le v\le s<H_0\le n, H_0-v\ge2$. For every $0\le z'\le t$ the exponent in **bits** is at most

$$
 \max\left(\frac{2z'+\min(z',A)+2\min(r,(z'-A)_+)}2,\ r+t-z'\right).       \tag{3}
$$

*Proof.* Below $p$ the observed words equal the pre-final words. Their XOR there is prescribed by $L$. Put $\ell=\min(A,L)$ and $Z=(x_L\gg q)\bmod2^\ell$. The upper digits of the pre-final words differ by $2^{s-p}+\sigma$ modulo $2^{n-p}$, with $|\sigma|<2^r$, from the remainder of the flipped lower run. Thus

$$
 D_w/2^q=2^{s-q}+(2^\ell-1)-2Z+2^A\sigma\pmod{2^{n-q}}.
$$

The upper observed digit difference at $p$ is $2^{s-p}+\sigma+V D_w$. The last term vanishes modulo $2^r$. For $d_m=x_{H,[p,v)}-x_{L,[p,v)}$, it follows that $\sigma=d_m+2^r\epsilon$ for one $\epsilon\in\{-1,0,1\}$. Above $v$ the observed digit difference becomes

$$
  2^{s-v}+\epsilon+2^{H_0-v}V(D_w/2^q)\pmod{2^{n-v}}.
$$

On $[v,H_0)$ split the addition by $2^{s-v}+\epsilon$ into polynomially many disjoint affine pieces. Adding a unit fixes the initial run of ones or zeros and leaves the rest shared. Apply this below and above $s$, using the resulting increment $0,1,2$ at $s$. For 2, share its bottom bit. Each piece gives its true carry $c_0$ into $H_0$.

Let $T_i=(x_i\gg H_0)\bmod2^{z'}$. Impose the following extra equation **before** expanding any observation-kernel direction.

$$
 T_H-T_L+2VZ-2^A Vd_m
  =c_0+V\big(2^{s-q}+2^\ell-1+\epsilon 2^{A+r}\big)\pmod{2^{z'}}.       \tag{4}
$$

Only $2z'$ top bits, at most $\min(z',A)$ known low bits, and at most $2\min(r,(z'-A)_+)$ middle bits occur. Their contributions to (4) are ordinary integer weights, including for shared low bits whose fixed XOR offset is absorbed in the origin. Split these variables evenly between two lists. Eliminate every other affine direction from the binary observation. Join the lists on complementary **pairs** consisting of the reduced binary syndrome and the cyclic sum modulo $2^{z'}$. This proves the first charge in (3). For each full left word, $L,\epsilon$, and right middle digit, the low right word is fixed, the right digit through $H_0$ is fixed, and (4) fixes the bottom $z'$ bits of the remaining right word. The affine unit pieces partition the corresponding upper translation. Thus the pair volume is $O^*(2^{n+r+t-z'})$. Every resulting lift has one full target, proving the second charge. Invert the left output and require the physical cube, stride, actual $L$, and true $\epsilon\bmod2^{H_0-v}$. The last modulus distinguishes all three labels. Disjoint list assignments and unit pieces give one emission per seed. [Mixed-group reporter](chain.py)

In units of $T$, write $q'=7+d/T, e'=e/T$. Near the limiting cutoff, $r/T=e'-27, t/T=e'-q', A/T=64-e'-q'$. The minimizer of (3) is $z'=(r+t+A/2)/3+O(1)$, with $A<z'<t, z'-A<r$. The exponent per $T$ is $(2(r+t)-A/2)/(3T)$. Equating this to $.555d/T$ gives

$$
 e'=(3\cdot.555d/T+54+1.5q'+32)/4.5=35.5778869601\ldots.
$$

This is the endpoint of (3) on this family. Smaller top bands are nested. The construction allows **all** $n-1$ freely chosen bits of the odd first multiplier for every allowed second multiplier. The stride is constructed from $K_1$.

**Free low and high digits of the final multiplier.** Write $K_2=k+2^p V$, with arbitrary positive odd $k<2^\eta$. Under the hypotheses above also require $v'=v+\eta\le s, s+\eta\le H_0$. A second reporter takes $O^*(2^{r+t+4\eta})$. For a constant-sign input run of $w_L,w_H$, the corresponding digits of $kw_L,kw_H$ agree or complement up to a signed numerical displacement of magnitude at most $k$. On equal inputs this is the difference of the two entering multiplication carries. On complementary inputs the correction to the complemented product digit is $1-k+c_L+c_H$, with $0\le c_i<k$. Allow the first $\eta$ bits of each run to vary independently. Above them the remaining difference relative to identity or complement is $0,1,-1$, with the same disjoint unit pieces as above. Below $q$ the two outputs agree exactly. Between $q,p$ there are at most two runs, by (2), costing at most $2\eta$ extra directions.

In the interval $[p,v')$ allow both words independently, costing $r+\eta$ extra directions. In (2) the signed middle term multiplied by $k$ has magnitude below $2^{v'}$. Consequently, from $v'$ through $H_0$ the upper output difference is $k2^{s-v'}+\epsilon$, where $\epsilon\in\{-1,0,1\}$. The correction $2^p V D_w$ vanishes there. Use unit pieces below $s$, allow independent $\eta$-bit digits at $s$, and use a zero or one carry above $s+\eta$, since $0\le k+c\le 2^\eta$ for the incoming signed unit $c$. Above $H_0$ the $t$ right bits are free. For each left word this covers $O^*(2^{2\eta+r+\eta+\eta+t})$ right words with multiplicity. Gaussian elimination gives the asserted time. Check the actual $L$ and the carry $\epsilon=\lfloor((x_L\bmod2^{v'})+k2^q(2^L-1-2W))/2^{v'}\rfloor$. In any short unit window identify equal shift residues. The resulting pieces are disjoint. At $e'=32.25,\eta/T=.15$ the exponent is $0.5476531384\ldots$ in $H$. [Two-band reporter](lowbits.py)

## 5. Two successive syndromes on dense whole-domain matrices

Let $p\le a$, and let $r_1$ be the number of independent observation equations supported within both low $p$-bit output prefixes. Give owner A all raw positions whose residue modulo $a$ is below $p$, and B the rest. A has $v_A=2p+\min(p,n-2a)$ bits. Choose $h\le n-2a\le p\le n-b-h$. Define $e=n-b-h$, and $r_2=n-\operatorname{rank}[M_{L,[e,n)},M_{H,[e,n)}]\ge n-2(b+h)$. With $\delta=-\log(9602443772/10^{10})=0.0585264839\ldots$, the mean time exponent is at most

$$
 \max\{v_A+2p-r_1,\ n-v_A,\ n-r_1-\delta h,\ n-r_2\}+O(\log n).      \tag{5}
$$

Guess the raw stride carries at the constantly many ownership changes and enforce actual exits on each list. The first shift preserves ownership. On either branch $y=y_A+y_B\pmod N$, where $y_i$ is the multiplication by $K_1$ of that owner's first-shift contribution and $2^p\mid y_B$. In each carry phase group A records having the same $y_A\bmod2^{n-h}$ on both branches. Hashing all A records suffices. They give the same two entire output prefixes through $e$, for **every** B, since the unknown high $h$ middle bits shift down only to $e$, and final multiplication is triangular on prefixes.

**Counting groups.** The three length-$h$ raw windows ending at $n-2a,n-a,n$ belong to A. Fix all exterior A bits and the three entering and leaving carries. In each column, the low first-shift words on both branches depend on the two adjacent raw XORs on each branch. Fixing the emitted strings and exits fixes those words below $n-h$, including bits in neighboring gaps. Odd $K_1$ preserves equality. A self-contained elementary certificate partitions the windows into four-column blocks. For fixed incoming carries, a block emits four 4-bit XOR digits and three exits. Complement any lane with entering carry one, including its stride and input bits, to normalize all entries to zero. This conjugates the output labels. Exhausting all 4096 stride triples and all 4096 raw triples gives at most **4008** distinct labels per block, including exits. Thus $2^{v_A}(4008/4096)^{\lfloor h/4\rfloor}O(1)$ groups suffice, independently of stride. This alone yields every window width below $28.2548958135\ldots T$. [Four-column census](block.cpp)

For the stronger constant in (5), count the entire emitted string before recording final exits. After the two left XOR bits at a column the raw triple has two complementary possibilities. The two right XOR bits specify the incoming carry triple up to complement. A determinized state is a singleton or a complementary pair. For each of the four left symbols and its two raw triples, update each possible carry by coordinatewise majority of raw, stride and carry. Group distinct outgoing carries by complementary class, retaining whether one or two survive in each successor. Emitting the outgoing rather than incoming parity changes only endpoint labels. Normalize by complementing lanes to set the representative to zero, permuting the lanes, and identifying global complements of a doubleton. With four stride bits of look-ahead this gives 1,224 states. For each of the eight next stride triples, the positive integer vector $f$ satisfies $10^{10}\sum m_{ij}f_j\le8(9602443772)f_i$. The multiplicities count distinct next symbols. Induction and bounded endpoint weights give $O((8\cdot9602443772/10^{10})^h)$ strings per exterior. The verifier regenerates every transition and checks all 9,792 inequalities using integers. This uses the published Wave 3C certificate. The new algorithm applies the grouping **inside** the low-syndrome join and uses a second quotient to decide expansion. [Transfer generator](../xsetseed_astra_w3_worstcase/merged.py) · [Integer weights](../xsetseed_astra_w3_worstcase/merged_certificate_4.json) · [Rechecked certificate](dense-certificate.txt)

**Lookup and mean.** Index B by the two $p$-bit digits of its products starting at $b$. For each A group and each compatible output-prefix pair $(x_L,x_H)\bmod2^p$, invert $K_2$ at that precision. For branch $i$, with representative contribution $A_i$, the requested B digit is

$$
 ((K_2^{-1}x_i\bmod2^p)\mathbin{\rm xor}(A_i\bmod2^p))-(A_i\gg b)-c_i\pmod{2^p},\qquad c_i\in\{0,1\}.
$$

There are $2^{2p-r_1}$ permitted pairs, found by Gaussian elimination. The four carry guesses cost a constant. Deduplicate identical probes for the group. For any fixed group and B record, each carry guess induces exactly one candidate pair of low digits and thus one first syndrome. The target-mean proposal count is at most $4\cdot2^{-r_1}$ times the number of group–record pairs. Evaluate the representative's true second projected syndrome before expanding. It is common to the whole group, so the expected number of expanded **seeds** is at most $2^{n-r_2}$, since each seed has only one valid carry phase and one second syndrome. Check the full target on expansion. This proves (5) for arbitrary individual half ranks. [Two-syndrome reporter](dense.py)

For invertible halves, take $p=r_1=r, w=\lfloor(n-r)/2\rfloor$. Normalize the left matrix to the identity. Right column $j<r$ is $e_j+e_{w+j}$. On $[r,n)$ cyclically shift the exterior coordinates by $w$. This is block triangular and invertible, with exactly $r$ low-prefix equations. A width-$w$ window wholly in the exterior is disjoint from its shift. For a window starting at $i<r$, the exterior parts of its right low columns lie in $[w+i,w+r)$, after the left window and before any right exterior column. Those right exterior columns do not wrap. This proves full $2w$ rank, and shorter windows inherit independence. Arbitrary invertible common row mixing permits dense stored matrices. Every nonzero row combination uses both branches.

At $r=7.45T, h=1.24T$ the last two charges in (5) are at most $56.48T$, and both construction terms are smaller. More generally, choose $h/T=(10-r/T)/(2+\delta)$ near the endpoint. Then $r/T>7.5-1.25\delta$ with fixed slack suffices, giving $w/T<28.25+0.625\delta$. The first rank certificate reaches only $n-r$ on these cuts. This construction leaves unrestricted random invertible halves open. [Window construction in Wave 17B](../xsetseed_astra_w17_multilimb/REPORT.md)

## 6. Limits and verification

For arbitrary $K_1,G,M$, the global first-stage bound only supplies $w_H-w_L=K_1(G+j)+z\pmod N$, with $|j|<2^{n-a+1}$ and $|z|<2^{n-b+1}$, by bounding each right-shift perturbation in ordinary magnitude. Applying §3 independently to the resulting intervals at short-multiplier height $8T$ gives a charge bounded by $2^{(34+37+8)T+O(1)}$, which does not certify a gain. The thick-inverse condition bounds a two-limb generator. It supplies neither the known shared prefix nor the unit middle increment used in (4). **A whole-domain all-matrix improvement for every short multiplier at $h\ge7.5T$, or every thick residual just above $14.3T$, remains open.** Equation (5) covers every such multiplier on its stated observation family. General refined cubes, random invertible observation halves, and unrestricted representation or mixed-width algorithms for prescribed differences also remain open. The universal exponent is still $113/128$.

All **990** sorted seed-list comparisons matched, including **286** empty lists and **779** reported seed occurrences. There were 294 oracle scans over **332,242,080** reference points. Widths 12–24 and 64 occur in every row. Different policies and cuts reuse the indicated oracle scans.

| Solver | List comparisons | Scanned reference points |
|---|---:|---:|
| Five digit widths, Bellman, boundary and common depth | 630 | 101,437,440 |
| Streamed four-list translation and mixed-modulus chain | 28 | 34,862,032 |
| Cyclic range and short pre-final progression | 42 | 101,044,224 |
| Original signed saddle enclosures | 42 | 18,877,080 |
| Original and reflected folded saddles | 28 | 2,099,032 |
| Paired-chain modular join | 164 | 4,198,208 |
| Free top and bottom multiplier digits | 28 | 2,099,104 |
| Whole-domain two-syndrome grouping | 28 | 67,624,960 |

The reduced-width difference, range, and two-syndrome tests scan complete seed domains. Saddle tests scan the entire physical refined cubes. Native difference and range tests use output sections. Native matrix tests use raw sections with freely varying triple windows. The native two-ended-multiplier and four-list chain tests fix eight additional low output bits and compare against filtered scans of the entire $2^{20}$-seed cubes. The native four-list translation uses a lower planning rank to exercise several stopping depths while checking the full observation. Planted, empty and singular-half cases are included. For the equal-halves chain control at larger widths, bit zero of the common-half syndrome basis makes the target incompatible with the promised shared low output, checking an empty list without a large exceptional-target scan.

The hull audit checks 1,022 matrices directly, 6,096 polynomial norm inequalities, 16 eigenvector rows and 7,670 Bellman comparisons against the boundary policy and every common depth. It also compares 135 multiple-exterior, mixed-rank translation lists to direct enumeration over 1,962,240 words. The dissection audit checks 41,556 four-quarter record products with repeated binary and cyclic keys. At $m=24$ on the extremal word the exact Bellman plan stops at depths 3 through 7, with respective leaf counts $1,3,10,15,18$. The root and exponent certificates use dyadic bisection and rational bounds for the logarithm series. Each decimal emitted by the rate certificate is the lower endpoint of a certified interval of width $10^{-10}$. The matrix audit checks 1,693 maximum windows in full and the 9,792 carry-transfer inequalities. [Hull certificates](certificate.txt) · [Certified rates](rates.txt) · [Matrix certificates](dense-certificate.txt)

Run from this directory with Python 3.10+, NumPy and a C++17 compiler. The scripts import the existing Wave 16B arithmetic and vectorized oracle helpers read-only.

```sh
set -eo pipefail
python -B certify.py tables | diff - matrices.csv
python -B certify.py finite | diff - certificate.txt
python -B certify.py rates | diff - rates.txt
python -B certify.py dense | diff - dense-certificate.txt
g++ -O3 -std=c++17 -Wall -Wextra block.cpp -o .block
./.block | diff - block.txt
python -B verify.py hull | diff - hull.csv
python -B verify.py saddle | diff - saddle.csv
python -B ranges.py | diff - ranges.csv
python -B dissect_verify.py | diff - four.csv
python -B folded.py | diff - folded.csv
python -B verify.py chain | diff - chain.csv
python -B lowbits.py | diff - lowbits.csv
python -B dense.py | diff - dense.csv
```
