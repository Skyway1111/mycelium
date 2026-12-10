# Wave 19C · Variable-width carry hulls, paired chains, and two-owner compression

| Problem | Proved uniform-target time, polynomial factors suppressed |
|---|---:|
| Prescribed difference, $m$ active bits | $2^{\alpha m}$, sharp for the carry-hull stopping game, $\alpha=\log_2 v=0.3062688941\ldots$, $v^5=v^3+1$ |
| Folded saddle, top half of $K_1$ and top $8T$ of $K_2$ arbitrary | $H^{0.550127+o(1)}$, with the $H^{.555}$ cutoff at $8.1598837349\ldots T$ |
| Paired-chain saddle, every odd $K_1$, top $37.1T$ of $K_2$ arbitrary | $H^{0.552626+o(1)}$, with the $H^{.555}$ cutoff at $37.1619672629\ldots T$ for this bound |
| Same saddle, independent top and bottom digits of $K_2$ | $H^{0.542724+o(1)}$ at $32.25T$ upper and $2.25T$ lower, $H^{0.548769+o(1)}$ at $35T$ upper and $1T$ lower |
| Constructed invertible matrix halves, every contiguous $29.2T$-bit window of full joint column rank, every odd $K_1,K_2$ and every $G$ | $2^{56.489787T}$ on the whole seed domain. Widths strictly below $29.2403464067\ldots T$ are attainable |
| Same all-multiplier, all-stride family, global top-digit lookup | $2^{56.435949T}$ at $30.5T$ windows, $2^{56.468014T}$ at $30.53T$. Widths strictly below $30.5845296114\ldots T$ are attainable |

Use $N=2^n$, $T=n/64$, $A_j(u)=u\mathbin{\rm xor}(u\gg j)$, $v_i=A_a(u_i)$, $y_i=K_1v_i$, $w_i=A_b(y_i)$, and $x_i=K_2w_i$ modulo $N$, with $u_L=u$, $u_H=u+G$. The full target is $M_L x_L\oplus M_H x_H$ over $\mathbb F_2$. Only the target is randomized. Each relaxed pair of full words contributes $2^{-n}$ in expectation, irrespective of the ranks of the individual halves. The shifts round $30T,27T$ to the nearest integer as in the campaign. Write $H=2^d$, $d/T=D_*=32(1-1/(2\cdot 2^{113/128}-1))+O(1/T)=20.0949419654\ldots+O(1/T)$ at the saddle. Bounded rounding of cuts changes time by polynomial factors. Logs are binary. [Wave 18C](../xsetseed_astra_w18_coupled_elim/REPORT.md) · [Wave 18B](../xsetseed_astra_w18_automaton_join/REPORT.md)

## 1. Sharp variable-width carry framing

Consider the relation $x_H=x_L+D$. At a digit of width $B$, let $Q=2^B$, $g$ be the digit of $D$ and $c$ the entering carry. The two outgoing carries have $t_0=Q-g-c$ and $t_1=g+c$ actual input digits. An empty class is omitted. Its exact binary affine hull has dimension
$$
j(t)=2\lfloor\log t\rfloor-\nu_2(t),\quad t>0.
$$
Indeed the graph on one class is $(i,t-1-i)$ for $0\le i<t$, up to swap and complement. Consecutive pairs differ by masks of lengths $1+\nu_2(i)$ and $1+\nu_2(t-i)$. For $s=\nu_2(t)$ the $s$ equal-mask types come from $i=2^k$, $k<s$. The other types come in both orientations from $i=2^{s+k},t-2^{s+k}$ for $1\le k\le\lfloor\log(t/2^s)\rfloor$. Distinct high pivots in each component followed by the shared low pivots prove independence. This constructs a basis in polynomial time even for a word-sized digit.

**Leaf accounting.** Suppose the free strip has width $w$, rank parameter $r$ for the uniform target, and at most $2^f$ exterior labels. Known shared bits below the active portion are retained as shared directions. After covering $k$ bits in hulls of total dimension $R$, put $u=m-k$, $t=w-r+R-k$, $U=u-f$. Trace $l$ more bits exactly in two explicit lists, put the exteriors on the shorter one, then relax the remaining suffix. In the suffix the first right bit follows from the entering carry. Subsequent right carry bits are independent binary directions. Eliminate these directions, the processed hulls and the inactive shared bits from the target. Match complementary reduced syndromes, stream all affine lifts, and check the translation and all true carries. Boundary guesses for two lists and the exterior cost a constant. The list charge is $O^*(2^f+2^{(l+f)/2})$. Counting relaxed pairs gives a mean lift charge $O^*(2^{u+t+f-l})$. Balancing and clipping $l$ to $[0,u]$ gives
$$
O^*\big(2^f\max(1,2^{(U+t)/3},2^t)\big).
$$
Every true assignment has unique actual carries and exterior. Four raw lists for one exterior give the same time in $O^*(2^{l/4})$ list space. Split the traced digit into four quarters and guess their three carry seams. For each first-quarter record, traverse the second-quarter syndrome trie in XOR-translated order. A heap merges these sorted streams using one traversal per first-quarter record. Do the same for the other two quarters. Buffer matching runs in packets of at most $S=2^{\lceil l/4\rceil}$ records. For a longer buffered run, regenerate the opposite run by one fourth-quarter index probe per third-quarter record for each packet. Each full packet pays for its $S$ probes and the matched cross product pays for regeneration. Thus the merge costs $O^*(2^{l/2}+Z)$ for $Z$ matched quadruples, including repeated keys. Each quadruple has an affine lift. [Variable-width reporter](hull.py) · [Quarter-list merge and duplicate-key proof](../xsetseed_astra_w18_coupled_elim/REPORT.md)

**Upper bound.** Take **one bit** if the carry equals the next bit of $D$, and **two bits** otherwise. Write $S$ for equality and $A$ for inequality. For any tilt $v>1$, choose $z>v$ solving $z^3=v^2z+v$ at the two parameter values below. Use phase weights $p_A=1$, $p_S=v/z$. In phase $S$ a one-bit step is deterministic with hull dimension one, so its child weight times $v$ is at most $zp_S$. In phase $A$ the two-bit lengths are 1 and 3 in either order. The next boundary has one carry of each phase. Thus the weighted sum is at most $v^2+v/z=z^2p_A$. This rule needs only the current bit to choose the width and also works against a bitwise adversary.

For exponents $a,b$ with $z=2^{a+b}$ and $v=2^b$, the sum of child potentials $p\,2^{aU+bt}$ is at most the parent potential. Use two such pairs:
$$
(a,b)=(\alpha,\alpha),\quad v_0^5=v_0^3+1,\quad \alpha=\log v_0,
$$
$$
(a,b)=(a_1,b_1),\quad 2v_1(2-v_1)^2=1,\quad b_1=\log v_1=0.4885476227\ldots,\quad a_1=(1-b_1)/2=0.2557261886\ldots .
$$
Both roots in $(1,2)$ are unique by monotonicity. Expand inside $-U<t<U/2$, $U>0$. At the lower boundary the normalized leaf costs a constant. Its first potential is within a constant factor of one there. At the upper boundary the leaf costs $2^t$ and its second potential is within a constant factor of $2^t$. A final digit overshoots either boundary by only $O(1)$. Insufficient remaining bits inside the strip also give $U,t=O(1)$. Summing nonnegative potentials down this finite tree prices all stopped leaves. Each expansion has a descendant leaf and depth at most $n$. Starting in the strip, the resulting exponent is
$$
 f+\max\{\alpha(m-f+w-r),\ a_1(m-f)+b_1(w-r)\}.                 \tag{1}
$$
An initially exterior point uses the direct leaf. For a whole active word the larger root charge is $\alpha m$. The exact finite Bellman implementation also allows every available width up to the supplied cap. It minimizes the sum of the two explicit list lengths and the integer target-scaled lift bound over every $l$, or one expansion plus the sum of its children's costs over each candidate width. Its state is the covered length, carry and accumulated dimension, which has polynomial size. The boundary proof prices a policy available to this minimum.

**Lower bound, including bidirectional and inside-out framing.** Use the infinite alternating word beginning with low bit one, restricted to $m$ bits. Work at $v=v_0$, $z=v^2$. Order carries at each boundary as $(A,S)$ using the next bit of the infinite word. Let $H_B$ have entries $v^{j(t)}$ for feasible endpoint carries. With rows at the low end and columns at the high end,
$$
 H_1=\begin{pmatrix}1&1\\v&0\end{pmatrix},\qquad
 H_2=\begin{pmatrix}v^2&1\\v&v\end{pmatrix},\qquad
 P=v^{-2}\binom{1}{v^{-1}}(1,\,v^{-2}).
$$
For $B\ge3$, $H_B/z^B=P$. The heavy endpoint is in phase $A$. Its length has binary logarithm floor $B-1$, and the light endpoint has floor $B-2$. Both lengths are odd for an active entry and have valuation one for an inactive entry, from the low two alternating bits. These facts give all four entries. Put $F_0=I$, $F_1=H_1/z$, and $F_B=P$ for $B\ge2$. Then $H_B/z^B\ge F_B$ and $F_iF_j\ge F_{i+j}$ entrywise. Indeed $P^2=P$ follows from $v^2=1+v^{-3}$. Direct multiplication gives $F_1P,PF_1,F_1^2,H_2/z^2\ge P$. [Exact polynomial checks](certificate.py)

For $u$ unprocessed bits in any number of intervals with specified endpoint carries, use potential
$$
 v^{u+t}\prod_J (F_{|J|})_{c_J,o_J},\qquad t=R-(m-u).
$$
Guessing a new seam and summing its possibilities preserves or increases the potential by the matrix-product inequality. Processing any digit inside any interval changes the power by $v^{j(t_o)}/z^B$ and has the same property. This covers either scan direction, adaptive interior starts, multiple simultaneous seams and word-sized digits.

To verify stopping even with many outstanding seams, split the remaining bits into exactly traced blocks and affine suffixes, guessing the required carries. A raw block of length $l$ with given endpoints has $s$ actual inputs. The two explicit list lengths have maximum at least $(\prod_{\rm raw}s)^{1/2}$. Each nonempty relaxed suffix contributes $2^{2l-1}$ pairs. Thus the target-mean lift charge is $2^{R-m}\prod_{\rm raw}s\prod_{\rm suffix}2^{2l-1}$. All prior directions are independent by disjoint supports. The maximum of unit overhead, list work and mean lift work dominates their weighted geometric mean with weights $1-3\alpha,2\alpha,\alpha$. This gives $v^{u+t}$ times one local factor per block. For a raw block this factor is $(s/2^l)^{2\alpha}$, and for a suffix it is $v^{-1}$. Both dominate the corresponding $F_l$ entry. For $l\ge2$ the heavy fraction is at least $1/2$ and the light fraction at least $1/4$. Their factors are at least $v^{-2}$ and $v^{-4}$. Width one follows from its displayed matrix, including the impossible transition. Every $F_l$ entry for a nonempty feasible suffix is at most $v^{-1}$. Summing over any newly guessed seams proves the parent lower bound without a loss per seam. The initial carry is fixed and summing the top carry gives a positive constant times $v^m$. This proves the exact minimax exponent for **every cap $B_{\max}\ge2$**, even if all remaining bits are visible. The lower bound prices explicit raw lists and all target-compatible affine lifts at a stopping leaf. Unrestricted alternative representations remain a separate question.

With a one-bit-only bottom-up cap the exponent is $1/3$. Stopping immediately attains it. For $v=2^{1/3}$, $z=v^2$, $H_1(1,v^{-1})^\top\ge z(1,v^{-1})^\top$, and the whole-word leaf dominates $2^{(u+t)/3}$ up to a constant. At caps 2 and 5, exhaustive finite games at $m=8,12,16$ attain worst charges $(20,48,114)$ and $(20,48,113)$ in the implemented cost model. The alternating word attains each of these maxima. [Finite game results](finite.txt)

**Consequences.** For a cyclic interval of $2^j$ differences, eliminate both low $j$-bit words and use the at most three possible upper translations. The upper rank is at least $n-2j$. Substitute $m\le n-j$, $w-r\le j$ in (1). There are $O(2^{n+j})$ relaxed full pairs across these translations, so the mean final lift cost is $O(2^j)$. The resulting bound for $j<n/3$ is
$$
 O^*(2^j+2^{\max\{\alpha n,\ a_1(n-j)+b_1j\}}).
$$
The exponent of the second term stays at $\alpha n$ through $j/n=0.2170878542\ldots$. At $j\ge n/3$ the direct leaf gives $O^*(2^j)$. On the folded saddle the two first-shift words have constant sum $C_0$. Thus $\bar y_H=y_L-1-K_1C_0$. Project out both top $e_2$ final columns when $K_2\equiv1\pmod{2^{n-e_2}}$, folding the linear shift and complement into the observation. For $K_1\equiv1\pmod{2^{n-e_1}}$, the remaining low middle digits are affine in $d$ shared raw variables. Guess the single carry into the upper middle digit. The resulting strip has $w=d+e_1$, $m\le e_1$, $r\ge n-2e_2$, $f=0$. At $e_1=32T$, $e_2=8T$, (1) gives $H^{0.5501263940\ldots+o(1)}$. The lower-boundary term controls the stated cutoff. A smaller actual active width either decreases both strip terms or costs at most $2^{(w-r)_+}$ at an exterior stop, within the same bound here. The original signed saddle at unit $K_1$ was already controlled by this same lower-boundary tilt. [Range and folded reporters](consequences.py)

## 2. Two modular equations on a paired-chain saddle

Use the entire physical Wave 18C paired-chain cube. Write $s=n-a+d$, $m=n-s$, $q=s-b$. The free raw sites before refinement are $I=[n-2a,n-2a+d)$ and $I+a$. Write $B=\neg(I\cup(I+a))$ as an $n$-bit mask. With $z_0\subseteq B$ and $G=B-2z_0$ the two branches have XOR $B$ on this addition trace. At a one of $B$ the exit carry pins the left bit. At a zero the left bit is free, including the prescribed top exit. Pin each upper chain site to its selected value, leaving $d$ free sites. Here $A_a(B)=[s,n)$ as a mask. Choose the freely prescribed top first-shift digit $t_0$ to solve $2^m-1-2t_0\equiv K_1^{-1}\pmod{2^m}$, possible for every odd $K_1$. This gives $y_H=y_L+2^s$ throughout the cube. For each seed its carry toggles a unique $L$-bit run starting at $s$, $1\le L\le m$, with a full run also covering wrap. Writing $W=(w_L\gg q)\bmod2^L$,
$$
 w_H-w_L=2^s+2^q\delta,\qquad \delta=2^L-1-2W.                 \tag{2}
$$
Here $s\ge n-b$, so the upper run has no higher copy entering it. The top toggled run contributes $2^s$ modulo the word, and its copy shifted down by $b$ flips the lower run. The following quotient requires only (2) and the underlying toggled lower run. It applies to other efficiently checkable charts with the same middle increment and disjoint bands.

Let $K_2=k+2^p V$, $1\le k<2^p$ odd, $k\le2^\eta$, and let $J=K_2^{-1}\bmod N$. Use $\eta=\lceil\log k\rceil$, including zero for $k=1$. Put
$$
 H_0=q+p,\quad t=n-H_0,\quad g=(q-p)_+,\quad h=(p-q)_+,\quad j_0=\min(\eta,(p-b)_+).
$$
Require $H_0\le n$, $m+\eta\le\min(p,b)$, $0\le z\le t$, and $g+\min(z,m)\le q$. Define
$$
 S=2z+2\min(z,m+\eta)+(\min(z,m)-h)_+.
$$
The mean exponent in bits is bounded by
$$
 \boxed{\max\{(S+g+\eta+j_0)/2,\ g+\eta,\ j_0,\ m+t+2\eta-z-\min(z,m)\}+O(\log n).}       \tag{3}
$$

**First equation.** Fix $L$, put $d_m=L+\eta$, $v=q+d_m$, and $X_i=x_{i,[q,v)}$, interpreting a digit as an ordinary unsigned integer. The low $q$ output bits coincide. Since $|k\delta|<2^{d_m}$, (2) implies $k\delta=X_H-X_L+2^{d_m}\epsilon$ for one $\epsilon\in\{-1,0,1\}$. Above $v$, the new difference is
$$
 k2^{s-v}+\epsilon+2^{H_0-v}V(2^{s-q}+\delta)\pmod{2^{n-v}} .
$$
Through $H_0$ the first two terms form a known addition. Decompose signed unit additions by the initial run of ones or zeros. If $H_0>s$, keep the first $j_0$ bits at $s$ as one exact digit block. Given its left digit and the incoming carry, its right digit and exit are fixed. Guess the exit among at most two choices and use another unit run above it. An increment of two shares its bottom bit. If $H_0\le s$, the remaining $k2^{s-H_0}$ goes into the known upper increment. Call the resulting upper increment $C_0$. With $U=k^{-1}\bmod2^z$ and $T_i=x_{i,[H_0,H_0+z)}$, the first modular key is
$$
 T_H-T_L-VU(X_H-X_L)
 \equiv C_0+V(2^{s-q}+U2^{d_m}\epsilon)\pmod{2^z}.           \tag{4}
$$

**Second equation.** Let $j=\min(z,L)$, $P=x_L\bmod2^q=x_H\bmod2^q$, and $w_0=JP\bmod2^q$. The carry $C=\lfloor K_2w_0/2^q\rfloor$ is common to both branches. At bit $q$ the two pre-final $j$-bit digits complement exactly. Hence $X_H+X_L\equiv-k+2C\pmod{2^j}$. Put $D=2^h VJ$. Since $g+j\le q$,
$$
 C\equiv \lfloor DP/2^g\rfloor+c\pmod{2^j},\qquad
 c=\lfloor K_2w_0/2^q\rfloor-\lfloor2^h Vw_0/2^g\rfloor .
$$
The identity for the floors follows by replacing $w_0$ with $JP$ modulo $2^{g+j}$. We have $0\le c\le k$ when $g>0$, and $0\le c<k$ otherwise. Writing $P=P_0+2^g P_1$, $0\le P_0<2^g$, the second key is
$$
 X_H+X_L-2D P_1-2\lfloor DP_0/2^g\rfloor-2c
 \equiv-k\pmod{2^j}.                                           \tag{5}
$$
The modular sum in (5) and the modular difference in (4) use the **same middle bits**. Only $(j-h)_+$ further shared low bits occur linearly.

**Implementation and cost.** Keep all remaining binary directions in one elimination. Attach a quotient syndrome and the two cyclic residues to each record. The individually named bits comprise $2z$ upper bits, $2\min(z,d_m)$ middle bits, and $(j-h)_+$ shared low bits. Put the exact choices of $(P_0,c)$ on one list, and the short upper addition digit on the other. Balancing the individually named bits gives the first three charges in (3), including when a block alone exceeds half the bit budget. For fixed left word, labels $L,c,\epsilon$, and its actual left upper digit, (5) fixes $j$ right middle bits. There are $2^{d_m-j}$ choices for the rest. The unit pieces cover the higher middle uniquely for these labels, and (4) fixes $z$ right upper bits. Summing the $O(2^\eta)$ small carries and polynomially many $L,\epsilon$ gives at most $O^*(2^{n+m+t+2\eta-z-\min(z,m)})$ pairs counted with multiplicity. Uniform-target averaging proves the last charge. Invert the left word and check the true cube, stride, run length, $c$ and signed $\epsilon$. The true labels and list assignments are unique. [Coupled reporter](saddle.py)

For $k=1$, $p\le q$ near the cutoff and $z<m,t$, balancing (3) gives $z=(2(m+t)-g)/9+O(1)$ and charge $(5(m+t)+2g)/9+O(1)$. Since $t=n-2q+g$, the limiting $g$ solves $7g=9(.555)d-5(m+n-2q)$. Thus the free upper digit extends to $n-p=n-q+g=37.1619672629\ldots T$ with fixed slack. Smaller free bands are nested. Independent bottom and top digits in the summary use (3) directly. Oddness fixes the least significant bit, an $O(1)$ count adjustment. The stride is constructed for the chosen first multiplier.

**Low-precision Minkowski check.** A short relation as an integer lattice vector is insufficient to apply (4) to every odd multiplier. At any even $p\ge6$ take $K=1+2^{p-1}$. The relation $(d,r)=(2,2)$ is short, but every odd $|d|\le2^{p/2}$ gives centered $|dK\bmod2^p|\ge2^{p-1}-2^{p/2}>2^{p/2}$. An even denominator of valuation $v$ loses $v$ bits of precision when cancelled. Moreover the observation is binary-linear on the original output digits, so multiplying the output words by a general odd denominator changes the observed functions. This counterexample addresses the proposed unit-denominator inference. It supplies no hardness lower bound for these multipliers. The all-odd-$K_2$ paired saddle and unrestricted refined-cube reporter remain open. [Exact rate and denominator certificates](certificate.py)

## 3. Bidirectional carry grouping and three successive syndromes

Normalize the invertible left observation half to $I$. Choose $r$ with $n-r=2w$, $r\le w$. The right columns in the same basis are
$$
 R_j=\begin{cases}
 e_j+e_{w+j},&j<r,\\
 e_{r+((j-r+w)\bmod 2w)},&j\ge r .
 \end{cases}
$$
These halves are invertible. On a width-$w$ window in the exterior $[r,n)$, the right half is shifted by half a cycle, disjoint from the left window. For a window starting at $i<r$, the extra coordinates of its low right columns are $[w+i,w+r)$, disjoint from the left window and before the shifted right exterior columns. Those exterior columns have no wrap. The indicated pivots prove full $2w$ rank on **every** width-$w$ window. An arbitrary common invertible row change makes both stored halves dense. The algorithm recognizes the columns and decodes the target in that basis.

Put $E=n-b$, $e_0=r+w$, $e_1=E-h_A$, $e_2=E-h_B$. Assume
$$
 0\le h_B\le n-2a\le h_A\le\min(a,b),\quad
 r\le e_1\le e_0\le e_2\le E,\quad r+E-e_0\le\min(e_1,w).
$$
The first $r$ equations prescribe $x_{L,[0,r)}\oplus x_{H,[0,r)}$. Once both outputs are known below $e_1$, their desired digits on $[e_0,E)$ are **separately known**. At $i=e_0+j$, row $i$ gives $x_{L,i}=t_i\oplus x_{H,r+j}$ and row $r+j$ gives $x_{H,i}=t_{r+j}\oplus x_{L,r+j}$. The assumptions keep these rows outside the extra supports $[w,w+r)$. Imposing these digit equalities through $e_2$ and $E$ gives ranks $r_2=r+2(e_2-e_0)=2e_2-n$ and $r_3=2E-n$. These rows are distinct and independent.

**Ownership and group counts.** Owner A takes all raw positions congruent modulo $a$ to the positions in $[n-h_A,n-h_B)$. B takes the rest. Allocate stride carries at the constantly many ownership boundaries and require their actual exits, so $A_a$ separates by owner on both branches. In each branch write $y=y_A+y_B$, with $y_i$ the individual first-multiplier contribution. Group A records by their two contributions modulo $2^{n-h_A}$ and B records modulo $2^{n-h_B}$. Define $d_0=n-2a$. There are $d_0-h_B$ three-lane columns and $h_A-d_0$ two-lane columns in A, and $h_B$ exceptional three-lane columns in B. Thus A owns $v_A=3(d_0-h_B)+2(h_A-d_0)$ bits. The group-count savings in bits are
$$
 s_A=\delta_3(d_0-h_B)+\delta_2(h_A-d_0),\qquad s_B=\delta_3 h_B.
$$

To see this, fix the exterior raw sites of the owner and the carries at the window boundaries. In $k$ aligned lanes the visible left adjacent XORs identify the raw $k$-tuple up to complement. The visible right XORs additionally identify the incoming carry tuple up to complement, since the stride is known. For each of $2^{k-1}$ left symbols, try both raw tuples and the one or two possible incoming carries. Update by coordinatewise majority and partition the outgoing carries by complementary class. Each class produces one next symbol and a singleton or doubleton successor. Recording outgoing instead of incoming parity changes only endpoint labels. The adjacent XORs determine every retained bit of both first-shift words, including the effects on adjacent fixed exterior digits once exits are known. Equality survives multiplication by $K_1$. Thus distinct emitted strings bound the number of groups.

For a five-column lookahead, normalize each upcoming stride lane by its entering carry, sort the lanes, and additionally identify a simultaneous complement on doubletons. These changes bijectively relabel the symbols. For each possible next stride column the integer checker builds the successor multiplicities $m_{ij}$. Its positive vector satisfies $\sum_j m_{ij}f_j\le 2^k c_k f_i$ for each state and extension. Induction bounds the number of length-$l$ words by $O((2^k c_k)^l)$ even for fixed adversarial strides. Bounded initial and terminal normalizations do not affect the exponent.

| Lanes | States | Integer inequalities | Certified $c_k$ | $\delta_k=-\log c_k$ |
|---:|---:|---:|---:|---:|
| 2 | 800 | 3,200 | $15369776/18653515$ | $0.2793513730\ldots$ |
| 3 | 8,976 | 71,808 | $1273239/1325953$ | $0.0585263850\ldots$ |

The new savings come primarily from the two-lane region beyond $d_0$ and the conditional lookup. The older three-lane certificate is already slightly sharper in its own lane count. [Exact transfer construction](transfer.py) · [Certificate output](transfer.txt)

**First lookup.** Index each B group by the low $r$ bits and bits $[b,b+r)$ of both $y_B$ contributions. For each A group, enumerate the $2^r$ legal low output pairs and the at most $2^{2r}$ low B-digit pairs. For either branch, write $A$ for the A representative and $l$ for the low B digit. The required higher B digit is
$$
 ((K_2^{-1}x\bmod2^r)\mathbin{\rm xor}((A+l)\bmod2^r))-(A\gg b)-c\pmod{2^r},\qquad c\in\{0,1\}.
$$
Deduplicate probes. For a fixed coarse group pair its two low B digits are already fixed. Each of four carry guesses gives one implied low output pair and thus one first syndrome. The mean number of proposals is $O(2^{n-r-s_A-s_B})$. Check the true first syndrome from the representatives. This works even though B owns raw bits in the low prefix.

**Second lookup.** Let $l=e_2-e_1=h_A-h_B$, $Q=2^l$. All B members and all A members agree on the low output through $e_1$ in a fixed coarse pair. For an A member let $z=(y_A\gg(n-h_A))\bmod Q$. The next $l$ output bits in each branch equal
$$
       K_2\big(((z+C)\bmod Q)\mathbin{\rm xor}U\big)+V\pmod Q .
$$
Here $C$ is the corresponding B digit plus the carry from the known low middle sum, $U=y_{[e_1,e_2)}$, and $V=(K_2(w\bmod2^{e_1})\gg e_1)\bmod Q$. The unshifted $U$ is known since $e_2\le n-h_A$. All three parameters depend only on the coarse pair. For each of the $2^{4l}$ possible **pairs** of $(C,U)$ settings across the branches, index the A members by their two transformed digit values before adding $V$. The prescribed high portion $[e_0,e_2)$ gives a cyclic interval of length $2^{e_0-e_1}$ in each coordinate after subtracting the corresponding $V$. A range tree reports the Cartesian product as at most four ordinary rectangles in $O^*(1+Z)$ time. It stores each point in logarithmically many nodes, sorting their second coordinates. Thus all tables across A cost $O^*(2^{v_A+4l})$, including construction. The executable fills them on demand. Each returned A member and coarse B group now has one true second syndrome, so mean reports are $O^*(2^{n-r_2-s_B})$.

**Third lookup.** For one such A member, B's entire missing $h_B$-bit output digit through $E$ is prescribed. Apply the same digit formula with owners exchanged. Its mapping is bijective. Undo the final offset, multiply by $K_2^{-1}$, XOR the known unshifted digit, and subtract the middle offset. Retrieve the exact pair of top B digits from its group dictionary. All returned seeds satisfy $r_3$ independent rows. The mean cost of their full-target checks is $O^*(2^{n-r_3})$. A physical seed has unique ownership carries, an original group on each side, and a unique path through the two indexed lookups. Repeated records in a group retain their raw words. [Three-syndrome solver](windows.py)

Together the mean exponent is at most
$$
 \max\{v_A+4(h_A-h_B),\ n-v_A,\ v_A+3r,\ n-r-s_A-s_B,\ n-r_2-s_B,\ n-r_3\}+O(\log n).                   \tag{6}
$$
At $r=5.6T$, $h_A=10T$, $h_B=1.25T$, the first three terms are $55.25T$, $43.75T$, $37.05T$. The coarse-pair, A-member and final charges are $56.4897862219\ldots T$, $56.4268420187\ldots T$, and $54T$. The window width is $29.2T$. For the limiting width use units of $T$ and take the boundary values
$$
 h_B=2.5/(2-\delta_3),\qquad h_A=(52.5+7h_B)/6,\qquad
 r=7.5-4\delta_3-(h_A-4)\delta_2 .
$$
They give $(64-r)/2=29.2403464067\ldots$. Decrease $h_B$ and then $h_A$ slightly to make the table and A-member charges strict, and increase $r$ slightly for the coarse-pair charge. The other costs and geometric inequalities have fixed slack, as checked with rational intervals. Shorter windows inherit independence. [Rate checks](rates.txt)

## 4. A global top-digit table reaches $30.5845T$

Keep the same window matrices. Group **both** owners at the same middle precision $c=n-h$ in both branches, with $d_0\le h\le\min(a,b)$. For example, assign A the residue classes of raw positions $[n-h,n-h/2)$ and B all others. In the parameter region $h/2\ge d_0$, A owns $v_A=h+O(1)$ bits. Both owners have compressed columns. Across their two groups the total saving is
$$
 S=\delta_3d_0+\delta_2(h-d_0).
$$
Boundary carries and the number of ownership intervals are constant. Use the first lookup from §3. The coarse pairs cost $O^*(2^{n-r-S})$ in target mean, including false carry probes. Discard pairs failing the true first syndrome.

Put $e=n-b-h$, $J=e+w$, and choose $0\le j\le h$ with $r\le e\le e_0$, $J+j\le n$. A surviving group pair fixes the two low middle words $l_i=y_i\bmod2^c$. Write $Z_i=y_i\gg c$, $U_i=(l_i\gg e)\bmod2^h$, and clear the $h$-bit digit at $e$ in $A_b(l_i)$ to obtain $B_i$. The two copies of the missing top digit are disjoint, giving the full-word identity
$$
 x_i=K_2B_i+2^e K_2\big((Z_i\mathbin{\rm xor}U_i)+2^b Z_i\big)\pmod N .       \tag{7}
$$
The high row $e_0+t$ reads $x_{L,e_0+t}\oplus x_{H,r+t}$. For $0\le t<e-r$ the right bit is known from the coarse pair. Therefore the left output digit $[e_0,J)$ is prescribed. The unshifted copy $2^b Z_L$ in (7) remains valid when $J$ passes the end of the known middle prefix.

For $j=0$, sort the $2^h$ numbers $K_2((Z\mathbin{\rm xor}U)+2^b Z)\bmod2^w$ for every $h$-bit $U$, retaining $Z$. These $2^{2h}$ entries are shared across every group and carry phase. After subtracting the offset from $K_2B_L$, the prescribed high digit is a single cyclic interval of length $2^{e_0-e}$. Each hit recovers the whole left middle word and hence a single seed. This already reaches $30.1313444819\ldots T$.

**Coupled extension.** For $j>0$ the next $j$ right bits begin at $e$, exactly where the right top digit first enters. Put $s_i=K_1^{-1}l_i\bmod2^c$. The first-shift words' top digits are the raw words' top digits since $h\le a$. For the physical carry $b_c$ into bit $c$ in $u+G$,
$$
 Z_H=Z_L+\Delta\pmod{2^h},\quad
 \Delta=K_1((G\gg c)+b_c)+\lfloor K_1s_H/2^c\rfloor-\lfloor K_1s_L/2^c\rfloor .
$$
Use the phase's carry or try its two possible values and verify it. Thus the required right digit at $[e,e+j)$ is
$$
 Y(Z)=K_2\big(((Z+\Delta)\bmod2^j)\mathbin{\rm xor}(U_H\bmod2^j)\big)+V_H\pmod{2^j},
 \qquad V_i=\lfloor K_2 B_i/2^e\rfloor .
$$
For each $U_L$ and each triple $(\Delta,U_H,V_H)\bmod2^j$, compute from (7) the low $w$ bits $f_0$ and the following $j$ bits $f_1$ of $K_2((Z\mathbin{\rm xor}U_L)+2^b Z)$. The target block $t_*=t_{[J,J+j)}$ is fixed for the entire query. Assign this $Z$ to the **one** bucket
$$
 (t_*\mathbin{\rm xor}Y(Z))-f_1\pmod{2^j}.
$$
Sort by $f_0$ inside each bucket. This costs $O^*(2^{2h+3j})$. To query the old cyclic interval, also split it at the carry threshold for $f_0+(V_L\bmod2^w)$. On each resulting interval that carry $b'$ is known. Retrieve exactly the bucket $(V_L\gg w)+b'\bmod2^j$. These comparisons impose both the original $e-r$ high rows and the additional $j$ rows. Inverting the recovered left middle word, checking the two true owner keys and the ownership carries, and checking the full observation gives exactly one emission per physical solution.

For each coarse pair, carry guess and possible $Z$, there is a unique first syndrome and a unique supported target block of $e-r+j$ higher rows if its first syndrome is correct. These target coordinates are disjoint. Uniform-target averaging therefore charges the global-table hits at most $O^*(2^{n-S+h-e-j})$ in total. This count includes hits having the wrong raw owner keys. The complete bound is
$$
 \boxed{\max\{v_A+3r,\ n-v_A,\ 2h+3j,\ n-r-S,\ b+2h-S-j\}+O(\log n).}       \tag{8}
$$
There is no individual member scan after a coarse hit. [Global table and physical reporter](topdigit.py)

| Window $w/T$ | $h/T$ | $j/T$ | Mean exponent per $T$, rounded up |
|---:|---:|---:|---:|
| 30 | 16 | 0 | 56.413678 |
| 30.1 | 16.5 | 0 | 56.474003 |
| 30.5 | 19.5 | 5.1 | 56.435949 |
| 30.53 | 19.6 | 5.2 | 56.468014 |

In units of $T$, set $h=(113/6+29.5+4\delta_3-4\delta_2)/(8/3-\delta_2)$, $j=(56.5-2h)/3$ and $r=7.5-4\delta_3-(h-4)\delta_2$. The final three charges in (8) equal $56.5$ here, giving $h=19.8758972085\ldots$, $j=5.5827351942\ldots$, $w=(64-r)/2=30.5845296114\ldots$. Decreasing $h$ slightly while keeping $j$ fixed makes the table and digit-hit charges strict. Increasing $r$ slightly compensates the smaller group saving. All other inequalities have fixed slack. For $j=0$ the corresponding limiting cut solves $(2-\delta_2)h=29.5+4\delta_3-4\delta_2$. These endpoints describe these bounds and the constructed family. [Rational enclosures](rates.txt)

**Generic matrices and the Wave 18B low run.** The matrix result is an explicit family for all strides and multipliers. For independent uniform invertible halves, the expected number of nonzero equations supported in both low $r$-bit prefixes is $(2^r-1)^2/(2^n-1)$, by intersecting their two independent uniform $r$-dimensional annihilator spaces. For the cuts above, the first quotient is empty with probability tending to one. This proof therefore gives no generic-halves improvement. On the Wave 18B low visible run the two-lane transfer bounds the *number* of admissible raw pairs by $O(2^{(2-\delta_2)\ell})$. Inserting this density in its three-run witness formula gives $64-(30+10\delta_2)/(4+\delta_2)$ per $T$, or $56.3368027367\ldots$. Its sufficient index-overhead threshold is $\delta_2/3=0.0931171243\ldots$. The witness formula alone does not price the index. There is also an exact obstruction to a direct reuse of the record grouping. At $M=[I\mid I]$ the Wave 18B quotient by the high columns equals the complete low output prefix on each individual posting. Every group preserving that key is a singleton, for every stride. This obstructs that unmodified interface and leaves alternative joint low-run indexes open. The universal all-matrix, all-stride exponent remains $113/128$.

## 5. Verification and reproduction

All **297** sorted answer lists matched independent brute force, across **209,796,688** oracle points. The first eight suites cover every integer width 12 through 24, plus 64. Three additional comparisons exercise arbitrary-precision arithmetic on a 144-bit physical section with 72-bit table keys. The reduced-width difference, range and matrix controls scan whole seed domains. The paired-chain and folded controls scan whole refined cubes, including every vertex of each native $2^{20}$-seed cube. Native prescribed-difference and cyclic-range oracles use fixed exterior output bits. Native local-window controls use 19 free raw bits including three- and two-lane windows. Global-table controls use 6-, 12- and 18-free-bit raw sections. They include the full 20-bit hidden digit with a 5-bit coupled extension, alternating stride, and production constants. Multiple-exterior strip controls compare the entire abstract translation relation, including all-output zero-difference targets. Empty and multiple-solution cases exercise duplicate handling.

| Reporter | Answer-list comparisons | Independent oracle points |
|---|---:|---:|
| Variable-width physical translation, three policies or list implementations | 84 | 67,624,960 |
| Multiple-exterior, mixed-rank translation strips | 28 | 489,984 |
| Cyclic differences | 14 | 33,681,408 |
| Folded saddle | 14 | 1,049,552 |
| Two modular equations on paired chains | 108 | 4,198,208 |
| Two-owner local window solver | 16 | 35,123,200 |
| Global hidden-digit window solver | 15 | 33,816,576 |
| Coupled global hidden-digit window solver | 15 | 33,812,544 |
| Three window reporters on the same 144-bit section | 3 | 256 |

Run from this directory with Python 3.10+ and NumPy. The scripts import arithmetic, elimination, four-list and independent oracle helpers from prior waves read-only. Decimal entries in the rate certificate are lower endpoints of rational intervals of width $10^{-10}$. Bisection isolates algebraic roots and a rational atanh series bounds logarithms. The three-lane and two-lane inequalities use integers throughout weight generation and validation.

```sh
set -eo pipefail
export OPENBLAS_NUM_THREADS=1
python -B certificate.py finite | diff - finite.txt
python -B transfer.py | diff - transfer.txt
python -B certificate.py rates | diff - rates.txt
for suite in hull strip range fold saddle windows top pairedtop
do
    python -B verify19.py "$suite" | diff - "$suite.csv"
done
```

[Verification driver](verify19.py) · [Finite certificates](finite.txt) · [Hull](hull.csv) · [Multiple exteriors](strip.csv) · [Cyclic range](range.csv) · [Folded saddle](fold.csv) · [Paired chain](saddle.csv) · [Local window solver](windows.csv) · [Global digit](top.csv) · [Coupled global digit](pairedtop.csv)
