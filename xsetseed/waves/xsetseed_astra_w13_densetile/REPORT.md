# Wave 13A · Asymmetric output cuts and sparse affine tiles

For every odd multiplier pair and every stride, the low-output row solver now uses **$p=\lfloor a/2\rfloor$ bits of each branch**. Its uniform-target time is $O^*(2^{n-r(p,p)})$. An invertible-halves example with **full high-column rank $R_{20n/64}=40n/64$** and **zero** previously used low-row rank takes **$O^*(2^{50n/64})$**. A different example, with five bits of relative displacement per 64 bits of word width, takes **$O^*(2^{55.489239n/64})$** by asymmetric high-column tabulation. The symmetric Wave 12B tabulation has a build/query exponent of at least $57.310765n/64$ on that example.

For uniform dense observations, a second moment gives the sharp leading probability that a tile contains a deterministic interval hit. An exact algorithm with only point-membership access needs **all $N^2$ probes on an empty tile** of a typical matrix. A bounded-refinement lower bound survives every preselected balanced affine ordering and logarithmic-bit secondary phase protocols. A graph-dependent choice of basis can defeat the matching argument, even with explicit finer incidences, on a growing binary-linear multiplier family. The all-matrix, all-multiplier exponent stays at $113/128$. [Campaign](../../MATH_AND_WAVES.md) · [Wave 12B](../xsetseed_astra_w12_jointtile/REPORT.md)

## Problem and units

Write $P=2^n$, $s=n/64$, $a=\lfloor(30n+32)/64\rfloor$, $b=\lfloor(27n+32)/64\rfloor$, $A_j(x)=x\oplus(x\gg j)$, $F=K_2 A_b K_1 A_a$, $I=K_1^{-1}$, $J=K_2^{-1}$, $V(x)=I A_b^{-1}(Jx)$. Multiplication is modulo $P$. List every $u$ with $M_LF(u)\oplus M_HF(u+G)=t$, where $M=[M_L\mid M_H]$ has binary rank $n$. An exact pair satisfies

$$
 \|V(x_H)-V(x_L)-G\|_P\le W=2(2^{n-a}-1),\qquad L_0=2W+1.
$$

Indeed $A_a$ changes its input by at most $2^{n-a}-1$ as an integer. This necessary test is the deterministic interval test. The existential test lets both missing high digits vary independently. The solver expectations concern uniform $t$. The algorithms are complete for each $t$. $O^*$ hides polynomial factors. Scaled cuts have bounded rounding error.

## 1. Pinning the first-shift digits to one forward list

For prefix lengths $p_L,p_H\le\min(b,n-b)$, define

$$
 r=r(p_L,p_H)=n-\operatorname{rank}[M_L[:,p_L:n]\mid M_H[:,p_H:n]],\qquad p_\Sigma=p_L+p_H.
$$

Choose $0\le c\le a$. Give list A all seed positions whose residue mod $a$ is below $c$, and list B the rest. Let $m=\sum_{j\ge0}\min(c,(n-ja)_+)$ be the number of A bits and $e=(p_L-c)_++(p_H-c)_+$.

**Theorem 1.** Complete listing takes

$$
 O^*\!\left(2^m+2^{n-m}+2^{p_\Sigma-r}+2^{m+p_\Sigma+e-r}+2^{n-r}\right). \tag{1}
$$

Space $O^*(2^m+2^{n-m}+2^{p_\Sigma-r})$ suffices. In particular $p_L=p_H=c=\lfloor a/2\rfloor$ gives $O^*(2^{n-r(p_L,p_H)})$. At $r=p_L$ and $r=2p_L$ the rates are $49s$ and $34s$, respectively. Every family with $r(p_L,p_H)>(7.5+\epsilon)s$ for a fixed $\epsilon>0$ beats the frontier at this cut.

**Proof.** The A/B ownership changes at most five times. Guess the incoming carries of $u+G$ at those boundaries. In each owned band, add the corresponding digit of $G$ and its guessed incoming carry, and check the outgoing carry at each internal boundary. Every seed occurs in exactly one compatible pair and transcript. The shift by $a$ preserves ownership. The two contributions to each $A_a$ word have disjoint bit supports, so their integer sum is the word. After multiplying by $K_1$, each middle word is $A_i+B_i\bmod P$ for $i=L,H$. In **both** branches $B_i=0\bmod 2^c$.

Quotienting syndromes by the exterior column span gives a rank-$r$ map on the $p_\Sigma$ low output bits. Enumerate its $2^{p_\Sigma-r}$ solutions for the projected target. Multiply each low output by $J$ at its own precision to obtain a permitted pair $w_L,w_H$. For a B label store its digits $B_{i,0},B_{i,b}$, of width $p_i$ at positions $0,b$. For an A label and a permitted pair, try each $B_{i,0}$ divisible by $2^c$ and the carry $c_i\in\{0,1\}$ into bit $b$ of $A_i+B_i$. There are $4\cdot2^e$ choices. Put $v_i=(A_i+B_{i,0})\bmod 2^{p_i}$. The complementary digit follows from

$$
 B_{i,b}=(v_i\oplus w_i)-(A_i\gg b)-c_i\pmod{2^{p_i}}.
$$

Look up these four B digits. For each returned entry check the two actual carries, then the complete observation. Every seed passing the full test has one choice with its true carries. For any fixed label pair each carry guess specifies exactly one projected syndrome, with match probability $2^{-r}$ over the target. Thus the visits, including failed carry guesses, average $4\cdot 2^{n-r}$. Building lists, solving the affine prefix system and issuing the lookups give (1). Ordered dictionaries suffice.

At $p=c=\lfloor a/2\rfloor$, there are two full A bands and a third of size $n-2a+O(1)$. Thus $m=n-a+O(1)$, $m+2p=n+O(1)$, $e=0$, $r\le2p$. All terms meet the claimed bound. The earlier balanced-list argument guessed the low digits of both sums for each query. The one-sided divisibility removes those guesses. [Wave 12A, Theorem 1](../xsetseed_astra_w12_affinesplit/REPORT.md)

**Separation.** Take $n=64s$ with integral $s$. In $M=[S\mid S B]$ use any invertible $S$. The permutation $B$ swaps the lowest two $8s$-bit bands, preserving order within each, and reverses the remaining $48s$ positions. Then $r(8s,8s)=0$, $r(15s,15s)=14s$, giving $50s$. For $d\le27s$, the nullity of the top-$d$ columns is $(2d-48s)_+\le6s$. Enumerating all symmetric projected bases costs at least $2^{58s}$. The columns are fully independent through $d=24s$. Wave 12A's stated general balanced cost with a larger $p$ also misses the frontier. For $8s<p\le16s$, $r=2p-16s$ and its lookup exponent is $32s+4p-r$. Above $16s$, even $r\le p$ gives at least $32s+3p$. Arbitrary common row mixing can make both displayed halves dense.

## 2. Unequal high cuts and a complete modular table

Delete the top $d_L,d_H\le b$ output bits. Write $R$ for the rank of the deleted columns, $z=d_L+d_H-R$ for their nullity and $h=n-2b$. Classify each position of the deleted bands by whether **one or both** branches vary and whether **two or three** copies survive in $A_b^{-1}$. The top $h$ positions have three copies. Let $m_j$ count positions of each type and compile any $t_j$ of them, independently of the data.

| Type $j$ | Build factor $B_j$ across profiles | Mean query factor $Q_j$ if omitted |
|---|---:|---:|
| One branch, two copies | 4 | 2 |
| One branch, three copies | 8 | 2 |
| Both branches, two copies | 10 | $7/2$ |
| Both branches, three copies | 36 | $15/4$ |

**Theorem 2.** For every full-rank observation, every odd $K_1,K_2$, and every $G$, the time is

$$
 O^*\!\left(\prod_j B_j^{t_j}
      +2^{n-z}\prod_j Q_j^{m_j-t_j}
      +L_0\,2^R\right). \tag{2}
$$

Choosing a certificate from (1), (2), and the earlier bounds gives a sufficient matrix class. Both orders of the cuts and all table splits are available.

**Proof.** Projecting the observation fiber onto the undeleted bits gives an affine space of dimension $n-z$, with $2^z$ points over each projected base. Gaussian elimination enumerates these bases. For a branch's fixed low word $x_0$ let $w_0=Jx_0\bmod 2^{n-d_i}$, $y_0=A_b^{-1}(w_0)$. Its completions in the $w=Jx$ coordinates range freely in the missing top digit. Since $3b\ge n$ and $d_i\le b$, a selected bit $2^j$ in that digit contributes to $V$ the weight

$$
 I\big[2^j+\sigma(2^j\gg b)+\tau(2^j\gg 2b)\big].
$$

A clipped copy contributes zero. The signs come from the bits of $y_0$ at the copies. The variable bands on one side are disjoint. Complement the left selections and subtract the all-selected left baseline. Now both sides' selection weights enter with positive sign.

A single two-copy bit has two types of weight, each with two selections. A three-copy bit has four types. For a shared position sort the two types. Equal types give three choices $0,w,2w$. Unequal types give four. Summing over unordered profiles gives $2\cdot3+4=10$ or $4\cdot3+6\cdot4=36$. Store the modular sums of the compiled positions, sorted separately per profile. For every remaining combination query the full circular interval in that table. On a successful sum expand both orientations of each equal-type singleton. Invert the digit coordinates, check $M$, then recover $u=A_a^{-1}V(x_L)$ and check $F(u+G)=x_H$. These choices are disjoint and exhaustive, including coincident numeric sums from different selections.

Uniform target followed by a uniform projected base gives uniform independent ambient low words, because every base occurs for exactly $2^R$ targets. The decoder from $w_0$ to the low bits of $y_0$ is invertible triangular. Thus the live sign bits used at different positions are independent fair bits. At a shared position the equal-type probabilities are $1/2$ and $1/4$, giving the query factors in the table. Summing the independent raw completions across targets counts each arbitrary raw word pair $2^R$ times. There are $P L_0$ ambient interval pairs, so their mean number before the matrix check is exactly $2^R L_0$. This prices the orientation expansions and all range reports. Tables can be cached in space bounded by the first term up to a polynomial, with a streaming projected-basis traversal.

**Non-aligned invertible example and optimum of (2).** Use $M=[S\mid S B]$ again. Reverse the low $32s$ positions. Within the upper $32s$ positions rotate the right indices upward by $5s$, wrapping inside that half. Measured from the top, right depths $5s+1,\ldots,5s+c$ map to left depths $1,\ldots,c$. For all cuts through $27s$,

$$
 z=\min(d_L,(d_H-5s)_+).
$$

The wrapped right positions start below the first $27s$ left positions. The old low rank at $8s$ is zero. For a prescribed positive nullity $c$, choose the minimal cuts $d_L=c,d_H=c+5s$. Larger cuts only add positions or replace a one-branch position by a costlier shared one in (2).

Use units of $s$ for this calculation and put $\gamma=\log_2 36,\ \beta=\log_2 10$. For $5\le c\le10$ there are $c$ shared three-copy, $10-c$ single three-copy and $c-5$ single two-copy positions. The all-compiled build exponent is $A(c)=(\gamma-1)c+20$. Balance $A(c)=64-c$ to obtain

$$
 c_*=\frac{44}{\log_2 36}=8.5107617592,\qquad
 T=64-c_*=\mathbf{55.4892382409}.
$$

The raw output exponent is $39+c_*=47.5107617592$. Even $c=8.5$ gives $55.5$. With cuts $(10,15)$, compiling all five solo positions and $8.91204597$ shared positions gives the partially tabulated rate $56.07460930$. To see optimality **within (2)**, $\log B_j\le3\log Q_j$ for every type. Hence any split with exponent $T'$ satisfies $T'\ge64-c$ and $4T'\ge A(c)+3(64-c)$. The first bound suffices for $c\le c_*$. The second increases from $c_*$ up to $10$, since $\gamma>4$. For $c\ge10$, $A(c)=10\gamma+(c-10)\beta+10$ and $\beta>3$, so it continues increasing. For zero nullity enumerating projected bases costs $2^n$.

On the symmetric cut $d\ge10$ the earlier Wave 12B theorem has build exponent $(d-10)\beta+v\gamma$ and query exponent $64-(d-5)+(10-v)\log_2(15/4)$. The minimum of their maximum is where $v=10$ and $d=(69+10\beta-10\gamma)/(1+\beta)$. Below that cut the base count increases. Above it the balanced slope is $(\beta\log_2(15/4)-\gamma)/(\gamma+\log_2(15/4))>0$ until $v=0$, after which build increases. This minimum is **57.3107655**. For $d<10$ even the base exponent exceeds 59. The asymmetric cut retains left bits that were needlessly tabulated on the symmetric cut.

![Optimized table build and query exponents for the five-bit displacement family](high-cuts.svg)

**Schur complements.** For invertible $M_L$ put $B=M_L^{-1}M_H$. Direct column elimination gives

$$
 r=p_L-\operatorname{rank} B_{[0,p_L),[p_H,n)},\qquad
 R=d_L+\operatorname{rank} B_{[0,n-d_L),[n-d_H,n)}.
$$

Thus the certificates apply directly to matrices with small off-diagonal rank, using different row and column boundaries. A rank-$e$ perturbation to $B$ can lose at most $e$ bits in either certificate's exponent at fixed cuts. For example the $50s$ family tolerates $e<(6.5-\epsilon)s$.

**What an interior rank alone supplies.** For low coordinates $L$ and a disjoint high or interior set $H$, let $U$ be the observation row space supported on $L\cup H$. Projecting away arbitrary $H$ bits leaves exactly $\dim U-\operatorname{rank}(U\to H)=r(L)$ independent low constraints. Guessing the $H$ syndrome and taking the union of the resulting low lists therefore recovers the same projected low candidates. A gain from both sets needs a joint test before that union is materialized. At raw base zero, $J2^i$ can have any prescribed pattern above its set bit $i$ as the odd unit $J$ varies. These observations identify two limitations of directly transferring the high-band proof to scattered bits.

## 3. Asymmetric LLL expansion and the cost of implicit filtering

For the Wave 12B unrestricted **existential** reporter leave $r_L,r_H$ unexpanded upper digit bits, and use its common enclosing lattice box on the larger residual. Put $x=\min(r_L,r_H)$, $y=\max(r_L,r_H)\le h$. The larger input list costs $2^{2k-x}$. There are $2^{4k-x-y}$ expanded record pairs. In modulus $2^{n-y}$ the two lower uncertain limbs have widths $O(2^y)$. The fixed-dimensional dual lifting bound prices a constant-enlarged box by $O(W2^{2y})$ residues. Random full completions are uniform on the ambient word product on the target-and-tile average. Thus the joint candidate upper bound is $O^*(2^{4k-x+2y-a})$. Allowing zero change at the smaller residual's already fixed positions lets the existing joint templates run at width $y$. A complete exact residual table on a hit costs at most $O^*(36^y)$ in shared preprocessing. [Wave 3 lifting proof](../xsetseed_astra_w3_lll/REPORT.md) · [Wave 12B, Theorem 2](../xsetseed_astra_w12_jointtile/REPORT.md)

The optimal **certified majorant** takes $y=x$, then $x=a/2-k+O(1)$. Input and candidates give exponent $3-a/(2k)$ in base $N=2^k$. At $k/s=10,11,11.37$ it is $1.50000,1.63636,1.68074$. The actual break-even powers are $1.25000,1.31818,1.34037$. Unequal depths alone do not improve this estimate. More selective indexes may have lower costs.

**Theorem 3 (fixed subdivisions).** Put $r_*=\lfloor a/4\rfloor,\ R_*=2^{r_*}$. Partition the $N^2$ edges of a tile into canonical blocks, fixed before sampling its private word maps and translation. Suppose the largest number of edges at one vertex in any block is $\Delta$. Each block uses a fixed partition of the common phase circle into at most $B$ cells. Allow it also a deterministic $q$-bit interactive protocol on the two actual phase values, required to accept all equal phases. At or above the cut, charge a visit for every same-cell pair accepted by the protocol. Below it, require a charged finer tagged endpoint for each such edge. One charged object can serve at most $D$ distinct block-endpoint incidences. For $S=B2^q\le P$ the mean tile cost on the random chart ensemble below is at least

$$
 \Omega\!\left(\frac{N^2}{D(S+\Delta)}\right). \tag{3}
$$

In particular the $2^{n-a/4}$ whole-graph exponent survives polynomial refinement above $R_*$ cells, $q=O(\log n)$, and polynomial sharing on every preselected product of affine $R_*$-point flats. It also survives genuinely mixed affine $2r_*$-dimensional flats when **both** coordinate projections have dimension at least $r_*$. Their fibers have size at most $R_*$. For $B=R_*^{1+\epsilon}$ the bound with $q=0,D=1,\Delta\le R_*$ is $\Omega(2^n/R_*^{1+\epsilon})$ over all tiles.

**Proof.** Each accepting leaf of a deterministic protocol is a rectangle, by induction on the transcript. Group each diagonal phase value by its leaf. All cross pairs within a group pass. Intersect these groups with the original phase cells and cut them into pieces of size at most $\lceil P/S\rceil$. There are at most $2S+1$ pieces. Independent uniform phases land in a common piece with probability between $1/(2S+1)$ and $O(1/S)$.

Use independent random affine injections of the own labels into the $n-k$ raw low bits and independent uniform affine own top maps, leaving opposite top contributions fixed and taking a uniform full translation. This ensemble can have invertible halves. Use identity opposite top tags and complete the own low injections with outer bases on each side. Conditional on the whole left map, two right words at distinct column labels in a common row are independent uniform full words conditioned on distinct low parts. The conditioning costs at most $(1-2^{-(n-k)})^{-1}$, and the right cross tag in the row is fixed. Joint success on two such edges is $O(S^{-2})$. The column case exchanges sides. These estimates apply to any fixed grouping of the vertices. The same two-edge upper bound holds whenever the column labels differ, by conditioning on the left map even if the rows also differ.

In a block of $m_B$ edges, the common-piece edge count $E$ has mean $\Omega(m_B/S)$. Its endpoint degrees satisfy $\mathbb E\sum_v d_v^2=O(m_B/S+m_B\Delta/S^2)$. Independent random edge priorities retain a matching by keeping edges minimal at both endpoints. Summing their conditional retention probabilities and applying Cauchy–Schwarz gives at least $E^2/\sum_v d_v^2$ in expectation, with the empty case contributing zero. A second Cauchy–Schwarz after averaging yields an expected matching of size $\Omega(m_B/(S+\Delta))$. Its edges cost visits or distinct tagged incidences. Sum over the partition and divide by $D$. For a positive-fraction version, use precision $S_1=\max(S,\Delta)$ in the piece size cap. When $S_1\le N^2$, the two-edge bound gives second moment $O((N^2/S_1)^2)$ for the total common-piece edge count. The sum of block matching sizes is bounded by that count and has mean $\Omega(N^2/S_1)$. Cauchy–Schwarz on its upper tail gives a positive probability of that order of matching size. A full translation decomposes into a target, an outer tile index and a private origin. Averaging fixes a graph and private origin with the same order of uniform-target total cost. In the positive-fraction range one can fix them so a constant fraction of targets has a constant fraction of such tiles. Block-dependent partitions and protocols may be specified in advance. A predicate whose left side can be summarized in $q$ one-way bits is covered by the same proof. The uniform diagonal requirement applies to filters that preserve every deterministic interval hit throughout the word universe. A filter calibrated only on its particular graph need not meet it.

### An adaptive basis can defeat the matching witness

**Theorem 4.** Suppose each $K_i\in\{1,1+2^{n-1}\}$ and $G=g+\eta 2^{n-1}$, $\eta\in\{0,1\}$, $0\le g<2^{n-a+1}$. The lower bits of $g$ can be dense and odd. On transverse physical tiles with $r_*\le k\le2r_*$, there is a graph-dependent affine ordering with target-and-tile mean cost

$$
 O^*\big(N+(N/R_*)^2+N^2/2^{a-1}\big)=O^*(N).
 \tag{4}
$$

It reports every deterministic interval hit, using $R_*$ coarse cells and explicitly materializing tagged incidences below every live canonical block. On transverse tiles this disproves an extension of the matching lower bound to graph-chosen flags with the old “every multiplier and stride” quantifier. The construction uses binary linearity of the inverse phases.

**Proof.** Multiplication by $1+2^{n-1}$ XORs the low bit into the high bit. Hence $V$ is binary linear. Let $H_j=\operatorname{top}_j V(x_L)\oplus\operatorname{top}_j V(x_H)$, affine in the two tile labels. Use ordinary top-$r_*$ bins on $V(x_L), V(x_H)-G$ for the coarse cells. For $j=r_*$ or $\ell=a-1$, a genuine interval hit forces $H_j$ to belong to a set $C_j$ of at most $2j+1$ masks. Indeed the bin width $T=2^{n-j}$ satisfies $g<T,\ W<T$. After removing the top half-word flip, the two high bin integers differ modulo $2^j$ by $-1,0,1,$ or $2$, since the difference inside the floor is $g+[-W,W]$ plus a low remainder in $[0,T)$. A unit increment or decrement XORs a low run of ones. A double increment XORs such a run shifted by one bit. Restore the fixed flip. The same conclusion at $j=r_*$ holds for **every** pair sharing an actual coarse cell, since their phase difference after subtracting $G$ has circular magnitude smaller than $T$.

Choose a subspace $E\le\mathbb F_2^{r_*}$ of dimension $2r_*-k$. The inverse image of $E$ under each private linear contribution to $H_{r_*}$ has dimension at least $r_*$, irrespective of rank. Choose $r_*$ flag directions on each side inside this inverse image and extend to bases. At the canonical cut, $H_{r_*}\bmod E$ is constant on each $R_*\times R_*$ block. The block quotient is obtained from its affine index in polynomial time. Check all $(N/R_*)^2$ indices and discard those outside $C_{r_*}\bmod E$. These blocks have no same-cell pairs. On uniform targets, tiles and canonical blocks the quotient is uniform. Adding a uniform within-block point recovers a uniform ambient pair and preserves the quotient. Only $O^*(N/R_*)$ blocks are live on average. Already their **total canonical matching capacity** is $O^*(N)$, without any assumption on how deeper blocks are handled.

Split each live block one level on both sides. In each child explicitly build its tagged lists of unary contributions to $H_\ell$. For each left key and each mask in $C_\ell$, report the equal translated XOR key on the right. Check every proposed pair by the full circular interval and seed equations. The cost is $O^*(R_*)$ plus proposals per live block. The unconditional expected number of proposals per tile is at most $N^2|C_\ell|/2^\ell$, since uniform ambient phases have uniform high XOR and each pair belongs to only one child. This proves (4), including all finer list construction. The coarse matching-capacity counterexample uses only the original $R_*$ cells. The implemented reporter uses higher precision **after** paying for the child lists.

Low algebraic degree or small paired-input carry width by itself cannot enforce (3). Given the two actual numerical phases, the exact circular interval is the union of three tests $(x-y+jP)^2\le W^2$, $j=-1,0,1$, with $G$ already subtracted on the right. Equivalently, a synchronous automaton on both actual bit strings can subtract and compare with the two fixed endpoints, using a constant number of carry/borrow states. Such predicates can suppress all collision false positives if a model grants their application before charging. The algorithmic issue is the cost of finding the surviving pairs.

## 4. Typical dense-matrix occupancy and oracle complexity

**Theorem 5.** Fix the arithmetic parameters before sampling a uniform full-row-rank $M$. Consider the maximal transverse private spaces at width $k$, and all ambient translations. Let $Z$ be the tile hit count. Take $\rho=L_0/P$ for deterministic interval hits or $\rho=1/P$ for actual seeds, and $\lambda=N^2\rho=o(1)$. Except on an $O(2^{-k}+2^{2k-n}+\sqrt\lambda)$ fraction of matrices,

$$
 \Pr_{\rm translate}(Z=1)=\lambda(1-O(\sqrt\lambda)),\qquad
 \Pr_{\rm translate}(Z\ge2)=O(\lambda^{3/2}).
 \tag{5}
$$

The requested range has exponential slack. For each such matrix, every physical tile label can be the unique positive on a suitable translation, and there is an empty translation. Any exact point-membership decision tree must query $N^2$ points on each empty input when given only this oracle. If a query can test an arbitrary set of at most $b_0$ pairs, even a worst-input error allowance $\varepsilon<1/2$ requires at least $(1-2\varepsilon)N^2/b_0$ expected queries on an empty input.

**Proof.** The uniform kernel is an $n$-plane. Failure of surjectivity onto either side's low $n-k$ coordinates costs $O(2^{-k})$ by a union bound on nonzero annihilators in its row space. A nonzero kernel vector supported on the two top blocks costs $O(2^{2k-n})$. Outside these exceptions the two private $k$-spaces are disjoint and their own low projections are injective.

Uniform ambient translation makes the two words at one edge independent and uniform, so $\mathbb E_\tau Z=\lambda$ for every such matrix. To average distinct edges, independently transform each branch by $(x_{\rm low},x_{\rm top})\mapsto(Ax_{\rm low},x_{\rm top}\oplus Sx_{\rm low})$, with $A$ uniform invertible and $S$ uniform linear. This preserves the uniform transverse-kernel law and fixes cross high tags. For two edges with different column labels the two right own low words, after translation, are uniform conditioned on being distinct. The shear makes their top difference uniform. The translation makes the first top uniform. Fixed cross tags preserve this law. Conditional on the left map and translation, each prescribed left word allows exactly $\rho P$ right words. The joint event has probability at most $\rho^2/(1-2^{-(n-k)})$. If the columns coincide, exchange sides. Both relations have the same fiber size in reverse. Thus $\mathbb E_{M,\tau} Z(Z-1)\le(1+O(2^{-(n-k)}))\lambda^2$ conditional on transversality. The moments of the tile counts are independent of the choice of private basis. Markov gives $\mathbb E_\tau Z(Z-1)=O(\lambda^{3/2})$ for all but $O(\sqrt\lambda)$ matrices. Since $0\le\lambda-\Pr(Z=1)\le\mathbb E Z(Z-1)$, (5) follows. Occupancy is invariant under private origin shifts, so these probabilities are also the fractions of tile cosets.

A singleton translate exists by (5). Shifting its origin by private directions moves that hit to any specified label. An empty translate exists since $\lambda<1$. Couple the algorithm's random coins on the empty input and on the singleton at $v$. Until a query covers $v$ their replies agree. Their required acceptance probabilities differ by at least $1-2\varepsilon$. Consequently each $v$ is covered with that probability on the empty transcript. Sum over all $N^2$ labels. For exact listing or decision almost all physical translates incur this empty-input cost. The oracle statement admits all translated origins and hides the affine word maps and origin from the querying algorithm.

For bounded-error decision **averaged over the natural unplanted distribution**, the constant answer “empty” already errs with probability at most $\lambda$. For ordinary two-party communication with free local computation, owners of succinct affine private descriptions can exchange $O(nk)$ bits and solve locally. If the tile truth table is public and has $Z$ positive entries, evaluating a supplied label pair takes at most $\lceil\log_2(Z+1)\rceil+1$ bits by sending an active row identifier, and its real matrix rank is at most $Z$. A running-time lower bound for succinct arithmetic inputs would need to price more than these interfaces.

## Verification

All **117 whole-domain comparisons** matched the full sorted seed sets of independent forward scans. They cover every integer width $12\le n\le24$ and total **301,953,024 forward evaluations** and **2,756 recovered seeds**. The counts include reruns of some inputs at different table splits. The target set includes planted, unplanted, empty and multiple-solution cases. The first-multiplier choices include production truncations, truncations of the full published $Q=193$ Wave 5A multiplier, and the strengthened $Q=8191$ inverse. Strides include zero, half-word, all ones, a dense even value and the production stride.

| Complete reduced-width solver | Runs | Forward evaluations | Recovered seeds |
|---|---:|---:|---:|
| First-shift prefix join, including partial pinning, unequal output lengths, $r=p$ and $r=2p$ | 39 | 100,651,008 | 2,117 |
| Unequal high cuts, including rank above the larger cut and all-compiled optima | 52 | 134,201,344 | 595 |
| Graph-dependent flag reporter, entire dense observation fibers | 13 | 33,550,336 | 16 |
| Unequal residual lattice join, entire dense observation fibers | 13 | 33,550,336 | 28 |

The high-cut suites traversed 15,703,040 projected bases and expanded 21,269,713 genuine raw interval witnesses. The flag oracle independently checked every physical pair and agreed on all 95,433 interval hits. The residual suite also compared all 9,049,410 existential label pairs with independent sorted sweeps of 67,100,672 single-branch completions. Small command-line seed streams were separately compared to Python forward evaluation. [Small suites](small.jsonl) · [Rank extremes](extra.jsonl) · [All-compiled cuts](optimal.jsonl) · [Flag comparisons](aligned.jsonl) · [Residual comparisons](residual.jsonl)

**Native width.** All **38** native slices or tiles matched. Their distinct oracle workloads are shown separately.

| $n=64$ suite | Runs | Exhaustive reference | Result |
|---|---:|---|---|
| Forward prefix joins | 4 | 4,194,304 seeds | 4 planted seeds recovered |
| Asymmetric high projections | 10 | 285,212,672 raw word pairs and 8,192 graph-compatible pairs | All raw interval sets and all seed sets matched |
| Graph-dependent flags | 8 | 20,971,520 physical label pairs | All 4 planted hits recovered and all 4 unplanted tiles empty |
| Unequal residuals | 4 | 10,485,760 physical pairs and 20,971,520 single-branch completions | All 28,617 existential pairs and 4 planted seeds recovered |
| Dense-tile occupancy, general multipliers | 12 | 31,457,280 physical pairs | All 6 planted tiles singleton at the specified label and all 6 unplanted tiles empty |

Both native all-compiled high examples at $(d_L,d_H)=(9,14)$ or its reversal used **one** interval query per base after building 4,718,592 or 3,538,944 table terms. Four additional projected bases tested $+W,-W,W+1,-W-1$ explicitly. The 12 native occupancy tiles had full $R_{2k}=4k$, $k=10,11$. Another 26 reduced-width occupancy samples checked 2,048 pairs and found 27 interval hits, showing the larger finite-width collision rate. The exact native interval means for a uniform translate are $(2^{36}-3)2^{-44}$ at $k=10$ and $(2^{36}-3)2^{-42}$ at $k=11$. Matrix draws for these samples conditioned on both opposite top maps having full span. Equation (5) has only the transversality exception in its proof. [Native counts](native.jsonl) · [Optimal cuts](optimal.jsonl) · [Rank extremes](extra.jsonl)

On the native $k=10$ dense production tile, the $(4,5)$ residual split used 98,304 records, 26,149,672 grid lookups and 2,356,813 exact probes to recover 1,652 existential pairs. On the $k=11$ production tile, the $(4,3)$ split used 786,432 records, 160,790,564 lookups and 15,294,782 probes. Even the structured flag reporter made 475,136 and 1,187,840 fine-key lookups on representative native $k=10,11$ tiles. The fractional-cut exponents describe growth with word width. [Residual counters](residual.jsonl) · [Flag counters](aligned.jsonl) · [Exponent values](bounds.json)

## Reproduction

Run from this directory with Python 3.10+ and a C++20 compiler supporting 128-bit integers. The residual audit reuses the preceding wave's exact lattice/grid routines read-only. The two all-multiplier matrix solvers have no archive dependencies. Matplotlib is optional for regenerating the figure.

~~~sh
export TMPDIR="$PWD"
c++ -std=c++20 -O3 -Wall -Wextra -Wpedantic dense.cpp -o .dense
c++ -std=c++20 -O3 -Wall -Wextra -Wpedantic residual.cpp -o .residual
python -B audit.py gate
python -B residual.py gate
python -B audit.py small > small.jsonl
python -B audit.py native > native.jsonl
python -B audit.py extra > extra.jsonl
python -B audit.py optimal > optimal.jsonl
python -B audit.py aligned > aligned.jsonl
python -B residual.py > residual.jsonl
python -B audit.py bounds > bounds.json
python -B audit.py figure
~~~

The standalones **.dense forward** and **.dense high** print one unsigned seed per line. Start the decimal input stream with $n,K_1,K_2,G,t$ and follow it with $n$ pairs of left/right observation row masks, row zero first. For the forward solver append $p_L,p_H,c,\text{vary},\text{fixed}$. Set the last two to $2^n-1,0$ for the entire seed domain. For the high solver append $d_L,d_H,\text{compiled},\text{slice},x_L,x_H$. Compiled-mask bit $i$ denotes position $n-\max(d_L,d_H)+i$ in $Jx$. Use slice and the two words zero for the whole fiber. Slice one selects the projected base of the two supplied words, which must be consistent with the target for the projected-base audit. The flag and residual drivers generate complete chart inputs. The normal seed-stream entries for those are **.dense aligned** and **.residual solve**. [Core solvers](dense.cpp) · [Affine flag implementation](affine_tile.hpp) · [Audit driver](audit.py) · [Residual reporter](residual.cpp) · [Residual driver](residual.py)

**Remaining openings.** The new matrix certificates cover full-rank high columns and shifted low-rank cuts, but a uniform dense matrix typically has neither certificate. The optimal unequal residual-box estimate at $k=10s$ is still $N^{1.5}$ for existential reporting. For arbitrary dense-matrix arithmetic inputs, an exact deterministic-interval emptiness test below $N^{1.25}$ there remains open. Polynomial sharing and short phase protocols are priced by (3). Unbounded shared preprocessing, graph-specific filters, more selective fine cells and adaptive affine orderings for general odd multipliers remain candidates. The point-oracle lower bound establishes the cost of hiding the affine description. A succinct-input lower bound would have to account for access to it.
